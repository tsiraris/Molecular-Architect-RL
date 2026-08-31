"""
======================================================================================
Stage-5 S1a — Does the Boltz-2 Prior Contain the Cryptic-Open Switch-II State?
======================================================================================

Role in the Pipeline:
This module replaces a low-power proxy with a direct structural measurement. Stage-4 M6 showed
that receptor CONFORMATION does not change ranking correlation (apo 4OBE rho = +0.392 versus
holo 6OIM rho = +0.439, CI [-0.19, +0.28], P = 0.35). That is a statement about a weak downstream
proxy, NOT about conformational sampling itself: a null on a noisy 94-molecule ranking is
consistent with the model sampling the open state perfectly and with it never sampling it at
all. This script asks the structural question directly, at high signal-to-noise:

    Given ONLY the KRAS sequence and no ligand, does a 50-member Boltz-2 diffusion ensemble
    contain a member in which the cryptic switch-II pocket is OPEN?

The readout is a continuous RMSD against a crystallographic ground truth, not a rank correlation
over 94 noisy labels. One structural number replaces a low-power proxy, and the answer bears
directly on whether the pipeline's centre of gravity can move toward conformational sampling.

How it Works:
1. Superpose each ensemble member onto 6OIM using the STABLE CORE only — every residue EXCEPT
   switch I (30-40) and switch II (59-76). Superposing on the mobile region would smear the very
   difference under test; this is the same error the Stage-4 M3 global-Ca gate made, and it is
   deliberately avoided here.
2. Under that core-only transform, compute switch-II Ca RMSD against BOTH references:
       6OIM  = holo,  switch-II OPEN   (the target state)
       4OBE  = apo,   switch-II CLOSED (the null state)
3. Report the best member, the full distribution, and the best-vs-ensemble-size convergence
   curve, which says how much sampling the state actually costs — the number that determines
   whether this is a usable capability or merely a demonstrable one.

Residue Numbering (fault-class guard):
The PhysDock construct carries a leading G expression tag, so model residue N corresponds to
KRAS residue N-1, and the construct also DELETES a disordered loop. Hard-coding that offset
would repeat the Stage-4 "identity by convention" fault. More than that, a single constant
offset is provably wrong for this system: the construct deletes the disordered SED loop, so
crystal numbering jumps at ~106 while Boltz numbers its output contiguously. One offset is right
before the gap and off by three after it, which produced contiguous ~10 A register-shifted
blocks at residues 109-114 and 138-143 — a large, structured, entirely artefactual signal. The
correspondence is therefore built by SEQUENCE ALIGNMENT, which handles the gap without assuming
anything about it.

Pre-Registered Verdicts (declared before the measurement):
    best switch-II Ca RMSD to 6OIM <= 2.0 A
        -> PASS. Boltz-2's prior CONTAINS the cryptic-open state and samples it from sequence
           alone with no ligand present. Conformational sampling is validated as a structural
           capability. ConforMix-style guidance is then an efficiency improvement, not a
           prerequisite.
    2.0 A < best <= 3.5 A
        -> PARTIAL. The prior reaches the neighbourhood of the open state but does not resolve
           it. Inference-time guidance (ConforMix) is justified and becomes the next build item.
    best > 3.5 A, AND members cluster near 4OBE
        -> FAIL. The prior is closed-state dominated. Guidance alone will not fix this; an
           MD-trained ensemble generator (AlphaFlow / BioEmu / CG-MLFF) is required.

Also reported, and interpreted independently of the RMSD bands:
    d(6OIM) - d(4OBE) per member. Negative means the member is closer to the OPEN state than to
    the CLOSED one, which is the qualitative claim that matters even if absolute RMSD misses the
    2.0 A bar. It is reported separately because it survives calibration error in the bands.


CLI:
    python -m stage5.s1a_ensemble_open \
        --ens ../artifacts/stage5/apo_sweep \
        --holo ../data/kras/6oim_protein.pdb \
        --apo  ../data/kras/4OBE_receptor.pdb \
        --out  ../artifacts/stage5/s1a_ensemble_open.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

# -----------------------------------------------------------------------------------------
# Region Definitions And Pre-Registered Bands: The two switch ranges define what is EXCLUDED
# from the superposition core, which is the decision that makes the measurement unbiased. The
# two thresholds were fixed before the ensemble was generated, so the verdict cannot be tuned
# after seeing the distribution.
# -----------------------------------------------------------------------------------------
SWITCH_I = (30, 40)                                                                         # Canonical KRAS switch I, mobile and therefore excluded from the superposition core
SWITCH_II = (59, 76)                                                                        # Canonical KRAS switch II: the cryptic pocket region and the object of measurement
POCKET_RESIDUES = [12, 68, 95, 96, 99, 102]                                                 # The project's own pocket definition from configs/kras_g12c.yaml, scored and reported alongside the canonical range
PASS_RMSD = 2.0                                                                             # Pre-registered: at or below this the open state is judged present in the prior
PARTIAL_RMSD = 3.5                                                                          # Pre-registered: above this the prior is judged closed-state dominated

AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",  # Three-letter to one-letter residue map used for offset detection by sequence, with X for anything non-standard
       "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
       "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}


def _load_ca(path, chain=None):
    """
    Extracts alpha-carbon coordinates and residue identities from a structure file.

    How it works:
    Returns coordinates keyed by residue sequence number together with the one-letter sequence
    in residue order, so that a numbering offset between two files can be DETECTED by matching
    sequence rather than assumed from convention. Returning all three objects from one pass is
    what makes that possible: the sequence and the number list are index-parallel, so an
    alignment over the sequences yields residue-number correspondences directly.

    Args:
        path (str or Path): Path to a .pdb or .cif structure.
        chain (str, optional): Restrict to a single chain. Defaults to None (all chains).

    Returns:
        Tuple[dict, str, list]: (resnum -> xyz array), the one-letter sequence, and the
        ordered list of residue numbers.

    Example:
        >>> ca, seq, nums = _load_ca("6oim_protein.pdb", "A")   # doctest: +SKIP
        >>> seq[:5]                                             # doctest: +SKIP
        'MTEYK'
    """
    # -------------------------------------------------------------------------------------
    # Backbone Extraction: Alternate conformers are collapsed so residue lookup is one-to-one,
    # and hydrogens and waters are stripped because neither can contribute to a Ca metric and
    # both differ between a prediction and a deposit. Anything without an alpha carbon is
    # skipped rather than classified, which keeps ligands and ions out of a backbone fit.
    # -------------------------------------------------------------------------------------
    import gemmi                                                                            # Imported locally, consistent with the lazy-import convention in this repo
    st = gemmi.read_structure(str(path))                                                    # Parse the structure, auto-detecting PDB versus mmCIF so predictions and deposits share one code path
    st.remove_alternative_conformations()                                                   # Collapse alternate conformers so residue lookup is one-to-one and no residue contributes twice
    st.remove_hydrogens(); st.remove_waters(); st.setup_entities()                          # Strip hydrogens and waters, then rebuild entity bookkeeping so the model is internally consistent
    ca, seq, nums = {}, [], []                                                              # Accumulators for coordinates, one-letter sequence, and residue numbering, the latter two index-parallel
    for ch in st[0]:                                                                        # Iterate chains of the first model, which is the only model a prediction has
        if chain and ch.name != chain:                                                      # Apply the optional chain filter, used for the crystallographic references
            continue                                                                        # Skip chains the caller excluded, since a crystal may carry several copies
        for r in ch:                                                                        # Iterate residues of the retained chain in file order
            a = r.find_atom("CA", "*")                                                      # Look up the alpha carbon, absent for ligands and heteroatoms
            if a is None:                                                                   # Anything without an alpha carbon is not a polymer residue
                continue                                                                    # Ligands must never enter a backbone superposition, where they would distort the transform
            n = int(r.seqid.num)                                                            # Residue sequence number as deposited or predicted, which the two files number differently
            ca[n] = np.array([a.pos.x, a.pos.y, a.pos.z])                                   # Record the alpha-carbon position, keyed by this file's own numbering
            seq.append(AA3.get(r.name, "X"))                                                # Record the one-letter code, X for anything non-standard, so alignment degrades gracefully
            nums.append(n)                                                                  # Record the residue number in file order, keeping sequence and numbering index-parallel
    return ca, "".join(seq), nums                                                           # Return coordinates, sequence, and ordering together, which is what makes alignment-based mapping possible


def _kabsch(P, Q):
    """
    Computes the optimal rigid-body rotation mapping point set P onto point set Q.

    How it works:
    Standard Kabsch — centre both clouds, form the cross-covariance, decompose it — with an
    explicit reflection correction so the result is a proper rotation of determinant +1. The
    correction is not optional for a chiral molecule: an improper rotation would fit a mirror
    image, reporting a small RMSD for a physically impossible superposition.

    Args:
        P (np.ndarray): Source coordinates of shape (n, 3).
        Q (np.ndarray): Target coordinates of shape (n, 3).

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: rotation, centroid of P, centroid of Q.

    Example:
        >>> R, cp, cq = _kabsch(np.eye(3), np.eye(3))
        >>> np.allclose(R, np.eye(3))
        True
    """
    # -------------------------------------------------------------------------------------
    # Optimal Superposition: Both centroids are returned alongside the rotation because the
    # caller applies this transform to atoms that took no part in deriving it — the mobile
    # region — and that application needs the same centring the fit used.
    # -------------------------------------------------------------------------------------
    cp, cq = P.mean(0), Q.mean(0)                                                           # Centroids of the source and target point clouds, returned so the caller can transform atoms outside the fit
    H = (P - cp).T @ (Q - cq)                                                               # Cross-covariance matrix of the centred clouds, whose decomposition yields the optimal rotation
    U, S, Vt = np.linalg.svd(H)                                                             # Singular value decomposition yielding the optimal rotation; the singular values are not needed here
    d = np.sign(np.linalg.det(Vt.T @ U.T))                                                  # Determinant sign, detecting an improper rotation that would fit a mirror image of a chiral molecule
    return (Vt.T @ np.diag([1.0, 1.0, d]) @ U.T).T, cp, cq                                  # Proper rotation, transposed for right-multiplication, plus both centroids


def _build_map(model_seq, model_nums, ref_seq, ref_nums):
    """
    Maps reference residue number -> model residue number by sequence alignment.

    How it works:
    A CONSTANT offset is wrong for this system: the PhysDock construct deletes the disordered
    SED loop, so crystal numbering jumps at ~106 while Boltz numbers its output contiguously. A
    single offset is right before the gap and off by three after it, which produced contiguous
    ~10 A register-shifted blocks at 109-114 and 138-143 — a large, structured, entirely
    artefactual signal that would have been read as a real conformational difference. Alignment
    handles the gap without assuming anything about it: only positions inside a matched block
    contribute, so the deletion simply produces two blocks instead of one.

    Args:
        model_seq (str): One-letter sequence of the predicted model.
        model_nums (list): Model residue numbers, index-parallel with `model_seq`.
        ref_seq (str): One-letter sequence of the crystallographic reference.
        ref_nums (list): Reference residue numbers, index-parallel with `ref_seq`.

    Returns:
        dict: Reference residue number mapped to model residue number, for every position the
        alignment supports; residues in neither matched block are simply absent.

    Example:
        >>> _build_map("GMTEY", [1,2,3,4,5], "MTEY", [1,2,3,4])          # doctest: +SKIP
        {1: 2, 2: 3, 3: 4, 4: 5}
    """
    # -------------------------------------------------------------------------------------
    # Alignment-Derived Correspondence: Only positions inside a matched block are recorded, so
    # an unresolved or deleted region reduces the number of correspondences rather than
    # producing wrong ones. `autojunk` is disabled because its heuristic discards frequently
    # repeated elements, which over a protein alphabet would silently drop common residues.
    # -------------------------------------------------------------------------------------
    from difflib import SequenceMatcher                                                     # Standard library aligner; adequate for two near-identical sequences of the same protein
    mp = {}                                                                                 # Accumulator mapping reference residue number to model residue number
    for blk in SequenceMatcher(None, ref_seq, model_seq, autojunk=False).get_matching_blocks():  # Walk the matched blocks; autojunk is disabled so common residues are not silently discarded
        for k in range(blk.size):                                                           # Walk every position inside this matched block
            mp[ref_nums[blk.a + k]] = model_nums[blk.b + k]                                 # Pair the two residue numbers at identical positions within the block, gaps handled implicitly
    return mp                                                                               # Return the full correspondence, gaps included as simple absences rather than as wrong entries


def _rmsd_region(model_ca, ref_ca, off, core_ref, region_ref):
    """
    Superposes a model on the stable core, then scores RMSD over the mobile region.

    How it works:
    The transform is fitted EXCLUSIVELY on core residues that exclude switch I and switch II.
    Because the mobile region contributes nothing to the fit, the resulting regional RMSD is an
    unbiased measure of conformational difference rather than a self-confirming one — fitting on
    the mobile region would minimise exactly the quantity being reported. The core RMSD is
    returned alongside as the sanity check on the frame: a poor core fit means the regional
    number was measured in an unreliable coordinate system and cannot be interpreted.

    Args:
        model_ca (dict): Model alpha carbons keyed by model residue number.
        ref_ca (dict): Reference alpha carbons keyed by reference residue number.
        off (int or dict): Alignment map from reference to model residue numbers; an integer
            offset is still accepted for legacy calls and applied additively.
        core_ref (list): Reference residue numbers forming the stable superposition core.
        region_ref (list): Reference residue numbers of the region to be scored.

    Returns:
        Tuple[Optional[float], Optional[float], int]: core RMSD, region RMSD, and the
        number of region residues actually paired.

    Example:
        >>> _rmsd_region({}, {}, 0, [], [])                     # doctest: +SKIP
        (None, None, 0)
    """
    # -------------------------------------------------------------------------------------
    # Core-Only Fit, Region-Only Score: The resolver is chosen once by type, so the same code
    # serves both the alignment map and the superseded constant offset. Pairing requires a
    # residue to be resolved in BOTH structures, so unresolved density reduces the pairing
    # rather than corrupting it, and a pairing below thirty residues is refused outright
    # because a transform fitted on fewer is not determined well enough to score against.
    # -------------------------------------------------------------------------------------
    M = off if isinstance(off, dict) else None                                              # 'off' may now be an alignment map; an int is retained only for legacy calls
    g = (lambda r: M.get(r)) if M else (lambda r: r + off)                                  # Resolve a reference residue number to its model counterpart, by map or by additive offset
    core = [(model_ca[g(r)], ref_ca[r]) for r in core_ref                                   # Pair core residues resolved in BOTH structures, so unresolved density reduces rather than corrupts the fit
            if g(r) in model_ca and r in ref_ca]
    if len(core) < 30:                                                                      # Refuse to fit a transform on a pairing too sparse to be meaningful
        return None, None, 0                                                                # Signal an uninterpretable comparison rather than returning a misleading number
    P = np.array([c[0] for c in core]); Q = np.array([c[1] for c in core])                  # Assemble the paired core coordinate arrays in matching order
    R, cp, cq = _kabsch(P, Q)                                                               # Fit the transform on core atoms alone, excluding both switch regions so the score cannot confirm itself
    core_rmsd = float(np.sqrt((((P - cp) @ R + cq - Q) ** 2).sum(1).mean()))                # Core superposition quality, the sanity check on the fit itself and on the frame everything below uses
    reg = [(model_ca[g(r)], ref_ca[r]) for r in region_ref                                  # Pair mobile-region residues, which took no part in fitting the transform
           if g(r) in model_ca and r in ref_ca]
    if not reg:                                                                             # Handle a region entirely unresolved in one of the two structures
        return core_rmsd, None, 0                                                           # Return the core quality but withhold a region RMSD no residues support
    Pr = np.array([c[0] for c in reg]); Qr = np.array([c[1] for c in reg])                  # Assemble the paired region coordinates in matching order
    reg_rmsd = float(np.sqrt((((Pr - cp) @ R + cq - Qr) ** 2).sum(1).mean()))               # Apply the CORE-derived transform to the region and score it, never refitting on the region itself
    return core_rmsd, reg_rmsd, len(reg)                                                    # Return both RMSDs and the residue count actually compared, so a thin comparison is visible


def main():
    """
    CLI entry point: scores every ensemble member against the open and closed references.

    How it works:
    Loads both crystallographic references, derives the stable core and the scored regions from
    the OPEN reference's own resolved numbering, then walks every diffusion sample. The
    numbering correspondence is built once, from the first member, since all members share one
    construct. Each member is scored against both references under a core-only transform, and
    the ensemble is summarised by its best member, its distribution, and the best-so-far
    convergence curve that says how much sampling the state actually costs.

    Args:
        None. Reads all paths from the command line.

    Returns:
        None. Writes the verdict JSON and prints a human-readable summary.

    Example:
        $ python -m stage5.s1a_ensemble_open --ens ../artifacts/stage5/apo_sweep
    """
    # -------------------------------------------------------------------------------------
    # Argument Parsing: Both references are exposed rather than fixed, because the identity of
    # the OPEN and CLOSED states is the scientific content of this measurement and must be
    # auditable from the invocation rather than buried in the module.
    # -------------------------------------------------------------------------------------
    ap = argparse.ArgumentParser(description="Stage-5 S1a: cryptic-open state in the Boltz-2 prior")  # Instantiate the CLI parser with a description naming the structural question under test
    ap.add_argument("--ens", default="../artifacts/stage5/apo_sweep", help="Boltz output directory")  # The apo diffusion ensemble generated from sequence alone, with no ligand present
    ap.add_argument("--holo", default="../data/kras/6oim_protein.pdb", help="Open-state reference")  # The OPEN-state crystallographic reference, which defines the target state and the residue numbering
    ap.add_argument("--apo", default="../data/kras/4OBE_receptor.pdb", help="Closed-state reference")  # The CLOSED-state crystallographic reference, which defines the null state
    ap.add_argument("--ref_chain", default="A", help="Chain id in the crystallographic references")  # Chain filter for the deposits, which frequently carry several copies of the protein
    ap.add_argument("--out", default="../artifacts/stage5/s1a_ensemble_open.json")          # Destination for the machine-readable verdict and the full per-member record
    a = ap.parse_args()                                                                     # Parse sys.argv into a namespace holding the five resolved settings

    # -------------------------------------------------------------------------------------
    # Load References and Define the Stable Core: Every residue list is derived from the OPEN
    # reference's own RESOLVED numbering rather than from the canonical ranges directly, so a
    # residue unresolved in the crystal is excluded automatically instead of being requested
    # and silently dropped later. The core is the complement of both switch regions, which is
    # what makes the subsequent regional RMSD unbiased.
    # -------------------------------------------------------------------------------------
    holo_ca, holo_seq, holo_nums = _load_ca(a.holo, a.ref_chain)                            # Open-state crystallographic reference, whose resolved numbering defines every residue list below
    apo_ca, apo_seq, _ = _load_ca(a.apo, a.ref_chain)                                       # Closed-state crystallographic reference; its sequence is unused since mapping is built against the open reference
    core_ref = [n for n in holo_nums                                                        # Stable core: every resolved residue OUTSIDE both mobile switch regions, which is what the transform is fitted on
                if not (SWITCH_I[0] <= n <= SWITCH_I[1])
                and not (SWITCH_II[0] <= n <= SWITCH_II[1])]
    sw2_ref = [n for n in holo_nums if SWITCH_II[0] <= n <= SWITCH_II[1]]                   # Canonical switch-II residues, the primary scored region and the object of the pre-registered bands
    pkt_ref = [n for n in holo_nums if n in POCKET_RESIDUES]                                # The project's own pocket-residue list, scored and reported alongside as an independent view of the same question
    print(f"[S1a] core residues {len(core_ref)} | switch-II {len(sw2_ref)} | pocket-list {len(pkt_ref)}")  # State the realised sizes of all three residue sets, so a thin core is visible before any scoring

    # -------------------------------------------------------------------------------------
    # Score Every Ensemble Member: Both PDB and CIF outputs are collected, since Boltz's output
    # format depends on how the batch was invoked. An empty directory exits clearly rather than
    # producing statistics over nothing — the failure mode where a still-running or misnamed
    # ensemble silently yields a confident verdict over zero members.
    # -------------------------------------------------------------------------------------
    models = sorted(Path(a.ens).rglob("*_model_*.pdb")) + sorted(Path(a.ens).rglob("*_model_*.cif"))  # Collect every diffusion sample in both output formats, sorted so the convergence curve is reproducible
    if not models:                                                                          # Detect an empty or still-running ensemble directory
        raise SystemExit(f"no model files found under {a.ens}")                             # Exit clearly rather than reporting statistics over nothing
    print(f"[S1a] found {len(models)} ensemble members")                                    # State the ensemble size actually found, which the convergence curve is conditional on

    # -------------------------------------------------------------------------------------
    # Per-Member Scoring: The numbering correspondence is built ONCE, from the first member,
    # because every member shares the same construct and rebuilding it per member would cost
    # an alignment for no information. Each member is scored against both references and over
    # both residue definitions, and the qualitative open-versus-closed call is recorded
    # per member so it survives independently of the absolute RMSD bands.
    # -------------------------------------------------------------------------------------
    rows, off = [], None                                                                    # Accumulator for per-member results, plus the lazily built numbering correspondence
    for m in models:                                                                        # Iterate every diffusion sample in the ensemble
        mca, mseq, mnums = _load_ca(m)                                                      # Load this member's backbone and sequence; no chain filter, since a prediction carries one chain
        if off is None:                                                                     # Build the correspondence once, from the first member, since all members share one construct
            off = _build_map(mseq, mnums, holo_seq, holo_nums)                              # Alignment-derived map; supersedes the constant offset, which broke at the SED gap
            print(f"[S1a] alignment map built: {len(off)} residue correspondences")         # Report how many residues were actually mapped, so a thin correspondence is visible before scoring
        c_h, sw2_h, n2 = _rmsd_region(mca, holo_ca, off, core_ref, sw2_ref)                 # Switch-II RMSD to the OPEN reference under a core-only fit; the paired count is captured but unused here
        _, sw2_a, _ = _rmsd_region(mca, apo_ca, off, core_ref, sw2_ref)                     # Switch-II RMSD to the CLOSED reference, computed identically so the two are directly comparable
        _, pkt_h, _ = _rmsd_region(mca, holo_ca, off, core_ref, pkt_ref)                    # Same comparison over the project's pocket-residue list, an independent view of the same question
        rows.append({"model": m.name, "core_rmsd": c_h, "sw2_to_holo": sw2_h,               # Record every quantity for this member, including the core fit that licenses the rest
                     "sw2_to_apo": sw2_a, "pocket_to_holo": pkt_h,
                     "closer_to_open": (None if (sw2_h is None or sw2_a is None)            # Per-member qualitative call, independent of the absolute RMSD bands and robust to their calibration
                                        else bool(sw2_h < sw2_a))})

    # -------------------------------------------------------------------------------------
    # Aggregate, Build the Convergence Curve, and Apply the Pre-Registered Verdict: The
    # convergence curve is the practical number — best-so-far against ensemble size says
    # whether reaching the open state costs five samples or fifty, which is what determines
    # whether this is a usable capability or merely a demonstrable one. The verdict applies
    # bands fixed before the ensemble existed and pairs each with the action it licenses.
    # -------------------------------------------------------------------------------------
    v = np.array([r["sw2_to_holo"] for r in rows if r["sw2_to_holo"] is not None])          # Switch-II distances to the open state across the ensemble, excluding unscorable members
    va = np.array([r["sw2_to_apo"] for r in rows if r["sw2_to_apo"] is not None])           # Switch-II distances to the closed state across the ensemble, the null the open distances are read against
    best = float(v.min()) if v.size else None                                               # The headline statistic: the closest any member came to the open state
    curve = [float(v[:k].min()) for k in range(1, v.size + 1)] if v.size else []            # Best-so-far versus ensemble size, showing what sampling actually costs in practice

    if best is None:                                                                        # Guard the case where no member produced a scorable switch-II region
        verdict, action = "UNINTERPRETABLE", "No member yielded a scorable switch-II region."  # Refuse a verdict rather than classify an ensemble that was never measured
    elif best <= PASS_RMSD:                                                                 # PASS band: the prior samples the cryptic-open state unaided
        verdict, action = "PASS", (                                                         # Record the classification together with the action it licenses, so the artifact is readable without the runbook
            "Boltz-2's prior CONTAINS the cryptic-open switch-II state and reaches it from "
            "sequence alone, with no ligand present. Conformational sampling is validated as a "
            "structural capability. ConforMix-style guidance becomes an efficiency improvement "
            "rather than a prerequisite. Report this alongside the M6 null: the ensemble reaches "
            "the open state, but that state does not change ranking at this oracle's precision.")
    elif best <= PARTIAL_RMSD:                                                              # PARTIAL band: the neighbourhood is reached but not resolved
        verdict, action = "PARTIAL", (                                                      # Record the classification and name the build item it justifies
            "The prior reaches the neighbourhood of the open state without resolving it. "
            "Inference-time guidance (ConforMix) is justified and becomes the next build item.")
    else:                                                                                   # FAIL band: the prior is dominated by the closed state
        verdict, action = "FAIL", (                                                         # Record the classification and name what would be required instead
            "The prior is closed-state dominated. Guidance alone will not fix this; an "
            "MD-trained ensemble generator (AlphaFlow / BioEmu / CG-MLFF) is required.")

    # -------------------------------------------------------------------------------------
    # Assemble And Persist The Verdict: The payload states its own question, echoes the
    # pre-registered thresholds, records the numbering correspondence for auditability, and
    # carries the complete per-member record so nothing is hidden behind the summary. The
    # qualitative count is included separately because it survives calibration error in the
    # bands, and the convergence curve because it is what makes the result actionable.
    # -------------------------------------------------------------------------------------
    payload = {                                                                             # Assemble the complete machine-readable verdict, self-describing down to the question it answers
        "question": "Does the Boltz-2 apo ensemble contain the cryptic-open switch-II state?",
        "n_members": len(rows),                                                             # Ensemble size actually scored, which every distribution statistic is conditional on
        "numbering_offset_model_minus_reference": off,                                      # Detected, not assumed; recorded for auditability, and now holding the full alignment map
        "superposition_core": f"all residues excluding switch I {SWITCH_I} and switch II {SWITCH_II}",
        "switch_II_to_holo_6OIM": {                                                         # Distribution of distances to the OPEN reference, reported in full rather than as a best value alone
            "best": best, "median": (float(np.median(v)) if v.size else None),
            "worst": (float(v.max()) if v.size else None)},
        "switch_II_to_apo_4OBE": {                                                          # Distribution of distances to the CLOSED reference, the null against which the open distances are read
            "best": (float(va.min()) if va.size else None),
            "median": (float(np.median(va)) if va.size else None)},
        "n_members_closer_to_open": int(sum(1 for r in rows if r["closer_to_open"])),       # Qualitative count, robust to the absolute RMSD bands and therefore reported independently of them
        "convergence_curve_best_vs_n": curve,                                               # Best-so-far as a function of ensemble size, the number that says whether the state is cheap or expensive to reach
        "thresholds": {"pass": PASS_RMSD, "partial": PARTIAL_RMSD},                         # Echo the pre-registered bands into the artifact, so the verdict can be audited against them
        "verdict": verdict,                                                                 # The pre-registered classification, applied to thresholds fixed before the ensemble existed
        "action": action,                                                                   # The prose consequence, readable without the runbook so the result cannot be over-read
        "per_member": rows,                                                                 # Full per-member record so nothing is hidden behind the summary
    }
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)                        # Create the artifacts directory if this is a fresh instance, so no manual preparation is needed
    out.write_text(json.dumps(payload, indent=2))                                           # Serialise the verdict as indented JSON, readable by both the summary tooling and a human

    # -------------------------------------------------------------------------------------
    # Console Summary: Both distributions are printed before the verdict, so the reader sees
    # the evidence before the classification. The conditional expressions guard the case where
    # no member scored, which would otherwise raise inside the format string and lose the
    # artifact that was already written.
    # -------------------------------------------------------------------------------------
    print("=" * 78)                                                                         # Opening banner rule delimiting this measurement in a mixed-campaign transcript
    print("STAGE-5 S1a — CRYPTIC-OPEN STATE IN THE BOLTZ-2 PRIOR")                          # Title naming the structural question the run answers
    print("=" * 78)                                                                         # Closing banner rule
    print(f"  members scored               : {len(rows)}")                                  # Ensemble size actually scored, which every statistic below is conditional on
    print(f"  switch-II RMSD to 6OIM (open): best {best:.3f} | median {np.median(v):.3f} | worst {v.max():.3f}" if v.size else "  no scorable members")  # Full distribution to the OPEN state, guarded so an unscorable ensemble reports plainly rather than raising
    print(f"  switch-II RMSD to 4OBE (clsd): best {va.min():.3f} | median {np.median(va):.3f}" if va.size else "")  # Distribution to the CLOSED state, the null the open distances must be read against
    print(f"  members closer to OPEN       : {payload['n_members_closer_to_open']} / {len(rows)}")  # The qualitative count, which stands whether or not the absolute bands are met
    print(f"  VERDICT                      : {verdict}   (pass <= {PASS_RMSD}, partial <= {PARTIAL_RMSD})")  # The pre-registered verdict printed together with the bands it was applied against
    print(f"  -> {action}")                                                                 # The action this verdict licenses, stated explicitly so the result is not over-read
    print(f"  artifact                     : {out}")                                        # Echo the artifact path so the transcript records where this run's evidence landed


if __name__ == "__main__":                                                                  # Standard guard so the module is importable without executing the CLI
    main()                                                                                  # Dispatch to the command-line entry point when run as a script
