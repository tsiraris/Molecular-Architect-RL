"""
======================================================================================
Stage-5 S2 — Protein-Nucleic Acid Interface Scorer
======================================================================================

Role in the Pipeline:
This module is the measuring instrument for the S2 sequence ablation. `pna_build.py` produces
the two arms; this scores each prediction against its crystal and returns the single number the
ablation compares between them. Its design decisions are therefore about making that number
mean what it claims to mean, because an interface metric that quietly absorbs error elsewhere
would show no difference between arms regardless of whether Boltz reads the nucleic sequence.

What It Measures:
Given a Boltz-2 prediction of a protein-DNA/RNA complex and its crystal structure, it superposes
on the PROTEIN ONLY and then reports the nucleic-acid C1' RMSD. The choice of frame is the whole
point. Superposing globally would let a correctly placed protein absorb a misplaced duplex and
flatter the result. Fitting on the protein alone asks the interface question directly: given the
protein positioned correctly, is the nucleic acid where the crystal says it should be — in the
right place AND the right orientation?

Why C1' and Not Phosphorus:
C1' is the glycosidic anchor, present in every nucleotide including modified and abasic residues
common in DNA-repair complexes. Backbone phosphorus is absent from 5' termini and from several
modified residues, so a P-based metric silently drops exactly the positions where repair enzymes
do their most sequence-specific work — biasing the measurement toward the regions where sequence
matters least, which is the opposite of what this experiment needs.

Residue Mapping — Never by Residue Number:
Crystals carry disordered gaps and author-assigned numbering that does not match a prediction's
contiguous 1..N (here: 317 predicted versus 315 crystal residues over ranges 1-317 and 1-325).
Chains are therefore paired by SEQUENCE ALIGNMENT rather than by residue number, because two
artifacts must be paired on verified identity rather than on a convention that happens to hold.

Nucleic Chain Assignment:
The two strands of a duplex are interchangeable in the input but not in the output, so the
scorer tries BOTH assignments of predicted strands to crystal strands and keeps the better.
Fixing the assignment by name would inflate RMSD by up to the duplex length whenever Boltz
happened to emit the strands in the opposite order — a pure artifact of output ordering that
would be indistinguishable from a genuine placement failure.

Why the Protein Fit Is Reported Alongside:
`protein_fit_rmsd` is not decoration; it is the sanity check that licenses the nucleic number.
A poor protein fit means the coordinate frame itself is unreliable, so the nucleic RMSD measured
in that frame says nothing about the interface. The S2 analysis consequently cuts on protein fit
below 2 A before pooling, and that cut is why the reported effect rests on 22 complexes.

CLI:
    python -m stage5.pna_score --pred model_0.pdb --crystal 1N3A.pdb
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import gemmi

# -----------------------------------------------------------------------------------------
# Amino-Acid Alphabet: Three-letter to one-letter map, used solely to build the sequence
# strings the aligner consumes. Unmapped residue names become X rather than raising, which
# lets modified and non-standard amino acids participate in the alignment as wildcards rather
# than truncating the chain at the first unusual residue.
# -----------------------------------------------------------------------------------------
AA3 = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G",     # Three-letter to one-letter map for protein sequence alignment; unmapped names fall back to X
       "HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S",
       "THR":"T","TRP":"W","TYR":"Y","VAL":"V"}


def load(path):
    """
    Extracts protein alpha-carbons and nucleic C1' atoms, classified by backbone atom.

    How it works:
    Classification is by ATOM NAME rather than by entity metadata, because Boltz's PDB output
    carries no entity_type and gemmi's ligand removal raises on it. C1' is tested BEFORE CA,
    since modified nucleotides can carry an atom named CA which would otherwise misclassify them
    as protein — and a single misclassified nucleotide would enter the protein fit and corrupt
    the coordinate frame every downstream number depends on. Residues are accumulated in FILE
    order rather than by residue number, because file order is what the sequence aligner needs.

    Args:
        path (str): Path to a .pdb or .cif structure.

    Returns:
        Tuple[dict, dict]: Protein chains and nucleic chains, each mapping chain id to a list
        of (residue number, one-letter code, coordinate) tuples in file order.

    Example:
        >>> prot, nuc = load("model_0.pdb")                              # doctest: +SKIP
    """
    # -------------------------------------------------------------------------------------
    # Parse And Normalise: Format is auto-detected so predictions and deposits can be read by
    # the same function. Altlocs are collapsed and hydrogens dropped because both would add
    # atoms to one structure that the other lacks, and neither contributes to a C1' or CA
    # metric — leaving them in would only make the two sides harder to pair.
    # -------------------------------------------------------------------------------------
    st = gemmi.read_structure(str(path))                                                    # Parse the structure, auto-detecting PDB or mmCIF so predictions and deposits use one code path
    st.remove_alternative_conformations(); st.remove_hydrogens()                            # Collapse altlocs and drop hydrogens, neither of which contributes to a CA or C1' metric
    prot, nuc = {}, {}                                                                      # Accumulators keyed by chain id, holding residues in FILE order as the sequence aligner requires

    # -------------------------------------------------------------------------------------
    # Classify By Backbone Atom, Nucleotide First: The ordering of the two tests is
    # load-bearing. A modified nucleotide can carry an atom named CA, so testing CA first would
    # place it in the protein set, where it would enter the Kabsch fit and rotate the frame in
    # which every nucleic number below is then measured.
    # -------------------------------------------------------------------------------------
    for ch in st[0]:                                                                        # Iterate the chains of the first model, which is the only model a prediction has
        for r in ch:                                                                        # Iterate every residue in the chain, classifying each by the backbone atom it carries
            if r.name in ("HOH", "WAT"):                                                    # Detect solvent under either common naming convention
                continue                                                                    # Waters carry no interface information and would only add noise to either set
            c1 = r.find_atom("C1'", "*")                                                    # Glycosidic anchor identifies a nucleotide, present even in modified and abasic residues
            if c1 is not None:                                                              # Nucleic residue
                nuc.setdefault(ch.name, []).append(                                         # Record residue number, the base's one-letter code, and the C1' coordinate together
                    (int(r.seqid.num), r.name.strip()[-1], np.array([c1.pos.x, c1.pos.y, c1.pos.z])))
                continue                                                                    # Tested first so modified bases carrying an atom named CA are never read as protein
            ca = r.find_atom("CA", "*")                                                     # Alpha carbon identifies an amino acid, reached only after the nucleotide test has failed
            if ca is not None:                                                              # Protein residue
                prot.setdefault(ch.name, []).append(                                        # Record residue number, one-letter code (X when unmapped), and the CA coordinate together
                    (int(r.seqid.num), AA3.get(r.name, "X"), np.array([ca.pos.x, ca.pos.y, ca.pos.z])))
    return prot, nuc                                                                        # Return both sets keyed by chain, in file order, ready for sequence-based pairing


def align_pairs(a, b):
    """
    Pairs residues between two chains by sequence alignment rather than by residue number.

    How it works:
    Builds the one-letter sequence of each chain in file order and runs a standard matching-
    block alignment, then pairs coordinates position by position inside every matched block.
    Only matched blocks contribute, so disordered gaps and author-assigned numbering offsets
    simply reduce the number of pairs rather than producing mismatched ones. `autojunk` is
    disabled because the heuristic it enables discards frequently-repeated elements, which in a
    nucleic sequence over a four-letter alphabet would silently drop most of the chain.

    Args:
        a (list): Residues of the first chain as (num, letter, xyz).
        b (list): Residues of the second chain as (num, letter, xyz).

    Returns:
        Tuple[np.ndarray, np.ndarray]: Coordinate arrays of equal length, index-aligned.

    Example:
        >>> P, Q = align_pairs(pred_chain, crystal_chain)                # doctest: +SKIP
    """
    # -------------------------------------------------------------------------------------
    # Align On Sequence, Pair On Position Within Matched Blocks: Everything outside a matched
    # block is discarded rather than approximated, so the returned arrays contain only
    # correspondences the alignment actually supports. This is what makes the pairing verified
    # identity rather than filename-or-numbering convention.
    # -------------------------------------------------------------------------------------
    from difflib import SequenceMatcher                                                     # Standard library aligner, adequate here because prediction and crystal sequences are near-identical
    sa, sb = "".join(x[1] for x in a), "".join(x[1] for x in b)                             # One-letter sequences in file order, which is the order the coordinate lists are in
    P, Q = [], []                                                                           # Paired coordinate accumulators, kept index-parallel by construction
    for blk in SequenceMatcher(None, sa, sb, autojunk=False).get_matching_blocks():         # Walk the matched blocks; autojunk is disabled so repeated bases are not silently discarded
        for k in range(blk.size):                                                           # Every position inside a matched block is a true residue-to-residue correspondence
            P.append(a[blk.a + k][2]); Q.append(b[blk.b + k][2])                            # Pair the coordinates at this offset, taking each side from its own block start
    return np.array(P), np.array(Q)                                                         # Return equal-length, index-aligned coordinate arrays containing only supported correspondences


def kabsch(P, Q):
    """
    Returns the optimal rigid-body rotation mapping P onto Q, with reflection correction.

    How it works:
    Centres both clouds, forms their cross-covariance, and takes its singular value
    decomposition, which yields the least-squares optimal rotation. The determinant sign check
    is not optional: without it the SVD can return an improper rotation — a reflection — which
    fits the point cloud better in a mirror-image sense while being physically meaningless for
    a chiral molecule. Both centroids are returned alongside, because the caller must apply the
    same transform to atoms that took no part in deriving it.

    Args:
        P (np.ndarray): Source coordinates, shape (n, 3).
        Q (np.ndarray): Target coordinates, shape (n, 3).

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: Rotation, centroid of P, centroid of Q.

    Example:
        >>> R, cp, cq = kabsch(np.eye(3), np.eye(3))
        >>> bool(np.allclose(R, np.eye(3)))
        True
    """
    # -------------------------------------------------------------------------------------
    # Centre, Decompose, Correct The Chirality: Five lines implementing the standard Kabsch
    # solution. The determinant test is the one that is easy to omit and expensive to omit:
    # a reflected fit would report a small RMSD for a mirror-image placement, which for a
    # chiral biomolecule is not merely wrong but unphysical.
    # -------------------------------------------------------------------------------------
    cp, cq = P.mean(0), Q.mean(0)                                                           # Centroids of both clouds, returned so the caller can apply the transform to atoms outside the fit
    H = (P - cp).T @ (Q - cq)                                                               # Cross-covariance of the centred clouds, whose SVD yields the optimal rotation
    U, S, Vt = np.linalg.svd(H)                                                             # Singular value decomposition; the singular values themselves are not needed here
    d = np.sign(np.linalg.det(Vt.T @ U.T))                                                  # Detect an improper rotation, which would fit a mirror image of a chiral molecule
    return (Vt.T @ np.diag([1.0, 1.0, d]) @ U.T).T, cp, cq                                  # Proper rotation with the reflection corrected, plus both centroids


def score(pred_path, crystal_path):
    """
    Scores one predicted complex against its crystal structure.

    How it works:
    Loads both structures, derives a rigid-body transform from the largest PROTEIN chain alone,
    and then applies that transform — unchanged and never refitted — to the nucleic atoms. The
    reported nucleic RMSD is therefore an interface measurement rather than a shape measurement:
    it asks whether the nucleic acid is correctly placed relative to a correctly placed protein.
    Both strand assignments are tried and the better kept, since duplex strands are
    interchangeable in the input but not in the output. Every refusal path returns an error dict
    rather than a number, so a complex that could not be scored is never confused with one that
    scored badly.

    Args:
        pred_path (str): Boltz-2 prediction.
        crystal_path (str): Deposited structure.

    Returns:
        dict: Protein fit quality, nucleic C1' RMSD under the protein-derived transform, the
        strand assignment chosen, and the residue counts actually compared; or a dict carrying
        a single `error` key when the complex could not be scored at all.

    Example:
        >>> score("model_0.pdb", "1N3A.pdb")                             # doctest: +SKIP
    """
    # -------------------------------------------------------------------------------------
    # Load Both Sides And Refuse Incomplete Pairs: A structure missing either polymer cannot
    # support an interface measurement, so it returns an error record rather than a number.
    # Distinguishing "could not be scored" from "scored badly" matters: the S2 analysis pools
    # RMSDs, and a fabricated value would enter that pool indistinguishably.
    # -------------------------------------------------------------------------------------
    pp, pn = load(pred_path)                                                                # Predicted protein and nucleic chains, classified by backbone atom
    cp, cn = load(crystal_path)                                                             # Crystal protein and nucleic chains, through the identical loader so both sides are treated the same
    if not pp or not cp or not pn or not cn:                                                # Refuse to score a pair missing either polymer on either side
        return {"error": "missing protein or nucleic chain in one structure"}               # Return an error record, never a number, so this complex cannot enter a pooled RMSD

    # -------------------------------------------------------------------------------------
    # Fit On The Protein Alone: The largest chain on each side is used, since that is the
    # chain a prediction and a deposit are most likely to share in full. The thirty-residue
    # floor is not cosmetic — a transform derived from a handful of atoms is badly determined,
    # and would move the nucleic acid by an amount unrelated to the interface. The resulting
    # protein RMSD is retained as the sanity check that licenses every number below it.
    # -------------------------------------------------------------------------------------
    pa = max(pp.values(), key=len); ca = max(cp.values(), key=len)                          # Largest protein chain on each side, most likely to correspond in full between prediction and deposit
    P, Q = align_pairs(pa, ca)                                                              # Sequence-aligned pairing, never by residue number, since crystal numbering does not match a prediction's contiguous 1..N
    if len(P) < 30:                                                                         # Too sparse a pairing cannot define a well-determined rigid-body transform
        return {"error": f"only {len(P)} protein residues aligned"}                         # Refuse rather than emit a nucleic RMSD measured in an unreliable frame
    R, c1, c2 = kabsch(P, Q)                                                                # Transform derived from protein atoms ONLY, which is what makes the nucleic number an interface measurement
    prot_rmsd = float(np.sqrt((((P - c1) @ R + c2 - Q) ** 2).sum(1).mean()))                # Quality of that fit, the sanity check on everything below; the S2 analysis cuts at 2 A on this value

    # -------------------------------------------------------------------------------------
    # Score The Nucleic Acid Under That Transform, Over Both Strand Assignments: The transform
    # is APPLIED, never refitted — refitting on the nucleic atoms would answer a different
    # question, namely whether the duplex has the right internal shape, which it can while
    # sitting in entirely the wrong place. Permuting the predicted strands guards against Boltz
    # emitting a duplex in the opposite order, which would otherwise inflate RMSD by up to the
    # duplex length for reasons having nothing to do with placement.
    # -------------------------------------------------------------------------------------
    pk, ck = sorted(pn), sorted(cn)                                                         # Predicted and crystal nucleic chain ids in a deterministic order, so the permutation set is reproducible
    best = None                                                                             # Best (mean squared deviation, assignment string, residue count) seen across permutations
    for perm in itertools.permutations(pk):                                                 # Strands are interchangeable in the input but not the output, so every assignment is tried
        d2, n = 0.0, 0                                                                      # Squared-deviation accumulator and residue count for this permutation
        for pchain, cchain in zip(perm, ck):                                                # Pair predicted strands to crystal strands under this permutation
            A, B = align_pairs(pn[pchain], cn[cchain])                                      # Sequence-aligned within the strand, so overhangs and unresolved termini reduce pairs rather than mispair them
            if len(A) == 0:                                                                 # No correspondence at all between these two strands under this pairing
                continue                                                                    # Contributes nothing to this permutation's score rather than counting as a perfect or a failed match
            At = (A - c1) @ R + c2                                                          # Apply the PROTEIN-derived transform, not a fresh fit, which is what keeps this an interface measurement
            d2 += float(((At - B) ** 2).sum()); n += len(A)                                 # Accumulate squared deviations and the residue count, so strands contribute in proportion to their length
        if n and (best is None or d2 / n < best[0]):                                        # Keep the better assignment, compared on mean squared deviation so strand counts cannot bias the choice
            best = (d2 / n, "->".join(f"{a}:{b}" for a, b in zip(perm, ck)), n)             # Record the score, a human-readable assignment string, and how many residues it rests on
    if best is None:                                                                        # No strand pairing produced any correspondence at all
        return {"error": "no nucleic residues could be aligned"}                            # Refuse rather than report a number that no residues support
    return {"protein_fit_rmsd": round(prot_rmsd, 3), "n_protein_aligned": len(P),           # Return the interface RMSD together with the fit quality and both counts that qualify it
            "nucleic_c1_rmsd": round(float(np.sqrt(best[0])), 3),
            "n_nucleic_aligned": best[2], "strand_assignment": best[1]}


def main():
    """
    CLI entry point: scores one prediction and prints the record as JSON.

    How it works:
    Takes both paths as required arguments — neither has a sensible default, since a scorer
    with a default crystal would silently score against the wrong reference — and prints the
    record as indented JSON so the output can be piped straight into a campaign's collection
    step. Note that `parse_args` is invoked twice; both calls parse the same argv and return
    equal values, so this is redundant rather than incorrect.

    Args:
        None. Configuration is taken from the command line.

    Returns:
        None. The side effect is the JSON record printed to stdout.

    Example:
        >>> main()                                                       # doctest: +SKIP
    """
    # -------------------------------------------------------------------------------------
    # CLI Parsing And Dispatch: Both paths are REQUIRED rather than defaulted, because a
    # scorer that silently falls back to a default crystal would produce a plausible number
    # against the wrong reference. Output
    # goes to stdout as JSON so a campaign loop can collect per-complex records by redirection.
    # -------------------------------------------------------------------------------------
    ap = argparse.ArgumentParser(description="Stage-5 S2: protein-nucleic acid interface scorer")  # Instantiate the CLI parser with a description naming the measurement it performs
    ap.add_argument("--pred", required=True); ap.add_argument("--crystal", required=True)   # Both paths are required, so the scorer can never silently score against a defaulted reference
    a = ap.parse_args()
    print(json.dumps(score(a.pred, a.crystal), indent=2))       # Score and print as indented JSON; both parse_args calls read the same argv, so this is redundant rather than incorrect


if __name__ == "__main__":                                                                  # Standard guard so the module stays importable without running the CLI
    main()                                                                                  # Dispatch to the command-line entry point when executed as a script
