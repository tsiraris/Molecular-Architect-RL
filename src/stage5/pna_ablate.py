"""
======================================================================================
Stage-5 S2 — Nucleic-Acid Sequence Ablation: Scoring and Verdict
======================================================================================

Role in the Pipeline:
This is the third and final module of the S2 chain: `pna_build.py` constructs the two arms,
`pna_score.py` measures one prediction, and this scores BOTH arms of every complex and applies
the pre-registered verdict bands. It is the module that turns a directory of predictions into
the finding, and its central design decision is that the comparison is PAIRED.

The Question:
Does Boltz-2 READ the nucleic-acid sequence, or does it place a generic duplex into a protein
groove using protein-side information alone? The same question the Stage-4 receptor ablation
asked of the protein-ligand channel, applied to the nucleic channel.

Pre-Registered Bands (fixed before any prediction was run):
    delta >= 2.0 A, CI excludes 0  -> SEQUENCE-DEPENDENT
    0.5 - 2.0 A,    CI excludes 0  -> WEAK
    CI includes 0                  -> NOT ESTABLISHED

Why the Comparison Is Paired:
The same complex appears in both arms, so pairing removes the between-complex variance that
would otherwise swamp the effect entirely. Boltz's accuracy varies far more between complexes
than between arms of one complex — indeed the S2 analysis found that variation to be BIMODAL,
near-crystallographic or catastrophic, so that the median describes no actual complex — and an
unpaired comparison would be measuring that spread rather than the ablation. Only complexes
scored successfully in BOTH arms enter the statistic, and the bootstrap resamples COMPLEXES
rather than arms, so the pairing is preserved inside every resample.

Sign Convention:
delta = shuffled minus native, so a POSITIVE delta means shuffling HURT, which is the evidence
that the model was using the sequence. A negative delta would mean the shuffled arm predicted
better than the deposited sequence, which would indicate the model ignores the sequence and the
difference is noise.

Scope Note (flagged):
This module pools every complex that scored in both arms, without filtering on protein-fit
quality. The headline S2 result — +10.95 A, CI [+6.68, +15.30], 82% of complexes, n = 22 — was
computed with a protein-fit < 2 A cut applied, because a nucleic RMSD measured in an unreliable
coordinate frame says nothing about the interface. Both per-arm protein fits are recorded in
`per_complex` here, so that cut can be applied to this artifact after the fact; it is not
applied inside this module, and the printed verdict is therefore the unfiltered one.
"""

import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from stage5.pna_score import score


def find_pred(root, pid):
    """
    Locates the model_0 prediction for one complex inside a Boltz output tree.

    How it works:
    Boltz nests its output by run and by record name, and the exact depth varies with how the
    batch was invoked, so the file is located by a recursive glob on the record name rather than
    by constructing a path. `model_0` is the top-ranked sample; taking the first hit is safe
    because a record name appears once per arm directory. Returning None rather than raising
    lets the caller skip an incomplete complex without aborting the whole ablation.

    Args:
        root (Path | str): Root of one arm's Boltz output tree.
        pid (str): Four-character PDB identifier naming the record.

    Returns:
        Path | None: The prediction file, or None when this arm produced none for this complex.

    Example:
        >>> find_pred(Path("../data/pna/native_out"), "1N3A")            # doctest: +SKIP
    """
    # -------------------------------------------------------------------------------------
    # Recursive Lookup By Record Name: Constructing the path directly would couple this module
    # to Boltz's output nesting, which differs between directory-mode and single-job runs. The
    # glob is on the record name, which build_campaign-style naming guarantees is unique
    # within an arm, so the first hit is the right one.
    # -------------------------------------------------------------------------------------
    hits = list(Path(root).rglob(f"{pid}*model_0.pdb"))                                     # Boltz nests output by run and record name, so search recursively rather than constructing a path
    return hits[0] if hits else None                                                        # Return the top-ranked sample, or None so the caller can skip an incomplete complex rather than abort


def main():
    """
    CLI entry point: scores both arms of every complex and applies the pre-registered bands.

    How it works:
    Walks the build manifest, locates both arms' predictions, and scores each against the SAME
    crystal reference, so the two arms differ only in the sequence that was folded. Complexes
    missing any component, or failing to score in either arm, are excluded rather than
    half-counted. The paired difference is bootstrapped over COMPLEXES, preserving the pairing
    inside every resample, and the verdict applies thresholds fixed before any prediction ran.
    A DNA/RNA breakdown is printed last, since the two polymer classes have different backbone
    flexibility and an effect present in only one of them would be a different finding.

    Args:
        None. Configuration is taken from the command line.

    Returns:
        None. Side effects are the printed report and the JSON artifact on disk.

    Example:
        >>> main()                                                       # doctest: +SKIP
    """
    # -------------------------------------------------------------------------------------
    # CLI Parsing And Manifest Load: The manifest written by pna_build.py is the single source
    # of truth for which complexes exist and how each was ablated, so this module reads it
    # rather than globbing the arm directories — which would silently include a complex that
    # the build step excluded as a no-op shuffle.
    # -------------------------------------------------------------------------------------
    ap = argparse.ArgumentParser(description="Stage-5 S2: nucleic-acid sequence ablation")  # Instantiate the CLI parser with a description naming the ablation it scores
    ap.add_argument("--root", default="../data/pna")                                        # Root holding the manifest, the crystals, and both arms' Boltz output trees
    ap.add_argument("--out", default="../artifacts/stage5/pna_ablation.json")               # Destination for the machine-readable record, including every per-complex measurement
    a = ap.parse_args()                                                                     # Parse sys.argv into a namespace holding the two resolved paths
    root = Path(a.root)                                                                     # Bind the root once, so every path below is built from a single verified prefix
    man = json.loads((root / "manifest.json").read_text())                                  # The build manifest is the source of truth for which complexes exist and how each was ablated

    # -------------------------------------------------------------------------------------
    # Score Both Arms Against The SAME Crystal: Using one reference for both arms is what makes
    # the difference attributable to the folded sequence rather than to the reference. Every
    # exclusion is all-or-nothing: a complex missing a component, or failing to score in either
    # arm, contributes to neither side, because a half-present complex would break the pairing
    # that the entire statistic depends on.
    # -------------------------------------------------------------------------------------
    rows = []                                                                               # Per-complex records carrying both arms' RMSDs and both arms' protein fits
    for x in man:                                                                           # Walk the manifest in build order, so the artifact's per-complex list is reproducible
        pid = x["pdb_id"]                                                                   # This complex's PDB identifier, which names both its predictions and its crystal
        cry = root / "crystals" / f"{pid}.pdb"                                              # The single crystal reference used for BOTH arms, which is what isolates the sequence variable
        pn, ps = find_pred(root / "native_out", pid), find_pred(root / "shuffled_out", pid) # Locate this complex's prediction in each arm's output tree
        if not (cry.exists() and pn and ps):                                                # Require the crystal and both arms; anything less cannot support a paired comparison
            continue                                                                        # Skip anything missing a component, contributing to neither arm rather than half-counting
        sn, ss = score(str(pn), str(cry)), score(str(ps), str(cry))                         # Score both arms against the same crystal, through the identical protein-frame scorer
        if "error" in sn or "error" in ss:                                                  # Detect a complex the scorer refused in either arm, for instance too few aligned protein residues
            continue                                                                        # A complex must score in BOTH arms to be paired, so a one-sided success is discarded entirely
        rows.append({"pdb_id": pid, "kind": x["kind"], "duplex": x["complementary_duplex"], # Record both arms' interface RMSDs together with both protein fits, so a fit-quality cut can be applied afterwards
                     "prot_len": x["prot_len"], "nuc_len": x["nuc_len"],
                     "native_rmsd": sn["nucleic_c1_rmsd"], "shuffled_rmsd": ss["nucleic_c1_rmsd"],
                     "native_prot_fit": sn["protein_fit_rmsd"], "shuffled_prot_fit": ss["protein_fit_rmsd"]})

    # -------------------------------------------------------------------------------------
    # Paired Difference And Its Interval: The bootstrap resamples COMPLEXES, so each draw takes
    # a complex's two arms together and the pairing survives inside every resample. Resampling
    # arms independently would destroy exactly the variance reduction that pairing buys, and
    # would produce an interval describing a comparison that was never made.
    # -------------------------------------------------------------------------------------
    n = np.array([r["native_rmsd"] for r in rows]); s = np.array([r["shuffled_rmsd"] for r in rows])  # The two arms' interface RMSDs as index-parallel vectors, one entry per paired complex
    d = s - n                                                                               # Positive means shuffling HURT, i.e. the model used the sequence; negative would mean it ignored it
    rng = np.random.default_rng(0)                                                          # Seeded generator so the interval is reproducible bit-for-bit across reruns
    boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])      # Paired bootstrap over COMPLEXES, so each draw carries a complex's two arms together and the pairing survives
    lo, hi = np.percentile(boot, [2.5, 97.5])                                               # Percentile 95% interval on the mean paired difference

    # -------------------------------------------------------------------------------------
    # Apply The Pre-Registered Bands: The thresholds were fixed before any prediction was run,
    # and both conditions are required at each level — an effect size AND an interval excluding
    # zero. Requiring both prevents a large but unstable point estimate from being promoted,
    # and prevents a tight interval around a trivial effect from being called a finding.
    # -------------------------------------------------------------------------------------
    delta = float(d.mean())                                                                 # The headline effect: mean degradation in interface placement caused by destroying the sequence
    verdict = ("SEQUENCE-DEPENDENT" if delta >= 2.0 and lo > 0 else                         # Apply the bands fixed before the run: effect size AND an interval excluding zero are both required
               "WEAK" if delta >= 0.5 and lo > 0 else
               "NOT ESTABLISHED")

    # -------------------------------------------------------------------------------------
    # Assemble And Persist The Record: Medians are reported alongside means because the S2 data
    # proved BIMODAL — near-crystallographic or catastrophic — so the two summaries disagree
    # informatively rather than redundantly. The fraction of complexes where shuffling hurt is
    # carried as well, since a mean can be produced by a handful of extreme complexes and that
    # fraction is what distinguishes a general effect from a few dramatic ones.
    # -------------------------------------------------------------------------------------
    rec = {"n_paired": len(rows), "native_median_rmsd": round(float(np.median(n)), 3),      # Assemble the complete record: both arms' medians, the effect with its interval, and every per-complex measurement
           "shuffled_median_rmsd": round(float(np.median(s)), 3),
           "mean_delta": round(delta, 3), "median_delta": round(float(np.median(d)), 3),
           "ci95": [round(float(lo), 3), round(float(hi), 3)],
           "p_delta_le_0": round(float((boot <= 0).mean()), 4),
           "frac_shuffle_worse": round(float((d > 0).mean()), 3),
           "verdict": verdict, "per_complex": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)                                   # Create the artifact directory on demand, so a fresh space needs no manual preparation
    Path(a.out).write_text(json.dumps(rec, indent=2))                                       # Serialise the record, including per-complex protein fits so a fit-quality cut can be applied afterwards

    # -------------------------------------------------------------------------------------
    # Human-Readable Report: Both medians are printed before the difference, so the reader sees
    # the absolute scale the effect sits on rather than a bare delta. The fraction of complexes
    # where shuffling hurt is printed immediately after, because it is what separates a general
    # effect from one driven by a few catastrophic complexes.
    # -------------------------------------------------------------------------------------
    print("=" * 78); print("STAGE-5 S2 — NUCLEIC-ACID SEQUENCE ABLATION"); print("=" * 78)  # Banner delimiting this measurement's block in a mixed-campaign terminal transcript
    print(f"  paired complexes        : {rec['n_paired']}")                                 # How many complexes scored in both arms, which is the sample the entire statistic rests on
    print(f"  native   median C1' RMSD: {rec['native_median_rmsd']} A")                     # Absolute interface accuracy on the deposited sequence, the baseline the effect is measured against
    print(f"  shuffled median C1' RMSD: {rec['shuffled_median_rmsd']} A")                   # Absolute interface accuracy after the sequence is destroyed, holding composition and stacking fixed
    print(f"  mean delta (shuf-nat)   : {rec['mean_delta']:+.3f} A   95% CI [{lo:+.3f}, {hi:+.3f}]  P(<=0)={rec['p_delta_le_0']:.4f}")  # The paired effect with its interval and the bootstrap mass at or below zero, all on one line
    print(f"  complexes where shuffling hurt: {rec['frac_shuffle_worse']:.0%}")             # The fraction affected, which separates a general effect from one driven by a few catastrophic complexes
    print(f"  VERDICT                 : {verdict}")                                         # The pre-registered verdict, applied to bands fixed before any prediction was run

    # -------------------------------------------------------------------------------------
    # DNA Versus RNA Breakdown: The two polymer classes differ in backbone flexibility and in
    # how much structure their sequence determines, so an effect present in only one of them
    # would be a materially different finding. The three-complex floor prevents reporting a
    # mean over a subset too small to mean anything.
    # -------------------------------------------------------------------------------------
    for k in ("dna", "rna"):                                                                # Break the effect down by polymer class, since the two differ in flexibility and in sequence-determined structure
        sub = [r for r in rows if r["kind"] == k]                                           # The paired complexes belonging to this polymer class
        if len(sub) >= 3:                                                                   # Refuse to report a mean over fewer than three complexes, which would carry no interpretation
            dd = np.mean([r["shuffled_rmsd"] - r["native_rmsd"] for r in sub])              # Mean paired difference within this class, computed from the same per-complex records
            print(f"    {k.upper():4s} n={len(sub):2d}  mean delta {dd:+.3f} A")            # Report the class, its size and its effect, so a class-specific result is visible rather than averaged away
    print(f"  artifact                : {a.out}")                                           # Echo the artifact path so the transcript records where this run's evidence landed


if __name__ == "__main__":                                                                  # Standard guard so the module stays importable without running the CLI
    main()                                                                                  # Dispatch to the command-line entry point when executed as a script
