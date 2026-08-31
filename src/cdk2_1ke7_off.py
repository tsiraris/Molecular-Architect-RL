"""
======================================================================================
Stage-5 — CDK2/1KE7 Site-Relocation Ablation, OFF-POCKET Arm
======================================================================================

Role in the Pipeline:
This is the NEGATIVE control of the CDK2 site-relocation ablation, and the counterpart to
`cdk2_1ke7_arm.py`. It docks the same 200 CDK2 reference ligands into the same receptor with the
same parameters, but centres the search box away from the ATP site. The pair together answer the
question a single arm cannot: is gnina's ranking accuracy a property of the protein-ligand
COMPLEX, or a property of the ligand alone? If the off-pocket arm reproduces the on-pocket
correlation, the oracle is reading ligand physicochemistry and the receptor is decorative — the
ligand-prior failure mode measured throughout Stage 4 and Stage 5.

How it Works:
Byte-for-byte identical to the on-pocket arm apart from ONE literal: the centre is loaded from
`offpocket_centre_1ke7.npy` instead of `pocket_centre_1ke7.npy`. Everything downstream — the
receptor pdbqt, the docking parameters, the failure handling, the artifact schema — is the same,
so the difference between the two arms' rank correlations is attributable to three floats and
nothing else. Keeping the two arms as separate files with literal paths, rather than one script
switching on argv, is deliberate: the arms are launched CONCURRENTLY in the same space, and a
literal removes any possibility of one process reading the other's box.

What the Result Means:
A collapse in the off-pocket arm licenses the claim that gnina's signal on CDK2 is genuinely
structural. Survival does not merely weaken that claim, it identifies the target as one where
the ligand prior dominates — which is a reportable characterisation of the oracle rather than a
failed experiment. Stage 5 later withdrew the notion of a universal ligand-prior floor: the
fraction is a joint property of oracle, target, receptor conformation and evaluation set, so
each target must be measured rather than inferred from any other.

Why the Probe Exists:
When gnina is absent from PATH, `dock_smiles` falls back to smina without raising: it returns
`ok=True` with a valid Vina affinity and `cnn_affinity=None`, so an entire campaign can complete
and yield nothing usable. The single-molecule probe below costs about twenty seconds and converts
that silent failure mode into an immediate assertion naming its own remedy —
`export PATH="$HOME/bin:$PATH"`, which is required in each fresh environment.

CLI:
    python src/cdk2_1ke7_off.py offpocket
"""

import sys, numpy as np, pandas as pd
sys.path.insert(0, ".")
from oracle.dock import dock_smiles, dock_many
from scipy.stats import spearmanr

# -----------------------------------------------------------------------------------------
# Arm Configuration And Inputs: Take the arm label from the command line, load the DISPLACED
# box centre this arm docks into, and read the same 200-molecule CDK2 reference set the
# on-pocket arm uses. The centre file named here is the only substantive difference between
# the two arms, which is what makes the comparison between them clean.
# -----------------------------------------------------------------------------------------
arm = sys.argv[1]                                                                           # Arm label taken from the command line, "pocket" or "offpocket"; it names the output artifact and does NOT select the box, which is literal below
ctr = tuple(float(v) for v in np.load(                                                      # Load the DISPLACED off-site centre and cast to a plain float tuple, since the docking API expects scalars rather than a NumPy array
    f"../data/cdk2/offpocket_centre_1ke7.npy"))
lab = pd.read_csv("../data/cdk2/cdk2_ref200.csv")                                           # The identical 200 CDK2 reference ligands and labels the on-pocket arm uses, so the two arms differ only in the box

# -----------------------------------------------------------------------------------------
# FAIL FAST — Single-Molecule Probe: A campaign can complete in full and return n=0 in minutes
# and returned n=0, because gnina was absent from PATH and dock_smiles silently fell back to
# smina: ok=True, a valid Vina affinity, and cnn_affinity=None. Nothing raised. One probe now
# costs 20 seconds and makes that failure impossible to repeat unnoticed. The assertion tests
# the POST-condition it actually cares about — that a CNN score came back — rather than the
# pre-condition that the executable appears to exist.
# -----------------------------------------------------------------------------------------
probe = dock_smiles(lab.smiles.iloc[0], "../data/cdk2/1KE7_receptor.pdbqt", ctr)            # Dock exactly one molecule through the full production path before committing the campaign
assert probe.ok and probe.cnn_affinity is not None, (                                       # Require BOTH a successful run and a non-None CNN score; the silent smina fallback satisfies the first and fails the second
    f"[{arm}] CNN rescoring unavailable (ok={probe.ok}, cnn={probe.cnn_affinity}). "
    "gnina is probably not on PATH; export PATH=$HOME/bin:$PATH and retry.")
print(f"[{arm}] probe OK: cnn={probe.cnn_affinity:.3f} — CNN scoring confirmed live", flush=True)  # Record in the transcript that CNN rescoring is genuinely live, flushed so the line survives an abrupt kernel death

# -----------------------------------------------------------------------------------------
# Dock The Reference Set And Report: Run all 200 molecules with parameters identical to M6 and
# to the on-pocket arm, so the two correlations are directly comparable without any
# renormalisation. Failed or CNN-less dockings become NaN rather than being dropped, keeping
# the array index-aligned with the label table. The artifact is arm-stamped rather than
# fixed-named, so that no run can overwrite the output of another.
# -----------------------------------------------------------------------------------------
res = dock_many(list(lab.smiles), "../data/cdk2/1KE7_receptor.pdbqt", ctr)                  # Dock the full 200-molecule reference set into the displaced box, with parameters identical to M6
cnn = np.array([x.cnn_affinity if (x.ok and x.cnn_affinity is not None) else np.nan for x in res])  # Extract CNNaffinity per molecule, mapping any failure to NaN so positions stay aligned with the label table
np.savez(f"../artifacts/stage5/cdk2_1ke7_{arm}.npz", cnn=cnn, y=lab.pchembl.to_numpy(float))  # Persist predictions beside their labels in one arm-stamped file, so the pair can never be separated
m = np.isfinite(cnn)                                                                        # Mask of molecules that produced a usable CNN score, which is also the completion-rate diagnostic
print(f"[{arm}] n={m.sum()}/200 rho={spearmanr(cnn[m], lab.pchembl.to_numpy(float)[m])[0]:+.4f}")  # Print completion count and rank correlation immediately, so the arm's verdict is visible without a separate analysis step
