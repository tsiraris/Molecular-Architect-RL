"""
======================================================================================
Stage-5 — CDK2/1KE7 Site-Relocation Ablation, POCKET Arm
======================================================================================

Role in the Pipeline:
This script runs the ON-POCKET arm of the CDK2 control that qualifies gnina as an oracle on a
target other than KRAS. Stage-4 established receptor dependence for Boltz-2 (M4c/M4d: delta|rho|
0.355, CI [0.182, 0.536], P < 10^-4), but a single target cannot distinguish a property of the
ORACLE from a property of KRAS. The site-relocation ablation supplies the missing control: dock
the same 200 CDK2 reference ligands twice, once into the true ATP site and once into a
deliberately displaced box, and ask whether ranking accuracy collapses when the site is wrong. An
oracle whose accuracy survives relocation is reading the ligand, not the complex.

How it Works:
The arm is selected by a command-line token and the pocket centre is loaded from the box this
script's filename names — `pocket_centre_1ke7.npy` here, `offpocket_centre_1ke7.npy` in the
companion `cdk2_1ke7_off.py`. Both arms then execute the IDENTICAL docking call with identical
parameters against the identical receptor, so the only difference between them is three floats.
Results are written to an arm-stamped npz and the rank correlation against measured pChEMBL is
printed immediately, so the comparison is available without a separate analysis step.

Why the Probe Exists:
When gnina is absent from PATH, `dock_smiles` falls back to smina without raising: it returns
`ok=True` with a valid Vina affinity and `cnn_affinity=None`, so an entire campaign can complete
and yield nothing usable. The single-molecule probe below costs about twenty seconds and converts
that silent failure mode into an immediate assertion naming its own remedy —
`export PATH="$HOME/bin:$PATH"`, which is required in each fresh environment.

Note on the Two-File Layout:
This arm and its off-pocket twin are separate files rather than one parameterised script because
they are launched CONCURRENTLY in the same space, and keeping the box path literal in each file
removes the possibility of one process reading the other's centre. The `arm` token from argv
labels the output; it does not select the box.

CLI:
    python src/cdk2_1ke7_arm.py pocket
"""

import sys, numpy as np, pandas as pd
sys.path.insert(0, ".")
from oracle.dock import dock_smiles, dock_many
from scipy.stats import spearmanr

# -----------------------------------------------------------------------------------------
# Arm Configuration And Inputs: Take the arm label from the command line, load the pocket
# centre this arm docks into, and read the 200-molecule CDK2 reference set. The centre file
# named here is the ON-POCKET box; the off-pocket twin loads a different file and is otherwise
# byte-identical, so any difference between the two runs is attributable to the box alone.
# -----------------------------------------------------------------------------------------
arm = sys.argv[1]                                                                           # Arm label taken from the command line, "pocket" or "offpocket"; it names the output artifact and does NOT select the box, which is literal below
ctr = tuple(float(v) for v in np.load(                                                      # Load the true ATP-site centre and cast to a plain float tuple, since the docking API expects scalars rather than a NumPy array
    f"../data/cdk2/pocket_centre_1ke7.npy"))
lab = pd.read_csv("../data/cdk2/cdk2_ref200.csv")                                           # The 200 CDK2 reference ligands with their measured pChEMBL labels, in deposition order

# -----------------------------------------------------------------------------------------
# FAIL FAST — Single-Molecule Probe: A campaign can complete in full and return n=0 in minutes
# and returned n=0, because gnina was absent from PATH and dock_smiles silently fell back to
# smina: ok=True, a valid Vina affinity, and cnn_affinity=None. Nothing raised. One probe now
# costs 20 seconds and makes that failure impossible to repeat unnoticed. Note that the
# assertion tests the POST-condition it actually cares about — that a CNN score came back —
# rather than the pre-condition that the executable appears to exist.
# -----------------------------------------------------------------------------------------
probe = dock_smiles(lab.smiles.iloc[0], "../data/cdk2/1KE7_receptor.pdbqt", ctr)            # Dock exactly one molecule through the full production path before committing the campaign
assert probe.ok and probe.cnn_affinity is not None, (                                       # Require BOTH a successful run and a non-None CNN score; the silent smina fallback satisfies the first and fails the second
    f"[{arm}] CNN rescoring unavailable (ok={probe.ok}, cnn={probe.cnn_affinity}). "
    "gnina is probably not on PATH; export PATH=$HOME/bin:$PATH and retry.")
print(f"[{arm}] probe OK: cnn={probe.cnn_affinity:.3f} — CNN scoring confirmed live", flush=True)  # Record in the transcript that CNN rescoring is genuinely live, flushed so the line survives an abrupt kernel death

# -----------------------------------------------------------------------------------------
# Dock The Reference Set And Report: Run all 200 molecules with parameters identical to M6, so
# these numbers are comparable to the KRAS arm without any renormalisation. Failed or
# CNN-less dockings become NaN rather than being dropped, which keeps the array index-aligned
# with the label table and lets the finite mask below report the true completion rate. The
# artifact is arm-stamped rather than fixed-named, so no run can overwrite another's output.
# -----------------------------------------------------------------------------------------
res = dock_many(list(lab.smiles), "../data/cdk2/1KE7_receptor.pdbqt", ctr)                  # Dock the full 200-molecule reference set into this arm's box, with parameters identical to M6
cnn = np.array([x.cnn_affinity if (x.ok and x.cnn_affinity is not None) else np.nan for x in res])  # Extract CNNaffinity per molecule, mapping any failure to NaN so positions stay aligned with the label table
np.savez(f"../artifacts/stage5/cdk2_1ke7_{arm}.npz", cnn=cnn, y=lab.pchembl.to_numpy(float))  # Persist predictions beside their labels in one arm-stamped file, so the pair can never be separated
m = np.isfinite(cnn)                                                                        # Mask of molecules that produced a usable CNN score, which is also the completion-rate diagnostic
print(f"[{arm}] n={m.sum()}/200 rho={spearmanr(cnn[m], lab.pchembl.to_numpy(float)[m])[0]:+.4f}")  # Print completion count and rank correlation immediately, so the arm's verdict is visible without a separate analysis step
