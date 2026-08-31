# Stage-4 measurements — adversarial verification

Eight pre-registered measurements designed to falsify every Stage-3 claim. Six reversed a prior
conclusion, three of them conclusions reached within Stage 4 itself.

Every measurement's thresholds, verdict bands and the design change each verdict would trigger were
written into the script before it ran. Module names carry the prefix of the artifact they produce.

| module | measurement | verdict |
|---|---|---|
| `m1_stereo_audit.py` | Featurizer stereochemical collapse | **Material** — 11.5% of molecules collapse; ceiling \|rho\| ≤ 0.986 |
| `m2_reward_acceptance.py` | Reward inversion, as a committed regression test | **Fail → fixed → pass** |
| `m3_l1_superpose.py` | Cryptic-pocket identification under global Cα superposition | Superseded by M3b |
| `m3b_l1_pocket.py` | The same question under pocket-local superposition | **Marginal** — ligand centroid 1.42–1.95 Å; L1 resolved |
| `m4_l2_ablation.py` | Receptor-dependence ablation | **Pass** — Δ\|rho\| 0.355, CI [0.182, 0.536]; L2 resolved |
| `m6_ensemble.py` | Ensemble versus static receptor conditioning | **Flat** — subsystem descoped |

`m3b_l1_pocket.py` imports the superposition and structure-loading primitives from
`m3_l1_superpose.py`; it refines the earlier gate rather than replacing it. The distinction is the
superposition frame: a global Cα fit distributes error across the whole protein, while a
pocket-local fit measures the quantity the question is actually about.

## Contents

| file | size |
|---|---|
| `__init__.py` | 0 B |
| `m1_stereo_audit.py` | 24.6 KB |
| `m2_reward_acceptance.py` | 22.0 KB |
| `m3_l1_superpose.py` | 39.3 KB |
| `m3b_l1_pocket.py` | 17.8 KB |
| `m4_l2_ablation.py` | 39.8 KB |
| `m6_ensemble.py` | 15.9 KB |
