# Source — the pipeline

All pipeline code. Two package-naming conventions coexist, and the distinction is deliberate.

**Stage-numbered packages** (`stage4/`, `stage5/`) are measurement suites tied to a specific stage.
Each was written to answer a fixed set of pre-registered questions and is closed once that stage
concludes.

**Topic-named packages** (`trust/`, `contam/`, `oracle/`, `surrogate/`, `reward/`, `pocket/`,
`activelearn/`, `gflownet/`, `retro/`, `eval/`) are reusable libraries with no stage affiliation.

**All scripts execute from `src/`**, resolving repository paths relative to it — for example
`cd src && python -m surrogate.multitask`.

Top-level modules: `chem_env.py` (the molecule-building MDP), `vec_env.py` (vectorised wrapper),
`gnn_agent.py` (the actor–critic network), `ppo.py` (buffer, GAE and minibatching),
`train_rl.py` (the training entrypoint), plus the CDK2 site-relocation arms and the sampling and
gallery utilities.

## Contents

| file | size |
|---|---|
| `cdk2_1ke7_arm.py` | 6.7 KB |
| `cdk2_1ke7_off.py` | 7.0 KB |
| `chem_env.py` | 81.6 KB |
| `gallery.py` | 10.6 KB |
| `gnn_agent.py` | 21.1 KB |
| `make_reference.py` | 8.0 KB |
| `ppo.py` | 22.5 KB |
| `run_gfn.py` | 16.5 KB |
| `run_stage3.py` | 14.4 KB |
| `sample_policy.py` | 19.6 KB |
| `train_rl.py` | 88.9 KB |
| `vec_env.py` | 15.0 KB |
