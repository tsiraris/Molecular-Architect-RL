# PhysDock — the physics-validation companion

A companion pipeline sharing this repository: DiffDock-L for pose generation, Boltz-2 for
co-folding, and OpenMM MM-GBSA for physics-based rescoring, validated against KRAS G12C crystal
structures. It carries its own README, environment specification and dependency list.

**PhysDock runs in a separate conda environment by design.** The `boltz` environment carries torch
and boltz but deliberately not rdkit, gnina, obabel, pandas or gemmi, so that the co-folding
oracle's dependency tree cannot drift into the main pipeline's. Boltz is therefore invoked by
absolute path from campaign scripts rather than through environment activation, and requires
`--no_kernels` in this container because Triton cannot JIT the cuequivariance triangle kernel.

Boltz's directory mode pays the model load once for an entire batch rather than once per complex,
which is the difference between a viable and an unviable campaign at panel scale. Sampling
parameters — `sampling_steps`, `diffusion_samples_affinity`, `recycling_steps` and `step_scale` —
are held fixed across all runs, since each alters the sampled distribution and breaks comparability
between arms.

## Contents

_No files at this level; see the subdirectories below._
