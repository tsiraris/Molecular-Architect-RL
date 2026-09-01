# Reference ligands and measured labels

`alr_ref_labels.csv` is the canonical 94-molecule KRAS reference set in deposition order. It is the
frame into which every KRAS analysis in Stages 4 and 5 aligns its predictions.

**Two properties govern how it must be joined.** Its labels are z-scored rather than raw pChEMBL,
so any comparison against an absolute scale must apply the surrogate's stored normalisation. And
eight of the 94 labels are duplicated, which makes a join keyed on the label ambiguous. Modules
that read this file therefore reconstruct the correspondence with a stable sort and verify the
result elementwise before use, rather than inferring it from row order.

## Contents

| file | size |
|---|---|
| `alr_ref_labels.csv` | 8.5 KB |
| `kras_g12c_ligands.csv` | 1.0 KB |
