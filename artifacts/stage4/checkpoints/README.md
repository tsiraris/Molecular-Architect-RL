# M5 surrogate checkpoints

The three featurizer variants compared in measurement M5, each a four-member deep ensemble with its
metrics and normalisation constants. Under version control despite the repository-wide exclusion of
`*.pt`, because they are small (≈2.4 MB per variant) and are the trained models behind a reported
result.

| variant | featurizer | held-out Spearman |
|---|---|---|
| `m5_v1/` | The production hand-built 2D featurizer | **0.538** |
| `m5_v15/` | Intermediate widening | 0.533 |
| `m5_v2/` | Full widening | 0.502 |

**The measured result is that hand-built widening reduces performance.** v1 therefore remains in
production, and Stage 6 evaluates a pretrained 3D representation instead of widening further.

`norm.json` records the z-scoring each ensemble was trained under. Any downstream comparison
against raw pChEMBL must apply it; the surrogate's predictions are in z units throughout.

## Contents

_No files at this level; see the subdirectories below._
