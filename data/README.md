# Data — inputs and the builders that produce them

Training and reference data, together with the scripts that construct it. Most of this directory is
excluded from version control, because it is a reproducible pull from ChEMBL and the PDB rather
than authored content: **the builders are the source of truth, not their output.**

| file | what it is | rebuilt by |
|---|---|---|
| `chembl_kras.csv` | Raw KRAS G12C activities from ChEMBL | `fetch_chembl_kras.py` |
| `surrogate_train.csv` | The merged, deduplicated surrogate training set | `build_training_set.py` |
| `kras_g12c_pocket.npy` | ESM-2 pocket embedding | `src/pocket/encode_pocket.py` |
| `build_docking_labels.py` | Produces docking labels for surrogate training | — |

**A property of the pocket embedding worth knowing before using it.** It is mean-pooled over the
pocket residues and is therefore identical for apo and holo conformations — it encodes sequence
identity, not geometry. Conformation-aware conditioning requires a geometric pocket representation,
which is a Stage-6 item.

## Contents

| file | size |
|---|---|
| `build_docking_labels.py` | 14.5 KB |
| `build_training_set.py` | 12.3 KB |
| `fetch_chembl_kras.py` | 18.1 KB |
