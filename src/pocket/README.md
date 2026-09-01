# Pocket conditioning

ESM-2 pocket encoding and FiLM conditioning of the graph embedding. The conditioning layer is
identity-initialised, so a conditioned agent begins numerically identical to the unconditioned
baseline and any divergence is attributable to the conditioning signal.

**The current encoding is mean-pooled over the pocket residues and is therefore invariant to
conformation** — it is identical for apo and holo structures. The limitation is in the pooling
rather than in ESM-2, and conformation-aware conditioning requires a geometric pocket
representation. This is a Stage-6 item.

## Contents

| file | size |
|---|---|
| `__init__.py` | 0 B |
| `conditioning.py` | 7.5 KB |
| `encode_pocket.py` | 21.7 KB |
