# Active-learning loop

The Stage-3 closed loop: generate, score with the surrogate, acquire, dock, retrain.

Contains the frozen Bemis–Murcko scaffold holdout carved at round 0. Holding a scaffold-disjoint
set out for the duration of the loop removes roughly 60% of the apparent Spearman variance across
rounds and isolates the residual signal — a mild monotonic decline attributable to proxy-directed
drift rather than to distribution shift.

## Contents

| file | size |
|---|---|
| `__init__.py` | 0 B |
| `acquire.py` | 12.3 KB |
| `calibrate_dock.py` | 31.1 KB |
| `generate.py` | 12.4 KB |
| `loop.py` | 38.3 KB |
