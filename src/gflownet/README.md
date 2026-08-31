# GFlowNet with Trajectory Balance

The GFlowNet arm of the Stage-3 comparison against PPO, trained with the Trajectory Balance
objective.

Two implementation details carry most of the performance. A **learned backward policy** rather than
a uniform one reduces trajectory-length sigma from roughly 27 to 4 nats, which is the difference
between a diffuse and a usable credit assignment. **Batched lockstep rollout** gives a sevenfold
throughput improvement over per-trajectory sampling.

## Contents

| file | size |
|---|---|
| `__init__.py` | 0 B |
| `agent.py` | 8.3 KB |
| `train_gfn.py` | 37.4 KB |
