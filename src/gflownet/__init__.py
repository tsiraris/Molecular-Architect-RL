"""
GFlowNet generative arm, trained with Trajectory Balance.

Role in the pipeline: the comparison arm against PPO. A GFlowNet samples proportionally to reward
rather than maximising it, which is the property that matters when the objective is a diverse set
of candidates rather than a single optimum.

Two implementation details carry most of the measured performance. A learned backward policy
rather than a uniform one reduces trajectory-length dispersion from roughly 27 to 4 nats, which is
the difference between diffuse and usable credit assignment. Batched lockstep rollout gives a
sevenfold throughput improvement over per-trajectory sampling.

Modules:
    agent      Forward and backward policy networks, and the log-partition estimate.
    train_gfn  The Trajectory Balance training loop.
"""
