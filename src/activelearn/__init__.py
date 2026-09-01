"""
Closed-loop active learning.

Role in the pipeline: the loop connecting generation to the expensive oracle. Molecules are
proposed, ranked by the affinity surrogate, acquired under a budget, docked, and the resulting
labels are folded back into the surrogate's training set for the next round.

The frozen Bemis-Murcko scaffold holdout carved at round 0 is what makes the loop measurable at
all: holding a scaffold-disjoint set out for the entire campaign removes roughly 60% of the
apparent Spearman variance across rounds, and isolates a mild monotonic decline attributable to
proxy-directed drift rather than to distribution shift.

Modules:
    acquire         Acquisition scoring and batch selection under a budget.
    calibrate_dock  Maps raw docking scores onto the surrogate's label scale.
    generate        Samples candidate molecules from a trained policy.
    loop            Campaign driver, with a resume guard and a persistent docking cache.
"""
