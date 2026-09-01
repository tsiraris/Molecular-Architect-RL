# Reward components

The multi-objective reward: the synthesizability gate, the property MPO, the uncertainty-penalised
affinity term, and the composite that combines them.

**The synthesizability gate** hard-bans exploit SMARTS patterns — carbon–sulfur triple bonds
(`S#C`), cumulated chains (`C#S#S#C`) — which score QED 0.8–0.9 while being impossible to
synthesise, enforces a synthetic-accessibility ceiling, and soft-penalises PAINS and BRENK alerts.
It applies to the entire terminal reward rather than to a single term.

**The affinity term** is `A = sigmoid(pred_z) − β·uncertainty` from the deep ensemble, so that
predictions made outside the surrogate's applicability domain carry no credit.

**The diversity term** is a rolling-archive Tanimoto penalty that directly counters mode collapse.

**A property of the reward path worth knowing before modifying it.** When the terminal reward is
routed through `property_mpo`, the realism terms — Bertz complexity, the synthetic-accessibility
proxy, structural alerts, halogen/phosphorus/sulfur penalties, QED and the ring-count window — are
not applied. This is flagged in the source and is the likely explanation for the saturated
macrocycles seen in one early run.

## Contents

| file | size |
|---|---|
| `__init__.py` | 0 B |
| `affinity_reward.py` | 4.5 KB |
| `composite.py` | 17.5 KB |
| `property_reward.py` | 9.7 KB |
| `synth_gate.py` | 15.7 KB |
| `warhead.py` | 5.4 KB |
