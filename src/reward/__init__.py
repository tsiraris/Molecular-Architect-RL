"""
Multi-objective reward components.

Role in the pipeline: turns a molecule into the scalar the RL agent optimises. The composite
combines a synthesizability gate, a property multi-parameter objective, an uncertainty-penalised
affinity term, and a diversity penalty.

**The synthesizability gate applies to the entire terminal reward rather than to a single term.**
A gate on one component is a gate the agent can route around, and Stage 1 documented it doing
exactly that: exploit patterns such as carbon-sulfur triple bonds and cumulated chains score QED
0.8-0.9 while being impossible to synthesise.

**The affinity term is `sigmoid(prediction) - beta * uncertainty`**, so predictions made outside
the surrogate's training coverage earn no credit rather than being penalised. Penalising would
teach the agent to avoid an arbitrary region of chemical space; withholding credit removes a
fabricated incentive.

Modules:
    synth_gate       Hard-banned motifs, SA ceiling, PAINS and BRENK alerts.
    property_reward  Property multi-parameter objective, combined by geometric mean.
    affinity_reward  Uncertainty-penalised affinity term.
    warhead          Covalent warhead pattern matching.
    composite        Combines the above into the terminal reward.
"""
