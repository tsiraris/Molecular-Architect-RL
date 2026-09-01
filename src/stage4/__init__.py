"""
Adversarial verification suite.

Role in the pipeline: eight pre-registered measurements written to falsify every claim the
previous stage had made. Six reversed a prior conclusion, three of them conclusions reached within
this suite itself.

Every measurement's thresholds, verdict bands, and the design change each verdict would trigger
were written into the module before it ran. Module names carry the prefix of the artifact they
produce, so a result can always be traced to the code that generated it.

Modules:
    m1_stereo_audit       Featurizer stereochemical collapse.
    m2_reward_acceptance  Reward inversion, committed as a regression test.
    m3_l1_superpose       Cryptic-pocket identification under global superposition.
    m3b_l1_pocket         The same question under pocket-local superposition.
    m4_l2_ablation        Receptor-dependence ablation.
    m6_ensemble           Ensemble versus static receptor conditioning.
"""
