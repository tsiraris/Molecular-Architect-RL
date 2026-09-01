"""
Evaluation metrics and independent validation.

Role in the pipeline: measures generator quality without reusing the surrogate that shaped it.
Validity, uniqueness, internal diversity and scaffold diversity are computed on sampled output,
and the top-k validation path re-docks the generator's own selections and checks them with
PoseBusters -- so a molecule scoring well under the reward must still survive an independent
physical check.

Modules:
    metrics          Validity, uniqueness, internal and scaffold diversity.
    validate_topk    Independent docking and PoseBusters validation of the top-k.
    al_curves        Active-learning curves across acquisition rounds.
    compare_ppo_gfn  Head-to-head comparison of the two generative arms.
    arbiter_pareto   Pareto selection across competing objectives.
"""
