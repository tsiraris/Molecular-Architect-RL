"""
Affinity surrogate and representation studies.

Role in the pipeline: the fast model every other component consumes. The acquisition function
ranks by its predictions, the reward is shaped by them, and its predictions gate what is docked -- so its
uncertainty -- so its training coverage bounds what the whole loop can reliably explore.

Two properties govern its use. **The split seed must match between training and any subsequent
calibration**, or the molecules treated as held out are not the ones held out at fit time. And
**predictions are in z units throughout**, so any comparison against raw pChEMBL must apply the
stored normalisation.

Modules:
    featurize        Molecular graph featurisation.
    dataset          Frozen Bemis-Murcko scaffold split and dataset construction.
    model            Ensemble member architecture.
    train_surrogate  Ensemble training.
    predict          Inference with ensemble uncertainty.
    repr_pilot       Representation comparison pilot.
    repr_pilot_ci    Its confirmatory arm, under a paired bootstrap.
    tabpfn_arm       In-context predictor comparison, with a head control.
    multitask        Multi-task corpus build and cross-target transfer measurement.
    learning_curve   Per-target learning curves.
"""
