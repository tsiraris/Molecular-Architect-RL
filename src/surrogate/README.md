# Affinity surrogate

The deep-ensemble affinity surrogate: featurizer, dataset with the frozen Bemis–Murcko scaffold
split, model definition, training and prediction.

**The split seed must match between training and any subsequent calibration**, or the molecules
treated as held out are not the ones held out at fit time.

**Two characterised limitations.** The training set is 1,917 molecules on a single target, which
bounds the applicability domain and is the reason Stage 6 builds a multi-task corpus across the
nine panel targets (~67,000 molecules). And the featurizer's element vocabulary must be verified
against the environment's action space rather than assumed to match it.

## Contents

| file | size |
|---|---|
| `__init__.py` | 0 B |
| `dataset.py` | 24.4 KB |
| `featurize.py` | 35.8 KB |
| `model.py` | 17.0 KB |
| `predict.py` | 14.7 KB |
| `train_surrogate.py` | 27.1 KB |
