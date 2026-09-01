# ADMET oracle qualification

Absorption, distribution, metabolism, excretion and toxicity endpoints, and the measurements that
decide whether any of them may be trusted on this pipeline's chemistry.

**Why qualification precedes use.** The reward already contains QED, but QED is a drug-likeness
proxy rather than an ADMET prediction: it says nothing about permeability, cardiotoxicity or
metabolic liability. The literature attributes roughly 30% of clinical setbacks and up to half of
development failures to ADMET properties, and the canonical failure mode — a series with excellent
enzymatic potency and cell permeability below 5e-6 cm/s — is one this reward could not distinguish
from success.

**But an unqualified ADMET model inside a generative reward reproduces fault R9 in a new
component.** Published models lose predictive power on chemotypes outside their training
distribution, and a generator produces novel chemotypes by design. Such a model would be
confidently wrong exactly where it is asked to work, and would steer generation while doing so.

| module | what it does |
|---|---|
| `fetch_admet_data.py` | Downloads six endpoints **in an isolated virtual environment** and writes each as a hashed snapshot |
| `qualify_admet.py` | Trains a per-endpoint model on a scaffold-disjoint split and measures three things: whether it beats a trivial baseline, how much of this project's chemistry falls inside its domain, and whether performance degrades with novelty |
| `empirical_domain.py` | Measures where each endpoint's performance **actually** falls off, rather than importing a threshold from elsewhere |

## Two decisions that shaped this module

**The downloader is isolated by design.** The data source pins `setuptools<81` and, installed into
the main environment, downgrades numpy, rdkit and scikit-learn — three packages every measurement
in this project depends on. The descriptor cache was verified bit-identical afterwards, so nothing
was lost, but the risk was real. `fetch_admet_data.py` therefore runs in its own virtualenv and
writes plain CSVs; `qualify_admet.py` never imports the downloader's dependencies. This is the same
isolation principle PhysDock applies to the co-folding oracle.

**Every snapshot is SHA-256 hashed**, because the upstream datasets are not under version control.
Without a digest, a qualification figure cannot be attributed to a defined dataset and is not
reproducible.

## A threshold that was imported rather than measured

`qualify_admet.py` gates each endpoint at 0.40 nearest-neighbour Tanimoto — a value taken from the
affinity surrogate, which was calibrated on **single-target** chemistry with 1,917 molecules. The
ADMET models train on 910 to 12,328 **structurally diverse** compounds and have no reason to share
that boundary.

`empirical_domain.py` exists because that assumption was wrong. It scans eight novelty strata,
finds the lowest at which performance remains intact, and recomputes coverage there. Classification
endpoints are compared on `AUROC - 0.5` rather than raw AUROC, because a 15% relative drop on a
metric whose floor is 0.5 is not the same quantity as the same drop on a correlation — verified
directly: 0.95 to 0.88 reads as a 7% loss on the raw scale and is a 24% loss of discriminative
signal.

## Run order, from `src/`

```
# once, in an isolated environment
python -m venv ~/tdcenv && ~/tdcenv/bin/pip install -q PyTDC "setuptools<81" pandas
cd src && ~/tdcenv/bin/python admet/fetch_admet_data.py --out ../data/admet

# then, in the main environment
python -m admet.qualify_admet --probe     # validates the snapshots, seconds
python -m admet.qualify_admet
python -m admet.empirical_domain
```

Outputs are written to `artifacts/stage7/`.
