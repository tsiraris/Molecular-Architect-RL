#!/usr/bin/env python3
"""
======================================================================================
Stage-7 A9a — Download the ADMET endpoints, in an ISOLATED environment
======================================================================================

Why this is a separate script in a separate environment:
PyTDC pins `setuptools<81` and, on installation into the main environment, downgraded numpy from
2.2.6 to 1.26.4, rdkit to 2023.9.6 and scikit-learn to 1.2.2 -- three packages every Stage-6
artifact depends on. The descriptor cache was verified bit-identical afterwards (max absolute
difference 0.000e+00), so nothing was lost, but the risk was real and must not recur.

**This follows the principle PhysDock already establishes in this project: an oracle's dependency
tree must not drift into the main pipeline's.** PyTDC is needed only to DOWNLOAD data; once the
endpoints are on disk as CSVs, nothing downstream needs it. So it lives in its own virtualenv and
the qualification script never imports it.

Each endpoint is written with a SHA-256 digest, because TDC datasets are NOT under version
control -- the maintainers' own benchmark assessment notes it is "not possible to attribute the
benchmarking results to a particular well-defined dataset version unambiguously". Without a
digest, a qualification figure cannot be reproduced.

    ~/tdcenv/bin/python fetch_admet_data.py --out ../data/admet
======================================================================================
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from tdc.single_pred import ADME, Tox

ENDPOINTS = [
    ("Caco2_Wang",                 "ADME", "regression"),
    ("Lipophilicity_AstraZeneca",  "ADME", "regression"),
    ("Solubility_AqSolDB",         "ADME", "regression"),
    ("hERG",                       "Tox",  "classification"),
    ("CYP3A4_Veith",               "ADME", "classification"),
    ("AMES",                       "Tox",  "classification"),
]

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="../data/admet")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

manifest = {}
for name, loader_name, task in ENDPOINTS:
    loader = Tox if loader_name == "Tox" else ADME
    df = loader(name=name, path=str(out / "_raw")).get_data()
    # Persist exactly the two columns the qualification reads, so the downstream script has a
    # fixed schema and never depends on TDC's own column naming changing between releases.
    slim = pd.DataFrame({"smiles": df["Drug"].astype(str), "y": df["Y"].astype(float)})
    csv = out / f"{name}.csv"
    slim.to_csv(csv, index=False)

    h = hashlib.sha256()
    with open(csv, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    manifest[name] = {"task": task, "n": len(slim), "csv": csv.name,
                      "sha256_16": h.hexdigest()[:16],
                      "n_positive": int(slim.y.sum()) if task == "classification" else None,
                      "y_min": round(float(slim.y.min()), 4),
                      "y_max": round(float(slim.y.max()), 4)}
    print(f"{name:26} n={len(slim):6d}  sha {manifest[name]['sha256_16']}  "
          f"y [{manifest[name]['y_min']}, {manifest[name]['y_max']}]"
          + (f"  positives {manifest[name]['n_positive']}" if task == "classification" else ""))

import tdc
manifest["_pytdc_version"] = getattr(tdc, "__version__", "unknown")
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))
print(f"\nmanifest: {out/'manifest.json'}  (PyTDC {manifest['_pytdc_version']})")
