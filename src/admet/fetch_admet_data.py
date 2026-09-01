#!/usr/bin/env python3
"""
======================================================================================
Stage-7 A9a — Download the ADMET endpoints, in an ISOLATED environment
======================================================================================

Role in the Pipeline:
This script retrieves the critical Absorption, Distribution, Metabolism, Excretion, and 
Toxicity (ADMET) datasets required to qualify the RL agent's generated molecules. It uses 
the Therapeutics Data Commons (PyTDC) library to download public benchmarks for properties 
like hERG inhibition, Ames mutagenicity, and aqueous solubility.

Why Isolation is Critical (Dependency Drift Prevention):
PyTDC pins restrictive dependencies (e.g., `setuptools<81`). Installing it into the main 
environment previously caused catastrophic downgrades to core libraries (`numpy` from 2.2.6 
to 1.26.4, `rdkit` to 2023.9.6, and `scikit-learn` to 1.2.2) upon which Stage-6 artifacts 
depend. This script strictly enforces the PhysDock architectural principle: an external 
oracle's dependency tree must not pollute the main pipeline. 

Because PyTDC is only needed to download static CSVs, this script is executed exclusively 
in an isolated virtual environment (`tdcenv`). Once the endpoints are on disk, nothing 
downstream ever imports PyTDC again.

Data Standardization & Fingerprinting:
TDC datasets are historically not placed under strict version control. To guarantee total 
reproducibility, this script:
  1. Standardizes all downloaded DataFrames to exactly two columns (`smiles`, `y`), decoupling 
     the pipeline from any future changes in TDC's column naming conventions.
  2. Computes a SHA-256 cryptographic hash for every generated CSV.
  3. Writes a master `manifest.json` recording sizes, hashes, and target distributions.

Example Manifest Output (`manifest.json`):
    {
      "Caco2_Wang": {
        "task": "regression",
        "n": 906,
        "csv": "Caco2_Wang.csv",
        "sha256_16": "a1b2c3d4e5f6g7h8",
        "n_positive": null,
        "y_min": -7.76,
        "y_max": -3.53
      },
      ...
      "_pytdc_version": "0.4.1"
    }

CLI Usage:
    ~/tdcenv/bin/python fetch_admet_data.py --out ../data/admet
======================================================================================
"""
# -----------------------------------------------------------------------------------------
# Global Imports
# Standard libraries for I/O, hashing, and configuration, followed by the isolated data loaders.
# -----------------------------------------------------------------------------------------
import argparse                                                                             # Parse command-line arguments to specify the output directory
import hashlib                                                                              # Compute cryptographic hashes to fingerprint downloaded datasets
import json                                                                                 # Serialize dataset metadata into a machine-readable manifest
from pathlib import Path                                                                    # Object-oriented filesystem paths for robust file I/O

import pandas as pd                                                                         # Manipulate and standardize the downloaded tabular data
from tdc.single_pred import ADME, Tox                                                       # PyTDC endpoint loaders for Pharmacokinetics (ADME) and Toxicity (Tox)

# -----------------------------------------------------------------------------------------
# Endpoint Configuration
# Define the precise ADMET tasks to be downloaded. Each tuple contains:
# (TDC_Dataset_Name, TDC_Loader_Class, ML_Task_Type).
# -----------------------------------------------------------------------------------------
ENDPOINTS = [
    ("Caco2_Wang",                 "ADME", "regression"),                                   # Caco-2 cell effective permeability (intestinal absorption proxy)
    ("Lipophilicity_AstraZeneca",  "ADME", "regression"),                                   # Octanol-water partition coefficient (logD, lipophilicity)
    ("Solubility_AqSolDB",         "ADME", "regression"),                                   # Aqueous solubility (logS)
    ("hERG",                       "Tox",  "classification"),                               # hERG channel inhibition (predicts fatal cardiac arrhythmias)
    ("CYP3A4_Veith",               "ADME", "classification"),                               # CYP3A4 enzyme inhibition (predicts metabolic drug-drug interactions)
    ("AMES",                       "Tox",  "classification"),                               # Ames test (predicts DNA mutagenicity and carcinogenicity)
]

# -----------------------------------------------------------------------------------------
# CLI Parsing & Setup
# Read target directories from the terminal and initialize the filesystem tree.
# -----------------------------------------------------------------------------------------
ap = argparse.ArgumentParser()                                                              # Initialize the CLI argument parser
ap.add_argument("--out", default="../data/admet")                                           # Define the output directory flag, defaulting to the standard data tree
a = ap.parse_args()                                                                         # Parse sys.argv into a configuration namespace
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)                                   # Resolve the absolute output path and ensure the directory tree exists

# -----------------------------------------------------------------------------------------
# Data Download, Standardization, and Fingerprinting
# Fetch raw data, strip it to a fixed two-column schema, hash the contents, and log metrics.
# -----------------------------------------------------------------------------------------
manifest = {}                                                                               # Initialize an empty dictionary to collect dataset metadata and cryptographic hashes
for name, loader_name, task in ENDPOINTS:                                                   # Iterate sequentially through the configured PyTDC datasets
    loader = Tox if loader_name == "Tox" else ADME                                          # Select the appropriate PyTDC loader class dynamically based on the configuration tuple
    df = loader(name=name, path=str(out / "_raw")).get_data()                               # Download the raw dataset to a temporary folder and load it into a pandas DataFrame
    # Persist exactly the two columns the qualification reads, so the downstream script has a
    # fixed schema and never depends on TDC's own column naming changing between releases.
    slim = pd.DataFrame({"smiles": df["Drug"].astype(str), "y": df["Y"].astype(float)})     # Standardize the DataFrame to strictly two columns ('smiles', 'y') to decouple from PyTDC's internal schema
    csv = out / f"{name}.csv"                                                               # Construct the absolute path for the standardized output CSV file
    slim.to_csv(csv, index=False)                                                           # Write the standardized dataset to disk, omitting the arbitrary pandas integer index

    h = hashlib.sha256()                                                                    # Initialize a SHA-256 cryptographic hasher to fingerprint the file
    with open(csv, "rb") as f:                                                              # Open the newly written CSV in raw binary read mode
        for blk in iter(lambda: f.read(1 << 20), b""):                                      # Iterate through the file in 1MB chunks to prevent memory bloat on large datasets
            h.update(blk)                                                                   # Update the hash state with the current binary chunk
    manifest[name] = {"task": task, "n": len(slim), "csv": csv.name,                        # Populate the manifest with essential metadata: task type, row count, and filename
                      "sha256_16": h.hexdigest()[:16],                                      # Store the first 16 characters of the SHA-256 digest for version tracking and reproducibility
                      "n_positive": int(slim.y.sum()) if task == "classification" else None, # Compute the exact number of positive labels if this is a binary classification task
                      "y_min": round(float(slim.y.min()), 4),                               # Extract and round the absolute minimum target value in the dataset
                      "y_max": round(float(slim.y.max()), 4)}                               # Extract and round the absolute maximum target value in the dataset
    print(f"{name:26} n={len(slim):6d}  sha {manifest[name]['sha256_16']}  "                # Print a scannable terminal summary of the dataset name, size, and hash
          f"y [{manifest[name]['y_min']}, {manifest[name]['y_max']}]"                       # Append the absolute target range to the terminal output
          + (f"  positives {manifest[name]['n_positive']}" if task == "classification" else "")) # Append the positive class count exclusively for classification datasets

# -----------------------------------------------------------------------------------------
# Manifest Serialization
# Stamp the active library version and write the fully populated JSON artifact to disk.
# -----------------------------------------------------------------------------------------
import tdc                                                                                  # Import the base PyTDC module locally to query its internal version string
manifest["_pytdc_version"] = getattr(tdc, "__version__", "unknown")                         # Extract the PyTDC version, defaulting to 'unknown' if the attribute is missing
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))                          # Serialize the complete metadata dictionary to a JSON manifest file and write to disk
print(f"\nmanifest: {out/'manifest.json'}  (PyTDC {manifest['_pytdc_version']})")           # Print the final confirmation showing the manifest path and the library version utilized