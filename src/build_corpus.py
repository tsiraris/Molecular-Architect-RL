#!/usr/bin/env python3
"""
=========================================================================
Stage-06 — Multi-Task Panel Corpus Assembly
=========================================================================

Assemble the multi-task corpus across the nine panel targets.

Pages ChEMBL for every activity of the assay type each target was built under, keeps records
carrying both a structure and a pChEMBL value, and collapses replicate measurements on the same
structure by median -- matching the curation build_campaign.py applied to the 94-molecule
reference sets, so the multi-task table and the panel are curated identically.

The replicate count is retained per row because a molecule measured once and one measured twelve
times carry different label reliability, and that is usable downstream.

Writes data/panel/multitask_corpus.csv. Run from src/.

Returns:
    None. Writes directly to `../data/panel/multitask_corpus.csv`.

Example CSV Output:
    target,smiles,pchembl,n_replicates
    EGFR,COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1,8.23,3
    KRAS_G12C,C=CC(=O)N1CCC(c2cc(O)ccc2)CC1,7.1,1
    AKT1,O=C(Nc1ccc(N2CCC(N3CCNCC3)CC2)cc1)c1ccccc1,6.85,12
"""

# -----------------------------------------------------------------------------------------
# Global Imports
# Load standard libraries for HTTP requests, data processing, and external configurations.
# -----------------------------------------------------------------------------------------
import csv                                                                          # Standard library CSV writer for outputting the curated multitask corpus
import json                                                                         # Standard library JSON parser for interpreting the ChEMBL API responses
import statistics as st                                                             # Standard library statistics module used to compute the median across replicate assays
import time                                                                         # Standard library time module used for exponential backoff during API retries
import urllib.request                                                               # Standard library HTTP client for executing synchronous REST queries against ChEMBL
from collections import defaultdict                                                 # Standard library data structure for grouping replicate measurements by SMILES key

import yaml                                                                         # External dependency for parsing the target configuration file defining the panel

# -----------------------------------------------------------------------------------------
# Setup & State Initialization
# Parse the target schema and initialize the data accumulators.
# -----------------------------------------------------------------------------------------
T = yaml.safe_load(open("../configs/targets.yaml"))                                 # Load the master configuration dictionary defining the 9 panel targets and their assay types
BASE = "https://www.ebi.ac.uk/chembl/api/data/activity"                             # Define the base REST endpoint for querying ChEMBL bioactivity records
rows = defaultdict(dict)                                                            # Initialize a nested dictionary structure tracking uniquely seen SMILES and their values per target

# -----------------------------------------------------------------------------------------
# API Paging & Curation
# Iterate over each target, dynamically page through ChEMBL, and extract valid records.
# -----------------------------------------------------------------------------------------
for t, d in T.items():                                                              # Iterate sequentially over each target identifier (t) and its configuration dictionary (d)
    seen, off = {}, 0                                                               # Initialize the local target cache for tracking SMILES and reset the API pagination offset to 0
    while True:                                                                     # Enter an infinite pagination loop, relying on explicit breaks when the API returns an empty page
        q = (f"{BASE}?target_chembl_id={d['chembl']}&standard_type={d['assay']}"    # Construct the API query string targeting the specific ChEMBL ID and standard assay type
             f"&pchembl_value__isnull=false&format=json&limit=1000&offset={off}")   # Enforce that only records with valid pChEMBL values are returned, paginating in chunks of 1000
        page = None                                                                 # Initialize the page payload container to None before attempting the network request
        for a in range(4):                                                          # retry-then-raise: an empty page is
            try:                                                                    # indistinguishable from exhaustion, and
                page = json.load(urllib.request.urlopen(q, timeout=90))             # silently truncating a target would bias
                break                                                               # the corpus without any visible failure
            except Exception:                                                       # Catch network timeouts, 50X errors, or connection resets during the request
                time.sleep(3 * (a + 1))                                             # Execute exponential backoff, waiting progressively longer before retrying the failed request
        if page is None:                                                            # Evaluate if the loop exhausted all 4 retry attempts without successfully fetching the data
            raise SystemExit(f"{t}: FAILED at offset {off}")                        # Crash the script loudly, as missing data structurally compromises the multi-task evaluation
        acts = page.get("activities", [])                                           # Safely extract the list of activity records from the JSON response
        if not acts:                                                                # Check if the extracted list is completely empty, signaling the end of the dataset
            break                                                                   # Break the while loop and advance to process the next target in the panel
        for r in acts:                                                              # Iterate sequentially over every individual activity record returned in the current page
            s, v = r.get("canonical_smiles"), r.get("pchembl_value")                # Extract the 1D SMILES sequence and the numeric pChEMBL affinity value from the record
            if s and v:                                                             # Ensure neither the structure nor the value is missing or null
                seen.setdefault(s, []).append(float(v))                             # Append the casted float value to the SMILES key, automatically grouping replicates
        off += 1000                                                                 # Increment the pagination offset by the chunk limit to fetch the next sequential page
    rows[t] = seen                                                                  # Commit the fully parsed dictionary of SMILES and their replicate values into the master target map
    print(f"{t:12} activities-kept {sum(len(v) for v in seen.values()):6d}"         # Output a progress log showing the target name and the total raw activities collected
          f"  unique {len(seen):6d}", flush=True)                                   # Output the total number of uniquely identified structural sequences, flushing the I/O buffer

# -----------------------------------------------------------------------------------------
# Median Collapse & Export
# Collapse replicate measurements and write the final tabular dataset to disk.
# -----------------------------------------------------------------------------------------
uni = set()                                                                         # Initialize a global set to track globally unique SMILES structures across all 9 panel targets
with open("../data/panel/multitask_corpus.csv", "w", newline="") as f:              # Open the target CSV file in write mode, ensuring native newline handling for consistent cross-platform output
    w = csv.writer(f)                                                               # Instantiate the standard library CSV writer object bound to the open file handle
    w.writerow(["target", "smiles", "pchembl", "n_replicates"])                     # Write the explicit header row establishing the schema for the multi-task dataset
    for t, seen in rows.items():                                                    # Iterate over the fully populated master map, unpacking the target and its curated SMILES dictionary
        for s, v in seen.items():                                                   # Iterate over each unique SMILES sequence and its list of replicate pChEMBL measurements
            w.writerow([t, s, round(st.median(v), 4), len(v)])                      # Compute the median value of the replicates, round it, and write the unified record to disk
            uni.add(s)                                                              # Add the structural sequence to the global uniqueness tracker

# -----------------------------------------------------------------------------------------
# Execution Statistics
# Calculate and print structural overlaps and verify size limits for downstream processing.
# -----------------------------------------------------------------------------------------
tot = sum(len(v) for v in rows.values())                                            # Calculate the absolute total number of rows committed to the output CSV
print(f"\nrows written {tot:,} | unique structures across targets {len(uni):,}")    # Print the aggregate corpus size and the globally unique structure count
print(f"rows minus unique = {tot - len(uni):,} cross-target duplicates")            # Compute and display the structural overlap (molecules measured against multiple targets)
print(f"TabPFN row envelope ~50,000 -> {'INSIDE' if tot <= 50000 else 'OUTSIDE'}")  # Verify the final corpus size strictly adheres to the TabPFN scaling threshold