#!/usr/bin/env python3
"""
Assemble the multi-task corpus across the nine panel targets.

Pages ChEMBL for every activity of the assay type each target was built under, keeps records
carrying both a structure and a pChEMBL value, and collapses replicate measurements on the same
structure by median -- matching the curation build_campaign.py applied to the 94-molecule
reference sets, so the multi-task table and the panel are curated identically.

The replicate count is retained per row because a molecule measured once and one measured twelve
times carry different label reliability, and that is usable downstream.

Writes data/panel/multitask_corpus.csv. Run from src/.
"""
import csv
import json
import statistics as st
import time
import urllib.request
from collections import defaultdict

import yaml

T = yaml.safe_load(open("../configs/targets.yaml"))
BASE = "https://www.ebi.ac.uk/chembl/api/data/activity"
rows = defaultdict(dict)

for t, d in T.items():
    seen, off = {}, 0
    while True:
        q = (f"{BASE}?target_chembl_id={d['chembl']}&standard_type={d['assay']}"
             f"&pchembl_value__isnull=false&format=json&limit=1000&offset={off}")
        page = None
        for a in range(4):                                                                  # retry-then-raise: an empty page is
            try:                                                                            # indistinguishable from exhaustion, and
                page = json.load(urllib.request.urlopen(q, timeout=90))
                break                                                                       # silently truncating a target would bias
            except Exception:                                                               # the corpus without any visible failure
                time.sleep(3 * (a + 1))
        if page is None:
            raise SystemExit(f"{t}: FAILED at offset {off}")
        acts = page.get("activities", [])
        if not acts:
            break
        for r in acts:
            s, v = r.get("canonical_smiles"), r.get("pchembl_value")
            if s and v:
                seen.setdefault(s, []).append(float(v))
        off += 1000
    rows[t] = seen
    print(f"{t:12} activities-kept {sum(len(v) for v in seen.values()):6d}"
          f"  unique {len(seen):6d}", flush=True)

uni = set()
with open("../data/panel/multitask_corpus.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["target", "smiles", "pchembl", "n_replicates"])
    for t, seen in rows.items():
        for s, v in seen.items():
            w.writerow([t, s, round(st.median(v), 4), len(v)])
            uni.add(s)

tot = sum(len(v) for v in rows.values())
print(f"\nrows written {tot:,} | unique structures across targets {len(uni):,}")
print(f"rows minus unique = {tot - len(uni):,} cross-target duplicates")
print(f"TabPFN row envelope ~50,000 -> {'INSIDE' if tot <= 50000 else 'OUTSIDE'}")
