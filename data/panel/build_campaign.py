"""
======================================================================================
Stage-5 Panel — Campaign Assembly: Seven Targets, 94 Stratified Ligands Each
======================================================================================

Role in the Pipeline:
This script builds the entire nine-target panel's inputs in one pass: it pulls measured
activities from ChEMBL for seven proteins beyond KRAS and CDK2, reduces each to 94 molecules
stratified across the full potency range, writes the gnina input tables, and emits one Boltz-2
YAML per molecule into a single directory. The panel exists because a result measured on one
target characterises that target, not the method; seven additional proteins spanning distinct
binding physics are what converted a single-target observation from an observation into the
asymmetry finding (weak-oracle effect on 8/9 targets, strong-oracle effect on 0/9).

How it Works:
For each target the script pages the ChEMBL activity endpoint until exhausted, collapses
replicate assays on the same structure by median, discards anything RDKit cannot parse, sorts
by potency with a stable sort, and takes 94 evenly spaced indices across the sorted range. That
last step is the reason the panel can measure ranking at all: a random sample of a ChEMBL target
is dominated by the potent end, and rank correlation on a compressed label range is
uninterpretable. The protein sequence for Boltz is fetched from the SAME PDB entry that gnina
docks into, so the two oracles are asked about the same construct rather than about two
constructs that merely share a name — a mismatch this project has already been caught by.

Boltz Input Layout:
Every molecule becomes one YAML in a single flat directory, named `{TARGET}__{index:03d}.yaml`.
Directory mode is deliberate: it pays Boltz's ~57 s model load ONCE for the whole batch rather
than per molecule. `msa: empty` is set because the panel compares oracles under identical
conditions and MSA retrieval would introduce a per-target confound as well as queue latency.

Pre-Sanitisation:
An unparseable SMILES crashes Boltz's YAML parser on an RDKit valence pre-condition, taking the
rest of the batch with it; that is how three of 94 CDK2 inputs were lost mid-run. Parsing every
structure here, before any GPU time is committed, converts a mid-campaign crash into a silently
smaller and fully documented input set.

Outputs:
    prep/{TARGET}_ref94.csv     gnina input table: stratified SMILES and pChEMBL labels
    boltz_in/{TARGET}__NNN.yaml one Boltz-2 co-folding + affinity job per molecule
    campaign_manifest.json      per-target provenance: counts, PDB, ChEMBL id, assay type, range

CLI:
    python data/panel/build_campaign.py
"""

import json, pathlib, urllib.request as U
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger; RDLogger.DisableLog('rdApp.*')

# -----------------------------------------------------------------------------------------
# Panel Definition And Endpoints: Each target maps to the ChEMBL target id, the assay type its
# literature actually reports, and the PDB entry gnina docks into. The assay type is per-target
# rather than global because mixing Ki and IC50 within one label column would compare
# quantities measured under different conventions, and the PDB id is carried here so that the
# Boltz sequence and the gnina receptor provably originate from the same structure.
# -----------------------------------------------------------------------------------------
P = {"CA2":("CHEMBL205","Ki","1G54"), "THROMBIN":("CHEMBL204","Ki","1H8D"),                 # Seven targets beyond KRAS and CDK2, each as (ChEMBL target id, assay type, PDB entry)
     "HIVPR":("CHEMBL243","Ki","1HXW"), "ERA":("CHEMBL206","IC50","3ERT"),
     "BRD4":("CHEMBL1163125","IC50","3MXF"), "MDM2":("CHEMBL5023","IC50","4HG7"),
     "HSP90":("CHEMBL3880","IC50","2XJX")}
B = "https://www.ebi.ac.uk/chembl/api/data"                                                 # Base URL of the ChEMBL REST API, held once so every paged request below is provably against the same service
bz = pathlib.Path("boltz_in"); bz.mkdir(exist_ok=True)                                      # One flat directory for every Boltz job, so directory mode pays the ~57 s model load once for the whole batch
manifest = {}                                                                               # Accumulator for per-target provenance, written last so the manifest describes only what was actually built

# -----------------------------------------------------------------------------------------
# Per-Target Assembly Loop: Each target is built independently and end-to-end, so a failure on
# one leaves the others' artifacts intact and reproducible. The unpacking in the loop header
# keeps the ChEMBL id, assay type and PDB entry bound together for the whole iteration, which
# is what prevents a target's sequence being taken from one structure and its box from another.
# -----------------------------------------------------------------------------------------
for t,(cid,stype,pdb) in P.items():                                                         # Walk the panel, unpacking each target's ChEMBL id, assay type and PDB entry together

    # -------------------------------------------------------------------------------------
    # Page The ChEMBL Activity Endpoint: Request only activities carrying a computed pChEMBL
    # value, in pages of 1000, until either the endpoint is exhausted or an ample pool is
    # collected. The cap exists because 3000 activities is already far more than the 94 the
    # stratification needs, and paging further would spend minutes to change nothing.
    # -------------------------------------------------------------------------------------
    rows, off = [], 0                                                                       # Accumulator for (structure, label) pairs and the paging offset into the endpoint
    while len(rows) < 3000:                                                                 # Page until exhausted or ample: 3000 activities is far more than the 94 the stratification consumes
        u=(f"{B}/activity?target_chembl_id={cid}&standard_type={stype}"                     # Build the paged query, restricted to this target and to the assay type its literature reports
           f"&pchembl_value__isnull=false&format=json&limit=1000&offset={off}")
        d=json.load(U.urlopen(u, timeout=60))                                               # Fetch and parse one page, with a generous timeout since the endpoint is occasionally slow under load
        if not d["activities"]: break                                                       # An empty page means the endpoint is exhausted for this target, so stop rather than loop to the cap
        rows += [(a["canonical_smiles"], float(a["pchembl_value"]))                         # Retain structure and label together as tuples, so no later step can pair them by position
                 for a in d["activities"] if a.get("canonical_smiles") and a.get("pchembl_value")]
        off += 1000                                                                         # Advance the offset by exactly one page, matching the limit above

    # -------------------------------------------------------------------------------------
    # Reduce To One Row Per Structure: Collapse replicate assays on the same molecule by
    # MEDIAN rather than mean, since ChEMBL replicates carry occasional order-of-magnitude
    # outliers that a mean would propagate into the label. This also removes the duplicate
    # structures that would otherwise make a stratified draw silently sample one molecule
    # several times, which is the ambiguity that made a label-keyed join unusable elsewhere.
    # -------------------------------------------------------------------------------------
    df = pd.DataFrame(rows, columns=["smiles","pchembl"]).dropna()                          # Tabulate the collected pairs and discard any row missing either a structure or a label
    df = df.groupby("smiles", as_index=False)["pchembl"].median()                           # Collapse replicate assays per structure by median, which resists the order-of-magnitude outliers ChEMBL carries

    # -------------------------------------------------------------------------------------
    # Pre-Sanitise Before Any GPU Time Is Committed: An unparseable SMILES crashes Boltz's
    # YAML parser on an RDKit valence pre-condition, which is how three of 94 CDK2 inputs were
    # lost mid-run. Parsing here converts a mid-campaign crash into a smaller, documented set.
    # -------------------------------------------------------------------------------------
    df = df[[Chem.MolFromSmiles(s) is not None for s in df.smiles]].reset_index(drop=True)  # Keep only structures RDKit can sanitise, so no downstream consumer can be killed by a malformed deposit

    # -------------------------------------------------------------------------------------
    # Stratify Across The Full Potency Range: Sort by label with a STABLE sort so ties keep a
    # deterministic order across reruns, then take 94 evenly spaced indices. This is what
    # makes rank correlation interpretable: a random ChEMBL sample is dominated by the potent
    # end, and a compressed label range produces a correlation that reflects the sampling
    # rather than the oracle. De-duplication after the draw guards the rare case where spacing
    # lands twice on one structure, so the panel size is a floor rather than a promise.
    # -------------------------------------------------------------------------------------
    df = df.sort_values("pchembl", kind="mergesort").reset_index(drop=True)                 # Stable sort ascending by potency, so tied labels retain a deterministic and reproducible order
    idx = np.linspace(0, len(df)-1, 94).astype(int)                                         # Ninety-four evenly spaced positions across the sorted range, stratifying the draw over the whole potency span
    sub = df.iloc[idx].drop_duplicates("smiles").reset_index(drop=True)                     # Take the stratified subset and drop any structure the spacing selected twice, so 94 is a ceiling rather than a guarantee
    sub.to_csv(f"prep/{t}_ref94.csv", index=False)                                          # Write the gnina input table for this target, which run_gnina.py consumes verbatim

    # -------------------------------------------------------------------------------------
    # Protein Sequence For Boltz, From The SAME Structure gnina Docks Into: Taking the
    # sequence from the identical PDB entry is what makes the two oracles comparable. A
    # construct mismatch — the same protein, a different construct — has already produced a
    # false discrepancy in this project, so the sequence is derived from the PDB id carried
    # through the loop rather than looked up independently by target name.
    # -------------------------------------------------------------------------------------
    e=json.load(U.urlopen(f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb}/1", timeout=30))  # Fetch entity 1 of the docking structure from the RCSB REST API, so sequence and receptor share one provenance
    seq=e["entity_poly"]["pdbx_seq_one_letter_code_can"].strip().replace("\n","")           # Canonical one-letter sequence, whitespace-stripped and unwrapped into the single line Boltz expects

    # -------------------------------------------------------------------------------------
    # Emit One Boltz Job Per Molecule: Each YAML declares the protein chain, the ligand, and
    # an affinity property naming the ligand as the binder. `msa: empty` is deliberate — the
    # panel compares oracles under identical conditions, and MSA retrieval would introduce
    # both a per-target confound and unbounded queue latency. The flat naming scheme keeps
    # every job in one directory, which is what lets directory mode amortise the model load.
    # -------------------------------------------------------------------------------------
    for i,s in enumerate(sub.smiles):                                                       # Walk the stratified molecules, using the enumeration index as the zero-padded job identifier
        (bz/f"{t}__{i:03d}.yaml").write_text("\n".join([                                    # Write one job per molecule into the shared directory, named so target and position are recoverable from the filename
          "version: 1","sequences:","  - protein:","      id: A",f"      sequence: {seq}",
          "      msa: empty","  - ligand:","      id: L",f"      smiles: '{s}'",
          "properties:","  - affinity:","      binder: L"])+"\n")

    # -------------------------------------------------------------------------------------
    # Record Per-Target Provenance And Report: The manifest states what was actually built for
    # each target — count, structure, ChEMBL source, assay type, sequence length and realised
    # label range — so any later analysis can be audited against its own inputs rather than
    # against the intent expressed at the top of this file.
    # -------------------------------------------------------------------------------------
    manifest[t]={"n":len(sub),"pdb":pdb,"chembl":cid,"stype":stype,"prot_len":len(seq),     # Record what was built rather than what was requested, so the manifest is evidence rather than intent
                 "pchembl_range":[float(sub.pchembl.min()),float(sub.pchembl.max())]}
    print(f"  {t:9s} n={len(sub):3d}  prot={len(seq):3d}aa  pChEMBL {sub.pchembl.min():.2f}-{sub.pchembl.max():.2f}", flush=True)  # Report each target as it completes, flushed so progress survives an interrupted session

# -----------------------------------------------------------------------------------------
# Persist The Manifest And Confirm The Job Count: The manifest is written after every target
# has been built, so it can never describe a campaign that was only partly assembled. Counting
# the YAML files on disk rather than trusting the loop's arithmetic is the same principle the
# whole project applies to joins: verify the post-condition, do not assert the intention.
# -----------------------------------------------------------------------------------------
pathlib.Path("campaign_manifest.json").write_text(json.dumps(manifest, indent=2))           # Serialise the provenance record last, so a partial campaign leaves no manifest claiming completeness
print(f"\ntotal Boltz inputs: {len(list(bz.glob('*.yaml')))}")                              # Count the jobs actually on disk rather than the number intended, verifying the post-condition directly
