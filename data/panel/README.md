# Nine-target panel — campaign builders

The scripts that construct the Stage-5 nine-target evaluation panel. This directory contains code
only; the data it produces (`prep/`, `boltz_in/`, `boltz_out/`, `campaign_manifest.json`) is
excluded from version control as reproducible output.

**Run in this order.**

**`preflight.py`** exercises the entire chain on a single molecule per target — structure download,
parsing, chain selection, pocket definition from the crystal ligand, receptor writing and ChEMBL
retrieval — so that a broken component fails in seconds rather than partway through a seven-hour
campaign. Protein chains are named explicitly per target, making each construct an auditable
decision: thrombin is chains H and L, HIV-1 protease the obligate A/B homodimer, the remainder
single-chain. The receptor is written and then re-read from disk, and the residue and chain counts
are taken from the re-read copy.

**`build_campaign.py`** pulls ChEMBL activities per target under a single assay type, collapses
replicate measurements on the same structure by median, sanitises every SMILES through RDKit before
any GPU time is committed, and selects 94 **potency-stratified** molecules per target. The
stratification is what makes rank correlation interpretable: a random ChEMBL sample is dominated by
the potent end, and a correlation computed over a compressed label range reflects the sampling
rather than the oracle. The protein sequence for co-folding is taken from the same PDB entry the
docking receptor is derived from, so both oracles are asked about the same construct.

**`run_gnina.py`** executes the docking campaign. It is idempotent at target granularity, so an
interrupted run resumes at the first incomplete target, and it retains both CNNaffinity and the raw
Vina affinity from the same run — the second column is what makes third-oracle independence
testable rather than assumed.

**The panel spans binding-site physics rather than protein family**, since a panel of nine kinases
would succeed and fail together and add data without adding information: a cryptic allosteric
pocket (KRAS G12C), an ATP site (CDK2), Zn²⁺ coordination (CA2), a charged S1 salt bridge
(thrombin), deep peptidomimetic subsites (HIV-1 PR), an enclosed hydrophobic pocket (ERα),
water-mediated acetyl-lysine recognition (BRD4), a shallow protein–protein interface (MDM2), and an
induced-fit lid with a conserved water network (HSP90).

## Contents

| file | size |
|---|---|
| `build_campaign.py` | 14.4 KB |
| `preflight.py` | 17.0 KB |
| `run_gnina.py` | 8.2 KB |
