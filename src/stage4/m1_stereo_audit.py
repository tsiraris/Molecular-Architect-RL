"""
=====================================================
Stage-4 M1 β€” Stereochemical Collapse Audit (Fault R1)
=====================================================

Role in the Pipeline:
This script performs a critical diagnostic audit (Measurement 1 / M1) to quantify 
"Fault R1": the representational failure of the Stage-3 surrogate model. The Stage-3 
featurizer ("v1") was stereochemically blind. Therefore, distinct stereoisomers 
(enantiomers, cis/trans isomers, atropisomers) mapped onto byte-identical graphs. 
Because ChEMBL contains different measured pChEMBL affinities for these isomers, 
the surrogate was forced to predict conflicting numbers from identical inputs. 
This introduced irreducible aleatoric noise (conflicting experimental values mapped
to identical graphs), artificially suppressing the holdout Spearman correlation 
(lower maximum) during active learning.

How it works:
The script executes a purely cheminformatic, oracle-free analysis over the ChEMBL 
KRAS G12C training set:
    1. Dual Canonicalization: Every SMILES is canonicalized twice using RDKitβ€”once 
       without stereochemistry (v1 key) and once with it (v2 key).
    2. Collision Detection: It groups the dataset by the v1 key. Any group containing 
       multiple distinct v2 keys represents a "collision" (distinct molecules wrongly 
       viewed as identical by Stage-3).
    3. Noise Quantification: It calculates the fraction of the dataset affected, the 
       standard deviation of the pChEMBL values within these collision groups, and the 
       implied theoretical ceiling on achievable Spearman correlation constrained by this noise.

Pre-Registered Decision Logic:
To prevent "moving the goalposts", strict thresholds determine if Fault R1 is material.
If (collision_frac >= 0.02) OR (mean_within_group_sd >= 0.20):
    -> R1 is MATERIAL. The mild monotonic decline in Stage-3 holdout Spearman is 
       partially confounded by this self-inflicted representational noise. A v1-vs-v2 
       surrogate A/B test (M2) becomes mandatory.
If both are below threshold:
    -> R1 is IMMATERIAL. Finding F1 (proxy-directed drift) stands unqualified. M2 is skipped.

CLI Usage:
    python -m stage4.m1_stereo_audit --base_csv data/kras/chembl_kras.csv \\
        --out artifacts/stage4/m1_stereo_audit.json
"""

import argparse                                                                             
import json                                                                                 
import sys                                                                                  
from pathlib import Path                                                                    

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))                                # Dynamically insert the src/ root onto the pythonpath ensuring module resolution regardless of terminal execution context

import numpy as np                                                                          
import pandas as pd                                                                         
from rdkit import Chem                                                                      
from rdkit import RDLogger                                                                  

RDLogger.DisableLog("rdApp.*")                                                              # Globally disable RDKit's internal C++ application logging to maintain a clean console output during batch parsing

COLLISION_FRAC_THRESHOLD = 0.02                                                             # Pre-registered threshold: the dataset collision fraction limit above which Fault R1 is deemed material
WITHIN_GROUP_SD_THRESHOLD = 0.20                                                            # Pre-registered threshold: the mean intra-group pChEMBL deviation limit above which Fault R1 is deemed material


def _canonical_keys(smi: str):
    """
    Derives the stereo-blind and stereo-aware canonical keys for a given molecule.

    How it works:
    Parses the raw SMILES into an RDKit molecule. It then generates two canonical SMILES 
    strings: the 'v1_key' explicitly strips isomeric data (mimicking the Stage-3 featurizer), 
    and the 'v2_key' retains isomeric data (representing the true physical molecule). A 
    comparison of these keys downstream detects stereochemical collisions.

    Args:
        smi (str): The raw input SMILES string extracted directly from the ChEMBL dataset.

    Returns:
        Optional[Tuple[str, str]]: A tuple containing (v1_key, v2_key). Returns None if 
        the molecule fundamentally fails RDKit parsing.

    Example:
        >>> k = _canonical_keys("C[C@H](N)C(=O)O")
        >>> k[0] == k[1]
        False
    """
    # -------------------------------------------------------------------------------------
    # Dual Canonicalization: Parse the raw sequence and extract both topological 
    # (stereo-stripped v1_key) and exact stereochemical identities (v2_key).
    # -------------------------------------------------------------------------------------
    mol = Chem.MolFromSmiles(smi)                                                           # Attempt to parse the raw ChEMBL SMILES string into a validated topological RDKit graph object
    if mol is None:                                                                         # Guard against structurally malformed rows which frequently appear in raw bulk bioassay exports
        return None                                                                         # Return a null flag so the parent loop can discard the row and increment the unparsed counter
    v2_key = Chem.MolToSmiles(mol, isomericSmiles=True)                                     # Generate the stereo-aware canonical SMILES representing the true chemical identity (Stage-4 standard)
    v1_key = Chem.MolToSmiles(mol, isomericSmiles=False)                                    # Generate the stereo-stripped canonical SMILES matching what the Stage-3 surrogate actually perceived
    return v1_key, v2_key                                                                   # Return the topological and exact keys as a tuple to enable downstream collision grouping


def audit(base_csv: str, smiles_col: str = "smiles", label_col: str = "pchembl") -> dict:
    """
    Executes the stereochemical collapse audit and quantifies irreducible label noise.

    How it works:
    1. Loads the bioassay CSV and drops invalid rows.
    2. Canonicalizes every valid molecule into v1 (blind) and v2 (aware) keys.
    3. Groups the dataset by the v1 key. Groups containing multiple unique v2 keys 
       are flagged as "collision groups".
    4. Calculates the fraction of the dataset trapped in these collisions.
    5. Computes the variance of the measured pChEMBL labels within these groups. 
       This variance represents forced aleatoric noise.
    6. Derives an implied Spearman correlation ceiling: sqrt(1 - (noise_var / total_var)).
    7. Evaluates these metrics against the pre-registered thresholds to deliver a verdict.

    Args:
        base_csv (str): Filepath to the ChEMBL dataset containing SMILES and affinities.
        smiles_col (str, optional): The dataframe column header for SMILES. Defaults to "smiles".
        label_col (str, optional): The dataframe column header for affinities. Defaults to "pchembl".

    Returns:
        dict: A comprehensive, machine-readable JSON payload containing row counts, 
        collision fractions, variance spreads, correlation ceilings, and the final verdict.

    Example:
        >>> audit("data/chembl_kras.csv", "smiles", "pchembl")                # doctest: +SKIP
    """
    # -------------------------------------------------------------------------------------
    # Data Ingestion & Preprocessing
    # Load the experimental baseline data, validate columns, and discard corrupted rows.
    # -------------------------------------------------------------------------------------
    df = pd.read_csv(base_csv)                                                              # Load the designated raw bioactivity CSV from disk into a Pandas dataframe into memory
    if smiles_col not in df.columns or label_col not in df.columns:                         # Validate that the specifically requested targeting columns actually exist in the parsed dataframe
        raise KeyError(f"Expected columns {smiles_col!r} and {label_col!r}; got {list(df.columns)}") # Halt execution immediately with a descriptive error to prevent obscure downstream grouping failures
    df = df[[smiles_col, label_col]].dropna()                                               # Isolate the structural and labeling columns and aggressively drop any rows containing null values
    rows = []                                                                               # Initialize an empty accumulator list to house the successfully canonicalized data triples
    n_unparsed = 0                                                                          # Initialize a tracking integer to maintain an honest count of molecules RDKit outright rejects
    # Iterate over the SMILES strings and their corresponding labels, canonicalizing them 
    # into v1 and v2 key SMILES, and append them to the accumulator.
    for smi, y in zip(df[smiles_col], df[label_col]):                                       # Iterate simultaneously over the aligned structural strings and their corresponding continuous labels
        keys = _canonical_keys(str(smi))                                                    # Process the sequence to extract both the stereo-blind and stereo-aware canonical identity keys
        if keys is None:                                                                    # Detect if the RDKit parsing subroutine returned a null flag indicating a broken chemical graph
            n_unparsed += 1                                                                 # Increment the unparsed tracker to ensure transparency in the final statistical reporting denominator
            continue                                                                        # Bypass this corrupted record entirely so it does not infect the clean collision populations
        rows.append((keys[0], keys[1], float(y)))                                           # Package the v1 key, v2 key, and the floating point label into a tuple and append it to the accumulator

    # All the [v1_key, v2_key, y] tuples into a Pandas dataframe
    can = pd.DataFrame(rows, columns=["v1_key", "v2_key", "y"])                             # Convert the accumulated clean triples into a structured Pandas dataframe for high-speed grouping

    # -------------------------------------------------------------------------------------
    # Collision Group Isolation: Group the dataset by v1 key (stereo-blind SMILES) and 
    # count the distinct v2 keys (stereo-aware SMILES) within each group. If a group contains
    # more than one distinct v2 key, it is a collision group. Then extract the complete set
    # of original dataframe rows that belong exclusively to these identified collision groups, 
    # and calculate the collision fraction of the dataset (as the percentage of the total).
    # -------------------------------------------------------------------------------------
    grp = can.groupby("v1_key")                                                             # Execute a dataframe grouping operation clustering all molecules by their identical Stage-3 representations
    n_distinct_v2 = grp["v2_key"].nunique()                                                 # Count the absolute number of distinct, true physical stereoisomers hidden within each collapsed group
    collided_keys = n_distinct_v2[n_distinct_v2 > 1].index                                  # Filter the group indices to isolate only those v1 keys that conceal two or more conflicting molecules
    collided = can[can["v1_key"].isin(collided_keys)]                                       # Extract the complete set of original dataframe rows that belong exclusively to these identified collision groups

    n_total = len(can)                                                                      # Calculate the honest denominator representing all molecules that were successfully parsed and canonicalized
    n_collided = len(collided)                                                              # Calculate the absolute count of molecules trapped in a state of representational ambiguity
    collision_frac = (n_collided / n_total) if n_total else 0.0                             # Compute the fractional percentage of the dataset affected, serving as the first core pre-registered metric

    # ------------------------------------------------------------------------------------------
    # Aleatoric Noise Quantification & Correlation Limits: If any collision groups were 
    # detected, compute the population standard deviation of the target labels inside each
    # group, and the arithmetic mean of those spreads. Then square the stds to obtain the 
    # intra-group variance, and store the absolute worst-case group std. Finally, compute 
    # the maximum attenuation ceiling for the Spearman correlation coefficient as: 
    # max(1 - noise_share) over each row, where noise_share is the ratio of the intra-group
    # variance multiplied by the collision fraction to the total variance of all dataset labels.
    # ------------------------------------------------------------------------------------------
    if n_collided:                                                                          # Branch logic ensuring variance decomposition only occurs if actual collision groups were detected
        within_sd = collided.groupby("v1_key")["y"].std(ddof=0)                             # Compute the population standard deviation (ddof=0) of the target labels isolated inside each collision group
        mean_within_sd = float(np.nanmean(within_sd.values))                                # Calculate the arithmetic mean of those internal spreads to derive the second pre-registered decision metric
        within_var = float(np.nanmean((within_sd.values) ** 2))                             # Calculate the mean intra-group variance specifically required for the mathematical attenuation ceiling formula
        max_within_sd = float(np.nanmax(within_sd.values))                                  # Extract the absolute worst-case group standard deviation, acknowledging that extreme outliers drive model instability
    else:                                                                                   # Fallback branch executed if the dataset is entirely free of stereochemical conflicts
        mean_within_sd, within_var, max_within_sd = 0.0, 0.0, 0.0                           # Set all noise variance statistics safely to zero to maintain a well-formed report structure

    total_var = float(np.var(can["y"].values, ddof=0)) if n_total else 0.0                  # Compute the total global variance of all valid labels across the entire experimental dataset
    noise_share = (within_var * collision_frac / total_var) if total_var > 0 else 0.0       # Calculate the fraction of global variance strictly caused by stereochemical collapse, weighted by collision prevalence
    ceiling = float(np.sqrt(max(0.0, 1.0 - noise_share)))                                   # Compute the theoretical correlation maximum achievable by a perfect v1 model constrained by this irreducible noise

    # -------------------------------------------------------------------------------------
    # Threshold Evaluation & Verdict Generation: If the collision fraction exceeds its 
    # threshold, and/or the mean std of the collided groups exceeds its threshold, the 
    # stereochemical collapse is declared material. Otherwise, it is declared immaterial.
    # Last, it returns a dictionary containing the full forensic analysis.
    # -------------------------------------------------------------------------------------
    material = (collision_frac >= COLLISION_FRAC_THRESHOLD                                  # Flag the fault as definitively material if the overall percentage of collided molecules breaches the threshold
                or mean_within_sd >= WITHIN_GROUP_SD_THRESHOLD)                             # ...or if the magnitude of the contradictory labels inside the groups breaches the tolerance threshold

    return {                                                                                # Construct and return the comprehensive dictionary payload containing the full forensic analysis
        "featurizer_fault": "R1_stereochemical_collapse",                                   # Embed the specific fault identifier to ensure the resulting artifact remains completely self-describing
        "n_rows_in_csv": int(len(df)),                                                      # Embed the total row count remaining immediately after the initial null-dropping sanitation phase
        "n_parsed": int(n_total),                                                           # Embed the honest denominator representing molecules that passed full topological validation
        "n_unparsed": int(n_unparsed),                                                      # Embed the count of structurally invalid molecules to guarantee complete transparency
        "n_collided": int(n_collided),                                                      # Embed the absolute count of individual molecules trapped inside ambiguous collision states
        "collision_frac": round(collision_frac, 5),                                         # Embed the primary diagnostic metric representing dataset contamination, cleanly rounded
        "mean_within_group_sd_pchembl": round(mean_within_sd, 5),                           # Embed the secondary diagnostic metric tracking the average severity of label contradictions
        "max_within_group_sd_pchembl": round(max_within_sd, 5),                             # Embed the worst-case group deviation parameter highlighting extreme surrogate confusion
        "total_label_variance": round(total_var, 5),                                        # Embed the global dataset variance to allow manual mathematical verification of the ceiling
        "noise_share_of_variance": round(noise_share, 5),                                   # Embed the calculated ratio of variance that the v1 representation made theoretically unlearnable
        "implied_v1_correlation_ceiling": round(ceiling, 5),                                # Embed the critical headline ceiling denoting the absolute maximum possible correlation for a v1 surrogate
        "thresholds": {                                                                     # Embed the explicit pre-registered threshold rules governing the logic of the diagnostic decision
            "collision_frac": COLLISION_FRAC_THRESHOLD,                                     # Echo the hardcoded prevalence limit established before any data was measured
            "within_group_sd": WITHIN_GROUP_SD_THRESHOLD,                                   # Echo the hardcoded magnitude tolerance limit established before any data was measured
        },
        "verdict": "MATERIAL" if material else "IMMATERIAL",                                # Embed the final binary conclusion dictating whether corrective pipeline actions are required
        "action": ("R1 is material: attach this confound to every Stage-3 holdout-Spearman "
                   "number, and run the v1-vs-v2 surrogate A/B (M2) before any Stage-5 work."
                   if material else
                   "R1 is real but immaterial on this dataset: report it as a fixed defect "
                   "and leave finding F1 unqualified. M2 becomes optional."),               # Embed the prose procedural instructions so operators can proceed without referencing runbooks
    }


def main():
    """
    CLI entry point: audits how much stereochemical information the featurizer discards.

    How it Works:
    Reads the measured corpus, featurises every molecule, and counts how many distinct
    stereoisomers collapse onto an identical graph representation. The collapse rate bounds
    the correlation any model built on this featurizer can achieve, because two molecules
    the representation cannot distinguish must receive the same prediction while carrying
    different labels.

    Args:
        None. Configuration is taken from the command line.

    Returns:
        None. The side effect is the JSON verdict written to the artifacts directory.

    Example:
        >>> main()                    # doctest: +SKIP
    """
    # -------------------------------------------------------------------------------------
    # CLI Parameter Parsing: Initialize an argument parser to accept the pChEMBL CSV and 
    # target column names, and define the output path. Then, perform the core diagnostic 
    # audit, and write the findings in to a formatted JSON artifact to disk. 
    # -------------------------------------------------------------------------------------
    ap = argparse.ArgumentParser(description="Stage-4 M1: stereochemical collapse audit")   # Instantiate the argument parser and inject the module description for CLI help displays
    ap.add_argument("--base_csv", required=True,                                            # Define the strictly mandatory argument pointing to the target experimental dataset file
                    help="ChEMBL CSV with measured pChEMBL (e.g. data/kras/chembl_kras.csv)")
    ap.add_argument("--smiles_col", default="smiles", help="Name of the SMILES column")     # Expose an optional override argument to accommodate datasets with varied topological headers
    ap.add_argument("--label_col", default="pchembl", help="Name of the measured label column") # Expose an optional override argument to accommodate datasets utilizing alternative affinity units
    ap.add_argument("--out", default="artifacts/stage4/m1_stereo_audit.json",               # Define the output path for the JSON artifact, injecting a sensible default location
                    help="Destination JSON artifact")
    args = ap.parse_args()                                                                  # Execute the parser mapping the CLI inputs directly into the local namespace object

    res = audit(args.base_csv, args.smiles_col, args.label_col)                             # Dispatch the core diagnostic function using the extracted arguments to retrieve the verdict

    out = Path(args.out)                                                                    # Wrap the destination string path in a pathlib object to enable robust OS-level manipulation
    out.parent.mkdir(parents=True, exist_ok=True)                                           # Instruct the OS to construct any missing parent directories required by the target output path
    out.write_text(json.dumps(res, indent=2))                                               # Serialize the python verdict dictionary into clean JSON formatting and commit it to the disk

    # -------------------------------------------------------------------------------------
    # Standard Output Formatting: Print a highly readable, structured summary of the 
    # findings to the terminal.
    # -------------------------------------------------------------------------------------
    print("=" * 78)                                                                         # Print a heavy separator line to visually isolate the audit results in dense terminal logs
    print("STAGE-4 M1 β€” STEREOCHEMICAL COLLAPSE AUDIT (fault R1)")                          # Print the formal module header matching the internal Stage-4 runbook designation
    print("=" * 78)                                                                         # Print a secondary heavy separator line closing the title block
    print(f"  parsed molecules            : {res['n_parsed']}  (unparsed: {res['n_unparsed']})") # Display the total processed molecule count alongside the quantity rejected during parsing
    print(f"  collided molecules          : {res['n_collided']}")                           # Display the raw integer count of molecules identified as stereochemically compromised
    print(f"  collision fraction          : {res['collision_frac']:.4f}   (threshold {COLLISION_FRAC_THRESHOLD})") # Display the computed collision ratio against the strict pre-registered threshold
    print(f"  mean within-group sd        : {res['mean_within_group_sd_pchembl']:.4f}   (threshold {WITHIN_GROUP_SD_THRESHOLD})") # Display the computed noise magnitude against the strict pre-registered threshold
    print(f"  max  within-group sd        : {res['max_within_group_sd_pchembl']:.4f}")      # Display the worst-case internal group variance indicating maximal surrogate confusion
    print(f"  implied v1 corr. ceiling    : {res['implied_v1_correlation_ceiling']:.4f}")   # Display the mathematically derived ultimate boundary for Stage-3 correlation capabilities
    print(f"  VERDICT                     : {res['verdict']}")                              # Display the objectively calculated final binary conclusion regarding the fault's materiality
    print(f"  -> {res['action']}")                                                          # Display the explicit programmatic next steps the pipeline operator must undertake
    print(f"  artifact                    : {out}")                                         # Display the absolute file path confirming where the JSON artifact was permanently saved


if __name__ == "__main__":                                                                  # Execute the protective boilerplate ensuring the script only runs when explicitly invoked
    main()                                                                                  # Fire the main CLI orchestration function kicking off the audit execution