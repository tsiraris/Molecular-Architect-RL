"""
======================================================================================
Stage-4 M6 — Ensemble vs. Static Receptor Conditioning (PPM1D Protocol)
======================================================================================

Role in the Pipeline:
This module determines whether a conformational ensemble improves docking correlation 
against experimental affinities compared to using a single, static crystal structure. 
It docks 94 known reference ligands into four KRAS G12C holo crystals and one apo 
crystal. It then compares the Spearman correlation of the baseline 6OIM structure 
against the aggregated "ensemble best" score.

Context & Precedent:
Following the PPM1D protocol (Meller et al.), cryptic-pocket-aware scoring across an 
ensemble historically recapitulated relative potencies much better than a static 
AlphaFold structure. However, because `gnina`'s baseline correlation on this specific 
KRAS target is intrinsically weak (rho ~ 0.22-0.29), this script explicitly tests 
whether ensemble conditioning can rescue a WEAK signal. A null result here does not 
necessarily discredit Boltz-2, as the foundational oracle signals differ.

Execution Mechanics:
This script supports sharding (`--only`). Because running 94 ligands across 5 structures 
is computationally heavy, the workload can be distributed as four concurrent processes 
(one per receptor), outputting `.npz` shards that are subsequently aggregated.
"""
import argparse, json, sys                                                                  
from pathlib import Path                                                                    
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))                                
import numpy as np, pandas as pd                                                            
from scipy.stats import spearmanr                                                           
from rdkit import Chem                                                                      
from oracle.dock import dock_many                                                           

# -----------------------------------------------------------------------------------------
# Target Receptor Ensemble Definitions: Define the precise PDB structures and corresponding
# reference ligands representing the ensemble.
# -----------------------------------------------------------------------------------------
RECEPTORS = ["6OIM", "6UT0", "5V9U", "5F2E", "4OBE"]                                        # Define the list of 4 holo structures and 1 apo structure (4OBE, closed switch-II) comprising the ensemble
LIGCODE = {"6OIM": "MOV", "6UT0": "M1X", "5V9U": "91S", "5F2E": "5UT", "4OBE": "MOV"}       # Map each receptor to its co-crystallized ligand identifier; 4OBE uses 6OIM's ligand for spatial targeting
PDBQT = {"6OIM": "6oim_receptor.pdbqt", "6UT0": "6UT0_receptor.pdbqt",                      # Map the 6OIM and 6UT0 PDB IDs to their specific PDBQT filenames
         "5V9U": "5V9U_receptor.pdbqt", "5F2E": "5F2E_receptor.pdbqt", "4OBE": "4OBE_receptor.pdbqt"} # Map the remaining PDB IDs to their respective PDBQT files


def _centre(sdf):
    """
    Calculates the 3D centroid of a crystal reference ligand to define the docking box.
    
    How it works:
    Reads the designated SDF file using RDKit, strips hydrogens, and extracts the X, Y, Z 
    coordinates of all heavy atoms. Averages these coordinates to find the geometric 
    centroid, which serves as the precise center for the docking search space.
    
    Args:
        sdf (str or Path): The filesystem path to the reference ligand SDF.
        
    Returns:
        tuple: A tuple of three floats (X, Y, Z) representing the spatial centroid.
        
    Raises:
        ValueError: If the file is unreadable or empty.
    """
    # -------------------------------------------------------------------------------------
    # Box Center Calculation: Iterate through the SDF to extract the first valid molecule,
    # skipping hydrogen atoms and strict valency checks. If the generator didn't yield 
    # nothing, extract the 3D conformer object containing the spatial coordinates of the 
    # ligand, and iterate over all atoms to extract the X, Y, and Z Cartesian coordinates
    # and group them into a dense 2D numerical array for vectorized math. Return the 
    # geometric centroid by averaging across the rows as a native Python tuple.
    # -------------------------------------------------------------------------------------
    m = next((x for x in Chem.SDMolSupplier(str(sdf), removeHs=True, sanitize=False) if x), None)   # Lazily iterate through the SDF to extract the first valid molecule, skipping hydrogens and strict valency checks
    if m is None:                                                                                   # Check if the generator yielded nothing, implying an empty or completely unreadable file
        raise ValueError(f"no readable molecule in {sdf}")                                          # Throw a loud exception since a pocket center cannot be mathematically calculated without coordinates
    c = m.GetConformer()                                                                            # Extract the default 3D conformer object containing the spatial coordinates of the ligand
    p = np.array([[c.GetAtomPosition(i).x, c.GetAtomPosition(i).y, c.GetAtomPosition(i).z]          # Iterate over all atoms to extract the X, Y, and Z Cartesian coordinates
                  for i in range(m.GetNumAtoms())])                                                 # Group the extracted coordinates into a dense 2D numerical array for vectorized math
    return tuple(float(v) for v in p.mean(axis=0))                                                  # Compute the geometric centroid by averaging across the rows, returning as a native Python tuple


def main():
    """
    CLI Entry Point: Executes the ensemble docking evaluation and computes the final verdict.

    How it works:
    1. Loads the true pChEMBL affinities for the 94 reference ligands.
    2. Iterates through the ensemble (or a single requested shard). 
    3. Resolves the pocket center for each receptor (with specific logic granting 
       the 4OBE apo structure the 6OIM centroid, which is valid due to prior Ca-superposition).
    4. Executes the batch docking pipeline and extracts CNN pKd predictions and Vina scores.
    5. If aggregating, it collapses the ensemble predictions by taking the maximum score 
       across all states (simulating conformational selection).
    6. Calculates the delta in Spearman correlation between the baseline (static 6OIM) 
       and the ensemble best, issuing an `ENSEMBLE_HELPS` or `FLAT` verdict.

    Args:
        None. Configuration is taken from the command line.

    Returns:
        None. The side effect is one prediction shard per receptor plus the pooled verdict.

    Example:
        >>> main()                                                       # doctest: +SKIP
    """
    # ---------------------------------------------------------------------------------------
    # CLI Parsing and Data Ingestion: Bind file paths, load ground-truth experimental labels,
    # extract SMILES and pChEMBL potencies, and initialize the tracking dictionaries.
    # ---------------------------------------------------------------------------------------
    ap = argparse.ArgumentParser(description="Stage-4 M6: ensemble vs static receptor")     # Initialize the CLI parser with a description of the module's experimental goal
    ap.add_argument("--labels", default="../physdock/data/ligands/alr_ref_labels.csv")      # Define the path to the ground-truth CSV containing experimental pChEMBL binding affinities
    ap.add_argument("--proc", default="../physdock/data/processed")                         # Define the base directory containing the pre-processed receptor and ligand coordinate files
    ap.add_argument("--pdbqt_dir", default="../data/kras")                                  # Define the directory housing the PDBQT files formatted for the docking engine
    ap.add_argument("--out", default="../artifacts/stage4/m6_ensemble.json")                # Define the final destination path for the serialized JSON conclusion artifact
    # To handle the immense computational load, the script supports sharding (--only), 
    # allowing the workload to be fanned out as concurrent processes across separate compute nodes.
    ap.add_argument("--only", default=None, help="Dock one receptor and write its shard")   # Define an optional shard argument to isolate processing to a single receptor for parallelization
    a = ap.parse_args()                                                                     # Parse the passed command-line arguments into a local namespace object

    lab = pd.read_csv(a.labels)                                                             # Load the ground-truth experimental labels into a pandas DataFrame
    smis = list(lab["smiles"])                                                              # Extract the 1D SMILES strings corresponding to the 94 reference ligands
    y = np.array(lab["pchembl"], dtype=float)                                               # Extract the experimental pChEMBL potencies as a dense, floating-point numpy array
    scores, vina = {}, {}                                                                   # Initialize empty dictionaries to track the CNN and standard Vina scores per receptor

    # -----------------------------------------------------------------------------------------------
    # Targeted Ensemble Docking: For each target receptor in the ensemble, calculate the coordinate
    # centroid of the reference ligand to define the docking box, execute the batch docking pipeline
    # for all the reference ligands, collect the CNNaffinity and minimizedAffinity scores, and 
    # compute the Spearman correlation between the experimental and predicted affinities. 
    # Note: 4OBE is apo and has no bound ligand, so it borrows 6OIM's box centre. This is valid ONLY
    # because 4OBE was Ca-superposed into the 6OIM frame during preparation (apo->holo Ca RMSD 1.36 A
    # over 166 residues).
    # -----------------------------------------------------------------------------------------------
    for r in ([a.only] if a.only else RECEPTORS):                                           # Iterate over the specified single shard, or the full ensemble list if no shard was requested
        src = "6OIM" if r == "4OBE" else r                                                  # Final redundant assignment cementing the centroid donor logic for the apo structure
        ctr = _centre(Path(a.proc) / f"{src}_{LIGCODE[src]}.sdf")                           # Dynamically compute the absolute X,Y,Z coordinate centroid of the reference ligand for this receptor
        print(f"[M6] {r}: centre {tuple(round(v,2) for v in ctr)}", flush=True)             # Output the computed target box center coordinates to the console to verify spatial alignment
        res = dock_many(smis, str(Path(a.pdbqt_dir) / PDBQT[r]), ctr)                       # Execute the batch docking pipeline against this specific receptor for all 94 reference ligands
        
        # gnina CNNaffinity = predicted pKd, HIGHER is stronger. Failures -> NaN, never imputed.
        scores[r] = np.array([x.cnn_affinity if (x.ok and x.cnn_affinity is not None) else np.nan   # Extract deep learning pKd predictions, strictly assigning NaN to any failed docking attempts
                              for x in res], dtype=float)                                           # Cast the extracted scores into a dense, 1D floating-point NumPy array for statistical analysis
        # Vina/minimizedAffinity in kcal/mol, LOWER is stronger. Orthogonal physics-only signal.
        vina[r] = np.array([x.affinity if (x.ok and x.affinity is not None) else np.nan                 # Extract standard Vina thermodynamic energies, strictly assigning NaN to failures
                            for x in res], dtype=float)                                                 # Cast the classical energy scores into a dense floating-point array
        ok = ~np.isnan(scores[r])                                                                       # Generate a boolean mask identifying indices where the CNN affinity was successfully computed
        print(f"[M6] {r}: n={int(ok.sum())} rho={spearmanr(scores[r][ok], y[ok])[0]:+.4f}", flush=True) # Calculate and print the Spearman correlation against empirical data for this specific receptor

    # -------------------------------------------------------------------------------------------
    # Data Aggregation & Verdict Analysis: If the execution was constrained to a single shard,
    # save the intermediate results to disk as .npz files. Then, vertically stack the individual
    # receptor score arrays (shape: receptors x ligands), and compute the ensemble score by 
    # taking the maximum predicted affinity across all structures for each ligand. Finally, only 
    # for the ligands that successfully docked in both the ensemble and the static 6OIM receptor,
    # compute the Spearman correlation between the experimental and predicted affinities, and the
    # delta in Spearman correlation between the baseline (static 6OIM) and the ensemble. Last, 
    # issue an `ENSEMBLE_HELPS` (if >= 0.10) or `FLAT` verdict based on the computed delta, and 
    # write the final verdict and metrics on disk.
    # -------------------------------------------------------------------------------------------
    if a.only:                                                                              # Check if the execution was constrained to a specific parallel shard
        np.savez(f"../artifacts/stage4/m6_shard_{a.only}.npz",                              # Save the intermediate results as an uncompressed NumPy archive targeting the artifacts directory
                 cnn=scores[a.only], vina=vina[a.only], y=y)                                # Bundle the CNN scores, Vina scores, and true labels into the binary archive
        print(f"[M6] shard {a.only} written")                                               # Print a confirmation indicating the isolated shard has successfully written to disk
        return                                                                              # Immediately terminate execution since the sharded workflow does not perform the final ensemble aggregation

    M = np.vstack([scores[r] for r in RECEPTORS])                                           # Vertically stack the individual receptor score arrays into a 2D matrix (shape: receptors x ligands)
    best = np.nanmax(M, axis=0)                                                             # Compute the ensemble score by taking the maximum predicted affinity across all structures for each ligand
    ok = ~np.isnan(best) & ~np.isnan(scores["6OIM"])                                        # Generate a strict boolean mask isolating ligands that successfully docked in BOTH the ensemble and the static 6OIM run
    
    out = {"static_6OIM": round(float(spearmanr(scores["6OIM"][ok], y[ok])[0]), 4),         # Compute and format the baseline Spearman correlation of the single static 6OIM receptor
           "ensemble_best": round(float(spearmanr(best[ok], y[ok])[0]), 4),                 # Compute and format the aggregated ensemble's Spearman correlation using the maximum affinity approach
           "n": int(ok.sum())}                                                              # Record the total number of ligands that survived to participate in the statistical comparison
           
    out["delta"] = round(abs(out["ensemble_best"]) - abs(out["static_6OIM"]), 4)            # Calculate the absolute difference in correlation performance to measure the ensemble's impact
    out["verdict"] = "ENSEMBLE_HELPS" if out["delta"] >= 0.10 else "FLAT"                   # Classify the outcome: require at least a 0.10 absolute improvement to conclude that the ensemble strategy is beneficial
    
    Path(a.out).write_text(json.dumps(out, indent=2))                                       # Serialize the final statistical verdict and metrics to a nicely formatted JSON file on disk
    print(json.dumps(out, indent=2))                                                        # Echo the identical JSON payload to standard output for immediate review by the operator