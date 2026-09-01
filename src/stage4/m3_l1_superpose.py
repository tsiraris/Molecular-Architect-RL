"""
=========================================================================
Stage-4 M3 β€” Cryptic Switch-II Pocket Verification by Ca Superposition
=========================================================================

Role in the Pipeline:
This module provides a rigorous, structurally grounded measurement to resolve limitation L1 
(Unverified Cryptic Pocket Identification by Boltz-2). Boltz-2 predicts molecular complexes 
in an arbitrary, unpredictable coordinate frame. A previous Stage-3 metric compared a Boltz-2 
ligand centroid directly against the 6OIM (holo - pocket open) crystal ligand centroid and 
obtained a 19.1 Γ… difference. Because the two complexes were not mathematically aligned into
a shared coordinate space first, that 19.1 Γ… figure measured was an arbitrary frame offset, 
not a structural error.

This script rectifies that flaw by performing an unbiased superposition:
    1. It parses both the Boltz-2 predicted complex and the 6OIM crystal complex using `gemmi`.
    2. It matches protein residues by sequence ID and extracts paired Alpha-Carbon (Ca) atoms.
    3. It computes the optimal rigid-body transformation (Kabsch algorithm via SVD) mapping the 
       prediction to the crystal USING PROTEIN Ca ATOMS ONLY. The ligand is strictly excluded.
    4. It applies that protein-derived transform to the predicted LIGAND and calculates the true 
       centroid displacement and per-atom RMSD against the crystal ligand.

Why it is Blocking:
The KRAS G12C switch-II pocket is "cryptic" (it does not exist in the apo/unbound state). If 
Boltz-2 failed to open this pocket, its previously observed high affinity correlation (rho = -0.722) 
is an artifact of ligand-side memorization (confound L2) rather than structural understanding.

Pre-Registered Thresholds & Verdicts:
    - Ca RMSD > 3.0 Γ…        -> UNINTERPRETABLE: The protein backbone failed to superpose. 
                                The ligand number is void.
    - Ligand RMSD <= 2.0 Γ…   -> PASS: Boltz-2 found the cryptic pocket. The correlation is 
                                structurally grounded.
    - Ligand RMSD 2.0-5.0 Γ…  -> MARGINAL: Right pocket, wrong pose geometry. Holo-conditioning 
                                becomes mandatory for downstream physics.
    - Ligand RMSD > 5.0 Γ…    -> FAIL: Boltz-2 missed the pocket entirely. Reverse the charter.

CLI Usage:
    python -m stage4.m3_l1_superpose \\
        --pred_cif  artifacts/boltz/predictions/sotorasib/sotorasib_model_0.cif \\
        --ref_pdb   data/kras/6oim_protein.pdb \\
        --ref_sdf   data/kras/6oim_ligand.sdf \\
        --out       artifacts/stage4/m3_l1_superpose.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))                                # Dynamically insert the src/ directory onto the python import path to prevent bare-terminal execution faults (E2)

import numpy as np

# -----------------------------------------------------------------------------------------
# Pre-Registered Decision Thresholds
# Hardcoded, pre-declared limits used to automatically categorize the accuracy of the pose.
# -----------------------------------------------------------------------------------------
CA_RMSD_UNINTERPRETABLE = 3.0                                                               # Define the maximum acceptable protein backbone RMSD before the entire superposition is deemed a failure
LIGAND_RMSD_PASS = 2.0                                                                      # Define the strict upper limit (<= 2.0 A) for a completely successful cryptic pocket identification
LIGAND_RMSD_MARGINAL = 5.0                                                                  # Define the marginal upper limit (<= 5.0 A) where the general pocket is correct but the pose is flawed


def _load_structure(path: str):
    """
    Parses a PDB or mmCIF structure into a unified, cleaned in-memory object.

    How it works:
    Utilizes `gemmi` to read the structural file (natively supporting the mmCIF format emitted 
    by Boltz-2). It standardizes the complex by collapsing alternative conformations to their 
    primary occupancy and stripping away hydrogens and ordered waters. This ensures a clean, 
    1-to-1 backbone pairing process later.

    Note: `gemmi` is used here instead of Biopython to satisfy Stage-3 dependency constraints 
    (it is a hard dependency of the ProLIF stack and native to this specific environment).

    Args:
        path (str): Filesystem path pointing to the target .pdb or .cif structure file.

    Returns:
        gemmi.Structure: The fully parsed, stripped, and prepared molecular structure.

    Example:
        >>> st = _load_structure("data/kras/6oim_protein.pdb")
        >>> st[0].count_atom_sites() > 0
        True
    """
    # -------------------------------------------------------------------------------------
    # Structure Parsing & Cleaning
    # Import the parser locally, load the file, and aggressively strip irrelevant entities.
    # -------------------------------------------------------------------------------------
    import gemmi
    st = gemmi.read_structure(str(path))                                                    # Instruct gemmi to read the file from disk, automatically inferring PDB or mmCIF from the contents
    st.remove_alternative_conformations()                                                   # Forcefully remove secondary structural states to ensure exact 1-to-1 residue pairing later
    st.remove_hydrogens()                                                                   # Strip all hydrogen atoms since crystal definitions and predictions model them inconsistently
    st.remove_waters()                                                                      # Purge all ordered solvent molecules as they are entirely irrelevant to a rigid backbone fit
    st.setup_entities()                                                                     # Recalculate internal entity and subchain topologies to repair the object state after removals
    return st                                                                               # Yield the fully sanitized gemmi structure object back to the caller


def _ca_by_seqid(st, chain_id: str = None) -> dict:
    """
    Extracts alpha-carbon (Ca) 3D coordinates, indexing them strictly by sequence number.

    How it works:
    Iterates through the provided structure's residues. It isolates the "CA" atom for 
    polymer residues (ignoring ligands/ions). By returning a dictionary keyed by the 
    biological sequence ID rather than the array index, it ensures robust alignment even 
    if the crystal structure is missing disordered loops that the prediction included.

    Args:
        st (gemmi.Structure): A parsed and cleaned gemmi Structure object.
        chain_id (str, optional): A specific chain to restrict extraction to. Defaults to None.

    Returns:
        dict: A mapping of integer residue sequence IDs to NumPy arrays of shape (3,).

    Example:
        >>> ca_map = _ca_by_seqid(st, "A")
        >>> len(ca_map) > 100
        True
    """
    # ----------------------------------------------------------------------------------------------
    # Backbone Extraction: For every polymer chain in the structure, and for every residue in
    # that chain, extract the alpha-carbon atom and index its XYZ coordinates by the residue's
    # sequence ID. A dictionary containing all these sequence ID to coordinate mappings is returned.
    # ----------------------------------------------------------------------------------------------
    out = {}                                                                                # Initialize an empty dictionary to accumulate the sequence-indexed coordinate arrays
    model = st[0]                                                                           # Isolate the very first structural model (standard for both Boltz outputs and crystal PDBs)
    for chain in model:                                                                     # Iterate sequentially over every polymer chain embedded within the current model
        if chain_id is not None and chain.name != chain_id:                                 # Evaluate whether a specific chain was requested and if the current chain fails to match it
            continue                                                                        # Skip the entirety of this mismatched chain without extracting any coordinates
        for res in chain:                                                                   # Iterate sequentially over every individual residue contained within the accepted chain
            atom = res.find_atom("CA", "*")                                                 # Query the residue specifically for an alpha-carbon atom, ignoring alternate location identifiers
            if atom is None:                                                                # Check if the query returned None, which identifies ligands, ions, or non-standard residues
                continue                                                                    # Skip this non-backbone entity to ensure it never influences the spatial superposition
            out[int(res.seqid.num)] = np.array([atom.pos.x, atom.pos.y, atom.pos.z])        # Extract the XYZ coordinates, wrap them in a NumPy array, and key them by the integer sequence ID
    return out                                                                              # Return the populated dictionary mapping sequence numbers to 3D spatial coordinates


def _kabsch(P: np.ndarray, Q: np.ndarray):
    """
    Computes the optimal rigid-body transformation mapping point set P onto point set Q.

    How it works:
    Implements the classic Kabsch algorithm. It centers both coordinate sets at the origin, 
    computes their cross-covariance matrix, and decomposes it via Singular Value Decomposition 
    (SVD). It explicitly checks the determinant to prevent improper rotations (reflections) 
    that would physically mirror the molecule, returning a proper 3x3 rotation matrix.

    Args:
        P (np.ndarray): Source coordinates (e.g., the prediction) of shape (n, 3).
        Q (np.ndarray): Target coordinates (e.g., the crystal reference) of shape (n, 3).

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: A tuple containing the 3x3 rotation 
        matrix `R`, the centroid of `P`, and the centroid of `Q`. 

    Example:
        >>> R, cp, cq = _kabsch(pred_coords, ref_coords)
        >>> fitted_P = (pred_coords - cp) @ R + cq
    """
    # -------------------------------------------------------------------------------------
    # Kabsch Algorithm (Optimal Superposition): Calculates the geometric centroid of both
    # point sets, shifts them to the origin, computes their 3x3 cross-covariance matrix (H), 
    # and decomposes it via SVD to extract an orthogonal rotation vectors (U, S, Vt). Then, 
    # it explicitly checks the sign of the determinant to prevent physically impossible 
    # reflections and returns a proper 3x3 rotation matrix (R) alongside both centroids.
    # -------------------------------------------------------------------------------------
    cp = P.mean(axis=0)                                                                     # Calculate the geometric centroid of the source point cloud by averaging across the rows
    cq = Q.mean(axis=0)                                                                     # Calculate the geometric centroid of the target point cloud by averaging across the rows
    H = (P - cp).T @ (Q - cq)                                                               # Shift both sets to the origin and compute their 3x3 cross-covariance matrix via dot product
    U, S, Vt = np.linalg.svd(H)                                                             # Perform Singular Value Decomposition on the covariance matrix to extract orthogonal rotation vectors
    d = np.sign(np.linalg.det(Vt.T @ U.T))                                                  # Calculate the sign of the determinant to check if the SVD generated a physically impossible reflection
    D = np.diag([1.0, 1.0, d])                                                              # Construct a correction matrix that will flip the final axis if an improper rotation was detected
    R = (Vt.T @ D @ U.T).T                                                                  # Calculate the corrected proper rotation matrix and transpose it for standard right-multiplication
    return R, cp, cq                                                                        # Return the rotation matrix alongside both original centroids to allow full spatial translation


def _ligand_coords_from_structure(st, exclude_resnames=("HOH",)) -> np.ndarray:
    """
    Extracts the heavy-atom 3D coordinates of the non-polymer ligand from the predicted complex.

    How it works:
    Boltz-2 designates small molecules as separate non-polymer entities. This function 
    traverses the structure and isolates any residue that lacks an alpha-carbon AND is 
    not on the exclusion list (like water). It deliberately avoids hardcoding specific 
    residue names to universally catch whatever ligand the model predicted. Hydrogens 
    are skipped to ensure compatibility with standard heavy-atom RMSD metrics.

    Args:
        st (gemmi.Structure): The parsed and cleaned predicted complex.
        exclude_resnames (tuple, optional): Residue names to actively ignore. Defaults to ("HOH",).

    Returns:
        np.ndarray: A dense float array of ligand heavy-atom coordinates, shape (n_atoms, 3).

    Example:
        >>> xyz = _ligand_coords_from_structure(st)
        >>> xyz.shape[1]
        3
    """
    # ----------------------------------------------------------------------------------------------
    # Predicted Ligand Extraction: For every chain of the primary structural model, and for every 
    # non-polymer residue embedded in the current chain (i.e., bypassing all the CΞ± atoms because in 
    # PDB/mmCIF files, except for peptides, the CΞ± atoms belong to the protein backbone),iterate over
    # every individual atom within the current residue (excluding hydrogens), extract and append its 
    # XYZ coordinates to a list. If the residue is on the exclusion list, or lacks an alpha carbon 
    # atom, skip it entirely. Finally, convert the list to a dense float array and return it.
    # ----------------------------------------------------------------------------------------------
    coords = []                                                                             # Initialize an empty python list to accumulate the isolated ligand coordinate vectors
    for chain in st[0]:                                                                     # Iterate sequentially through every chain present in the primary structural model
        for res in chain:                                                                   # Iterate sequentially through every residue embedded in the current chain
            # Bypassing all the CΞ± atoms because in PDB/mmCIF files, except for peptides, 
            # the CΞ± atoms belong to the protein backbone
            if res.find_atom("CA", "*") is not None:                                        # Check if the residue possesses an alpha carbon atom, identifying it strictly as a polymer/protein
                continue                                                                    # Bypass this residue entirely as it is part of the protein backbone, not the ligand's non-polymer core
            if res.name in exclude_resnames:                                                # Check if the residue's formal name matches any entries in the explicit exclusion list
                continue                                                                    # Bypass this residue entirely (typically dropping explicitly named solvent molecules)
            for atom in res:                                                                # Iterate sequentially over every individual atom within this surviving non-polymer residue
                if atom.element.name == "H":                                                # Check if the current atom is chemically defined as a Hydrogen
                    continue                                                                # Skip the Hydrogen atom to strictly adhere to heavy-atom-only RMSD evaluation conventions
                coords.append([atom.pos.x, atom.pos.y, atom.pos.z])                         # Extract the XYZ spatial coordinates and append them to the accumulator list
    return np.asarray(coords, dtype=float)                                                  # Convert the accumulated list into a dense, floating-point NumPy array and return it


def _ref_ligand_coords(ref_sdf: str) -> np.ndarray:
    """
    Loads the crystal reference ligand's heavy-atom coordinates from a standalone SDF file (true crystal).

    How it works:
    Utilizes RDKit to parse an explicitly separated SDF file representing the true crystal 
    ligand (prepared in Stage 3). It bypasses sanitization (since crystal structures often 
    contain severe chemical strains) and strips hydrogens. It extracts the raw 3D coordinates 
    in absolute file order, which is necessary for downstream symmetry-aware fallbacks.

    Args:
        ref_sdf (str): Filesystem path to the reference ligand SDF.

    Returns:
        np.ndarray: A dense float array of reference heavy-atom coordinates, shape (n_atoms, 3).

    Raises:
        ValueError: If the SDF file is empty, corrupted, or contains no readable molecules.
    """
    # ---------------------------------------------------------------------------------------
    # Reference Ligand Extraction: Use RDKit to parse the reference ligand SDF file, 
    # bypassing sanitization (since crystal structures often contain severe chemical strains) 
    # and stripping hydrogens. Extract the raw 3D coordinates in absolute file order, which 
    # is necessary for downstream symmetry-aware fallbacks. Returns a dense 2D float array of 
    # all reference heavy-atom coordinates, shape (n_atoms, 3).
    # ---------------------------------------------------------------------------------------
    from rdkit import Chem
    supplier = Chem.SDMolSupplier(str(ref_sdf), removeHs=True, sanitize=False)              # Instantiate an RDKit SDF reader, explicitly forcing hydrogen removal and bypassing strict valency sanitization
    mol = next((m for m in supplier if m is not None), None)                                # Extract the first successfully parsed molecule from the supplier, ignoring any leading corrupted records
    if mol is None:                                                                         # Evaluate whether the SDF file failed to yield even a single valid molecular graph
        raise ValueError(f"No readable molecule in {ref_sdf}")                              # Halt execution and raise a loud exception to prevent math operations on non-existent data
    conf = mol.GetConformer()                                                               # Retrieve the default 3D conformer object bound to the parsed RDKit molecule
    return np.array([[conf.GetAtomPosition(i).x,                                            # Extract the X coordinate for the current atom index from the conformer geometry
                      conf.GetAtomPosition(i).y,                                            # Extract the Y coordinate for the current atom index from the conformer geometry
                      conf.GetAtomPosition(i).z]                                            # Extract the Z coordinate for the current atom index from the conformer geometry
                     for i in range(mol.GetNumAtoms())], dtype=float)                       # Execute a list comprehension over all atoms, casting the final nested list into a 2D float array


def superpose_and_score(pred_path: str, ref_pdb: str, ref_sdf: str,
                        pred_chain: str = None, ref_chain: str = "A") -> dict:
    """
    Orchestrates the entire Ca-only superposition process and scores ligand placement.

    How it works:
    1. Loads both the predicted complex and the crystal reference.
    2. Identifies the shared subset of Alpha-Carbon residues between both structures.
    3. Calculates an optimal rotation/translation matrix using ONLY the shared protein backbone.
    4. Applies this exact matrix to transform the predicted ligand into the crystal's frame.
    5. Calculates the resulting Centroid Displacement. If atom counts match, calculates 
       per-atom RMSD. Assesses the result against pre-registered thresholds.

    Args:
        pred_path (str): Boltz-2 predicted complex (.cif or .pdb).
        ref_pdb (str): Crystal protein structure (e.g. 6OIM).
        ref_sdf (str): Crystal reference ligand SDF.
        pred_chain (str, optional): Target chain in the prediction. Defaults to None.
        ref_chain (str, optional): Target chain in the crystal. Defaults to "A".

    Returns:
        dict: A comprehensive, machine-readable JSON dictionary containing the final verdict, 
        quantitative metrics (RMSDs, displacements), and the strict operational action required.

    Example:
        >>> superpose_and_score(pred, "4OBE.pdb", "ref.sdf")                # doctest: +SKIP
    """
    # ------------------------------------------------------------------------------------------------
    # Setup and Backbone Extraction: Parses the predicted complex and the crystal reference into gemmi
    # objects, isolates the protein backbone (Ca atom positions) from the sequence-indexed dicts, 
    # and computes the intersection of sequence IDs between the two structures, to isolate residues 
    # physically present in both structures. If the intersection is too small (< 30), the algorithm
    # fails. If the intersection is large enough, the algorithm proceeds into the construction of 
    # the ordered Nx3 coordinate (point cloud) matrices for both prediction and reference structures.
    # ------------------------------------------------------------------------------------------------
    pred_st = _load_structure(pred_path)                                                    # Parse the predicted Boltz-2 complex from the filesystem into a standardized gemmi object
    ref_st = _load_structure(ref_pdb)                                                       # Parse the ground-truth crystal protein structure from the filesystem into a standardized gemmi object
    pred_ca = _ca_by_seqid(pred_st, pred_chain)                                             # Extract the sequence-indexed dictionary of alpha-carbon coordinates for the prediction
    ref_ca = _ca_by_seqid(ref_st, ref_chain)                                                # Extract the sequence-indexed dictionary of alpha-carbon coordinates for the reference
    shared = sorted(set(pred_ca) & set(ref_ca))                                             # Compute the intersection of sequence IDs to isolate residues physically present in both structures
    if len(shared) < 30:                                                                    # Verify that a sufficient minimal number of paired residues exist to perform a stable mathematical fit
        return {"verdict": "UNINTERPRETABLE",                                               # Return an immediate failure dictionary indicating the algorithm lacks the data to proceed
                "reason": f"only {len(shared)} shared Ca residues; check chain ids and residue numbering", # Provide a highly specific error message indicating a likely chain identifier mismatch
                "n_shared_ca": len(shared)}                                                 # Embed the critically low residue count directly into the output payload for debugging

    P = np.array([pred_ca[i] for i in shared])                                              # Construct the ordered Nx3 source coordinate array using exclusively the paired prediction residues
    Q = np.array([ref_ca[i] for i in shared])                                               # Construct the ordered Nx3 target coordinate array using exclusively the paired reference residues

    # ---------------------------------------------------------------------------------------
    # Kabsch Alignment: Executes the Kabsch algorithm to derive the optimal rotation matrix
    # and both (prediction and reference) protein-backbone cloud centroids, then applies the 
    # transform to the prediction to match the reference. Last, it calculates the RMSD of the
    # fitted backbones to be able to assess the quality of the transform downstream.
    # Caution: The transformation is fitted exclusively using the protein backboneβ€”the ligand 
    # is entirely excluded from the fit to prevent algorithmic bias.
    # ---------------------------------------------------------------------------------------
    R, cp, cq = _kabsch(P, Q)                                                               # Execute the Kabsch algorithm to derive the optimal rotation matrix and both cloud centroids
    P_fit = (P - cp) @ R + cq                                                               # Translate the prediction to origin, apply the rotation, and translate to the reference centroid
    ca_rmsd = float(np.sqrt(((P_fit - Q) ** 2).sum(axis=1).mean()))                         # Calculate the Root Mean Square Deviation of the fitted protein backbone to validate the transform quality

    # ----------------------------------------------------------------------------------------
    # Ligand Scoring: Extract the heavy-atom coordinates of the predicted ligand, and if the 
    # extraction did not return an empty array (where the process stops immediately), also 
    # extract the heavy-atom coordinates of the reference ligand, and apply the Kabsch 
    # transform to the predicted ligand's coordinates. Finally, calculate first the absolute
    # Euclidean distance between the aligned centroid and the reference centroid, and then 
    # the mean per-atom RMSD between them, assussuming that the ligand atoms are in the same
    # order in both files. If the ligand atom count between them doesn't match, process fails.
    # ----------------------------------------------------------------------------------------
    lig_pred = _ligand_coords_from_structure(pred_st)                                       # Extract the raw, unaligned heavy-atom coordinates of the predicted ligand
    if lig_pred.size == 0:                                                                  # Check if the extraction returned an empty array, meaning the model failed to predict any ligand
        return {"verdict": "UNINTERPRETABLE",                                               # Return a failure dictionary indicating the absence of the primary measurement target
                "reason": "no non-polymer ligand atoms found in the prediction",            # Document explicitly that the non-polymer entity was entirely missing from the CIF file
                "ca_rmsd": round(ca_rmsd, 4), "n_shared_ca": len(shared)}                   # Include the successfully calculated backbone metrics as they remain diagnostically valid
    lig_ref = _ref_ligand_coords(ref_sdf)                                                   # Extract the raw heavy-atom coordinates of the ground-truth crystal ligand from the SDF
    lig_fit = (lig_pred - cp) @ R + cq                                                      # Apply the exact protein-derived rigid body transformation to the predicted ligand's coordinates

    centroid_disp = float(np.linalg.norm(lig_fit.mean(axis=0) - lig_ref.mean(axis=0)))      # Calculate the absolute Euclidean distance between the aligned predicted centroid and the reference centroid
    if lig_fit.shape[0] == lig_ref.shape[0]:                                                # Evaluate if the predicted ligand and reference ligand contain the exact same number of heavy atoms
        lig_rmsd = float(np.sqrt(((lig_fit - lig_ref) ** 2).sum(axis=1).mean()))            # Calculate the direct per-atom RMSD assuming the atoms happen to be perfectly ordered identically
        rmsd_note = "per-atom RMSD in file order; not symmetry-corrected"                   # Append a disclaimer noting that this simple RMSD does not account for symmetrical functional groups
    else:                                                                                   # Execute this block if the predicted molecule degraded or atom counts mismatch
        lig_rmsd = None                                                                     # Nullify the per-atom RMSD variable since a 1-to-1 atomic calculation is mathematically impossible
        rmsd_note = (f"atom counts differ (pred {lig_fit.shape[0]} vs ref {lig_ref.shape[0]}); " # Generate a detailed warning string explaining the exact mismatch in atomic quantities
                     "centroid displacement is the valid statistic")                        # Direct the user to rely exclusively on the centroid displacement metric

    # -------------------------------------------------------------------------------------
    # Final Verdict & Action Evaluation: Select the decision metric, per-atom RMSD if 
    # available, falling back to centroid displacement if necessary. Then, evaluate first 
    # if the backbone alignment failed, then if the ligand alignment metric falls within
    # the strictest success threshold (LIGAND_RMSD_PASS) and then the marginal threshold.
    # For each case, assign the final verdict and corrective action. Finally, it returns
    # the final verdict dictionary containing all calculated metrics and verdicts.
    # -------------------------------------------------------------------------------------
    decision_metric = lig_rmsd if lig_rmsd is not None else centroid_disp                   # Select the more stringent per-atom RMSD if available, falling back to centroid displacement if necessary
    if ca_rmsd > CA_RMSD_UNINTERPRETABLE:                                                   # Evaluate if the foundational protein backbone alignment failed to reach acceptable tolerance
        verdict = "UNINTERPRETABLE"                                                         # Lock the final verdict to uninterpretable, discarding any ligand calculations
        action = ("Backbone superposition failed. Verify chain ids and residue numbering "  # Assign the mandatory corrective action requiring manual investigation of the chain topologies
                  "before interpreting any ligand statistic. Do NOT record this as L1 evidence.")
    elif decision_metric <= LIGAND_RMSD_PASS:                                               # Evaluate if the ligand alignment metric falls within the strictest success threshold
        verdict = "PASS"                                                                    # Lock the final verdict to a complete pass
        action = ("Boltz-2 identified the cryptic switch-II pocket. L1 is RESOLVED. "       # Assign the positive operational consequence confirming the structural grounding of the model
                  "rho = -0.722 is structurally grounded; L2 memorisation remains open (see M4).")
    elif decision_metric <= LIGAND_RMSD_MARGINAL:                                           # Evaluate if the ligand alignment falls into the intermediate, partially successful threshold
        verdict = "MARGINAL"                                                                # Lock the final verdict to marginal success
        action = ("Right pocket, unreliable pose. Boltz-2 is usable for RANKING but not as a " # Assign the operational consequence requiring additional holo-conditioning steps
                  "pose source for downstream physics. Holo-conditioning on 6OIM becomes mandatory.")
    else:                                                                                   # Execute this block if the ligand missed the pocket entirely
        verdict = "FAIL"                                                                    # Lock the final verdict to an absolute failure
        action = ("Boltz-2 did NOT find the switch-II pocket. rho = -0.722 is a ligand-side " # Assign the severe operational consequence rejecting the model's structural awareness
                  "artifact. REVERSE the charter: do not promote Boltz-2 on pose grounds, and "
                  "promote the Stage-5 conformational-ensemble subsystem from optional to mandatory.")

    return {                                                                                # Construct and return the final comprehensive dictionary payload encapsulating all results
        "limitation": "L1_cryptic_switchII_pocket",                                         # Hardcode the specific architectural limitation being tested
        "n_shared_ca": int(len(shared)),                                                    # Export the integer count of protein residues utilized in the transformation fit
        "ca_rmsd": round(ca_rmsd, 4),                                                       # Export the computed backbone RMSD rounded to 4 decimal places
        "ligand_centroid_displacement": round(centroid_disp, 4),                            # Export the computed centroid displacement rounded to 4 decimal places
        "ligand_rmsd": (round(lig_rmsd, 4) if lig_rmsd is not None else None),              # Export the computed per-atom RMSD rounded to 4 decimals, or null if uncalculated
        "rmsd_note": rmsd_note,                                                             # Export the contextual string explaining the limitations of the RMSD calculation
        "decision_metric_used": ("ligand_rmsd" if lig_rmsd is not None else "centroid_displacement"), # Export a string flag indicating exactly which metric drove the final verdict
        "thresholds": {"ca_uninterpretable": CA_RMSD_UNINTERPRETABLE,                       # Embed the specific numerical threshold defining an uninterpretable alignment
                       "pass": LIGAND_RMSD_PASS,                                            # Embed the specific numerical threshold defining a successful pass
                       "marginal": LIGAND_RMSD_MARGINAL},                                   # Embed the specific numerical threshold defining a marginal result
        "verdict": verdict,                                                                 # Export the finalized discrete categorical verdict string
        "action": action,                                                                   # Export the resulting operational directive mandated by the verdict
        "supersedes": ("The Stage-3 figure of 19.1 A was a direct centroid comparison without " # Export a historical note officially deprecating the flawed previous stage measurement
                       "Ca superposition and is void. This artifact replaces it."),
    }


def main():
    """
    CLI entry point: Executes the superposition and writes a JSON artifact plus a summary.

    How it works:
    Finally, it serializes the resulting dictionary to a JSON file and prints a neatly 
    formatted summary to standard output.

    Args:
        None (Reads from `sys.argv`).

    Returns:
        None

    Example:
        >>> main()
    """
    # -------------------------------------------------------------------------------------
    # Argument Parsing and Execution Dispatch: Parses command-line arguments specifying the
    # locations of the predicted CIF, the reference PDB, and the reference SDF. It then 
    # passes these into `superpose_and_score`, and write the returned dictionary to a JSON
    # file in the output directory.
    # -------------------------------------------------------------------------------------
    ap = argparse.ArgumentParser(description="Stage-4 M3: Ca-superposed L1 pocket verification")  # Instantiate the argument parser with a descriptive help string
    ap.add_argument("--pred_cif", required=True, help="Boltz-2 predicted complex (.cif or .pdb)") # Define the mandatory argument for the predicted structural file path
    ap.add_argument("--ref_pdb", required=True, help="Crystal protein structure, e.g. 6OIM")      # Define the mandatory argument for the ground-truth protein PDB path
    ap.add_argument("--ref_sdf", required=True, help="Crystal reference ligand SDF")              # Define the mandatory argument for the ground-truth ligand SDF path
    ap.add_argument("--pred_chain", default=None, help="Chain id in the prediction (default: all)") # Define the optional argument to restrict prediction extraction to a specific chain
    ap.add_argument("--ref_chain", default="A", help="Chain id in the crystal (default: A)")      # Define the optional argument to restrict crystal extraction, defaulting to chain A
    ap.add_argument("--out", default="artifacts/stage4/m3_l1_superpose.json",                     # Define the optional output target path for the final JSON artifact payload
                    help="Destination JSON artifact")
    args = ap.parse_args()                                                                  # Execute the parser against sys.argv and map the results into a namespace object

    res = superpose_and_score(args.pred_cif, args.ref_pdb, args.ref_sdf,                    # Dispatch the parsed file paths and configurations into the core analytical function
                              args.pred_chain, args.ref_chain)                              # Pass the specific chain identifiers to constrain the backbone extraction

    out = Path(args.out)                                                                    # Wrap the string output path in a Pathlib object for robust filesystem manipulation
    out.parent.mkdir(parents=True, exist_ok=True)                                           # Ensure the entire parent directory tree exists, creating it silently if it does not
    out.write_text(json.dumps(res, indent=2))                                               # Serialize the result dictionary into nicely indented JSON and write it directly to disk

    # -------------------------------------------------------------------------------------
    # Console Output Formatting
    # Print a highly scannable, formatted summary table to the terminal.
    # -------------------------------------------------------------------------------------
    print("=" * 78)                                                                         # Print a solid top border line to visually separate the output block in the terminal
    print("STAGE-4 M3 β€” L1 CRYPTIC POCKET VERIFICATION (Ca superposition)")                 # Print the formal title of the executed verification script
    print("=" * 78)                                                                         # Print a solid bottom border line beneath the title
    for k in ("n_shared_ca", "ca_rmsd", "ligand_centroid_displacement",                     # Iterate sequentially through the critical quantitative metric keys
              "ligand_rmsd", "decision_metric_used", "verdict"):                            # Ensure the iteration concludes with the final categorical verdict
        print(f"  {k:<32}: {res.get(k)}")                                                   # Print each key left-aligned to 32 characters followed by its corresponding value
    print(f"  -> {res.get('action', res.get('reason'))}")                                   # Print the mandated operational action, falling back to the failure reason if uninterpretable
    print(f"  artifact                        : {out}")                                     # Print the final absolute path confirming where the JSON artifact was saved


if __name__ == "__main__":                                                                  # Ensure the main routine only triggers if the file is executed directly as a script
    main()                                                                                  # Invoke the CLI entry point