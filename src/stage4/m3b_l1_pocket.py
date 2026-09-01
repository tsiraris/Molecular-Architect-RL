"""
======================================================================================
Stage-4 M3b β€” Pocket-Local Ca Superposition & Assignment-Based Ligand RMSD
======================================================================================

Role in the Pipeline:
This module refines and supersedes the global-Ca gate established in `m3_l1_superpose.py`. 
While a global protein alignment is standard practice, it is structurally invalid for KRAS. 
The KRAS Switch I and Switch II regions are intrinsically highly mobile, and Switch II *is* 
the cryptic pocket itself. A global rigid-body fit averages out this localized motion, 
artificially misaligning the exact binding site we are attempting to evaluate. 

How it Works (The M3b Upgrades):
1. Pocket-Local Alignment: Instead of aligning the entire protein, this script dynamically 
   identifies "pocket-lining" residues (those within a defined radius of the crystal ligand). 
   The Kabsch transformation is calculated EXCLUSIVELY on this local subset of alpha carbons, 
   anchoring the coordinate frame perfectly around the binding site.
2. Symmetry-Agnostic Ligand RMSD: Simple per-atom RMSD relies on file-order matching, which 
   fails for symmetric molecules or arbitrary prediction orderings. This script computes a 
   full pairwise distance matrix between predicted and reference heavy atoms, applying the 
   Hungarian algorithm (`linear_sum_assignment`) to find the optimal 1-to-1 atomic mapping. 

Pre-Registered Verdicts:
The script inherits the M3 decision thresholds (PASS <= 2.0 Γ…, MARGINAL <= 5.0 Γ…, FAIL > 5.0 Γ…) 
but applies them to the mathematically rigorous assignment-based RMSD (or centroid displacement) 
derived from the pocket-local fit. File-order ligand RMSD is permanently retired.
"""


import argparse, json, sys                                                                  
from pathlib import Path                                                                    
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))                                
import numpy as np                                                                          
from scipy.optimize import linear_sum_assignment                                            
from stage4.m3_l1_superpose import (_load_structure, _kabsch,                                  
                                 _ligand_coords_from_structure, _ref_ligand_coords)         


def _elems(st, exclude=("HOH",)):
    """
    Extracts the element symbols (e.g., "C", "N", "O") of the predicted ligand's heavy atoms.
    
    How it works:
    Traverses the structural model to isolate non-polymer residues (ignoring exclusions 
    like water). It extracts the chemical element symbol for every heavy atom (skipping 
    Hydrogens). The resulting list precisely matches the extraction order of the spatial 
    coordinates, allowing downstream validation of atom types if needed.
    
    Args:
        st (gemmi.Structure): The parsed, cleaned predicted complex.
        exclude (tuple, optional): Residue names to actively ignore. Defaults to ("HOH",).
        
    Returns:
        list: A list of string element symbols ordered matching the coordinate array.
    """
    # -------------------------------------------------------------------------------------
    # Element Extraction: Iterate through every chain and residue of the gemmi structure, 
    # bypassing polymer residues (as Ca atoms belong only to the protein backbone) and 
    # hydrogens. Extract the element symbol for every heavy atom of the ligand and append 
    # it to a list.
    # -------------------------------------------------------------------------------------
    out = []                                                                                # Initialize an empty accumulator list intended to exactly match the coordinate array's length and order
    for ch in st[0]:                                                                        # Iterate sequentially through every chain present in the primary structural model
        for r in ch:                                                                        # Iterate sequentially through every individual residue embedded in the current chain
            if r.find_atom("CA", "*") is not None or r.name in exclude: continue            # Bypass polymer residues (those containing alpha carbons) and explicitly excluded heteroatoms (e.g., water)
            for a in r:                                                                     # Iterate sequentially over every atom within this surviving non-polymer ligand residue
                if a.element.name != "H": out.append(a.element.name)                        # Record the string element symbol exclusively for heavy atoms, skipping Hydrogens entirely
    return out                                                                              # Return the populated element list aligned perfectly with the 3D coordinate array


# -----------------------------------------------------------------------------------------
# CLI Parsing & Configuration: Parse the command-line arguments for the ground-truth 
# crystal protein PDB and reference ligand SDF, the target crystal chain, the spatial 
# radius defining the pocket shell, and the output path for the final JSON artifact.
# -----------------------------------------------------------------------------------------
ap = argparse.ArgumentParser(); ap.add_argument("--pred_cif", required=True)                # Instantiate the CLI parser and define the mandatory flag for the Boltz-2 predicted complex file
ap.add_argument("--ref_pdb", required=True); ap.add_argument("--ref_sdf", required=True)    # Define the mandatory flags for the ground-truth crystal protein PDB and reference ligand SDF
ap.add_argument("--ref_chain", default="A"); ap.add_argument("--radius", type=float, default=10.0)  # Define the target crystal chain (default A) and the spatial radius defining the pocket shell
ap.add_argument("--out", default="../artifacts/stage4/m3b_l1_pocket.json")                  # Define the destination path for the final JSON artifact containing the mathematical verdict
a = ap.parse_args()                                                                         # Parse sys.argv into a namespace object to access the provided command-line configurations


# -----------------------------------------------------------------------------------------
# Data Ingestion & Pocket Definition: Load the predicted CIF and reference PDB into gemmi 
# objects, and parse the heavy-atom coordinates from the reference ligand SDF. To define 
# the pocket, we first extract the alpha carbons of the ground-truth crystal structure, 
# then determine which ones are within the defined radius of the crystal ligand.
# -----------------------------------------------------------------------------------------
pred, ref = _load_structure(a.pred_cif), _load_structure(a.ref_pdb)                         # Parse both the predicted CIF and the reference PDB into standardized gemmi objects, stripping waters/hydrogens
lig_ref = _ref_ligand_coords(a.ref_sdf)                                                     # Extract the raw heavy-atom 3D coordinates from the ground-truth crystal ligand SDF file

pocket = set()                                                                              # Initialize an empty set to accumulate the sequence integer IDs of all pocket-lining residues
for ch in ref[0]:                                                                           # Iterate through the chains of the ground-truth crystal structure
    if ch.name != a.ref_chain: continue                                                     # Strictly isolate the parsing to the specific chain identifier requested via the CLI
    for r in ch:                                                                            # Iterate through every residue belonging to the targeted crystal chain
        if r.find_atom("CA", "*") is None: continue                                         # Ensure the residue is a valid polymer unit by verifying the presence of an alpha carbon
        xyz = np.array([[at.pos.x, at.pos.y, at.pos.z] for at in r])                        # Extract and aggregate the 3D spatial coordinates for all heavy atoms within this specific residue
        if np.linalg.norm(xyz[:, None] - lig_ref[None], axis=-1).min() <= a.radius:         # Compute pairwise distances and check if ANY residue atom falls within the defined radius of ANY ligand atom
            pocket.add(int(r.seqid.num))                                                    # Permanently flag this residue's integer sequence ID as a component of the local binding pocket


def ca(st, cid):
    """
    Extracts alpha-carbon 3D coordinates, indexed strictly by sequence number.

    How it Works:
    Indexes alpha-carbons strictly by residue sequence number rather than by position in the chain.
    **Positional indexing breaks on this construct**: it deletes a disordered loop, so a constant
    offset is correct on only one side of the gap and would silently misalign every residue after it.

    Args:
        st (gemmi.Structure): A parsed and cleaned gemmi Structure object.
        cid (str): A specific chain ID to restrict extraction to (or None for all).

    Returns:
        dict: A mapping of integer residue sequence IDs to NumPy arrays of shape (3,).

    Example:
        >>> ca(structure, 'A')
    """
    # -------------------------------------------------------------------------------------
    # Backbone Extraction: For every polymer chain in the structure, bypassing the chains 
    # that do not match the target ID, and for every residue in that chain, extract the 
    # alpha-carbon atom XYZ coordinates, wrapping them in a NumPy array, and key them by
    # sequence ID. A dictionary containing all these sequence ID to coordinate mappings is 
    # returned.
    # -------------------------------------------------------------------------------------
    d = {}                                                                                  # Initialize an empty dictionary to accumulate the sequence-indexed alpha-carbon coordinates
    for ch in st[0]:                                                                        # Iterate sequentially through every chain present in the primary structural model
        if cid and ch.name != cid: continue                                                 # Apply the optional chain filter, bypassing any chains that do not match the target ID
        for r in ch:                                                                        # Iterate sequentially through every individual residue embedded in the accepted chain
            at = r.find_atom("CA", "*")                                                     # Query the residue specifically for an alpha-carbon atom, inherently skipping non-polymers
            if at is not None: d[int(r.seqid.num)] = np.array([at.pos.x, at.pos.y, at.pos.z])  # Extract the XYZ spatial coordinates, wrap them in a NumPy array, and key them by the sequence ID
    return d                                                                                # Return the populated dictionary mapping sequence numbers to their respective 3D coordinates


# -------------------------------------------------------------------------------------------
# Pocket Analysis: Generate the sequence-indexed alpha-carbon maps for both the predicted 
# and reference structures, then compute the intersection of sequence IDs between the two 
# structures to find residues physically present in both, and filter the intersection to 
# isolate only the sequence IDs present in the defined pocket. Pre-populate the final output
# JSON payload with the residue pairing statistics, and the exact spatial shell radius.
# -------------------------------------------------------------------------------------------
pca, rca = ca(pred, None), ca(ref, a.ref_chain)                                             # Generate the sequence-indexed alpha-carbon maps for both the predicted and reference structures
shared_all = sorted(set(pca) & set(rca))                                                    # Compute the global intersection of sequence IDs to find residues physically present in both models
shared_pkt = [i for i in shared_all if i in pocket]                                         # Filter the global intersection to isolate only the sequence IDs explicitly flagged as pocket-lining

res = {"n_pocket_residues": len(shared_pkt), "n_shared_ca": len(shared_all),                # Pre-populate the final output JSON payload with the fundamental residue pairing statistics
       "pocket_radius": a.radius}                                                           # Record the exact spatial shell radius utilized to guarantee algorithmic reproducibility

# -----------------------------------------------------------------------------------------
# Dual Superposition & Hungarian RMSD Scoring: Initiate a loop to perform the mathematical 
# fitting procedure twice: globally, then strictly pocket-locally. If the intersection is 
# too small (< 8), the algorithm fails. If the intersection is large enough, proceed into 
# the construction of the global transform (Kabsch for the selected backbone), apply it to 
# the source and target structures, and compute the resulting RMSDs. Then, the pocket-local
# repeats the process, and then transforms the predicted ligand into the crystal's frame,  
# calculates the Euclidean distance between their centroids. It extracts the element list 
# of the ligand's heavy atoms, and if the predicted ligand and the reference ligand have 
# the same number of heavy atoms, it generates a pairwise Euclidean distance matrix between
# all predicted and reference ligand atoms. Last, it then applies the Hungarian algorithm
# to find the optimal 1-to-1 mapping between the predicted and reference ligands, and then
# compute the lower-bound RMSD, as the mean of the minimum pairwise RMSDs.
# -----------------------------------------------------------------------------------------
for tag, sel in (("global", shared_all), ("pocket", shared_pkt)):                           # Initiate a loop to perform the mathematical fitting procedure twice: globally, then strictly pocket-locally
    if len(sel) < 8: res[f"{tag}_ca_rmsd"] = None; continue                                 # Defensively abort the fit if fewer than 8 residues are available, preventing mathematically unstable matrices
    P, Q = np.array([pca[i] for i in sel]), np.array([rca[i] for i in sel])                 # Construct the ordered source (P) and target (Q) coordinate arrays utilizing identically paired sequence IDs
    R, cp, cq = _kabsch(P, Q)                                                               # Execute the Kabsch algorithm utilizing exclusively the selected backbone atoms to derive the rigid-body transform
    res[f"{tag}_ca_rmsd"] = round(float(np.sqrt((((P - cp) @ R + cq - Q) ** 2).sum(1).mean())), 4)  # Apply the derived transform, compute the backbone RMSD, and log it to the payload rounded to 4 decimals
    if tag == "pocket":                                                                     # Gate the subsequent ligand evaluation to ensure it only occurs using the highly accurate pocket-local transform
        lf = (_ligand_coords_from_structure(pred) - cp) @ R + cq                            # Transform the predicted ligand's coordinates into the crystal's frame using the protein-derived matrix
        res["ligand_centroid_displacement"] = round(float(np.linalg.norm(lf.mean(0) - lig_ref.mean(0))), 4)  # Calculate the absolute Euclidean distance between the transformed predicted centroid and the reference centroid
        ep = _elems(pred)                                                                   # Extract the ordered list of element symbols corresponding to the predicted ligand's heavy atoms
        if len(ep) == len(lf) and len(lf) == len(lig_ref):                                  # Verify that the predicted ligand and reference ligand contain the exact same quantity of heavy atoms
            D = np.linalg.norm(lf[:, None] - lig_ref[None], axis=-1)                        # Generate a complete pairwise Euclidean distance matrix [N x N] between all predicted and reference atoms
            r_i, c_i = linear_sum_assignment(D)                                             # Execute the Hungarian algorithm to solve for the optimal 1-to-1 bipartite atomic assignment mapping
            res["ligand_rmsd_assignment"] = round(float(np.sqrt((D[r_i, c_i] ** 2).mean())), 4)  # Compute the final assignment-based RMSD representing the true lower bound, completely immune to arbitrary file ordering


# --------------------------------------------------------------------------------------------
# Verdict Formulation & Artifact Export
# Apply predefined thresholds to the rigorously computed metrics and save the report to disk.
# --------------------------------------------------------------------------------------------
m = res.get("ligand_rmsd_assignment") or res.get("ligand_centroid_displacement")            # Select the optimal assignment RMSD if successfully computed, gracefully falling back to centroid displacement
res["verdict"] = ("PASS" if m <= 2.0 else "MARGINAL" if m <= 5.0 else "FAIL")               # Evaluate the chosen metric against the pre-registered decision bands (PASS <= 2.0A, MARGINAL <= 5.0A)
res["note"] = ("Pocket-local alignment supersedes the global-Ca gate: KRAS switch I/II are "
               "intrinsically mobile and switch II IS the cryptic pocket, so a global fit "
               "penalises the region under test. File-order ligand RMSD is never reported.")  # Inject a comprehensive explanatory note detailing why this specific script structurally supersedes M3
Path(a.out).parent.mkdir(parents=True, exist_ok=True)                                       # Robustly ensure the parent directory tree for the target output file physically exists on the disk
Path(a.out).write_text(json.dumps(res, indent=2))                                           # Serialize the populated results dictionary into nicely indented JSON and write it securely to the filesystem
print(json.dumps(res, indent=2))                                                            # Echo the final formatted JSON payload directly to the standard output terminal for immediate review