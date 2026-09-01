"""
======================================================================================
Stage-4 Surrogate Featurizer Module
======================================================================================

Role in the Pipeline:
This script serves as the unified, single-source-of-truth featurizer shared by both 
surrogate training pipelines (`surrogate/dataset.py`) and RL inference loops 
(`reward/affinity_reward.py`). The affinity surrogate must perceive the exact same 
mathematical graph representation whether ingesting historical ChEMBL data or 
evaluating a newly built RL molecule.

Stage-4 Upgrade β€” Stereochemistry & Expanded Dimensionality:
Stage 3 shipped a "v1" representation (11 node dims, 4 edge dims) that lacked a 
stereochemical channel. It mapped enantiomers, cis/trans isomers, and atropisomers 
onto byte-identical graphs. Since Sotorasib (the reference drug for KRAS G12C) has 
a potency-determining atropisomeric axis, v1 injected irreducible ALEATORIC label 
noise into the surrogate, placing a hard ceiling on predictive performance.
"v2" fixes this by incorporating atom chiral tags, bond stereo, formal charge, explicit 
hydrogen counts, heavy-atom degrees, and out-of-vocabulary flags.

    v1:  node = 11 dims, edge = 4 dims   (Stage-3 legacy behavior)
    v15: node = 14 dims, edge = 7 dims   (Ablation arm: v1 + stereo only)
    v2:  node = 26 dims, edge = 9 dims   (Stage-4 default)

Decoupling Note (Resolving Limitation L4):
The surrogate is trained on ChEMBL data, which contains chemistry (Br, I, P, B) that 
the RL agent's restricted action space cannot currently build. Clamping the surrogate's 
vocabulary to the generator's action space (as done in Stage 3) threw away crucial 
chemical context. The surrogate vocabulary is now a SUPERSET of the generator action 
space, allowing native featurization of complex ChEMBL labels.

WARNING: Switching versions changes `NODE_DIM` and `EDGE_DIM`. A surrogate trained 
under one version cannot be loaded under another. Every artifact must stamp its version.
"""

from typing import List, Optional, Tuple
from rdkit import Chem

# -----------------------------------------------------------------------------------------
# Global Feature Definitions & Version Control
# Define the vocabularies and graph dimensionalities for the supported representations.
# The active configuration is determined by the `_VERSION` global variable.
# -----------------------------------------------------------------------------------------
ATOM_TYPES_V1 = ["C", "N", "O", "F", "S", "Cl"]                                             # Define the legacy Stage-3 element vocabulary, deliberately restricted to the RL agent's exact action space
ATOM_TYPES_V2 = ["C", "N", "O", "F", "S", "Cl", "Br", "I", "P", "B"]                        # Define the expanded Stage-4 vocabulary, adding halogens (Br, I) and heteroatoms (P, B) present in ChEMBL data

_VERSION = "v1"                                                                             # Initialize the module-level switch naming the active representation schema; v1 is the measured-best arm (M5: ensemble rho 0.538 vs v15 0.533 vs v2 0.502)
ATOM_TYPES = ATOM_TYPES_V1                                                                  # Bind the live element vocabulary to the Stage-3 set, subject to rebinding by set_version()
NODE_DIM = len(ATOM_TYPES_V1) + 3 + 1 + 1                                                   # Calculate the v1 node dimensionality: 6 elements + 3 hybridisation + aromatic + ring = 11
EDGE_DIM = 4                                                                                # Calculate the v1 edge dimensionality: one-hot over SINGLE/DOUBLE/TRIPLE/AROMATIC = 4

_HYB = None                                                                                 # Initialize the global hybridization cache to None, to be filled lazily avoiding rdchem imports at module load time in odd environments.


def set_version(version: str) -> None:
    """
    Switches the live featurization schema between the defined representation versions.

    How it works:
    Atomically rebinds the module-level globals (`_VERSION`, `ATOM_TYPES`, `NODE_DIM`, 
    `EDGE_DIM`) so that all downstream functions (`atom_features`, `to_data`, etc.) 
    conform to the selected schema. This allows controlled A/B testing (e.g., in 
    `m1_stereo_audit.py`) while holding splits and hyperparameters strictly constant.

    Args:
        version (str): The requested version string ("v1", "v15", or "v2").

    Returns:
        None (Mutates module-level global variables in place).

    Raises:
        ValueError: If an unsupported version string is provided.

    Example:
        >>> set_version("v15")
        >>> print(NODE_DIM)
        14
    """
    # ----------------------------------------------------------------------------------------
    # Representation Switch: Declares all module-level representation globals, and then 
    # depending on the requested version string, rebinds them atomically. If, for example, 
    # "v15" is requested, `ATOM_TYPES` will be bound to the Stage-3 vocabulary, but `NODE_DIM`
    # and `EDGE_DIM` will be bound to the Stage-4 values.
    # ----------------------------------------------------------------------------------------
    global _VERSION, ATOM_TYPES, NODE_DIM, EDGE_DIM                                         # Declare intent to mutate all four module-level representation globals
    if version == "v1":                                                                     # Check whether the caller requested the legacy Stage-3 representation
        _VERSION = "v1"                                                                     # Record the live version string so artifacts can stamp their provenance
        ATOM_TYPES = ATOM_TYPES_V1                                                          # Point the live element vocabulary at the six-element Stage-3 list
        NODE_DIM = len(ATOM_TYPES_V1) + 3 + 1 + 1                                           # Restore the Stage-3 node width: 6 elements + 3 hybridisation + aromatic + ring = 11
        EDGE_DIM = 4                                                                        # Restore the Stage-3 edge width: one-hot over SINGLE/DOUBLE/TRIPLE/AROMATIC
    elif version == "v15":                                                                  # Ablation arm: Stage-3 features plus stereochemistry only, isolating fault R1 from the rest of v2
        _VERSION = "v15"                                                                    # Record the live version string so artifacts stamp their provenance
        ATOM_TYPES = ATOM_TYPES_V1                                                          # Keep the Stage-3 six-element vocabulary unchanged
        NODE_DIM = len(ATOM_TYPES_V1) + 3 + 1 + 1 + 3                                       # Stage-3 width of 11 plus the 3-dim chiral tag = 14
        EDGE_DIM = 4 + 3                                                                    # Stage-3 width of 4 plus the 3-dim bond-stereo block = 7
    elif version == "v2":                                                                   # Check whether the caller requested the Stage-4 stereochemistry-aware representation
        _VERSION = "v2"                                                                     # Record the live version string so artifacts can stamp their provenance
        ATOM_TYPES = ATOM_TYPES_V2                                                          # Point the live element vocabulary at the widened ten-element list
        NODE_DIM = len(ATOM_TYPES_V2) + 5 + 2 + 3 + 2 + 3 + 1                               # Restore the Stage-4 node width of 26 as itemised in the module docstring
        EDGE_DIM = 9                                                                        # Restore the Stage-4 edge width of 9 as itemised in the module docstring
    else:                                                                                   # Handle any string that names neither supported representation
        raise ValueError(f"Unknown featurizer version {version!r}; expected 'v1', 'v15' or 'v2'")  # Fail loudly rather than silently defaulting, because a wrong width corrupts a whole training run


def get_version() -> str:
    """
    Reports which featurization schema is currently loaded and active.

    How it works:
    Returns the protected module-level `_VERSION` variable. This is vital for provenance; 
    every Stage-4 artifact (CSVs, JSONs, checkpoints) must stamp the representation it 
    was produced under because checkpoints are completely incompatible across versions.

    Args:
        None.

    Returns:
        str: The active version string (e.g., "v2").

    Example:
        >>> get_version()
    """
    # -------------------------------------------------------------------------------------
    # Provenance Accessor: Return the current schema (version: "v1", "v15", or "v2") to 
    # ensure artifacts track their dimensionalities safely.
    # -------------------------------------------------------------------------------------
    return _VERSION                                                                         # Return the module-level version string naming the live representation


def _hyb_types():
    """
    Lazily loads and caches RDKit's hybridization type enumerations.

    How it works:
    Checks if the global `_HYB` cache is uninitialized. If so, it performs a local import 
    to fetch `rdkit.Chem.rdchem.HybridizationType`, avoiding premature loading crashes in 
    minimal environments. For Stage 4 (v2), the returned tuple is expanded to length 5 
    to capture hypervalent sulfur and phosphorus centers common in ChEMBL data.

    Args:
        None.

    Returns:
        tuple: (SP, SP2, SP3, SP3D, SP3D2) hybridization enums.
    """
    # -------------------------------------------------------------------------------------
    # Lazy Hybridization Loading: If the hybridization cache is currently uninitialized, 
    # perform a local import to fetch RDKit's hybridization type enums. Then, populate 
    # the global hybridization cache, widened in Stage 4 to cover hypervalent S and P 
    # centres, and return the now-guaranteed initialized tuple.
    # -------------------------------------------------------------------------------------
    global _HYB                                                                             # Declare the intent to modify the module-level global _HYB variable
    if _HYB is None:                                                                        # Check if the hybridization cache is currently uninitialized
        from rdkit.Chem.rdchem import HybridizationType as H                                # Import the HybridizationType enum locally to avoid circular or early import issues
        _HYB = (H.SP, H.SP2, H.SP3, H.SP3D, H.SP3D2)                                        # Populate the global cache, widened in Stage 4 to cover hypervalent S and P centres
    return _HYB                                                                             # Return the now-guaranteed initialized tuple of RDKit hybridization enums


def _chiral_types():
    """
    Lazily loads and returns the RDKit tetrahedral chirality tags.

    How it works:
    Performs a local import of `rdkit.Chem.rdchem.ChiralType` and returns the three tags 
    (unspecified, CW, CCW) required for stereochemistry differentiation in the v2 node block.

    Args:
        None.

    Returns:
        tuple: (CHI_UNSPECIFIED, CHI_TETRAHEDRAL_CW, CHI_TETRAHEDRAL_CCW).
    """
    # --------------------------------------------------------------------------------------------
    # Chirality Enum Resolution: Locally bind the tags required to differentiate enantiomers
    # (stereoisomers that are not superimposable mirror images) and diastereomers (stereoisomers
    # that are not superimposable and are not mirror images).
    # --------------------------------------------------------------------------------------------
    from rdkit.Chem.rdchem import ChiralType as C                                           # Import the ChiralType enum locally to keep module import free of rdchem side effects
    return (C.CHI_UNSPECIFIED, C.CHI_TETRAHEDRAL_CW, C.CHI_TETRAHEDRAL_CCW)                 # Return the three tetrahedral tags covering achiral, R-like and S-like centres


def atom_features(atom) -> List[float]:
    """
    Generates the continuous node feature vector for a single RDKit atom.

    How it works:
    Queries physical atomic properties from RDKit. If `_VERSION` is "v1", it returns 
    the legacy 11-dimensional array. If "v15", it appends the 3-dimensional chiral tag. 
    If "v2", it appends formal charge, explicit hydrogens, degree, chiral tags, and an 
    Out-Of-Vocabulary (OOV) flag to fully resolve complex ChEMBL chemistries without 
    information loss.

    Args:
        atom (Chem.Atom): An active RDKit atom instance.

    Returns:
        List[float]: A float list representing the node, length matched to `NODE_DIM`.

    Example:
        >>> m = Chem.MolFromSmiles("C")
        >>> feat = atom_features(m.GetAtomWithIdx(0))
    """
    # -------------------------------------------------------------------------------------
    # Node Feature Extraction (v1, v15 Prefix): Process elemental type, hybridization, 
    # aromaticity, and ring membership. If v15 is active, read the chirality tag, append it 
    # as a 3-dimensional one-hot (unspecified, CW, CCW) to the node vector, and return it.
    # -------------------------------------------------------------------------------------
    sym = atom.GetSymbol()                                                                  # Extract the string elemental symbol from the provided RDKit atom object
    feat = [1.0 if sym == k else 0.0 for k in ATOM_TYPES]                                   # Generate the element one-hot against the live vocabulary (all zeros if out of vocabulary)
    if _VERSION in ("v1", "v15"):                                                           # Frozen Stage-3 path; v15 appends only the chiral block below
        hyb = atom.GetHybridization()                                                       # Query RDKit for the atom's current topological hybridization state
        feat += [1.0 if hyb == t else 0.0 for t in _hyb_types()[:3]]                        # Append only SP/SP2/SP3 so the legacy width of 3 is preserved exactly
        feat += [1.0 if atom.GetIsAromatic() else 0.0,                                      # Evaluate if the atom is part of an aromatic system and append as a binary float
                 1.0 if atom.IsInRing() else 0.0]                                           # Evaluate if the atom is contained within any topological ring structure and append as a binary float
        if _VERSION == "v15":                                                               # Append ONLY the chirality channel, the single feature fault R1 identified as missing
            ct = atom.GetChiralTag()                                                        # Read the tetrahedral chirality tag that v1 discards entirely
            feat += [1.0 if ct == t else 0.0 for t in _chiral_types()]                      # Append the 3-dim chiral one-hot, taking v15 from 11 to 14 dimensions
        return feat                                                                         # Return the Stage-3 node vector, optionally extended by the chiral block

    # ----------------------------------------------------------------------------------------
    # Node Feature Extraction (v2 Additions): If v2 is active, append the following to the 
    # node vector: an explicit out-of-vocabulary (OOV) flag, an expanded hybridization 
    # block (S/SP/SP2/SP3/SP3D2), same aromaticity and ring membership as v1, a formal charge
    # block encoding positive/negative/neutral buckets, a normalized explicit hydrogen count, 
    # a normalized explicit heavy-atom degree, an the same as in v15 chirality block.
    # ----------------------------------------------------------------------------------------
    feat += [0.0 if sym in ATOM_TYPES else 1.0]                                             # Append an explicit out-of-vocabulary flag so "unknown element" is distinguishable from padding
    hyb = atom.GetHybridization()                                                           # Query RDKit for the atom's current topological hybridization state
    feat += [1.0 if hyb == t else 0.0 for t in _hyb_types()]                                # Append the widened 5-dim hybridisation one-hot covering SP through SP3D2
    feat += [1.0 if atom.GetIsAromatic() else 0.0,                                          # Evaluate if the atom is part of an aromatic system and append as a binary float
             1.0 if atom.IsInRing() else 0.0]                                               # Evaluate if the atom is contained within any topological ring structure and append as a binary float
    fc = atom.GetFormalCharge()                                                             # Read the integer formal charge, which v1 discarded entirely (so ionised and neutral forms collided)
    feat += [1.0 if fc < 0 else 0.0,                                                        # Encode the negative-charge bucket, covering carboxylates, phosphates and tetrazoles
             1.0 if fc == 0 else 0.0,                                                       # Encode the neutral bucket, which is the overwhelming majority case
             1.0 if fc > 0 else 0.0]                                                        # Encode the positive-charge bucket, covering protonated amines and quaternary nitrogens
    feat += [atom.GetTotalNumHs() / 4.0]                                                    # Append the explicit hydrogen count, scaled by 4 so the channel sits in roughly [0, 1] like the one-hots
    feat += [atom.GetDegree() / 4.0]                                                        # Append the heavy-atom degree, scaled by 4 for the same reason; distinguishes branch points from chain atoms
    ct = atom.GetChiralTag()                                                                # Read the tetrahedral chirality tag: THE channel whose absence collapsed enantiomers under v1
    feat += [1.0 if ct == t else 0.0 for t in _chiral_types()]                              # Append the 3-dim chiral one-hot over unspecified / clockwise / counter-clockwise
    return feat                                                                             # Return the fully constructed 26-dimensional Stage-4 node vector


def bond_features(bond) -> List[float]:
    """
    Generates the edge feature vector for a single RDKit bond.

    How it works:
    Under v1, maps the bond type to a 4-dimensional one-hot array. Under v15, it adds a 
    3-dimensional bond stereo array. Under v2, it adds conjugation and ring-membership 
    flags along with the 3-dimensional stereo geometry array. This prevents cis/trans 
    double-bond isomers from resulting in mathematically identical graphs.

    Args:
        bond (Chem.Bond): An active RDKit bond instance.

    Returns:
        List[float]: A float list representing the edge, length matched to `EDGE_DIM`.

    Example:
        >>> bond_features(mol.GetBondWithIdx(0))
    """
    # -------------------------------------------------------------------------------------
    # Edge Feature Extraction: First add the bond type as a 4-dimensional one-hot 
    # (SINGLE/DOUBLE/TRIPLE/AROMATIC) to the edge vector, and if v1 is active, return it.
    # If v15 is active, also append the double-bond geometry channel (that v1 discards) as 
    # a 3-dimensional one-hot, encoding the undefined geometry, Z (cis) and E (trans) cases
    # respectively and return the node vector. If v2 is active, append a conjugation flag 
    # tracking whether the bond is part of a conjugated system, a ring-membership flag 
    # so that ring bonds are distunguishable from acyclic bonds of the same order, and the
    # same stereo geometry block as v15.
    # -------------------------------------------------------------------------------------
    bt = bond.GetBondType()                                                                 # Extract the specific RDKit bond type object from the provided graph connection
    from rdkit.Chem import BondType as B                                                    # Import the BondType enum locally to map the bond type into discrete comparative categories
    feat = [1.0 if bt == t else 0.0 for t in (B.SINGLE, B.DOUBLE, B.TRIPLE, B.AROMATIC)]    # Map the bond type against SINGLE/DOUBLE/TRIPLE/AROMATIC, producing the shared 4-dim prefix
    if _VERSION in ("v1", "v15"):                                                           # Frozen Stage-3 edge path; v15 appends only bond stereo
        if _VERSION == "v15":                                                               # Append ONLY the double-bond geometry channel that v1 discards
            from rdkit.Chem.rdchem import BondStereo as S                                   # Late-bound enum import, consistent with the rest of this module
            st = bond.GetStereo()                                                           # Read the E/Z descriptor RDKit assigned to this bond
            feat += [1.0 if st == S.STEREONONE else 0.0,                                    # Encode undefined geometry
                     1.0 if st == S.STEREOZ else 0.0,                                       # Encode Z (cis)
                     1.0 if st == S.STEREOE else 0.0]                                       # Encode E (trans)
        return feat                                                                         # Return the Stage-3 edge vector, optionally extended by the stereo block

    # -------------------------------------------------------------------------------------
    # Edge Feature Extraction (v2 Extensions)
    # Add conjugation, ring topology, and precise geometrical arrangements.
    # -------------------------------------------------------------------------------------
    from rdkit.Chem.rdchem import BondStereo as S                                           # Import the BondStereo enum locally, consistent with the other late-bound RDKit enums
    feat += [1.0 if bond.GetIsConjugated() else 0.0,                                        # Append a conjugation flag, which carries planarity and delocalisation information v1 discarded
             1.0 if bond.IsInRing() else 0.0]                                               # Append a ring-membership flag so ring bonds are distinguishable from acyclic bonds of the same order
    st = bond.GetStereo()                                                                   # Read the double-bond stereochemistry descriptor assigned by RDKit
    feat += [1.0 if st == S.STEREONONE else 0.0,                                            # Encode "no defined geometry", the default for single bonds and undefined double bonds
             1.0 if st == S.STEREOZ else 0.0,                                               # Encode Z (cis) geometry
             1.0 if st == S.STEREOE else 0.0]                                               # Encode E (trans) geometry
    return feat                                                                             # Return the fully constructed 9-dimensional Stage-4 edge vector


def mol_to_graph(mol) -> Optional[Tuple[list, list, list]]:
    """
    Deconstructs an RDKit Mol object into raw Python lists of nodes, edges, and connectivity.

    How it works:
    Iterates over all atoms to compute the node feature matrix. Iterates over all bonds to 
    compute bidirectional edge index pairs (since PyG handles undirected graphs symmetrically) 
    and edge features. 

    Note: Under v2, stereochemistry must be assigned *before* passing the molecule here, 
    otherwise RDKit will report unspecified geometry, effectively degrading to a v1 state.

    Args:
        mol (Chem.Mol): The target RDKit molecule.

    Returns:
        Optional[Tuple[list, list, list]]: A tuple containing (node_features, 
        edge_index_pairs, edge_features), or None if the molecule is empty.

    Example:
        >>> mol_to_graph(Chem.MolFromSmiles("CCO"))                # doctest: +SKIP
    """
    # -------------------------------------------------------------------------------------
    # Python Graph Topology Construction: Deconstruct the RDKit object into primitive lists
    # of node, edge, and routing data, returned respectively as a (x, rows, attr) tuple.
    # -------------------------------------------------------------------------------------
    if mol is None or mol.GetNumAtoms() == 0:                                               # Check if the parsed molecule is chemically invalid or strictly empty (0 atoms)
        return None                                                                         # Return None to gracefully signal an empty or broken molecular graph preventing feature crashes
    x = [atom_features(a) for a in mol.GetAtoms()]                                          # Iterate sequentially over all atoms, generating the node feature list for each to form the matrix 'x'
    rows, attr = [], []                                                                     # Initialize empty lists to dynamically store the raw directional edge indices and edge feature attributes
    for b in mol.GetBonds():                                                                # Iterate sequentially through all defined RDKit bonds existing in the global molecule
        s, e = b.GetBeginAtomIdx(), b.GetEndAtomIdx()                                       # Unpack the integer indices representing the abstract source and destination atoms of the current bond
        f = bond_features(b)                                                                # Generate the one-hot edge feature list evaluating this specific connection
        rows.append([s, e]); attr.append(f)                                                 # Append the forward directional index pair [source, dest] and its corresponding feature list
        rows.append([e, s]); attr.append(f)                                                 # Append the reverse directional index pair [dest, source] and identical features forcing an undirected graph representation
    return x, rows, attr                                                                    # Return the finalized primitive tuple containing node features, edge coordinate pairs, and edge attributes


def smiles_to_graph(smi: str):
    """
    Parses a SMILES sequence and directly featurizes it into a raw Python graph tuple.

    How it works:
    Converts the sequence into an RDKit Mol. Critically for Stage-4 (v2), it explicitly 
    forces RDKit to perceive and assign stereochemistry (`cleanIt=True`, `force=True`) 
    before delegating to `mol_to_graph`. This ensures chiral tags implicitly present in 
    the SMILES are fully surfaced for feature extraction.

    Args:
        smi (str): The chemical sequence string.

    Returns:
        Optional[Tuple[list, list, list]]: The graph tuple, or None on parsing failure.

    Example:
        >>> smiles_to_graph("CCO")                # doctest: +SKIP
    """
    # -------------------------------------------------------------------------------------
    # String to Graph Integration: Parse the SMILES string into an RDKit object, and if v2 
    # is live, explicitly force RDKit to perceive and assign stereochemistry to the object,
    # so that chiral tags and bond stereo v2 channels are occupied. Pass the object to the 
    # graph featurizer, returning its output or None on parse failure.
    # -------------------------------------------------------------------------------------
    mol = Chem.MolFromSmiles(smi)                                                           # Parse the raw SMILES string into an RDKit Mol object, yielding None on invalid topology
    if mol is not None and _VERSION == "v2":                                                # Only perform the stereo perception pass when a valid molecule exists and v2 channels are live
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)                           # Force RDKit to (re)perceive chiral tags and bond stereo so the v2 channels are actually populated
    return mol_to_graph(mol)                                                                # Pass the stereo-annotated molecule to the graph featurizer, returning its output or None on parse failure


def to_data(mol, y: Optional[float] = None):
    """
    Converts an RDKit Mol into a tightly formatted `torch_geometric.data.Data` object.

    How it works:
    Invokes `mol_to_graph` and casts the returned primitive Python lists into properly 
    typed PyTorch tensors (`float32` for features, `long` for indices). Elegantly handles 
    isolated single-atom graphs by generating explicitly empty bounding tensors. Optionally 
    binds a scalar training label `y` to the payload.

    Args:
        mol (Chem.Mol): The input RDKit molecule.
        y (Optional[float], optional): A scalar training label. Defaults to None.

    Returns:
        Optional[torch_geometric.data.Data]: The PyG Data container, or None.

    Example:
        >>> to_data(Chem.MolFromSmiles("CCO"), y=0.4)                # doctest: +SKIP
    """
    # ---------------------------------------------------------------------------------------
    # PyTorch Tensor Casting: Convert the RDKit object through the "mol_to_graph" function 
    # into a raw Python feature tuple, then cast it into a PyTorch Data object, and if the
    # primary featurization process succeeded, unpack the tuple into node features, edge 
    # index pairs, and edge attributes. Then, convert the raw Python lists into PyTorch 
    # tensors and pack them into a PyTorch Data object. If there is an external scalar target 
    # value, attach it to the PyG Data container, and return the container in any case.
    # ---------------------------------------------------------------------------------------
    import torch                                                                            # Import PyTorch locally to avoid requiring it merely to load the surrounding script module in pure data pipelines
    from torch_geometric.data import Data                                                   # Import the PyG Data structure locally for standardized graph packaging
    g = mol_to_graph(mol)                                                                   # Convert the RDKit Mol object into raw python feature lists using the internal primary parser
    if g is None:                                                                           # Check if the primary featurization process failed (e.g., due to an empty molecule)
        return None                                                                         # Propagate the failure upward by returning None, bypassing all tensor allocations
    x, rows, attr = g                                                                       # Unpack the successfully computed sequence of node features, edge index pairs, and edge attributes
    
    if len(rows) == 0:                                                                      # Check for the edge case where the molecule consists of a single atom without any bonds
        edge_index = torch.empty((2, 0), dtype=torch.long)                                  # Instantiate an explicitly empty 2D coordinate tensor for the nonexistent edges mapped in long integers
        edge_attr = torch.empty((0, EDGE_DIM), dtype=torch.float32)                         # Instantiate an explicitly empty feature matrix representing 0 edges spanning the live EDGE_DIM features
    else:                                                                                   # Handle standard multi-atomic molecules that contain at least one valid bond
        edge_index = torch.tensor(rows, dtype=torch.long).t().contiguous()                  # Convert the list of [src, dst] pairs to a transposed, contiguous [2, num_edges] PyTorch long integer tensor
        edge_attr = torch.tensor(attr, dtype=torch.float32)                                 # Convert the raw list of edge features into a dense, properly shaped PyTorch float32 attribute tensor
    
    data = Data(x=torch.tensor(x, dtype=torch.float32),                                     # Wrap the compiled node feature arrays into a dense float32 tensor mapped to 'x' inside the PyG Data container
                edge_index=edge_index, edge_attr=edge_attr)                                 # Attach the correctly formatted continuous edge index coordinates and edge attributes to complete the base Data object
    
    if y is not None:                                                                       # Check if an external scalar target value (e.g., affinity regression label) was provided by the user
        data.y = torch.tensor([float(y)], dtype=torch.float32)                              # Wrap the scalar label into a strictly sized 1D float32 tensor and assign it securely to the Data object's 'y' attribute
    return data                                                                             # Return the fully constructed PyTorch Geometric Data instance ready for batching and neural inference


def batch_from_mols(mols):
    """
    Transforms a list of RDKit Mols into a unified, disconnected PyTorch Geometric `Batch`.

    How it works:
    Applies `to_data` sequentially to a list of molecules. It actively tracks which 
    molecules successfully translated into PyG graphs using a boolean `keep_mask`. It 
    then compresses all surviving molecular graphs into a single `Batch` object for 
    parallel neural processing.

    Args:
        mols (List[Chem.Mol]): A list of active RDKit molecule instances.

    Returns:
        Tuple[Optional[torch_geometric.data.Batch], List[bool]]: The compiled PyG Batch 
        (or None if all failed), and the boolean masking array tracking survivorship.

    Example:
        >>> batch_from_mols([Chem.MolFromSmiles("CCO")])                # doctest: +SKIP
    """
    # -------------------------------------------------------------------------------------
    # PyG Batch Aggregation: For every molecule in the input list, attempt to convert it
    # through the "to_data" function into a PyTorch Geometric Data object, and append it to
    # the master list of valid Data objects. If any of the featurization processes fail,
    # append None to the master list instead. Then, if there are any valid Data objects, 
    # aggregate them all into a single disconnected PyTorch Geometric Batch object.
    # -------------------------------------------------------------------------------------
    import torch                                                                            # Import PyTorch locally for executing deep batch tensor operations
    from torch_geometric.data import Batch                                                  # Import the PyG Batch object locally to consolidate multiple graphs into a single disconnected topology array
    datas, keep = [], []                                                                    # Initialize an empty list for valid Data objects alongside a boolean mask tracking which specific molecules survived
    for m in mols:                                                                          # Iterate sequentially over every RDKit molecule passed in the aggregated input list
        d = to_data(m)                                                                      # Attempt to reliably convert the individual RDKit molecule into a PyTorch Geometric Data object
        keep.append(d is not None)                                                          # Append True to the ongoing keep mask if featurization succeeded without error, otherwise append False
        if d is not None:                                                                   # Check if the generated PyG Data object is chemically sound and structurally valid
            datas.append(d)                                                                 # Add the correctly formatted PyG Data object to the master batch accumulation list
    if not datas:                                                                           # Check if the ultimate accumulation list is completely empty (i.e., every single molecule failed featurization)
        return None, keep                                                                   # Return None in place of a fully structured batch, alongside the fully populated boolean failure mask
    return Batch.from_data_list(datas), keep                                                # Merge the individual valid graphs into one monolithic memory-efficient PyG Batch object and return alongside the tracking mask