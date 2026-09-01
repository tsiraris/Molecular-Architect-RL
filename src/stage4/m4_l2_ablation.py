"""
==============================================================================
Stage-4 M4 β€” Boltz-2 Receptor-Dependence Ablation (Limitation L2: Memorization)
==============================================================================

Role in the Pipeline:
This module directly addresses Limitation L2. In Stage 3, Boltz-2 achieved a strong 
affinity correlation (rho = -0.722) against measured ChEMBL pChEMBL values. However, 
because Boltz-2 was trained on ChEMBL/BindingDB, this high correlation might merely 
reflect ligand-side memorization (recognizing the 2D ligand graph) rather than genuine, 
structure-based thermodynamic prediction using the receptor.

Following the protocol established by Bret, Sindt & Rognan (J. Chem. Inf. Model. 2026), 
this script performs a controlled ablation of the RECEPTOR sequence while holding the 
ligands constant. 

Ablation Arms:
    Arm A (Wildtype) : The true KRAS G12C sequence (Baseline Stage-3 condition).
    Arm B (Mutant)   : G12C -> G12D mutation (Removes covalent handle, reshapes pocket).
    Arm C (Shuffled) : Residue-shuffled KRAS (Preserves exact amino-acid composition but 
                       destroys structural/sequence information. The primary control).
    Arm D (Decoy)    : An entirely unrelated protein sequence (Optional).

Pre-Registered Thresholds & Verdicts:
We measure the drop in absolute Spearman correlation (|rho_A| - |rho_C|) between the 
wildtype and shuffled arms.
    - Delta >= 0.30       -> PASS: Boltz-2 genuinely uses the receptor structure.
    - 0.10 <= Delta < 0.30 -> WEAK: Partial dependence. Orthogonal physics triangulation mandatory.
    - Delta < 0.10        -> FAIL: Receptor-independent. Boltz-2 is merely a ligand prior.

CLI Usage:
    python -m stage4.m4_l2_ablation --base_csv data/kras/chembl_kras.csv \\
        --fasta data/kras/kras_g12c.fasta --msa artifacts/msa/kras_g12c.a3m \\
        --n_ref 30 --workdir artifacts/stage4/m4_l2 \\
        --out artifacts/stage4/m4_l2_ablation.json
"""

# -----------------------------------------------------------------------------------------
# Semantic Group: Global Imports & Path Configuration
# Standard libraries for CLI parsing, JSON I/O, subprocess execution, and RNG, followed by 
# data science libraries (NumPy, Pandas, SciPy) for stratified sampling and correlation math.
# -----------------------------------------------------------------------------------------
import argparse                                                                             # Import standard library parser to expose this ablation suite as a configurable CLI tool
import json                                                                                 # Import standard library JSON writer to serialize the machine-readable evaluation artifacts
import random                                                                               # Import standard library RNG to perform the deterministic, composition-preserving sequence shuffle
import subprocess                                                                           # Import standard library process spawner to invoke the external Boltz-2 prediction engine
import sys                                                                                  # Import standard library sys module to manipulate the Python path preventing terminal import faults (E2)
from pathlib import Path                                                                    # Import Pathlib for robust, object-oriented filesystem path manipulation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))                                # Dynamically inject the src/ directory into the python path to ensure cross-module imports resolve (fault E2)

import numpy as np                                                                          # Import NumPy to handle numerical array generation for stratified sampling indices
import pandas as pd                                                                         # Import Pandas to load, sort, and slice the experimental ChEMBL reference datasets
from scipy.stats import spearmanr                                                           # Import the Spearman rank-correlation routine, which serves as the core decision statistic

PASS_DELTA = 0.30                                                                           # Pre-registered threshold: A correlation magnitude drop >= 0.30 conclusively proves receptor dependence
WEAK_DELTA = 0.10                                                                           # Pre-registered threshold: A correlation magnitude drop < 0.10 proves complete receptor independence


def _read_fasta_seq(path: str) -> str:
    """
    Reads a single-record FASTA file, extracting only the raw amino-acid sequence.

    How it works:
    Loads the entire text file into memory, splits it by lines, and concatenates all lines 
    that are not blank and do not start with the FASTA header character ('>').

    Args:
        path (str): Filesystem path to the FASTA file.

    Returns:
        str: The contiguous, cleaned amino-acid sequence string.
    """
    # -------------------------------------------------------------------------------------
    # FASTA Parsing: Read the FASTA file, split it into lines, strip whitespace, and join
    # the sequence segments into a single string.
    # -------------------------------------------------------------------------------------
    lines = Path(path).read_text().splitlines()                                             # Read the target FASTA file into memory and split it into an iterable list of lines
    return "".join(l.strip() for l in lines if l and not l.startswith(">"))                 # Strip whitespace and concatenate all lines that are not empty and do not contain a FASTA header


def _make_arms(seq: str, mutate_pos: int, mutate_to: str, seed: int, decoy: str = None):
    """
    Generates the targeted receptor sequence variants for all ablation arms.

    How it works:
    - Arm A (Wildtype): Retains the original sequence.
    - Arm B (Mutant): Modifies a specific 1-indexed position to a new residue.
    - Arm C (Shuffled): Uses a seeded RNG to permute the wildtype sequence in place, 
      perfectly preserving the amino-acid ratio while destroying structural motifs.
    - Arm D (Decoy): Adopts an optional, entirely unrelated sequence.

    Args:
        seq (str): The baseline wildtype sequence.
        mutate_pos (int): The 1-indexed biological sequence position to mutate.
        mutate_to (str): The single-letter code for the replacement residue.
        seed (int): The RNG seed to guarantee reproducible sequence shuffling.
        decoy (str, optional): An unrelated protein sequence. Defaults to None.

    Returns:
        dict: A mapping of string arm names to their corresponding string sequences.
    """
    # -------------------------------------------------------------------------------------
    # Ablation Arm Construction: Store the unmodified sequence as the baseline "wildtype"
    # arm, then generate the mutant by applying a specific point mutation (G12C -> G12D), 
    # the shuffled by randomly shuffling the wildtype sequence, and optionally the decoy by
    # adopting an entirely unrelated sequence.
    # -------------------------------------------------------------------------------------
    arms = {"wildtype": seq}                                                                # Arm A: Store the unmodified wildtype target sequence to establish the baseline Stage-3 condition
    if 1 <= mutate_pos <= len(seq):                                                         # Ensure the requested mutation index is mathematically valid within the sequence boundaries
        mutated = list(seq)                                                                 # Cast the immutable python string into a mutable list of characters to enable positional replacement
        mutated[mutate_pos - 1] = mutate_to                                                 # Apply the specific point mutation, shifting from 1-indexed biology to 0-indexed computer science
        arms["mutant"] = "".join(mutated)                                                   # Arm B: Reassemble the mutated character list back into a string and store it (e.g., G12C -> G12D)
    rng = random.Random(seed)                                                               # Instantiate an isolated, seeded Random Number Generator to ensure exact byte-reproducibility across runs
    shuffled = list(seq)                                                                    # Create a fresh mutable copy of the wildtype sequence residues intended for randomized permutation
    rng.shuffle(shuffled)                                                                   # Permute the residues in-place, mathematically destroying structure while perfectly conserving atomic composition
    arms["shuffled"] = "".join(shuffled)                                                    # Arm C: Reassemble and store the shuffled sequence to act as the primary decisive control arm
    if decoy:                                                                               # Check if the operator explicitly supplied an unrelated decoy protein sequence via the CLI
        arms["decoy"] = decoy                                                               # Arm D: Store the decoy sequence, representing the absolute strongest form of target exchange
    return arms                                                                             # Return the fully constructed dictionary containing all defined ablation sequence arms


def _write_yaml(out_yaml: Path, seq: str, smiles: str, msa_path: str = None) -> Path:
    """
    Writes a formatted Boltz-2 input YAML to evaluate affinity for a specific sequence/ligand pair.

    How it works:
    Constructs a YAML document strictly adhering to Boltz-2 schema requirements. it addresses Stage-3 fault E5 by ensuring the `msa:` key is positioned as the immediate 
    sibling of the `sequence:` key. 

    Important Architecture Note:
    The exact same wildtype MSA is reused across ALL ablation arms. By holding the evolutionary 
    covariance matrix (MSA) constant and altering only the 1D sequence, this test sharply 
    isolates the model's reliance on the receptor sequence channel specifically.

    Args:
        out_yaml (Path): The target filepath for the generated YAML.
        seq (str): The amino-acid sequence for the current ablation arm.
        smiles (str): The SMILES string of the ligand to evaluate.
        msa_path (str, optional): The path to the cached wildtype .a3m alignment.

    Returns:
        Path: The absolute path to the successfully written YAML file.
    """
    # -------------------------------------------------------------------------------------
    # Boltz-2 YAML Generation: Generate the parent directory structure for the YAML file,
    # and construct and return the YAML document strictly adhering to Boltz-2 schema 
    # requirements. If a valid MSA path is provided, inject it into the YAML file at the 
    # correct location (i.e., as the immediate sibling of the `sequence:` key).
    # -------------------------------------------------------------------------------------
    out_yaml.parent.mkdir(parents=True, exist_ok=True)                                      # Robustly generate the parent directory structure for the YAML file if it does not already exist
    lines = ["version: 1", "sequences:",                                                    # Initialize the YAML string array with the mandatory schema version and sequence block header
             "  - protein:", "      id: A", f"      sequence: {seq}"]                       # Define the primary protein entity, assign it chain A, and inject the arm-specific amino-acid sequence
    if msa_path == "empty":                                                                 # Check for the explicit sentinel value designed to force Boltz-2 into single-sequence fallback mode
        lines.append("      msa: empty")                                                    # Inject the literal 'empty' token, intentionally starving the model of evolutionary covariance data
    elif msa_path:                                                                          # Evaluate if a legitimate filepath to a cached Multiple Sequence Alignment was provided
        lines.append(f"      msa: {msa_path}")                                              # Inject the MSA path directly adjacent to the sequence key to resolve parsing fault E5
    lines += ["  - ligand:", "      id: L", f"      smiles: '{smiles}'",                    # Define the non-polymer ligand entity, assign it chain L, and inject the quoted SMILES string
              "properties:", "  - affinity:", "      binder: L"]                            # Append the properties block demanding an affinity regression prediction explicitly targeting the ligand
    out_yaml.write_text("\n".join(lines) + "\n")                                            # Join the assembled YAML lines with newlines, append a trailing break, and write to disk
    return out_yaml                                                                         # Return the path object to allow the orchestrator to track the generated input files


def _run_boltz(input_dir: Path, out_dir: Path, no_kernels: bool = True) -> None:
    """
    Executes the Boltz-2 command-line interface over a directory of YAML inputs.

    How it works:
    Operates in directory-batch mode, pointing Boltz-2 to a folder containing all YAML input
    files at once, to amortize the heavy cost of loading model weights into VRAM once for 
    each ligand. By operating in batch mode, it loads the heavy weights into the GPU exactly
    once ("amortizing" the cost), scores the entire batch, and then exits. It generates 1 
    diffusion sample per ligand (as we are measuring affinity score, not sampling poses). By 
    default, it passes `--no_kernels` to disable fused Triton triangle kernels (specific math 
    operations used to calculate the triangular spatial relationships between amino acids), 
    and instead fall back to standard, pre-compiled PyTorch math. It runs slightly slower, but
    completely bypasses the catastrophic cloud container crash (diagnosed in Stage 4 as Fault E6).

    Args:
        input_dir (Path): Directory containing the generated YAMLs for the current arm.
        out_dir (Path): Destination directory for Boltz-2 predictions and JSONs.
        no_kernels (bool, optional): Whether to disable Triton kernels. Defaults to True.

    Raises:
        RuntimeError: If the Boltz-2 subprocess exits with a non-zero status.
    """
    # -------------------------------------------------------------------------------------
    # Boltz-2 Subprocess Invocation: Assemble the CLI command list to invoke the Boltz-2 
    # prediction mode against the target input directory, limiting diffusion to 1 sample, 
    # and allocating 4 CPU threads to the dataloader. If the `no_kernels` flag was set, 
    # disable fused triangle kernels to sidestep container CUDA linkage failures (Fault E6).
    # Execute the subprocess synchronously, capturing both stdout and stderr text streams 
    # for analysis, and raise a RuntimeError if the process exits with a non-zero status.
    # -------------------------------------------------------------------------------------
    cmd = ["boltz", "predict", str(input_dir), "--out_dir", str(out_dir),                   # Assemble the CLI base command invoking Boltz-2 prediction mode against the target input directory
           "--diffusion_samples", "1", "--output_format", "pdb",                            # Limit diffusion to 1 sample (we only need the affinity scalar) and set output to standard PDB
           "--num_workers", "4"]                                                            # Allocate 4 CPU threads to the dataloader to accelerate I/O bottlenecks without altering prediction math
    if no_kernels:                                                                          # Evaluate whether the Triton kernel disabling workaround was requested
        cmd.append("--no_kernels")                                                          # Append the flag to disable fused triangle kernels, sidestepping container CUDA linkage failures (fault E6)
    print(f"  [boltz] {' '.join(cmd)}")                                                     # Print the fully assembled CLI command to stdout to allow manual reproduction and debugging
    proc = subprocess.run(cmd, capture_output=True, text=True)                              # Execute the subprocess synchronously, capturing both stdout and stderr text streams for analysis
    if proc.returncode != 0:                                                                # Strictly evaluate the process return code to explicitly catch execution crashes (Stage-3 fault B1)
        raise RuntimeError(f"boltz predict failed (rc={proc.returncode})\n"                 # Raise a highly visible RuntimeError containing the exact failure code
                           f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}")  # Append the final 2000 characters of the output streams where Boltz-2 prints its actual stack traces


def _collect_affinities(out_dir: Path) -> dict:
    """
    Recursively scans the Boltz-2 output directory to harvest predicted affinity values.

    How it works:
    Searches for `affinity*.json` files. Parses each JSON and extracts the 
    `affinity_pred_value`. 
    
    Important Sign Note:
    The Boltz-2 regression head outputs log10(IC50 / uM). On this scale, a lower numerical 
    value represents stronger thermodynamic binding. Therefore, a mathematically correct 
    correlation against experimental pChEMBL (where higher is stronger) must be negative.

    Args:
        out_dir (Path): The root output directory for the current ablation arm.

    Returns:
        dict: A mapping of ligand IDs to their float `affinity_pred_value`.
    """
    # ---------------------------------------------------------------------------------------
    # Output Harvesting: Recursively search the entire output directory tree for any JSON 
    # files generated by the affinity head. For each discovered file, parse the JSON and 
    # extract the affinity value. Returns a dictionary mapping ligand IDs to their predicted
    # affinity values.
    # ---------------------------------------------------------------------------------------
    found = {}                                                                              # Initialize an empty dictionary to map the extracted affinity values to their specific ligand IDs
    for jf in out_dir.rglob("affinity*.json"):                                              # Recursively search the entire output directory tree for any JSON files generated by the affinity head
        try:                                                                                # Isolate the JSON parsing logic inside a try block so a single corrupted file does not crash the script
            payload = json.loads(jf.read_text())                                            # Read the text contents of the discovered JSON file and parse it into a standard Python dictionary
        except json.JSONDecodeError:                                                        # Explicitly catch only JSON decoding failures, preventing the masking of deeper algorithmic errors
            print(f"  [warn] unreadable affinity json: {jf}")                               # Print a localized warning notifying the operator of the specific corrupted file
            continue                                                                        # Skip this corrupted file and continue harvesting the remaining results for the arm
        value = payload.get("affinity_pred_value")                                          # Attempt to extract the predicted regression scalar representing log10(IC50 / uM)
        if value is None:                                                                   # Verify that the affinity head actually successfully produced a regression value
            continue                                                                        # Skip the file entirely; missing values must never be artificially imputed as zero
        ligand_id = jf.parent.name.replace("boltz_results_", "")                            # Extract the raw ligand identifier by stripping the default prefix from the parent folder name
        found[ligand_id] = float(value)                                                     # Cast the extracted regression scalar to a float and store it under the respective ligand ID
    return found                                                                            # Return the complete dictionary mapping of all harvested affinity predictions


def main():
    """
    CLI entry point: Orchestrates the entire M4 Ablation pipeline.

    How it works:
    1. Stratifies the provided ChEMBL dataset to select `n_ref` molecules evenly spaced 
       across the biological potency range.
    2. Constructs the sequence for each ablation arm (Wildtype, Mutant, Shuffled, Decoy).
    3. Writes the batch of YAML files and executes Boltz-2 for each arm sequentially.
    4. Collects the predicted affinities and computes the Spearman rank correlation against 
       the true pChEMBL labels.
    5. Applies the pre-registered decision thresholds to the Ξ”|rho| between the Wildtype 
       and Shuffled arms to determine if the model is genuinely receptor-dependent.
    6. Outputs a comprehensive JSON verdict artifact and a per-molecule CSV summary.

    Args:
        None. Configuration is taken from the command line.

    Returns:
        None. The side effect is the per-arm JSON verdict and its per-molecule table.

    Example:
        >>> main()                                                       # doctest: +SKIP
    """
    # -------------------------------------------------------------------------------------
    # Argument Parsing & CLI Configuration
    # -------------------------------------------------------------------------------------
    ap = argparse.ArgumentParser(description="Stage-4 M4: Boltz-2 receptor-dependence ablation")    # Instantiate the CLI parser and define the high-level description for the help menu
    ap.add_argument("--base_csv", required=True, help="ChEMBL CSV with measured pChEMBL")           # Define the mandatory argument targeting the experimental ground-truth dataset
    ap.add_argument("--fasta", required=True, help="Wildtype target FASTA (KRAS G12C)")             # Define the mandatory argument targeting the foundational wildtype protein sequence
    ap.add_argument("--msa", default=None, help="Cached .a3m alignment reused across ALL arms")     # Define the optional argument for the precomputed wildtype Multiple Sequence Alignment
    ap.add_argument("--decoy_fasta", default=None, help="Optional unrelated protein for arm D")     # Define the optional argument for injecting an unrelated decoy sequence
    ap.add_argument("--n_ref", type=int, default=30, help="Molecules per arm (runtime ~104 s each)")  # Define the subsampling limit to constrain overall computational runtime
    ap.add_argument("--mutate_pos", type=int, default=12, help="1-indexed residue to mutate")       # Define the 1-indexed biological position to target for the mutant arm (e.g., codon 12)
    ap.add_argument("--mutate_to", default="D", help="Replacement residue (G12C -> G12D)")          # Define the single-letter replacement amino acid for the mutant arm
    ap.add_argument("--smiles_col", default="smiles", help="Name of the SMILES column")             # Define the dynamic column header name containing the 1D chemical sequences
    ap.add_argument("--label_col", default="pchembl", help="Name of the measured label column")     # Define the dynamic column header name containing the experimental potency labels
    ap.add_argument("--seed", type=int, default=0, help="Seed for sampling and the shuffle")        # Define the universal RNG seed regulating both data stratification and sequence shuffling
    ap.add_argument("--workdir", default="artifacts/stage4/m4_l2", help="Scratch directory")        # Define the temporary scratch directory to house the heavy Boltz-2 I/O operations
    ap.add_argument("--out", default="artifacts/stage4/m4_l2_ablation.json", help="JSON artifact")  # Define the final destination filepath for the machine-readable evaluation payload
    args = ap.parse_args()                                                                          # Parse the supplied CLI arguments into an accessible python namespace

    # ---------------------------------------------------------------------------------------
    # Reference Set Stratification: Loads the experimental dataset, sorts it by potency, and
    # select an evenly distributed subset of molecules spanning the entire potency range.
    # ---------------------------------------------------------------------------------------
    df = pd.read_csv(args.base_csv)[[args.smiles_col, args.label_col]].dropna()             # Load the CSV, slice it to retain only the essential sequence and label columns, and drop nulls
    df = df.sort_values(args.label_col).reset_index(drop=True)                              # Sort the entire dataframe by measured potency to prepare for evenly spaced linear sampling
    idx = np.linspace(0, len(df) - 1, num=min(args.n_ref, len(df))).astype(int)             # Generate mathematically evenly spaced integer indices spanning from the weakest to strongest binder
    ref = df.iloc[idx].reset_index(drop=True)                                               # Execute the index slicing to materialize the stratified reference subset utilized identically by all arms
    print(f"[M4] stratified reference set: n={len(ref)} "                                   # Echo the final verified size of the reference subset to the terminal for sanity checking
          f"pChEMBL {ref[args.label_col].min():.2f}..{ref[args.label_col].max():.2f}")      # Echo the minimum and maximum experimental labels spanned to confirm distribution variance

    # -------------------------------------------------------------------------------------
    # Arm Construction & Batch Execution: Build the wildtype, mutant, shuffled, and decoy 
    # sequences, write the YAML files for each, and run the Boltz-2 model for prediction 
    # for each. Then, extract the predicted affinities, pair them with the experimental 
    # labels, and if there are enough paired molecules (>7), compute Spearman correlations 
    # per arm, record all their metrics, and construct a flat per-molecule debug table
    # containing the arm name, predicted affinity, and experimental pChEMBL affinity.
    # -------------------------------------------------------------------------------------
    seq = _read_fasta_seq(args.fasta)                                                       # Ingest the foundational wildtype target sequence from the specified FASTA file
    decoy = _read_fasta_seq(args.decoy_fasta) if args.decoy_fasta else None                 # Conditionally ingest the unrelated decoy sequence if the operator requested Arm D
    arms = _make_arms(seq, args.mutate_pos, args.mutate_to, args.seed, decoy)               # Generate the comprehensive dictionary of all sequence variants mapped by arm name
    workdir = Path(args.workdir)                                                            # Wrap the scratch directory path in a Pathlib object for robust child directory generation
    results, per_arm_rows = {}, []                                                          # Initialize accumulators for the high-level correlation metrics and the flat per-molecule debug table

    for arm_name, arm_seq in arms.items():                                                  # Iterate sequentially over every generated ablation arm variant
        in_dir = workdir / arm_name / "inputs"                                              # Define the specific input subdirectory destined to hold this arm's YAML configurations
        out_dir = workdir / arm_name / "outputs"                                            # Define the specific output subdirectory destined to receive this arm's Boltz-2 predictions
        in_dir.mkdir(parents=True, exist_ok=True)                                           # Robustly generate the input directory structure on the filesystem
        for i, smi in enumerate(ref[args.smiles_col]):                                      # Iterate synchronously over the stratified reference subset of molecules
            _write_yaml(in_dir / f"mol_{i:04d}.yaml", arm_seq, str(smi), args.msa)          # Generate and write the rigidly formatted Boltz-2 input YAML to disk
        print(f"[M4] arm '{arm_name}': {len(ref)} inputs -> {out_dir}")                     # Print a status update to the console tracking the progression of the multi-hour script
        _run_boltz(in_dir, out_dir)                                                         # Trigger the Boltz-2 subprocess to execute batch prediction over the generated input folder

        aff = _collect_affinities(out_dir)                                                  # Recursively traverse the output directory to extract all successfully generated affinity scalars
        paired = [(aff[f"mol_{i:04d}"], float(ref[args.label_col][i]))                      # Pair the model's regression prediction directly alongside the true experimental pChEMBL measurement
                  for i in range(len(ref)) if f"mol_{i:04d}" in aff]                        # Comprehend the list, silently dropping molecules where Boltz-2 failed to generate an output
        if len(paired) < 8:                                                                 # Defensively check if the arm yielded too few valid pairs to compute a statistically meaningful rank correlation
            results[arm_name] = {"n": len(paired), "rho": None,                             # Assign a null correlation to the payload to prevent misinterpretation of noise
                                 "note": "too few successful predictions for a rank correlation"}
            continue                                                                        # Terminate processing for this specific arm and proceed to the next iteration
        pred, true = zip(*paired)                                                           # Unzip the validated tuples into an array of predictions and an array of ground truths
        rho, pval = spearmanr(pred, true)                                                   # Execute the non-parametric Spearman rank correlation algorithm (Note: Negative correlation is CORRECT here)
        results[arm_name] = {"n": len(paired), "rho": round(float(rho), 4),                 # Record the sample size and the raw signed rank correlation rounded for clarity
                             "abs_rho": round(abs(float(rho)), 4),                          # Record the absolute magnitude of the correlation, which directly drives the decision threshold math
                             "p_value": float(pval)}                                        # Record the statistical p-value to provide completeness, though it is excluded from the automated decision
        for p, t in paired:                                                                 # Iterate over the paired metrics to construct the flat per-molecule debugging table
            per_arm_rows.append({"arm": arm_name, "affinity_pred_value": p, "pchembl": t})  # Append a comprehensive row representing the exact prediction vs truth for this arm
        print(f"[M4] arm '{arm_name}': n={len(paired)}  rho={rho:+.4f}")                    # Print the immediately computed arm correlation to the terminal so progress is visible

    # -----------------------------------------------------------------------------------------
    # Verdict Formulation: Extract the absolute correlation for the Wildtype and Shuffled arms,
    # and if none of them is missing, subtract them to calculate the absolute correlation drop.
    # Then, compare the drop to the high-confidence, and if the drop exceeds it, declare PASS.
    # If the drop is less than the high-confidence but higher than the low-confidence, declare
    # WEAK. If the drop is less than the low-confidence, declare FAIL.
    # -----------------------------------------------------------------------------------------
    a = results.get("wildtype", {}).get("abs_rho")                                          # Extract the absolute correlation magnitude achieved by the pristine wildtype sequence
    c = results.get("shuffled", {}).get("abs_rho")                                          # Extract the absolute correlation magnitude achieved by the composition-matched shuffled control
    if a is None or c is None:                                                              # Detect whether a catastrophic failure prevented the generation of the two critical decisive metrics
        verdict, delta, action = "INCOMPLETE", None, (                                      # Override the evaluation logic, declaring the entire ablation experiment officially incomplete
            "Wildtype or shuffled arm produced no usable correlation. Re-run those arms "
            "before interpreting anything; do NOT record a verdict from partial arms.")
    else:                                                                                   # Proceed with threshold evaluation if both foundational metrics successfully generated
        delta = round(a - c, 4)                                                             # Calculate the absolute correlation drop induced by mathematically destroying the receptor sequence
        if delta >= PASS_DELTA:                                                             # Evaluate if the correlation drop definitively breached the high-confidence threshold
            verdict, action = "PASS", (                                                     # Assign the PASS verdict and detail the operational consequence
                "Boltz-2 is genuinely receptor-dependent on this target. The Stage-3 "
                "rho = -0.722 is defensible subject to M3. Proceed with Boltz-2 as the "
                "Stage-5 primary oracle, with L2 downgraded from blocking to disclosed.")
        elif delta >= WEAK_DELTA:                                                           # Evaluate if the correlation drop indicates only partial or weak receptor dependence
            verdict, action = "WEAK", (                                                     # Assign the WEAK verdict and enforce multi-signal triangulation
                "Partial receptor dependence. Boltz-2 must NOT be the sole label source. "
                "Orthogonal-signal triangulation (physics tier + competitive ranking) is "
                "promoted from recommended to mandatory in Stage 5.")
        else:                                                                               # Handle the condition where the model's correlation barely changed despite a destroyed receptor
            verdict, action = "FAIL", (                                                     # Assign the FAIL verdict, classifying the model as a mere ligand prior
                "Boltz-2 affinity is essentially receptor-independent here: rho = -0.722 is "
                "a LIGAND PRIOR, not structure-based prediction. DEMOTE Boltz-2 from oracle "
                "to prior. This is a negative result and it is the most defensible finding "
                "in the project - report it prominently rather than burying it.")

    # -------------------------------------------------------------------------------------
    # Payload Construction & Artifact Export: Assemble the machine-readable dictionary
    # encapsulating the entire experiment including the per-arm results, the absolute drop,
    # and the verdict, and export it to a JSON file.
    # -------------------------------------------------------------------------------------
    payload = {                                                                             
        "limitation": "L2_boltz2_memorisation",                                             # Hardcode the specific algorithmic limitation evaluated by this script
        "protocol": "Bret, Sindt & Rognan, J. Chem. Inf. Model. 2026, 66(3):1511-1521",     # Formally cite the peer-reviewed methodology this script implements
        "n_ref_requested": int(args.n_ref),                                                 # Log the initial requested subset size to ensure complete methodological transparency
        "msa_shared_across_arms": bool(args.msa),                                           # Log the boolean confirming the strict isolation of the 1D sequence channel via shared MSA
        "arms": results,                                                                    # Embed the detailed per-arm statistical results mapping
        "delta_abs_rho_wildtype_minus_shuffled": delta,                                     # Isolate the exact mathematical value driving the automated decision logic
        "thresholds": {"pass": PASS_DELTA, "weak": WEAK_DELTA},                             # Embed the pre-registered thresholds to guarantee future auditability
        "sign_note": ("affinity_pred_value is log10(IC50/uM): LOWER binds STRONGER, so a "
                      "correct correlation against pChEMBL is NEGATIVE. Magnitudes are "
                      "compared; the sign is preserved unflipped in the per-arm records."), # Append a critical warning preventing analysts from erroneously "correcting" the negative signs
        "verdict": verdict,                                                                 # Export the finalized discrete categorical verdict
        "action": action,                                                                   # Export the resulting operational directive mandated by the verdict
    }

    out = Path(args.out)                                                                    # Wrap the target artifact output string in a Pathlib object
    out.parent.mkdir(parents=True, exist_ok=True)                                           # Robustly ensure the parent directory tree exists before attempting file I/O
    out.write_text(json.dumps(payload, indent=2))                                           # Serialize the evaluation payload into a beautifully formatted JSON and write to disk
    pd.DataFrame(per_arm_rows).to_csv(out.with_suffix(".per_molecule.csv"), index=False)    # Convert the flat debug list into a Pandas DataFrame and export it as a parallel CSV artifact

    # -------------------------------------------------------------------------------------
    # Console Output Formatting: Output a neatly formatted summary of the experiment.
    # -------------------------------------------------------------------------------------
    print("=" * 78)                                                                         # Print a solid top border line to visually frame the summary in the terminal
    print("STAGE-4 M4 β€” BOLTZ-2 RECEPTOR-DEPENDENCE ABLATION (limitation L2)")              # Print the formal title of the executed verification suite
    print("=" * 78)                                                                         # Print a solid bottom border line beneath the title
    for name, r in results.items():                                                         # Iterate sequentially over every arm successfully executed during the run
        print(f"  arm {name:<10}: n={r.get('n')}  rho={r.get('rho')}")                      # Output the arm name, sample size, and resulting signed correlation value
    print(f"  delta |rho| (wt - shuffled) : {delta}   (pass >= {PASS_DELTA}, weak >= {WEAK_DELTA})")  # Output the primary mathematical decision statistic alongside its evaluation thresholds
    print(f"  VERDICT                     : {verdict}")                                     # Output the final derived operational classification
    print(f"  -> {action}")                                                                 # Output the detailed prose explaining the immediate consequence of the verdict
    print(f"  artifact                    : {out}")                                         # Output the absolute file path confirming successful artifact serialization


if __name__ == "__main__":                                                                  # Ensure the main routine only triggers if the file is executed directly as a script
    main()                                                                                  # Invoke the CLI entry point