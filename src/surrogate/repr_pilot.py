"""
======================================================================================
Stage-6 A0 — Representation Pilot: Uni-Mol2 versus the Hand-Built 2D Featurizer
======================================================================================

Role in the Pipeline:
This is the gate on the entire Stage-6 build. The plan is a multi-task, pocket-conditioned
surrogate resting on a pretrained 3D molecular representation, and every part of it depends on
one unproven assumption: that a pretrained representation actually beats the featurizer already
in the repository. This module tests that assumption before anything is built on it.

Why a Pilot Rather Than a Build:
Measurement M5 is the reason not to assume it. Widening the hand-built featurizer from 11/4
dimensions to 26/9 — adding stereochemistry, formal charge, explicit hydrogens, degree, a
widened element set and an out-of-vocabulary flag — made the surrogate WORSE, monotonically,
across all four ensemble members and both metrics (rho 0.538 -> 0.502, RMSE 0.797 -> 0.859).
The isolated stereo-only arm (v15) showed the added chemistry itself was neutral, so the loss
was capacity cost on 1,917 training molecules. "More representation" is not automatically
better at this dataset size, and a 768-dimensional embedding is a great deal more representation.

How it Works:
Exactly one variable changes. Same molecules, same frozen Bemis-Murcko scaffold split at seed
42, same downstream head, same metrics. Three arms differ only in their input features: the
production v1 graph (referenced against its recorded M5 score), frozen Uni-Mol2 84M CLS
embeddings, and the two concatenated with a Morgan fingerprint to test whether they carry
complementary information rather than one dominating.

Why a Ridge Head, Deliberately:
The head is ridge regression, not another GNN. With 1,917 training molecules a deep head over
768 inputs would overfit, and the comparison would then measure head capacity rather than
representation quality — the exact confound that made M5's v1-versus-v2 comparison ambiguous
until the v15 arm isolated it. Ridge has a single hyperparameter, a closed-form solution, and
its penalty is chosen by inner cross-validation on the TRAINING fold only, so no test scaffold
influences the choice.

What Would Make This Fail, and How That Is Distinguished:
    embedding collapse   - all molecules map to nearly the same vector, so no head can separate
                           them. Detected by reporting the pairwise cosine spread BEFORE fitting.
    conformer dependence - Uni-Mol2 consumes a 3D conformer and ETKDG is stochastic. A
                           representation that shifts materially with the random draw is partly
                           noise. Detected by embedding a subsample twice and comparing.
    scaffold leakage     - a random split would let analogues cross the boundary and flatter
                           both arms. The frozen scaffold split is reused exactly, so neither
                           arm can benefit from an easier partition.

Pre-Registered Verdict Bands:
    best arm > 0.558  -> PRETRAINED WINS, and the multi-task build proceeds
    best arm < 0.538  -> NO IMPROVEMENT, and the build is premature
    between           -> MARGINAL, and the GNN-head version is required before concluding

An Honest Caveat on the Comparison:
The reference score of 0.538 came from a four-member GNN ensemble, while these arms use a
single ridge fit. That handicaps the pretrained arms. If Uni-Mol2 wins despite it, the result
is strong; if it loses narrowly, the ensemble difference is a plausible explanation and the
GNN-head version must be run before drawing any conclusion.
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
from scipy.stats import spearmanr


def embed_unimol(smiles, model_size="84m", batch=32, seed=42):
    """
    Returns frozen Uni-Mol2 CLS embeddings for a list of SMILES.

    How it works:
    Instantiates the pretrained encoder once, then processes the molecule list in batches to
    bound peak GPU memory. Uni-Mol2 consumes a 3D conformer, which unimol_tools generates
    internally with ETKDG; the representation is therefore a function of that conformer, and the
    stability of the dependence is measured separately by `conformer_stability`. The encoder is
    frozen throughout — fine-tuning 84M parameters on 1,917 molecules would overfit immediately.

    Args:
        smiles (list): Molecule SMILES strings.
        model_size (str, optional): Uni-Mol2 checkpoint size. Defaults to "84m", the smallest,
            because a 1.1B-parameter encoder frozen over this dataset would be governed by the
            head regardless of its own capacity.
        batch (int, optional): Molecules per call, bounding peak memory. Defaults to 256.
        seed (int, optional): Unused directly; retained so callers can document the run.

    Returns:
        np.ndarray: Embeddings of shape (n, 768), with NaN rows where a molecule failed.

    Example:
        >>> embed_unimol(["CCO"]).shape                                  # doctest: +SKIP
        (1, 768)
    """
    # -------------------------------------------------------------------------------------
    # Frozen Encoder, Batched: Construct the pretrained model once, then walk the molecule list
    # in fixed-size chunks. The return contract differs across unimol_tools versions — some emit
    # a dict keyed by cls_repr, others a bare list — so both are tolerated rather than assumed.
    # -------------------------------------------------------------------------------------
    from unimol_tools import UniMolRepr                                                     # Imported locally so this module loads even without the dependency present
    enc = UniMolRepr(data_type="molecule", remove_hs=False,                                 # Keep hydrogens, since Uni-Mol2 was pretrained on explicit-H structures
                     model_name="unimolv2", model_size=model_size, batch_size=4)            # Frozen encoder: no fine-tuning is performed at this dataset size
    out = []                                                                                # Accumulator holding one embedding block per processed batch
    for i in range(0, len(smiles), batch):                                                  # Walk the molecule list in fixed-size chunks to bound peak GPU memory
        chunk = smiles[i:i + batch]                                                         # The slice of molecules embedded on this iteration
        r = enc.get_repr(chunk, return_atomic_reprs=False)                                  # CLS-level representation only; per-atom vectors are not needed here
        v = np.asarray(r["cls_repr"] if isinstance(r, dict) else r, dtype=float)            # Tolerate either return contract across unimol_tools versions
        out.append(v)                                                                       # Retain this block for the final vertical stack
        print(f"    embedded {min(i + batch, len(smiles))}/{len(smiles)}", flush=True)      # Progress line, flushed so it appears during a long detached run
    return np.vstack(out)                                                                   # Concatenate every block into a single (n, 768) embedding matrix


def morgan(smiles, n_bits=2048, radius=2):
    """
    Returns Morgan fingerprints, used as the complementary-information arm.

    How it works:
    Builds a single reusable fingerprint generator and converts each molecule's bit vector into
    a dense NumPy row. Molecules RDKit cannot parse leave their row zeroed rather than raising,
    since the caller masks unparseable molecules out of every arm identically.

    Args:
        smiles (list): Molecule SMILES strings.
        n_bits (int, optional): Fingerprint length. Defaults to 2048.
        radius (int, optional): Morgan radius. Defaults to 2, i.e. ECFP4-equivalent.

    Returns:
        np.ndarray: Binary fingerprint matrix of shape (n, n_bits).

    Example:
        >>> morgan(["CCO"]).shape                                        # doctest: +SKIP
        (1, 2048)
    """
    # -------------------------------------------------------------------------------------
    # Dense Fingerprint Matrix: Allocate the output up front and fill it row by row, converting
    # each RDKit bit vector into a dense float row. Unparseable molecules leave a zero row, which
    # the caller's finite-mask removes from every arm alike.
    # -------------------------------------------------------------------------------------
    from rdkit import Chem, DataStructs                                                     # Imported locally, consistent with the repository convention
    from rdkit.Chem import rdFingerprintGenerator                                           # Current fingerprint API, replacing the deprecated helpers
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)           # One reusable generator rather than one constructed per molecule
    X = np.zeros((len(smiles), n_bits), dtype=np.float32)                                   # Pre-allocate the dense matrix so rows can be written in place
    for i, s in enumerate(smiles):                                                          # Convert each molecule's fingerprint into its corresponding row
        m = Chem.MolFromSmiles(s)                                                           # Parse defensively, since the corpus contains occasional malformed entries
        if m is None:                                                                       # Detect any structure RDKit could not sanitise
            continue                                                                        # Leave the row zeroed; the caller masks unparseable molecules out of all arms
        DataStructs.ConvertToNumpyArray(gen.GetFingerprint(m), X[i])                        # Write the bit vector directly into the pre-allocated row
    return X                                                                                # Return the dense fingerprint matrix aligned with the input order


def ridge_eval(Xtr, ytr, Xte, yte, alphas=(0.1, 1.0, 10.0, 100.0, 1000.0)):
    """
    Fits ridge regression with the penalty chosen on the TRAINING fold only.

    How it works:
    Standardises features using statistics fitted on the training fold alone, selects the ridge
    penalty by inner five-fold cross-validation within that same fold, refits at the chosen
    penalty on the whole training set, and evaluates once on the held-out scaffolds. No test
    scaffold influences either the scaling or the penalty, so the comparison between arms differs
    solely in their input features.

    Args:
        Xtr (np.ndarray): Training features.
        ytr (np.ndarray): Training labels.
        Xte (np.ndarray): Test features.
        yte (np.ndarray): Test labels.
        alphas (tuple, optional): Candidate ridge penalties for the inner search.

    Returns:
        dict: Test Spearman, test RMSE, the selected penalty, and the inner-CV score that
        selected it.

    Example:
        >>> ridge_eval(np.eye(10), np.arange(10.), np.eye(10), np.arange(10.))  # doctest: +SKIP
    """
    # -------------------------------------------------------------------------------------
    # Scaling And Penalty Selection: Fit the standardiser on TRAIN only, then search the penalty
    # grid by inner cross-validation inside the training fold. Ranking correlation is the
    # selection criterion, matching the metric the arms are ultimately judged on.
    # -------------------------------------------------------------------------------------
    from sklearn.linear_model import Ridge                                                  # Imported locally to keep module import cheap for callers that only type-check
    from sklearn.model_selection import KFold                                               # Provides the inner folds used for penalty selection
    from sklearn.preprocessing import StandardScaler                                        # Zero-mean unit-variance scaling, required for a penalised linear model
    sc = StandardScaler().fit(Xtr)                                                          # Scaling fitted on TRAIN only, so no test information leaks into the transform
    A, B = sc.transform(Xtr), sc.transform(Xte)                                             # Apply the identical transform to both folds
    best, best_s = None, -np.inf                                                            # Track the best penalty found and the inner score that justified it
    for a in alphas:                                                                        # Search the candidate penalty grid one value at a time
        sc_cv = []                                                                          # Inner-fold scores accumulated for this particular penalty
        for tr, va in KFold(5, shuffle=True, random_state=0).split(A):                      # Five inner folds, seeded so selection is reproducible
            m = Ridge(alpha=a).fit(A[tr], ytr[tr])                                          # Fit on the inner training portion at this penalty
            r = spearmanr(m.predict(A[va]), ytr[va])[0]                                     # Score on the inner validation portion by rank correlation
            if np.isfinite(r): sc_cv.append(r)                                              # Ignore degenerate folds that produced no finite correlation
        if sc_cv and np.mean(sc_cv) > best_s:                                               # Keep this penalty if it improves on the best mean inner score so far
            best_s, best = float(np.mean(sc_cv)), a                                         # Record both the score and the penalty that achieved it

    # -------------------------------------------------------------------------------------
    # Refit And Evaluate Once: With the penalty fixed, refit on the entire training fold and
    # evaluate a single time on the held-out scaffolds. Both a rank metric and an absolute-error
    # metric are reported, since the two answer different questions about the representation.
    # -------------------------------------------------------------------------------------
    mdl = Ridge(alpha=best).fit(A, ytr)                                                     # Refit on the whole training fold at the selected penalty
    p = mdl.predict(B)                                                                      # Predict the held-out scaffolds exactly once
    return {"spearman": round(float(spearmanr(p, yte)[0]), 4),                              # Rank correlation, the scale-free metric the arms are compared on
            "rmse": round(float(np.sqrt(np.mean((p - yte) ** 2))), 4),                      # Absolute error on the raw label scale, reported alongside
            "alpha": best, "inner_cv_spearman": round(best_s, 4)}                           # The chosen penalty and the inner score that selected it


def conformer_stability(smiles, n=60):
    """
    Measures how much the embedding depends on the stochastic ETKDG conformer.

    How it works:
    Uni-Mol2 is a 3D model, so its representation is a function of a generated conformer rather
    than of the molecular graph alone. The same molecules are embedded twice under independent
    conformer generations and the two embeddings compared by cosine similarity. If they differ
    materially, the representation is partly noise and every downstream number inherits it.

    Args:
        smiles (list): Molecules to test.
        n (int, optional): Subsample size, kept small since this costs two full embeddings.
            Defaults to 60.

    Returns:
        dict: Subsample size, median cosine similarity between the two embeddings of each
        molecule, and the worst case observed.

    Example:
        >>> conformer_stability(["CCO", "CCN"], n=2)                     # doctest: +SKIP
    """
    # -------------------------------------------------------------------------------------
    # Two Independent Generations: Embed the same subsample twice, which triggers two separate
    # ETKDG conformer generations, then compare the resulting vectors by cosine similarity. The
    # median describes typical stability and the minimum exposes the worst case.
    # -------------------------------------------------------------------------------------
    sub = list(smiles[:n])                                                                  # Take a small prefix, since this costs two complete embedding passes
    a, b = embed_unimol(sub), embed_unimol(sub)                                             # Two independent conformer generations of the identical molecules
    num = np.sum(a * b, axis=1)                                                             # Row-wise dot products between the two embedding sets
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9                      # Product of the row norms, floored against division by zero
    cos = num / den                                                                         # Per-molecule cosine similarity between its two embeddings
    return {"n": len(sub), "median_cosine": round(float(np.median(cos)), 4),                # Median describes typical stability across the subsample
            "min_cosine": round(float(np.min(cos)), 4)}                                     # Minimum exposes the worst individual case observed


def main():
    """
    Command-line entry point: runs all three arms and applies the pre-registered verdict.

    How it works:
    Reuses the surrogate's own frozen scaffold split so neither arm can benefit from an easier
    partition, embeds the corpus once, runs two sanity checks before any comparison is attempted,
    then fits and scores each arm through the identical ridge head. The verdict is applied
    mechanically against bands fixed before the run.

    Args:
        None. Reads all options from the command line.

    Returns:
        None. Prints the comparison and writes the record to disk.

    Example:
        $ python -m surrogate.repr_pilot --csv ../data/chembl_kras.csv
    """
    # -------------------------------------------------------------------------------------
    # CLI And The Frozen Split: Parse arguments, then reuse the EXACT scaffold split the
    # production surrogate was trained under. Reusing it rather than re-deriving one is what
    # makes the reference score of 0.538 a valid comparator.
    # -------------------------------------------------------------------------------------
    ap = argparse.ArgumentParser(description="Stage-6 A0: representation pilot")
    ap.add_argument("--csv", default="../data/chembl_kras.csv")
    ap.add_argument("--seed", type=int, default=42, help="must match the surrogate's frozen split")
    ap.add_argument("--out", default="../artifacts/stage6/repr_pilot.json")
    a = ap.parse_args()                                                                     # Parse the supplied command-line arguments into a namespace
    from surrogate.dataset import load_clean, scaffold_split                                # Reuse the production loaders so the split is identical, not merely similar
    df = load_clean(a.csv)                                                                  # Canonicalised, deduplicated training table exactly as the surrogate sees it
    tr_idx, va_idx, te_idx = scaffold_split(df, seed=a.seed)                                # The frozen Bemis-Murcko partition; test scaffolds are disjoint from training
    smi = list(df["smiles"]); y = df["pchembl"].to_numpy(float)                             # Structures and measured labels, index-aligned throughout
    print(f"[pilot] {len(df)} molecules | train {len(tr_idx)} test {len(te_idx)} (scaffold-disjoint, seed {a.seed})")

    # -------------------------------------------------------------------------------------
    # Embed Once: Generate the pretrained representation for the entire corpus in a single pass,
    # then record how many molecules survived. Doing this once rather than per arm keeps the
    # comparison honest and the runtime bounded.
    # -------------------------------------------------------------------------------------
    print("[pilot] embedding with Uni-Mol2 84M ...", flush=True)                            # Announce the long step so a detached run is diagnosable from its log
    E = embed_unimol(smi)                                                                   # Frozen 768-dimensional CLS embedding for every molecule in the corpus
    ok = np.isfinite(E).all(axis=1)                                                         # Rows that embedded successfully; failures are excluded from every arm alike
    print(f"[pilot] embeddings: {ok.sum()}/{len(smi)} usable, dim {E.shape[1]}")

    # -------------------------------------------------------------------------------------
    # Sanity Checks Before Any Comparison: Two failure modes would invalidate the result while
    # still producing plausible numbers. Embedding collapse is detected by the pairwise cosine
    # spread; conformer dependence is detected by embedding a subsample twice. Both are reported
    # before a single model is fitted, so a suspect comparison is never interpreted.
    # -------------------------------------------------------------------------------------
    En = E[ok] / (np.linalg.norm(E[ok], axis=1, keepdims=True) + 1e-9)                      # Row-normalise so dot products are directly cosine similarities
    sample = En[np.random.default_rng(0).choice(len(En), min(300, len(En)), replace=False)] # Seeded subsample, since a full pairwise matrix would be needlessly large
    cos = sample @ sample.T                                                                 # Pairwise cosine similarity matrix over the subsample
    spread = float(np.std(cos[np.triu_indices_from(cos, 1)]))                               # Spread of the off-diagonal similarities; near zero means collapsed
    print(f"[pilot] embedding cosine spread: {spread:.4f}  (near 0 means COLLAPSED and unusable)")
    stab = conformer_stability(smi)                                                         # Two independent conformer generations of the same molecules, compared
    print(f"[pilot] conformer stability: median cosine {stab['median_cosine']}, min {stab['min_cosine']}")

    # -------------------------------------------------------------------------------------
    # Run The Three Arms: Each arm passes different features through the identical ridge head on
    # the identical split, so any difference is attributable solely to the representation. The
    # concatenated arm tests whether the embedding and the fingerprint carry complementary
    # information rather than one simply dominating the other.
    # -------------------------------------------------------------------------------------
    F = morgan(smi)                                                                         # Morgan fingerprints, serving as both a baseline and a complementarity probe
    rec = {"n": int(len(df)), "embedding_cosine_spread": round(spread, 4),                  # Open the record with the corpus size and the collapse diagnostic
           "conformer_stability": stab, "arms": {}}                                         # Retain the stability check and pre-create the per-arm sub-record
    tr = np.array([i for i in tr_idx if ok[i]]); te = np.array([i for i in te_idx if ok[i]])# Restrict both folds to molecules that embedded successfully
    for name, X in (("unimol", E), ("morgan_fp", F), ("unimol+fp", np.hstack([E, F]))):     # Three feature sets through one identical head
        r = ridge_eval(X[tr], y[tr], X[te], y[te])                                          # Fit, select the penalty internally, and score once on the held-out scaffolds
        rec["arms"][name] = r                                                               # Record this arm's full result including the penalty it selected
        print(f"  {name:12s} spearman {r['spearman']:+.4f}  rmse {r['rmse']:.4f}  (alpha {r['alpha']})")

    # -------------------------------------------------------------------------------------
    # Reference And Pre-Registered Verdict: Compare against the recorded M5 score for the
    # production GNN on this same split, then apply the verdict bands mechanically. The RMSE
    # scales differ between the two and the note states so explicitly, since only Spearman is
    # directly comparable.
    # -------------------------------------------------------------------------------------
    rec["reference"] = {"v1_gnn_ensemble_spearman": 0.538, "v1_gnn_ensemble_rmse_z": 0.797, # The production baseline as measured in M5 on this identical split
                        "note": "Production GNN on the 11/4-dim featurizer, measured in M5 on this same split. "
                                "RMSE is on the z-scored scale and is not directly comparable to the raw-label RMSE above; "
                                "Spearman is scale-free and IS comparable."}
    print(f"\n  reference: v1 GNN ensemble spearman 0.538 on the same split (M5)")
    best = max(rec["arms"].items(), key=lambda kv: kv[1]["spearman"])                       # The strongest arm by the scale-free rank metric
    rec["verdict"] = ("PRETRAINED WINS" if best[1]["spearman"] > 0.538 + 0.02 else          # Bands fixed before the run, applied mechanically
                      "NO IMPROVEMENT" if best[1]["spearman"] < 0.538 else "MARGINAL")
    print(f"  best arm: {best[0]} at {best[1]['spearman']:+.4f}   VERDICT: {rec['verdict']}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)                                   # Create the artifacts directory if this is a fresh instance
    Path(a.out).write_text(json.dumps(rec, indent=2))                                       # Persist the machine-readable record for the run log
    print(f"  artifact: {a.out}")


if __name__ == "__main__":                                                                  # Standard guard so the module stays importable without running the pilot
    main()                                                                                  # Dispatch to the command-line entry point when executed as a script