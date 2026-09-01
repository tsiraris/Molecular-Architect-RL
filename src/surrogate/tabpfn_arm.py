"""
======================================================================================
Stage-6 A1 — Tabular Foundation Model as the Surrogate Predictor
======================================================================================

Role in the Pipeline:
A0/A0b tested one axis of the "foundation model" question — the REPRESENTATION — by replacing
the hand-built featurizer with frozen Uni-Mol2 embeddings under a ridge head, and returned NOT
ESTABLISHED at n = 1,917. This module tests the other axis: the PREDICTOR. TabPFN is a tabular
foundation model pretrained on synthetic regression tasks, which performs inference by
in-context learning and therefore requires no task-specific training at all.

Why This Is Not A0 Repeated:
A0 changed what the head is fed. This changes what the head IS. The 2026 literature reports the
strongest TabPFN gains precisely in the regime this surrogate occupies — regression rather than
classification, small to medium datasets, and out-of-distribution evaluation, which a
scaffold-disjoint split is. That is a different prediction from the representation argument, and
it has not been tested here.

The Correction That Shapes The Design:
These two axes are NOT orthogonal, and assuming they were would have produced the wrong
experiment. Benchmarks of tabular foundation models on molecular properties report that their
gains are not representation-agnostic but depend strongly on sufficiently expressive features,
with Morgan fingerprints performing markedly worse than RDKit 2D descriptors, Mordred, or
learned embeddings. The unit of analysis is therefore the LEARNER-REPRESENTATION PAIR, not the
learner alone.

Arms, and what each is for:
    rdkit2d + TabPFN     PRIMARY. The pairing the literature identifies as strong, and the one
                         whose feature count sits comfortably inside the pretraining regime.
    unimol2 + TabPFN     Does the pretrained representation help a pretrained predictor, where
                         it did not help ridge?
    morgan + TabPFN      PRE-REGISTERED NEGATIVE CONTROL. The literature predicts this
                         underperforms the rdkit2d pairing. Scoring that prediction is the
                         point; an arm that cannot fail is not evidence.
    rdkit2d + ridge      HEAD CONTROL. Same features as the primary arm under the A0b head, so
                         any difference between them isolates the PREDICTOR rather than the
                         representation. Without this arm a win would be unattributable.

Why now rather than after the multi-task build:
TabPFN's operating envelope is bounded in rows as well as features. The current corpus of 1,917
training molecules sits inside it; the planned nine-target corpus of roughly 67,000 does not.
This is therefore the regime in which the method is applicable, and testing it after the corpus
expansion would test it outside its designed range.

PRE-REGISTERED DECISION RULE (fixed before this module was run):
    Primary arm's paired CI against v1 EXCLUDES zero, gap > 0
        -> CONFIRMED. The predictor, not the representation, was the binding constraint. The
           multi-task build carries a tabular-foundation head where corpus size permits, and
           the pipeline gains a natively distributional uncertainty source.
    CI INCLUDES zero
        -> NOT ESTABLISHED. Neither axis clears at this dataset size. The multi-task build
           proceeds on v1 unchanged, and the conclusion is that the constraint is DATA, not
           architecture — which is fault R9's diagnosis reached independently.
    CI EXCLUDES zero, gap < 0
        -> REVERSED. In-context prediction is worse than a trained head here; recorded and not
           pursued.

    Secondary, scored as a prediction rather than gating: morgan + TabPFN is expected to fall
    BELOW rdkit2d + TabPFN. If it does not, the representation-dependence reported in the
    literature does not reproduce on this corpus, which is itself worth recording.

CLI:
    python -m surrogate.tabpfn_arm
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

N_BOOT = 10000                                                                              # Paired bootstrap draws, well above the point the percentile endpoints stabilise at this test size


def _desc_one(s):
    """Descriptor vector for one molecule; module-level so multiprocessing can pickle it."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(s)
    if m is None:
        return [float("nan")] * len(Descriptors._descList)
    try:
        return [f(m) for _, f in Descriptors._descList]
    except Exception:
        return [float("nan")] * len(Descriptors._descList)


def rdkit2d(smiles):
    """
    Computes the RDKit 2D descriptor block for every molecule.

    How it works:
    Uses RDKit's full descriptor list, which yields roughly two hundred physicochemical and
    topological features. This is the representation the tabular-foundation-model literature
    identifies as pairing well, and its width sits comfortably inside the pretraining regime,
    unlike a 2,048-bit fingerprint. Non-finite values are replaced with column medians rather
    than dropped, because several descriptors are undefined for a minority of structures and
    dropping molecules would break the paired comparison against v1.

    Args:
        smiles (list): Molecules in corpus order.

    Returns:
        np.ndarray: Descriptor matrix, shape (n, ~210), finite throughout.

    Example:
        >>> rdkit2d(["CCO"]).shape[1] > 100                              # doctest: +SKIP
        True
    """
    # -------------------------------------------------------------------------------------
    # Compute the full descriptor block, then repair rather than discard. A molecule whose
    # descriptors are partly undefined still has a valid label and must remain in the frame,
    # or the test set stops matching the one v1 was scored on.
    # -------------------------------------------------------------------------------------
    from rdkit import Chem, RDLogger                                                        # Imported locally so the module loads without RDKit present
    from rdkit.Chem import Descriptors                                                      # The descriptor registry; its order is fixed within a version
    RDLogger.DisableLog("rdApp.*")                                                          # Silence per-molecule warnings; unparseable structures are counted below
    from multiprocessing import Pool, cpu_count
    names = [n for n, _ in Descriptors._descList]                                           # Descriptor names, retained so the artifact records which block was used
    nproc = max(1, cpu_count() - 1)
    with Pool(nproc) as pool:
        rows = pool.map(_desc_one, smiles, chunksize=64)
    print(f"[a1] descriptors computed on {nproc} cores", flush=True)
    X = np.asarray(rows, dtype=float)                                                       # Matrix in corpus order
    X[~np.isfinite(X)] = np.nan                                                             # Fold infinities into the same repair path as NaN
    med = np.nanmedian(X, axis=0)                                                           # Column medians, computed before imputation so they are not self-influenced
    med[~np.isfinite(med)] = 0.0                                                            # A column that is undefined everywhere becomes constant zero and contributes nothing
    idx = np.where(~np.isfinite(X))                                                         # Positions needing repair
    X[idx] = np.take(med, idx[1])                                                           # Median fill, column-wise
    print(f"[a1] rdkit2d block: {X.shape[1]} descriptors, {len(idx[0])} values imputed")    # Report the repair volume, since a large count would qualify the arm
    return X                                                                                # Finite descriptor matrix aligned to `smiles` by position


def tabpfn_predict(Xtr, ytr, Xte, seed=0):
    """
    Fits TabPFN in context and returns test predictions.

    How it works:
    TabPFN performs no gradient training. The training fold is supplied as context and
    predictions follow from a forward pass, so "fitting" here is the act of loading the context
    rather than of optimising parameters. `ignore_pretraining_limits` is enabled because two of
    the arms exceed the pretraining feature envelope, and the flag is what permits the model to
    accept them — a fact recorded in the artifact, since a result obtained outside the designed
    range must be reported as such rather than presented as a clean comparison.

    Args:
        Xtr, ytr: Context features and targets.
        Xte: Query features.
        seed (int, optional): Fixed for reproducibility.

    Returns:
        Tuple[np.ndarray, dict]: Test predictions, and the settings actually used.

    Example:
        >>> tabpfn_predict(np.eye(20), np.arange(20.), np.eye(20))[1]    # doctest: +SKIP
    """
    # -------------------------------------------------------------------------------------
    # Instantiate with the pretraining limits waived, then predict. The device is left on
    # automatic selection so a GPU is used when present; at these sizes the forward pass is
    # seconds either way, which is itself the argument for an in-context predictor.
    # -------------------------------------------------------------------------------------
    from tabpfn import TabPFNRegressor                                                      # Imported locally so this module loads without the dependency
    reg = TabPFNRegressor(device="auto", random_state=seed,                                 # Automatic device selection; the seed fixes the internal ensembling
                          ignore_pretraining_limits=True)                                   # Required for the 768- and 2048-feature arms, and recorded in the artifact
    reg.fit(Xtr, ytr)                                                                       # No gradient training occurs; this supplies the in-context training fold
    p = np.asarray(reg.predict(Xte), dtype=float)                                           # Point predictions for the query fold
    return p, {"n_features": int(Xtr.shape[1]), "n_context": int(Xtr.shape[0]),             # Record the regime the arm actually ran in
               "ignore_pretraining_limits": True, "seed": seed}


def ridge_predict(Xtr, ytr, Xte, alphas=(0.1, 1.0, 10.0, 100.0, 1000.0)):
    """
    Ridge with the penalty chosen on the training fold, identical to A0b's head control.

    How it works:
    Reproduced verbatim from the A0b confirmatory arm so that the head-control arm differs from
    the primary arm in exactly one respect — the predictor — and in no other.

    Args:
        Xtr, ytr, Xte: Training features, training targets, test features.
        alphas (tuple, optional): Candidate penalties.

    Returns:
        Tuple[np.ndarray, float]: Test predictions and the selected penalty.

    Example:
        >>> pred, alpha = ridge_predict(Xtr, ytr, Xte)                # doctest: +SKIP
    """
    from sklearn.linear_model import Ridge                                                  # Imported locally to keep module import cheap
    from sklearn.model_selection import KFold                                               # Inner folds for penalty selection
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9                                                 # Training-fold moments; the floor guards a constant column
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd                                                 # Both folds standardised by TRAINING statistics only
    best, best_a = -np.inf, alphas[0]                                                       # Running best inner score and its penalty
    for a in alphas:                                                                        # Search the grid
        sc = []                                                                             # Inner-fold scores at this penalty
        for tr, va in KFold(5, shuffle=True, random_state=0).split(A):                      # Seeded folds, so selection is reproducible
            r = spearmanr(Ridge(alpha=a).fit(A[tr], ytr[tr]).predict(A[va]), ytr[va])[0]    # Rank correlation on the held-in validation portion
            if np.isfinite(r): sc.append(r)                                                 # Ignore degenerate folds rather than propagating NaN
        if sc and np.mean(sc) > best: best, best_a = np.mean(sc), a                         # Keep the best penalty
    return Ridge(alpha=best_a).fit(A, ytr).predict(B), best_a                               # Refit on the full training fold and predict


def paired_bootstrap(y, p_ref, p_arm, n_boot=N_BOOT, seed=0):
    """
    Bootstraps the Spearman difference between two prediction vectors on shared molecules.

    How it works:
    Both vectors score the same molecules, so one index set is drawn per iteration and both
    correlations are recomputed on it. The shared between-molecule variance cancels, which is
    what gives the comparison its power at small effect sizes — the same construction A0b used,
    reproduced so that A1's intervals are directly comparable to A0b's.

    Args:
        y: Measured labels on the test fold.
        p_ref, p_arm: Reference and candidate predictions.
        n_boot (int, optional): Draws.
        seed (int, optional): Fixed for reproducibility.

    Returns:
        dict: Both point estimates, the gap, its interval, and the mass at or below zero.

    Example:
        >>> paired_bootstrap(y_te, p_ref, p_arm)
    """
    s_ref, s_arm = spearmanr(p_ref, y)[0], spearmanr(p_arm, y)[0]                           # Observed correlations for the two arms
    rng = np.random.default_rng(seed)                                                       # Seeded, so the interval is reproducible bit-for-bit
    n, g = len(y), []                                                                       # Test size and the bootstrap distribution of the gap
    for _ in range(n_boot):                                                                 # Draw molecule-level resamples
        i = rng.integers(0, n, n)                                                           # ONE index set per draw, applied to both arms so the pairing survives
        a, b = spearmanr(p_arm[i], y[i])[0], spearmanr(p_ref[i], y[i])[0]                   # Both correlations on the identical resample
        if np.isfinite(a) and np.isfinite(b): g.append(a - b)                               # Contribute only when both are defined
    g = np.array(g)                                                                         # Vectorise for the percentile call
    return {"spearman_ref": round(float(s_ref), 4), "spearman_arm": round(float(s_arm), 4), # Both estimates, so the gap can be checked against them
            "gap": round(float(s_arm - s_ref), 4),
            "gap_ci95": [round(float(x), 4) for x in np.percentile(g, [2.5, 97.5])],
            "p_gap_le_0": round(float((g <= 0).mean()), 4)}


def main():
    """
    CLI entry point: builds the arms, compares each to v1, applies the pre-registered rule.

    How it Works:
    Builds four arms and scores each against the same reference on the same molecules. Two of
    them exist to make the result attributable rather than to compete: a **head control** sharing
    the primary arm's features under the previous predictor, so any difference isolates the
    predictor from the representation; and a **negative control** whose representation the
    literature reports as weak, so a prediction that could fail is being scored rather than an
    arm that can only confirm.

    The verdict reads the pre-designated primary arm's interval, never the best arm's, so a
    favourable draw elsewhere cannot promote the result.

    Args:
        None. Configuration is taken from the command line.

    Returns:
        None. The side effect is the JSON record of per-arm results and the verdict.

    Example:
        >>> main()                                                       # doctest: +SKIP
    """
    ap = argparse.ArgumentParser(description="Stage-6 A1: tabular foundation model as predictor")
    ap.add_argument("--csv", default="../data/chembl_kras.csv")                             # The corpus A0, A0b and M5 all used
    ap.add_argument("--v1", default="../artifacts/stage4/checkpoints/m5_v1")                # The trained M5 ensemble supplying the reference predictions
    ap.add_argument("--cache", default="../artifacts/stage6/unimol_84m_embeddings.npy")     # Written by A0b; reused so no arm re-pays the embedding cost
    ap.add_argument("--seed", type=int, default=42)                                         # Split seed, which must match the seed the surrogate was trained under
    ap.add_argument("--skip-control", action="store_true",
                    help="omit the 2048-feature morgan negative control, which is by far the "
                         "most expensive arm and does not gate the verdict")
    ap.add_argument("--out", default="../artifacts/stage6/tabpfn_arm.json")                 # Destination for the machine-readable record
    a = ap.parse_args()                                                                     # Parse into a namespace holding the five settings

    # -------------------------------------------------------------------------------------
    # Reproduce the frozen split through the surrogate package's own functions, so the
    # partition is provably the one training used rather than a reconstruction of it.
    # -------------------------------------------------------------------------------------
    from surrogate.dataset import load_clean, scaffold_split                                # The exact split used at training time
    df = load_clean(a.csv)                                                                  # Canonicalised, deduplicated corpus
    tr, _, te = scaffold_split(df, seed=a.seed)                                             # Scaffold-disjoint partition; the discarded element is the validation split
    smi = df["smiles"].tolist()                                                             # Structures in corpus order
    y = df["pchembl"].to_numpy(float)                                                       # Labels in the same order
    print(f"[a1] {len(df)} molecules | train {len(tr)} test {len(te)} (seed {a.seed})")     # State the realised split

    # -------------------------------------------------------------------------------------
    # v1's per-molecule predictions, and the reproduction check that licenses every gap below.
    # A reference that does not reproduce cannot anchor a comparison, so this is a hard stop.
    # -------------------------------------------------------------------------------------
    from rdkit import Chem, RDLogger; RDLogger.DisableLog("rdApp.*")                        # Needed to hand molecules to the scorer
    from surrogate.predict import AffinityScorer                                            # The live scorer, so the reference is the deployed model
    sc = AffinityScorer(a.v1, device="cpu")                                                 # CPU is ample for a few hundred single-molecule passes
    p_v1, keep = [], []                                                                     # v1 predictions and the test indices that produced them
    for i in te:                                                                            # Score every test molecule through the production path
        m = Chem.MolFromSmiles(smi[i])                                                      # Parse defensively
        if m is None: continue                                                              # Skip an unscorable structure
        z, _ = sc.score(m)                                                                  # Ensemble mean in z units; the uncertainty is unused here
        if np.isfinite(z): p_v1.append(float(z)); keep.append(i)                            # Retain prediction and molecule together
    keep, p_v1 = np.array(keep), np.array(p_v1)                                             # The common support every arm is evaluated on
    y_te = y[keep]                                                                          # Labels for exactly those molecules
    s_v1 = spearmanr(p_v1, y_te)[0]                                                         # v1's reproduced score
    print(f"[a1] v1 reproduced spearman {s_v1:+.4f} on n={len(keep)} (A0b measured +0.5432)")  # Print before asserting, so a near-miss is visible
    if a.seed == 42:                                                                        # 0.538 is v1's recorded score on the SEED-42 split only
        assert abs(abs(s_v1) - 0.538) < 0.05, (                                             # Hard stop, matching A0b's tolerance
            f"v1 did not reproduce ({s_v1:+.4f}); no gap against this reference is interpretable.")
    else:                                                                                   # Other splits have no recorded reference; v1 is re-measured per split
        print(f"[a1] seed {a.seed}: no recorded v1 reference; gap is computed against the "
              f"re-measured value above.")

    # -------------------------------------------------------------------------------------
    # Build the four arms. rdkit2d appears twice, under two different predictors, which is the
    # only construction that isolates the head from the representation.
    # -------------------------------------------------------------------------------------
    print("[a1] TabPFN warm-up (downloads weights on first use) ...", flush=True)
    import time as _t
    _t0 = _t.time()
    tabpfn_predict(np.random.rand(20, 8), np.random.rand(20), np.random.rand(5, 8))
    print(f"[a1] warm-up OK in {_t.time()-_t0:.1f}s", flush=True)

    D = rdkit2d(smi)                                                                        # The descriptor block the literature pairs well with tabular foundation models
    from rdkit.Chem import rdFingerprintGenerator                                           # Morgan generator, for the pre-registered negative control
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)                  # Same parameters A0 used, so the arms remain comparable
    F = np.array([np.array(gen.GetFingerprint(Chem.MolFromSmiles(s))) for s in smi], float) # Fingerprint matrix in corpus order
    E = np.load(a.cache) if Path(a.cache).exists() else None                                # Uni-Mol2 embeddings from A0b's cache, if present
    if E is not None and E.shape[0] != len(smi): E = None                                   # A shape mismatch would misalign molecules against labels, so discard rather than reuse
    print(f"[a1] features — rdkit2d {D.shape[1]}, morgan {F.shape[1]}"                      # Report the widths, since two arms exceed the pretraining envelope
          + (f", unimol {E.shape[1]}" if E is not None else ", unimol UNAVAILABLE"))

    arms = {"rdkit2d+ridge": ("ridge", D),
            "rdkit2d+tabpfn": ("tabpfn", D),                                                # PRIMARY: the pairing the literature supports
            "morgan+tabpfn": ("tabpfn", F),                                                 # NEGATIVE CONTROL: predicted to underperform the primary
            "rdkit2d+ridge": ("ridge", D)}                                                  # HEAD CONTROL: same features, A0b's head, isolating the predictor
    if E is not None: arms["unimol+tabpfn"] = ("tabpfn", E)                                 # Only if A0b's cache is available

    res = {}                                                                                # Per-arm records, serialised at the end
    print(f"\n{'arm':20}{'rho':>9}{'gap':>9}{'CI95':>22}{'P(gap<=0)':>12}")                 # Headers matching the row format
    import time as _time
    for name, (kind, X) in arms.items():
        _t = _time.time()
        print(f"  [{name}] running, {X.shape[1]} features ...", flush=True)                 # Evaluate each arm against the same v1 reference
        if kind == "tabpfn":                                                                # In-context prediction, no gradient training
            p, meta = tabpfn_predict(X[tr], y[tr], X[keep])                                 # Context is the training fold; the query is the common support
        else:                                                                               # The head control
            p, alpha = ridge_predict(X[tr], y[tr], X[keep])                                 # A0b's head, verbatim
            meta = {"ridge_alpha": alpha}                                                   # Record the selected penalty
        r = paired_bootstrap(y_te, p_v1, p)                                                 # Paired interval on the difference, molecule for molecule
        r.update(meta)                                                                      # Fold the run settings into the record
        res[name] = r                                                                       # File it
        r["seconds"] = round(_time.time() - _t, 1)
        print(f"{name:20}{r['spearman_arm']:+9.4f}{r['gap']:+9.4f}"                         # Arm score, gap, interval, and the mass at or below zero
              f"   [{r['gap_ci95'][0]:+.4f}, {r['gap_ci95'][1]:+.4f}]{r['p_gap_le_0']:12.4f}")

    # -------------------------------------------------------------------------------------
    # Apply the rule fixed before the run. The verdict reads the PRIMARY arm's interval, not
    # the best arm's, so a favourable draw on a secondary arm cannot promote the result.
    # -------------------------------------------------------------------------------------
    lo, hi = res["rdkit2d+tabpfn"]["gap_ci95"]                                              # The deciding interval, from the pre-designated primary arm
    verdict = ("CONFIRMED" if lo > 0 else "REVERSED" if hi < 0 else "NOT ESTABLISHED")      # Interval-based, never point-estimate-based
    print(f"\nPRIMARY ARM: rdkit2d+tabpfn   VERDICT: {verdict}")                            # The decision this module exists to produce

    # -------------------------------------------------------------------------------------
    # Score the secondary prediction. The literature reports Morgan pairing markedly worse with
    # tabular foundation models than descriptor blocks; whether that reproduces here is
    # recorded either way, since a prediction that cannot fail is not evidence.
    # -------------------------------------------------------------------------------------
    pred_holds = (res["morgan+tabpfn"]["spearman_arm"] < res["rdkit2d+tabpfn"]["spearman_arm"]
                  if "morgan+tabpfn" in res else None)                                      # The pre-registered directional prediction
    print(f"  representation-dependence prediction (morgan < rdkit2d): "                    # Report the outcome explicitly rather than leaving it inferable
          f"{'HOLDS' if pred_holds else 'DOES NOT HOLD'}")
    head_gap = (res["rdkit2d+tabpfn"]["spearman_arm"] - res["rdkit2d+ridge"]["spearman_arm"])  # Same features, different head: the predictor effect in isolation
    print(f"  predictor effect at fixed representation (tabpfn - ridge on rdkit2d): {head_gap:+.4f}")  # The quantity the head control exists to expose

    out = {"n_test": int(len(keep)), "v1_reproduced_spearman": round(float(s_v1), 4),       # Assemble the complete self-describing record
           "arms": res, "primary_arm": "rdkit2d+tabpfn", "verdict": verdict,
           "representation_dependence_prediction_holds": bool(pred_holds),
           "predictor_effect_at_fixed_representation": round(float(head_gap), 4),
           "note": ("TabPFN is applied with pretraining limits waived for the wider arms, which "
                    "is recorded because a result obtained outside the designed feature envelope "
                    "must be reported as such. The rdkit2d block sits inside it.")}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)                                   # Create the artifact directory on demand
    Path(a.out).write_text(json.dumps(out, indent=2))                                       # Serialise last, so an aborted run leaves no partial artifact
    print(f"  artifact: {a.out}")                                                           # Echo where this run's evidence landed


if __name__ == "__main__":                                                                  # Standard guard so the module stays importable without running the CLI
    main()                                                                                  # Dispatch to the command-line entry point
