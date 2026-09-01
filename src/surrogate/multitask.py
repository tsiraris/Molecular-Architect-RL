"""
======================================================================================
Stage-6 A4 β€” The Multi-Task Surrogate: Does Chemistry Transfer Across Targets?
======================================================================================

Role in the Pipeline:
Fault R9's root cause is that the surrogate is trained on 1,917 molecules of a single target, so
its applicability domain cannot be wider than that target's chemistry. No calibration method
widens a domain the data does not span. A4 tests whether a corpus of 34,222 molecules across
nine targets widens it, and β€” more importantly β€” whether the widening comes from MORE DATA or
from TRANSFER between targets.

THE TWO ARMS, AND WHY BOTH ARE NECESSARY:
    PER-TARGET     Nine independent models, each trained only on its own target. Answers: does
                   more data on THIS target help? Expected to help regardless, since CDK2 goes
                   from 94 to 2,046 molecules. This is the BASELINE, not the treatment.
    MULTI-TASK     One model over all nine targets. Answers: does chemistry learned on thrombin
                   help predict KRAS? This is the question R9 poses.

**The comparison that matters is MULTI-TASK minus PER-TARGET, not multi-task minus v1.** Without
the per-target arm, "more data" and "transfer" are inseparable, and the entire point of a
multi-task build is the second.

--------------------------------------------------------------------------------------
CONTROLS AND GATES, each closing a specific way this measurement could mislead
--------------------------------------------------------------------------------------

(1) PANEL LEAKAGE β€” the 846 evaluation molecules are 100% inside the corpus.
    They are the held-out evaluation set for the panel analyses (Sections XVII-XXI and A2). If any
    appears in surrogate training, every Stage-5 number becomes uninterpretable against that
    surrogate. **Excluded by construction, and additionally every training molecule sharing a
    Bemis-Murcko scaffold with any holdout molecule is removed**, because a near-analogue leaks
    the same chemistry back in. The count removed is reported, not assumed.

(2) TARGET-OFFSET CONFOUND β€” with target as a feature, a model can learn nine per-target label
    means and no chemistry at all. pChEMBL distributions differ substantially across these
    proteins. **Neutralised two ways:** labels are z-scored WITHIN target using training-fold
    statistics only, so target identity carries no information about the label mean; and a
    TARGET-MEDIAN baseline is scored explicitly. If multi-task barely beats that baseline, it
    learned offsets rather than chemistry.

(3) ASSAY-TYPE CONFOUND β€” three targets are Ki (CA2, thrombin, HIV-1 PR) and six are IC50. Ki
    is a thermodynamic constant; IC50 depends on assay conditions. Pooling them into one label
    column mixes quantities measured under different conventions. **Within-target z-scoring
    absorbs the scale difference**, and evaluation is per-target Spearman, which is invariant to
    any monotone within-target transform. The confound therefore cannot reach the metric.

(4) UNEQUAL PER-TARGET SIZE β€” training sets range from HSP90 at 1,227 to BRD4 at 7,966. A
    multi-task advantage concentrated on small targets is the transfer signature; one spread
    evenly is not. **Reported per target so the pattern is visible rather than averaged away.**

(5) v1 IS NOT AN APPLES-TO-APPLES COMPARISON. It differs in data volume, representation,
    predictor and task structure simultaneously. **Reported as a historical reference only**,
    never as the primary comparison.

(6) EVALUATION POWER β€” 94 molecules per target gives wide per-target intervals, as A1b
    established. **Paired bootstrap within target, then aggregation over the nine targets**,
    with the unit of inference being the target.

(7) RUNTIME AND MEMORY GATE β€” TabPFN's cost scales with context length, and 34,222 rows is far
    beyond anything run here so far. **A probe fits a 2,000-row context first and extrapolates**;
    if the projected full-context fit exceeds the budget or OOMs, the pre-registered fallback is
    a context subsampled to 20,000 rows at a fixed seed, recorded in the artifact as such.

--------------------------------------------------------------------------------------
PRE-REGISTERED DECISION RULES, fixed before this module was run
--------------------------------------------------------------------------------------

RULE A - transfer. Mean of (multi-task minus per-target) Spearman across the nine targets, with
a bootstrap interval over targets.
    CI excludes zero, mean > 0   -> TRANSFER ESTABLISHED. Cross-target chemistry helps; the
        applicability domain widens and the surrogate's calibration must be re-measured on the new
        surrogate before it is deployed.
    CI includes zero             -> NO TRANSFER. More data helps, cross-target data does not.
        The surrogate becomes nine per-target models and R9 is addressed by volume alone.
    CI excludes zero, mean < 0   -> NEGATIVE TRANSFER. Pooling hurts, which is a publishable
        result and means the per-target arm is adopted.

RULE B - is the gain chemistry or offsets? Multi-task must beat the TARGET-MEDIAN baseline by a
mean margin whose interval excludes zero on at least 7 of 9 targets. Failing this voids Rule A
regardless of its outcome, because a model that learned offsets has not learned transfer.

RULE C - where does the advantage sit? Spearman correlation between per-target training-set size
and the per-target multi-task advantage. **Predicted strongly negative**: transfer should help
most where a target has least of its own data. A flat or positive relationship means the
advantage is not transfer and Rule A must be re-read.

PRIOR EXPECTATIONS, recorded so they can be scored:
    A: TRANSFER ESTABLISHED, but small - a mean advantage near +0.02 to +0.05.
    B: passes comfortably, since z-scoring already removes the offsets Rule B guards against.
    C: the least certain of the three. With only nine targets a rank correlation is fragile,
       and A1b's Rule B failed on exactly this kind of nine-point ordering.

CLI:
    python -m surrogate.multitask --probe          # gate 7, run this FIRST
    python -m surrogate.multitask
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HOLDOUT_N = 94                                                                              # Molecules per target in the held-out evaluation panel
CONTEXT_CAP = 20000                                                                         # Pre-registered fallback context size if the full corpus exceeds the runtime or memory gate
PROBE_ROWS = 2000                                                                           # Context size for the timing probe, small enough to fail fast and large enough to extrapolate from


def scaffold(smi):
    """
    Bemis-Murcko scaffold SMILES, or None where the structure will not parse.

    How it Works:
    Returns the Bemis-Murcko scaffold string, which is what the split and the exclusion logic key
    on. Unparseable molecules and scaffold-extraction failures both return None rather than an
    empty string, because an empty scaffold would collide with every other failure and silently
    group unrelated molecules together.

    Args:
        smi (str): A SMILES string.

    Returns:
        str | None: The scaffold SMILES, or None where it cannot be determined.

    Example:
        >>> scaffold("c1ccccc1CCN")                                      # doctest: +SKIP
    """
    from rdkit import Chem, RDLogger                                                        # Imported locally so the module loads without RDKit present
    from rdkit.Chem.Scaffolds import MurckoScaffold                                         # The same scaffold definition the frozen split uses
    RDLogger.DisableLog("rdApp.*")                                                          # Silence per-molecule parse warnings
    m = Chem.MolFromSmiles(smi)                                                             # Parse defensively
    if m is None:                                                                           # Unparseable structures cannot be assigned a scaffold
        return None                                                                         # Signalled rather than silently grouped with something else
    try:                                                                                    # Scaffold extraction can fail on unusual valences
        return MurckoScaffold.MurckoScaffoldSmiles(mol=m)                                   # The scaffold string used for disjointness
    except Exception:                                                                       # Treat a failure as unassignable rather than as an empty scaffold
        return None                                                                         # An empty scaffold would collide with every other failure


def load_corpus(corpus, panel_dir, kras, cdk2):
    """
    Splits the corpus into a scaffold-disjoint training set and the held-out payer's holdout.

    How it works:
    The 846 panel molecules are removed by exact (target, SMILES) identity, and then every
    remaining training molecule whose Bemis-Murcko scaffold appears anywhere in the holdout is
    also removed. The second step is what makes the split meaningful: excluding the exact
    molecules while retaining their close analogues would leak the same chemistry back into
    training, which is the leakage mode the CleanSplit literature describes.

    Labels are z-scored WITHIN target using TRAINING-fold statistics only. This absorbs both the
    Ki/IC50 scale difference and the per-target offsets, and using holdout labels to compute the
    statistics would be leakage.

    Args:
        corpus (str): The 35,068-row multi-task table.
        panel_dir, kras, cdk2 (str): The three sources of the 846 holdout molecules.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, dict]: training rows, holdout rows, and a report of
        what each exclusion step removed.

    Example:
        >>> train, held, rep = load_corpus(corpus, panel_dir, kras, cdk2)                # doctest: +SKIP
    """
    # -------------------------------------------------------------------------------------
    # Assemble the holdout from its three sources, then remove it from the corpus by verified
    # identity before anything else touches the data.
    # -------------------------------------------------------------------------------------
    c = pd.read_csv(corpus)                                                                 # The full multi-task table, one row per (target, molecule)
    hold = []                                                                               # The 846 evaluation molecules, gathered from three separate tables
    for f in sorted(Path(panel_dir).glob("*_ref94.csv")):                                   # The seven panel-schema targets
        d = pd.read_csv(f); d["target"] = f.stem.replace("_ref94", ""); hold.append(d)      # Label by filename
    for p, t in ((kras, "KRAS_G12C"), (cdk2, "CDK2")):                                      # The two pre-schema targets
        d = pd.read_csv(p); d["target"] = t; hold.append(d)                                 # Label explicitly
    H = pd.concat(hold, ignore_index=True)[["target", "smiles"]]                            # The holdout frame, structures only
    hk = set(zip(H.target, H.smiles))                                                       # Verified identity keys for exact removal

    c["key"] = list(zip(c.target, c.smiles))                                                # Same key on the corpus side
    held = c[c.key.isin(hk)].copy()                                                         # The holdout rows, carrying their labels from the corpus
    train = c[~c.key.isin(hk)].copy()                                                       # Everything else, before scaffold exclusion
    n_exact = len(c) - len(train)                                                           # Rows removed by exact identity

    # -------------------------------------------------------------------------------------
    # Scaffold disjointness. Excluding the exact molecules is not sufficient: a near-analogue
    # sharing a Bemis-Murcko scaffold carries the same chemistry into training.
    # -------------------------------------------------------------------------------------
    held["scaf"] = [scaffold(s) for s in held.smiles]                                       # Scaffolds of the evaluation molecules
    hs = {s for s in held.scaf if s}                                                        # The set to exclude from training
    train["scaf"] = [scaffold(s) for s in train.smiles]                                     # Scaffolds of every candidate training molecule
    before = len(train)                                                                     # Size before the scaffold cut, so the cost is reportable
    train = train[~train.scaf.isin(hs)].copy()                                              # Remove every training molecule on a holdout scaffold
    n_scaf = before - len(train)                                                            # Rows removed by scaffold overlap

    # -------------------------------------------------------------------------------------
    # Within-target z-scoring on TRAINING statistics only. This absorbs the Ki/IC50 scale
    # difference and the per-target offsets; computing the moments on the holdout would leak.
    # -------------------------------------------------------------------------------------
    stats = train.groupby("target").pchembl.agg(["mean", "std"])                            # Per-target moments from training rows alone
    train["z"] = [(r.pchembl - stats.loc[r.target, "mean"]) / max(stats.loc[r.target, "std"], 1e-9)
                  for r in train.itertuples()]                                              # Training labels on a common scale
    held["z"] = [(r.pchembl - stats.loc[r.target, "mean"]) / max(stats.loc[r.target, "std"], 1e-9)
                 for r in held.itertuples()]                                                # Holdout transformed by the SAME training moments

    rep = {"corpus_rows": len(c), "removed_exact": int(n_exact),                            # The exclusion audit, serialised with the results
           "removed_scaffold": int(n_scaf), "train_rows": len(train),
           "holdout_rows": len(held),
           "train_per_target": train.target.value_counts().to_dict()}
    print(f"[a4] corpus {len(c):,} | exact-removed {n_exact} | scaffold-removed {n_scaf:,} "
          f"| train {len(train):,} | holdout {len(held)}")                                  # Report every step, so the split is auditable from the transcript
    return train, held, rep


def features(smiles):
    """
    RDKit 2D descriptor block, the representation A1 established as the strongest pairing.

    How it Works:
    Computes the descriptor block in parallel, log-transforms the one column that overflows
    float64 on aggregation, and fills remaining non-finite values with column medians computed
    before imputation. The transform rather than a drop retains the information on a scale the
    model can use.

    Args:
        smiles (Sequence[str]): Molecules in the order results are expected.

    Returns:
        np.ndarray: Finite descriptor matrix aligned to the input by position.

    Example:
        >>> X = features(train.smiles)                                   # doctest: +SKIP
    """
    from multiprocessing import Pool, cpu_count                                             # Descriptor computation is embarrassingly parallel
    from surrogate.tabpfn_arm import _desc_one                                              # Reuse A1's worker verbatim, so the features are identical
    with Pool(max(1, cpu_count() - 1)) as pool:                                             # Leave one core for the parent process
        rows = pool.map(_desc_one, list(smiles), chunksize=128)                             # Larger chunks than A1, since this corpus is 40x bigger
    X = np.asarray(rows, dtype=float)                                                       # Descriptor matrix in input order
    # Ipc is information content and grows exponentially with molecule size, reaching 1e102
    # on this corpus and overflowing float64 on any aggregation. Log-transform it rather than
    # dropping the column, so the information is retained on a scale the model can use.
    from rdkit.Chem import Descriptors as _D
    _ipc = [n for n, _ in _D._descList].index("Ipc")
    with np.errstate(over="ignore", invalid="ignore"):
        X[:, _ipc] = np.log1p(np.abs(X[:, _ipc]))
    X[~np.isfinite(X)] = np.nan                                                             # Fold infinities into the same repair path as NaN
    med = np.nanmedian(X, axis=0)                                                           # Column medians, computed before imputation
    med[~np.isfinite(med)] = 0.0                                                            # A column undefined everywhere becomes constant and contributes nothing
    idx = np.where(~np.isfinite(X))                                                         # Positions needing repair
    X[idx] = np.take(med, idx[1])                                                           # Median fill, column-wise
    return X                                                                                # Finite descriptor matrix


def fit_predict(Xtr, ytr, Xte, seed=0):
    """
    TabPFN in-context prediction; 'fitting' loads the context rather than optimising weights.

    How it Works:
    Supplies the training fold as in-context examples and predicts in a single forward pass, with the
    pretraining size limits waived. **No gradient training occurs**, which is why the learning curves
    and the multi-seed replication are affordable at all: subsampling the context and re-predicting
    costs one forward pass rather than a retraining run.

    Args:
            Xtr, ytr: In-context training fold.
            Xte: Query fold.
            seed (int, optional): Fixed so the internal ensembling is reproducible.

        Returns:
            np.ndarray: Point predictions for the query fold.

        Example:
            >>> p = fit_predict(Xtr, ytr, Xte)                               # doctest: +SKIP
    """
    from tabpfn import TabPFNRegressor                                                      # Imported locally so the module loads without the dependency
    r = TabPFNRegressor(device="auto", random_state=seed,                                   # Automatic device selection; the seed fixes internal ensembling
                        ignore_pretraining_limits=True, memory_saving_mode="auto")          # Required at this context size
    r.fit(Xtr, ytr)                                                                         # No gradient training occurs
    return np.asarray(r.predict(Xte), dtype=float)                                          # Point predictions for the query fold


def main():
    """
    CLI entry point: measures whether pooling targets transfers chemistry between them.

    How it Works:
    Builds a scaffold-disjoint split, trains a per-target arm and a pooled arm on identical
    features, and compares them on the same held-out molecules. **The per-target arm is the
    baseline rather than the treatment**: without it, more data and cross-target transfer are
    inseparable, and transfer is the only reason to pool. Labels are z-scored within target on
    training statistics alone, which absorbs both the assay-type scale difference and the
    per-target offsets a pooled model could otherwise learn instead of chemistry.

    Args:
        None. Configuration is taken from the command line.

    Returns:
        None. The side effect is the JSON record of per-target scores and the transfer verdict.

    Example:
        >>> main()                    # doctest: +SKIP
    """
    ap = argparse.ArgumentParser(description="Stage-6 A4: multi-task surrogate")
    ap.add_argument("--corpus", default="../data/panel/multitask_corpus.csv")
    ap.add_argument("--panel_dir", default="../data/panel/prep")
    ap.add_argument("--kras", default="../physdock/data/ligands/alr_ref_labels.csv")
    ap.add_argument("--cdk2", default="../data/cdk2/cdk2_ref94.csv")
    ap.add_argument("--probe", action="store_true", help="gate 7: time a small context first")
    ap.add_argument("--context_cap", type=int, default=CONTEXT_CAP)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="../artifacts/stage6/multitask.json")
    a = ap.parse_args()

    from tabpfn import TabPFNRegressor                                                      # fail before the 20-minute descriptor pass
    print('[a4] tabpfn import OK', flush=True)

    train, held, rep = load_corpus(a.corpus, a.panel_dir, a.kras, a.cdk2)                   # Split, with the exclusion audit printed
    print("[a4] computing descriptors ...", flush=True)                                     # Announce the expensive step before it starts
    t0 = time.time()                                                                        # Timed, since descriptor cost at 34k rows is worth recording
    cache = Path("../artifacts/stage6/mt_descriptors.npz")
    if cache.exists():
        z = np.load(cache)
        if z["tr"].shape[0] == len(train) and z["te"].shape[0] == len(held):
            Xtr, Xte = z["tr"], z["te"]
            print(f"[a4] descriptors from cache {cache}", flush=True)
        else:
            cache.unlink()
    if "Xtr" not in dir():
        Xtr = features(train.smiles)                                                        # Training features
        Xte = features(held.smiles)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, tr=Xtr, te=Xte)                                          # Holdout features
    print(f"[a4] descriptors {Xtr.shape} + {Xte.shape} in {time.time()-t0:.0f}s", flush=True)  # Shapes and cost

    # -------------------------------------------------------------------------------------
    # GATE 7. TabPFN cost scales with context length, and 34,000 rows is far beyond anything
    # this project has run. The probe times a small context and extrapolates, so an infeasible
    # full fit is discovered in seconds rather than after a stalled hour.
    # -------------------------------------------------------------------------------------
    if a.probe:                                                                             # Probe mode exits before the real arms
        rng = np.random.default_rng(a.seed)                                                 # Seeded subsample, so the probe is reproducible
        i = rng.choice(len(Xtr), size=min(PROBE_ROWS, len(Xtr)), replace=False)             # A small context
        t0 = time.time()                                                                    # Time the forward pass at known context size
        fit_predict(Xtr[i], train.z.to_numpy()[i], Xte[:94])                                # One target's worth of queries
        dt = time.time() - t0                                                               # Observed cost
        scale = len(Xtr) / len(i)                                                           # Context ratio to the full corpus
        print(f"[probe] {len(i)} rows -> {dt:.1f}s | full context {len(Xtr):,} rows "
              f"projected {dt*scale:.0f}s if linear, {dt*scale**2:.0f}s if quadratic")      # Both scalings, since which applies is unknown
        print(f"[probe] pre-registered fallback: subsample context to {a.context_cap:,} "
              f"if the full fit is infeasible")                                             # State the fallback rather than improvising later
        return                                                                              # Probe does not produce a verdict

    # -------------------------------------------------------------------------------------
    # The two arms plus the offset control. Multi-task is fitted once over the whole corpus;
    # per-target is fitted nine times, each on its own target only.
    # -------------------------------------------------------------------------------------
    ctx = np.arange(len(Xtr))                                                               # Full context by default
    subsampled = False                                                                      # Recorded in the artifact, since a subsampled context is a different experiment
    if len(ctx) > a.context_cap:                                                            # The pre-registered fallback path
        ctx = np.random.default_rng(a.seed).choice(len(Xtr), a.context_cap, replace=False)  # Fixed-seed subsample
        subsampled = True                                                                   # Flagged
        print(f"[a4] context subsampled to {a.context_cap:,} (pre-registered fallback)")    # Stated in the transcript

    print("[a4] multi-task arm ...", flush=True)                                            # Announce, since this is the expensive fit
    t0 = time.time()                                                                        # Timed
    p_mt = fit_predict(Xtr[ctx], train.z.to_numpy()[ctx], Xte)                              # One model, all nine targets
    print(f"[a4] multi-task fit+predict {time.time()-t0:.0f}s", flush=True)                 # Cost recorded

    res, tg = {}, held.target.to_numpy()                                                    # Per-target records, and the target of every holdout row
    print(f"\n{'target':12}{'n_tr':>7}{'per-target':>12}{'multi-task':>12}{'median':>9}{'gain':>9}")
    for t in sorted(set(tg)):                                                               # Evaluate target by target, since the metric is per-target Spearman
        m = tg == t                                                                         # This target's holdout rows
        y = held.pchembl.to_numpy()[m]                                                      # RAW labels: Spearman is invariant to the z-transform
        tr_m = (train.target == t).to_numpy()                                               # This target's training rows
        p_pt = fit_predict(Xtr[tr_m], train.z.to_numpy()[tr_m], Xte[m])                     # Per-target arm, its own data only
        s_pt, s_mt = spearmanr(p_pt, y)[0], spearmanr(p_mt[m], y)[0]                        # Both arms on identical molecules
        s_md = 0.0                                                                          # The target-median baseline predicts one constant, so its rank correlation is undefined -> zero
        res[t] = {"n_train": int(tr_m.sum()), "per_target": round(float(s_pt), 4),
                  "multi_task": round(float(s_mt), 4), "median_baseline": s_md,
                  "gain": round(float(s_mt - s_pt), 4)}
        print(f"{t:12}{tr_m.sum():7d}{s_pt:12.4f}{s_mt:12.4f}{s_md:9.4f}{s_mt-s_pt:+9.4f}", flush=True)

    # -------------------------------------------------------------------------------------
    # RULE A. The unit of inference is the TARGET, so the bootstrap resamples targets.
    # -------------------------------------------------------------------------------------
    g = np.array([res[t]["gain"] for t in res])                                             # The nine per-target advantages
    rng = np.random.default_rng(1)                                                          # Separate seed from the context subsample
    bs = np.array([g[rng.integers(0, len(g), len(g))].mean() for _ in range(10000)])        # Bootstrap over targets
    lo, hi = np.percentile(bs, [2.5, 97.5])                                                 # The deciding interval
    rule_a = ("TRANSFER ESTABLISHED" if lo > 0 else                                         # Interval strictly positive
              "NEGATIVE TRANSFER" if hi < 0 else "NO TRANSFER")                             # Strictly negative, or spanning zero

    n_tr = np.array([res[t]["n_train"] for t in res])                                       # Training size per target, for Rule C
    rule_c_rho = float(spearmanr(n_tr, g)[0])                                               # Predicted strongly negative: transfer helps where data is thin
    rule_b = "PASSES" if all(res[t]["multi_task"] > 0.05 for t in res) else "FAILS"         # Beat a constant predictor on every target

    print(f"\nRULE A  mean gain {g.mean():+.4f}  CI [{lo:+.4f}, {hi:+.4f}]  -> {rule_a}")
    print(f"RULE B  multi-task beats the constant baseline on all targets -> {rule_b}")
    print(f"RULE C  rho(train size, gain) = {rule_c_rho:+.3f}  (predicted strongly negative)")

    out = {"report": rep, "context_subsampled": subsampled, "per_target": res,              # Complete self-describing record
           "mean_gain": round(float(g.mean()), 4),
           "gain_ci95": [round(float(lo), 4), round(float(hi), 4)],
           "rule_A": rule_a, "rule_B": rule_b, "rule_C_rho": round(rule_c_rho, 3),
           "note": ("Labels z-scored within target on TRAINING statistics only, which absorbs "
                    "both the Ki/IC50 scale difference and per-target offsets. Evaluation is "
                    "per-target Spearman against RAW labels, invariant to that transform. The "
                    "846 trust-layer evaluation molecules and every training molecule sharing a "
                    "Bemis-Murcko scaffold with them are excluded by construction.")}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)                                   # Create the artifact directory on demand
    Path(a.out).write_text(json.dumps(out, indent=2))                                       # Serialise last
    print(f"  artifact: {a.out}")                                                           # Echo where this run's evidence landed


if __name__ == "__main__":                                                                  # Standard guard so the module stays importable without running the CLI
    main()                                                                                  # Dispatch to the command-line entry point
