"""
======================================================================================
Stage-6 A6 — Learning Curves: Is Data Still the Binding Constraint?
======================================================================================

Role in the Pipeline:
A4 settled two of the three expansion axes. Adding TARGETS does not help: Rule A returned NO
TRANSFER at a mean gain of -0.0198, so cross-target chemistry contributes nothing measurable.
Adding ASSAY TYPES is ruled out by design, since the single-type-per-target rule is what makes
the Ki/IC50 confound tractable at all.

**The third axis has never been tested: does adding more molecules WITHIN a target still help?**
Fault R9's diagnosis was that the surrogate's applicability domain is bounded by its training
coverage, which implies more data helps. But that diagnosis was made about a 1,917-molecule
single-target model, and the per-target sets now run from 706 to 7,236. Whether the curve has
flattened is an empirical question that has never been asked, and the answer decides whether
further data collection is the highest-value move or wasted effort.

Why This Is Cheap:
TabPFN performs no gradient training -- the training fold is supplied as context and prediction
is a forward pass. Subsampling the context and re-predicting therefore costs a forward pass per
point, not a retraining run. Nine targets at five fractions with three seeds is 135 forward
passes over contexts of at most 7,236 rows, which A4 measured at 45 seconds for 26,627.

Design:
For each target, the training set is subsampled at 10/25/50/75/100% and the model is evaluated on
that target's fixed 94-molecule holdout. **The holdout never changes**, so every point on a
target's curve is measured against identical molecules and the curve is a within-target paired
quantity. Three subsampling seeds per fraction, because a single draw at 10% is a poor estimate
of what 10% of the data can do.

THE CONTROL THAT MAKES THIS INTERPRETABLE:
A curve that rises could mean data helps, or could mean the subsample at low fractions happened
to omit the chemistry the holdout needs. **Subsampling is therefore stratified by potency decile**,
so every fraction spans the same label range and a low-fraction model is not handicapped by having
seen only potent compounds. Without this, the curve would partly measure sampling bias.

PRE-REGISTERED DECISION RULES, fixed before this module was run:

    RULE A - has the curve flattened?
    Per target, the gain from 75% to 100% of available data, bootstrapped over targets.
        CI excludes zero, positive  -> STILL RISING. Data is the binding constraint and
            expanding the per-target corpora is the highest-value next move.
        CI includes zero            -> PLATEAUED. More molecules of the same kind will not
            help; the constraint is elsewhere, and collection effort should be redirected.

    RULE B - where does the curve bend?
    The smallest fraction whose mean Spearman is within 0.02 of the 100% value, reported per
    target. This is the practically useful number: it says how much of each corpus is doing the
    work.

    RULE C - does corpus size predict the remaining headroom?
    Spearman between a target's training size and its 75-to-100% gain, across the nine targets.
        **Predicted negative**: targets with less data should have more headroom left.
        A flat or positive relationship means headroom is not governed by corpus size, and
        Rule A's aggregate would then be hiding two different regimes.

PRIOR EXPECTATIONS, recorded so they can be scored:
    A: PLATEAUED. A4 showed per-target Spearmans of 0.73-0.92 across corpora spanning an order
       of magnitude in size (706 to 7,236), with no visible relationship between the two -- HSP90
       at 706 molecules scores 0.7464 while BRD4 at 7,236 scores 0.8380. That is not what a
       steeply rising curve looks like.
    B: the bend arrives early, somewhere around 25-50%.
    C: uncertain. Nine targets, and A4's Rule C failed on exactly this kind of nine-point
       ordering.

CLI:
    python -m surrogate.learning_curve
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.stats import spearmanr

FRACTIONS = (0.10, 0.25, 0.50, 0.75, 1.00)                                                  # Subsample fractions; 10% is included because a steep early rise would be visible only there
SEEDS = (0, 1, 2)                                                                           # Subsampling seeds per fraction, so a single unlucky draw cannot define a point
DECILES = 10                                                                                # Potency strata for the stratified subsample, matching the panel's own stratification


def stratified_subsample(y, frac, rng):
    """
    Draws a subsample that preserves the potency distribution.

    How it works:
    Splits the training labels into deciles and draws the same fraction from each, so every
    subsample spans the full label range. **Without this the curve would partly measure
    sampling bias**: a uniform draw at 10% can miss the potent tail entirely, and a model that
    never saw a potent compound would score poorly for a reason unrelated to corpus size.

    Args:
        y (np.ndarray): Training labels.
        frac (float): Fraction to retain.
        rng (np.random.Generator): Seeded.

    Returns:
        np.ndarray: Indices of the retained rows.

    Example:
        >>> len(stratified_subsample(np.arange(100.), 0.5, np.random.default_rng(0)))
        50
    """
    # -------------------------------------------------------------------------------------
    # Decile edges from the labels themselves rather than from a fixed grid, so the strata are
    # equally populated whatever the target's potency distribution looks like.
    # -------------------------------------------------------------------------------------
    if frac >= 1.0:                                                                         # The full-data point needs no draw and must be exactly the whole set
        return np.arange(len(y))                                                            # Every row
    edges = np.percentile(y, np.linspace(0, 100, DECILES + 1))                              # Equally-populated strata by construction
    edges[-1] += 1e-9                                                                       # Nudge the top edge so the maximum falls inside the last bin
    keep = []                                                                               # Indices retained, accumulated stratum by stratum
    for lo, hi in zip(edges[:-1], edges[1:]):                                               # Walk the deciles
        idx = np.where((y >= lo) & (y < hi))[0]                                             # Rows in this potency band
        if len(idx) == 0:                                                                   # A band can be empty when labels are heavily tied
            continue                                                                        # Nothing to draw
        k = max(1, int(round(frac * len(idx))))                                             # At least one row per non-empty band, so no band is dropped entirely
        keep.append(rng.choice(idx, size=min(k, len(idx)), replace=False))                  # Draw without replacement
    return np.concatenate(keep)                                                             # The stratified subsample


def main():
    """
    CLI entry point: measures whether more molecules per target would still help.

    How it Works:
    Subsamples each target's training set at five fractions and evaluates every point against
    that target's unchanged holdout, so each curve is a within-target paired quantity.
    **Subsampling is stratified by potency decile**: a uniform draw at ten percent can miss the
    potent tail entirely, and a model that never saw a potent compound would score poorly for
    a reason unrelated to corpus size.

    Args:
        None. Configuration is taken from the command line.

    Returns:
        None. The side effect is the JSON record of per-target curves and bend points.

    Example:
        >>> main()                    # doctest: +SKIP
    """
    ap = argparse.ArgumentParser(description="Stage-6 A6: per-target learning curves")
    ap.add_argument("--corpus", default="../data/panel/multitask_corpus.csv")
    ap.add_argument("--cache", default="../artifacts/stage6/mt_descriptors.npz")
    ap.add_argument("--panel_dir", default="../data/panel/prep")
    ap.add_argument("--kras", default="../physdock/data/ligands/alr_ref_labels.csv")
    ap.add_argument("--cdk2", default="../data/cdk2/cdk2_ref94.csv")
    ap.add_argument("--out", default="../artifacts/stage6/learning_curve.json")
    a = ap.parse_args()

    from tabpfn import TabPFNRegressor                                                      # Imported at the top of main so a missing dependency costs one second, not twenty minutes
    print("[a6] tabpfn import OK", flush=True)                                              # The fail-fast gate, learned the hard way in A4
    from surrogate.multitask import load_corpus                                             # Reuse A4's split verbatim, so the curves describe the same experiment

    train, held, _ = load_corpus(a.corpus, a.panel_dir, a.kras, a.cdk2)                     # Identical exclusion audit to A4
    z = np.load(a.cache)                                                                    # A4's descriptor cache, with Ipc already log-transformed
    Xtr, Xte = z["tr"], z["te"]                                                             # Features for both folds
    assert Xtr.shape[0] == len(train) and Xte.shape[0] == len(held), \
        "descriptor cache does not match the current split; delete it and rerun A4"         # Hard stop on a shape mismatch
    tg = held.target.to_numpy()                                                             # Target of every holdout row
    ytr_all, yte_all = train.z.to_numpy(), held.pchembl.to_numpy()                          # z-scored training labels; RAW holdout labels, since Spearman is invariant

    res = {}                                                                                # Per-target curves
    print(f"\n{'target':12}{'n_tr':>7}" + "".join(f"{int(f*100):>8}%" for f in FRACTIONS))
    t0 = time.time()                                                                        # Timed, since the whole point is that this is cheap
    for t in sorted(set(tg)):                                                               # Walk targets in a fixed order
        m, tr_m = tg == t, (train.target == t).to_numpy()                                   # This target's holdout and training rows
        Xt, yt = Xtr[tr_m], ytr_all[tr_m]                                                   # This target's training fold
        Xq, yq = Xte[m], yte_all[m]                                                         # Its fixed 94-molecule holdout, identical at every fraction
        curve = {}                                                                          # Fraction to the mean Spearman over seeds
        for f in FRACTIONS:                                                                 # Walk the fractions from smallest to largest
            scores = []                                                                     # One score per subsampling seed
            for s in SEEDS:                                                                 # Repeat the draw, so a single unlucky subsample cannot define the point
                idx = stratified_subsample(yt, f, np.random.default_rng(s))                 # Potency-stratified draw
                r = TabPFNRegressor(device="auto", random_state=0,                          # Model seed fixed; only the DATA draw varies
                                    ignore_pretraining_limits=True)                         # Same settings A4 and A5 used
                r.fit(Xt[idx], yt[idx])                                                     # In-context: no gradient training occurs
                scores.append(float(spearmanr(np.asarray(r.predict(Xq), float), yq)[0]))    # Score on the unchanged holdout
                if f >= 1.0:                                                                # The full-data point is deterministic, so repeating it would waste forward passes
                    break                                                                   # One evaluation suffices
            curve[f] = {"mean": round(float(np.mean(scores)), 4),                           # Mean across seeds
                        "sd": round(float(np.std(scores)), 4) if len(scores) > 1 else 0.0,
                        "n_used": int(len(idx))}                                            # Rows actually used, which differs slightly from frac*n after stratification
        res[t] = {"n_train": int(tr_m.sum()), "curve": {str(k): v for k, v in curve.items()},
                  "gain_75_100": round(curve[1.00]["mean"] - curve[0.75]["mean"], 4)}       # The quantity Rule A reads
        print(f"{t:12}{tr_m.sum():7d}" + "".join(f"{curve[f]['mean']:9.4f}" for f in FRACTIONS),
              flush=True)                                                                   # One row per target, printed as computed
    print(f"\n[a6] {len(res)} targets in {time.time()-t0:.0f}s")                            # Total cost, recorded

    # -------------------------------------------------------------------------------------
    # RULE A. The unit of inference is the target, so the bootstrap resamples targets -- the
    # same construction A1b, A4 and A5 used, which keeps every interval in this stage
    # comparable to every other.
    # -------------------------------------------------------------------------------------
    g = np.array([res[t]["gain_75_100"] for t in res])                                      # Per-target headroom between 75% and 100%
    rng = np.random.default_rng(1)                                                          # Separate seed from the subsampling
    bs = np.array([g[rng.integers(0, len(g), len(g))].mean() for _ in range(10000)])        # Bootstrap over targets
    lo, hi = np.percentile(bs, [2.5, 97.5])                                                 # The deciding interval
    rule_a = "STILL RISING" if lo > 0 else "PLATEAUED"                                      # Interval-based, never point-estimate-based

    # -------------------------------------------------------------------------------------
    # RULE B. The smallest fraction within 0.02 of the full-data score, per target. This is
    # the practically useful number: how much of each corpus is actually doing the work.
    # -------------------------------------------------------------------------------------
    bend = {}                                                                               # Target to the fraction at which the curve effectively reaches its plateau
    for t in res:                                                                           # Walk targets
        full = res[t]["curve"]["1.0"]["mean"]                                               # The full-data reference for this target
        hit = [f for f in FRACTIONS if res[t]["curve"][str(f)]["mean"] >= full - 0.02]      # Fractions within tolerance
        bend[t] = min(hit) if hit else 1.0                                                  # The smallest such fraction

    # -------------------------------------------------------------------------------------
    # RULE C. Does corpus size predict remaining headroom? A flat relationship would mean
    # Rule A's aggregate is averaging over two different regimes.
    # -------------------------------------------------------------------------------------
    n_tr = np.array([res[t]["n_train"] for t in res])                                       # Corpus size per target
    rho_c = float(spearmanr(n_tr, g)[0])                                                    # Predicted negative: less data should mean more headroom

    print(f"\nRULE A  mean 75->100% gain {g.mean():+.4f}  CI [{lo:+.4f}, {hi:+.4f}] -> {rule_a}")
    print(f"RULE B  curve reaches within 0.02 of full data at: "
          f"{ {t: f'{int(b*100)}%' for t, b in sorted(bend.items(), key=lambda x: x[1])} }")
    print(f"RULE C  rho(corpus size, headroom) = {rho_c:+.3f}  (predicted negative)")

    out = {"per_target": res, "mean_gain_75_100": round(float(g.mean()), 4),                # Complete self-describing record
           "gain_ci95": [round(float(lo), 4), round(float(hi), 4)],
           "rule_A": rule_a, "bend_fraction": {t: b for t, b in bend.items()},
           "rule_C_rho": round(rho_c, 3), "fractions": list(FRACTIONS), "seeds": list(SEEDS),
           "note": ("Subsampling is stratified by potency decile so every fraction spans the "
                    "same label range; a uniform draw at 10% can miss the potent tail entirely "
                    "and would make the curve partly a measure of sampling bias. The holdout is "
                    "fixed at 94 molecules per target and never changes, so each curve is a "
                    "within-target paired quantity. A4 established that adding TARGETS does not "
                    "help; this measures whether adding MOLECULES within a target still does.")}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)                                   # Create the artifact directory on demand
    Path(a.out).write_text(json.dumps(out, indent=2))                                       # Serialise last
    print(f"  artifact: {a.out}")                                                           # Echo where this run's evidence landed


if __name__ == "__main__":                                                                  # Standard guard so the module stays importable without running the CLI
    main()                                                                                  # Dispatch to the command-line entry point
