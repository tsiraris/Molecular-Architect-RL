"""
======================================================================================
Stage-7 A9b — Where Does Each ADMET Oracle Actually Stop Working?
======================================================================================

Role in the Pipeline:
A9 qualified six ADMET endpoints and gated all six. Every model beat its trivial baseline
comfortably -- Caco-2 at Spearman +0.8286, lipophilicity +0.8584, solubility +0.7768, hERG at
AUROC 0.9158, CYP3A4 0.9479, AMES 0.8039 -- yet panel coverage at the 0.40 Tanimoto gate ran
from 1.4% to 15.5%, mean roughly 10%.

**The gate threshold was imported, not measured, and that was an error.** The value 0.40 comes
from this project's affinity-surrogate applicability gate, which was calibrated for SINGLE-TARGET
KRAS chemistry on 1,917 molecules. The ADMET models are trained on 910 to 12,328 STRUCTURALLY
DIVERSE compounds, so their training sets span chemical space rather than one target's
structure-activity landscape, and there is no reason their applicability boundary should sit at
the same place.

A9's own Rule C supplies independent evidence that it does not. In the most novel tier measured,
Tanimoto below 0.35, performance barely degrades on four of six endpoints: Caco-2 falls 0.026,
AMES 0.021, solubility 0.066, CYP3A4 0.106. **The models work below the threshold that excluded
them.**

WHAT THIS MODULE DOES, AND WHAT IT DELIBERATELY DOES NOT:
It measures where each endpoint's performance ACTUALLY falls off, using strata finer than A9's
three bands and extending below 0.35 where A9 did not look. **It does not retroactively change
A9's verdict.** Rule B returned GATED at 0.40 and that stands as executed; adjusting a
pre-registered threshold after seeing results is the post-hoc move this project refuses. This is
a new measurement with its own rules, fixed before it ran.

--------------------------------------------------------------------------------------
PRE-REGISTERED DECISION RULES, fixed before this module was run
--------------------------------------------------------------------------------------

    RULE A - the empirical boundary, per endpoint.
        Performance is measured in eight Tanimoto strata from 0.00 to 0.80. **The boundary is
        the lowest stratum at which performance remains within 15% of the endpoint's overall
        scaffold-split value**, with all lower strata also within that band -- so a single
        favourable stratum below a failing one cannot define the boundary.
        For classification the comparison is on (AUROC - 0.5), the discriminative part, because
        a 15% relative drop on raw AUROC is not comparable to the same drop on a correlation.

    RULE B - coverage at the empirical boundary.
        Panel coverage recomputed at each endpoint's own boundary from Rule A.
        >= 50% -> USABLE: the endpoint can contribute to the reward for most molecules
        < 50%  -> GATED: it contributes only inside its domain and abstains outside

    RULE C - the control, and it can void Rule A.
        A boundary found by scanning eight strata could be a threshold selected on noise. Each
        endpoint's stratum values are therefore compared against a null in which the
        molecule-to-novelty assignment is permuted 200 times, preserving both the performance
        distribution and the stratum sizes while destroying the association between them.
        observed monotone trend beyond the null's 95th percentile -> REAL BOUNDARY
        otherwise -> NO MEASURABLE BOUNDARY, and the endpoint's performance does not depend on
            novelty in a way this data can resolve, so Rule A's boundary is not used

    RULE D - the aggregate decision for the pipeline.
        Endpoints USABLE at their empirical boundary, out of six.
        >= 3 -> ADMET ENTERS THE REWARD, gated per endpoint
        < 3  -> ADMET BECOMES A HARD FILTER on generated molecules rather than a reward term,
            because a term active on a minority of molecules is not a multi-objective
            optimisation signal, and ungating it would have the generator optimise against
            predictions the model has no basis for -- fault R9 in a new component

PRIOR EXPECTATIONS, recorded so they can be scored:
    A: boundaries land between 0.15 and 0.25 for the four large endpoints. hERG and Caco-2, the
       two small sets, are expected to be noisier and may return NO MEASURABLE BOUNDARY.
    B: coverage rises from roughly 10% to somewhere between 40% and 70%.
    D: ADMET ENTERS THE REWARD, on three or four endpoints rather than six.

Nine recorded predictions have failed across Stages 6 and 7 and two have held, including the
threshold this module exists to correct. These are recorded on the same terms.

CLI:
    python -m admet.empirical_domain
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

STRATA = [(0.00, 0.10), (0.10, 0.15), (0.15, 0.20), (0.20, 0.25),                           # Finer than A9's three bands, and extending below 0.35 where A9 did not look
          (0.25, 0.35), (0.35, 0.50), (0.50, 0.70), (0.70, 1.01)]
TOL = 0.15                                                                                  # A stratum counts as intact if performance is within 15% of the endpoint's overall value
MIN_STRATUM = 25                                                                            # Below this a stratum's metric carries no interpretation and is not used
N_PERM = 200                                                                                # Permutations for Rule C
USABLE_THR = 0.50                                                                           # Panel coverage at which an endpoint contributes to the reward ungated


def perf(task, ytrue, pred):
    """
    Endpoint performance, on the scale each task is judged by.

    How it Works:
    Dispatches on task type because the two are judged by different quantities: regression by
    rank correlation, which is what the downstream ranking consumes, and classification by AUROC.
    A single-class stratum returns NaN rather than a degenerate 0.5, because an undefined metric
    reported as chance would be indistinguishable from a genuinely uninformative model.

    Args:
        task (str): Either "regression" or "classification".
        ytrue (np.ndarray): Measured labels for this stratum.
        pred (np.ndarray): Model predictions, or positive-class probabilities.

    Returns:
        float: Spearman correlation or AUROC, or NaN where the metric is undefined.

    Example:
        >>> perf("regression", y, p)                                     # doctest: +SKIP
    """
    if task == "regression":                                                                # Continuous endpoint
        r = spearmanr(pred, ytrue)[0]                                                       # Rank correlation, the quantity this pipeline consumes
        return float(r) if np.isfinite(r) else np.nan                                       # NaN rather than a fabricated zero
    from sklearn.metrics import roc_auc_score                                               # Binary endpoint
    if len(set(ytrue.astype(int))) < 2:                                                     # AUROC is undefined on a single-class stratum
        return np.nan                                                                       # Report undefined rather than a degenerate 0.5
    return float(roc_auc_score(ytrue.astype(int), pred))                                    # Discrimination


def discriminative(task, v):
    """
    Puts both task types on a comparable scale for the tolerance test.

    How it works:
    A 15% relative drop on a raw AUROC is not the same quantity as a 15% drop on a Spearman
    correlation, because AUROC's floor is 0.5 rather than 0. **Classification values are
    therefore shifted to (AUROC − 0.5), the discriminative part**, so the same tolerance means
    the same thing on both.

    Args:
        task (str): Either "regression" or "classification".
        v (float): The raw metric value.

    Returns:
        float: The value shifted onto a common scale, so a relative tolerance means the same
        thing for both task types.

    Example:
        >>> discriminative("classification", 0.88)
        0.38
    """
    return v if task == "regression" else v - 0.5                                           # The part of the metric that carries information


def main():
    """
    CLI entry point: measures where each ADMET endpoint's performance actually falls off.

    How it Works:
    Scans eight novelty strata and identifies the lowest at which performance remains within
    tolerance of the endpoint's overall value, requiring every stratum above it to be intact
    as well -- so a single favourable stratum beneath a failing one cannot define a boundary.
    Classification endpoints are compared on the discriminative part of AUROC rather than its
    raw value, because a metric with a floor of 0.5 does not tolerate the same relative drop
    as a correlation.

    Args:
        None. Configuration is taken from the command line.

    Returns:
        None. The side effect is the JSON record of per-endpoint boundaries and recomputed coverage.

    Example:
        >>> main()                    # doctest: +SKIP
    """
    ap = argparse.ArgumentParser(description="Stage-7 A9b: empirical ADMET domain boundaries")
    ap.add_argument("--cache", default="../data/admet")
    ap.add_argument("--panel_dir", default="../data/panel/prep")
    ap.add_argument("--kras", default="../physdock/data/ligands/alr_ref_labels.csv")
    ap.add_argument("--cdk2", default="../data/cdk2/cdk2_ref94.csv")
    ap.add_argument("--qual", default="../artifacts/stage7/admet_qualification.json")
    ap.add_argument("--out", default="../artifacts/stage7/admet_empirical_domain.json")
    a = ap.parse_args()

    from tabpfn import TabPFNRegressor, TabPFNClassifier                                    # Both needed; importing one would not catch the other
    print("[a9b] tabpfn import OK", flush=True)                                             # The fail-fast gate
    from admet.qualify_admet import descriptors, scaffold_split, nn_tanimoto                # Reuse A9's exact featurisation and split, so the two measurements are comparable
    qual = json.loads(Path(a.qual).read_text())                                             # A9's record, for the overall values the tolerance is relative to
    man = json.loads((Path(a.cache) / "manifest.json").read_text())                         # Endpoint tasks and digests

    # -------------------------------------------------------------------------------------
    # The panel, loaded once. Coverage is always measured against a training fold, never
    # against a whole endpoint, because a model's domain is set by what it was fitted on.
    # -------------------------------------------------------------------------------------
    frames = [pd.read_csv(f)[["smiles"]] for f in sorted(Path(a.panel_dir).glob("*_ref94.csv"))]
    frames += [pd.read_csv(p)[["smiles"]] for p in (a.kras, a.cdk2) if Path(p).exists()]
    panel = pd.concat(frames, ignore_index=True).smiles.to_numpy()                          # The 846 evaluation molecules
    print(f"[a9b] panel: {len(panel)} molecules\n")                                         # The query set for Rule B

    res = {}                                                                                # Per-endpoint records
    for name, meta in ((k, v) for k, v in man.items() if not k.startswith("_")):            # Skip the version key
        task = meta["task"]                                                                 # regression or classification
        df = pd.read_csv(Path(a.cache) / f"{name}.csv")                                     # The hashed snapshot A9 used
        smi, y = df["smiles"].to_numpy(), df["y"].to_numpy(dtype=float)                     # Structures and labels
        tr, te = scaffold_split(smi)                                                        # The same split function A9 used, so figures are comparable
        X = descriptors(smi)                                                                # Same descriptor block as A9 and the affinity surrogate

        # Fit once on the training fold, then evaluate the SAME predictions within each stratum.
        # Refitting per stratum would confound the boundary with training-set size.
        if task == "regression":                                                            # Continuous endpoint
            m = TabPFNRegressor(device="auto", random_state=0, ignore_pretraining_limits=True)
            m.fit(X[tr], y[tr]); pred = np.asarray(m.predict(X[te]), dtype=float)           # One fit, one prediction vector
        else:                                                                               # Binary endpoint
            m = TabPFNClassifier(device="auto", random_state=0, ignore_pretraining_limits=True)
            m.fit(X[tr], y[tr].astype(int))                                                 # In-context
            pred = np.asarray(m.predict_proba(X[te]), dtype=float)[:, 1]                    # Positive-class probability
        overall = perf(task, y[te], pred)                                                   # The value the tolerance band is relative to
        nn = nn_tanimoto(smi[te], smi[tr])                                                  # Each test molecule's distance from the training fold

        # ---- RULE A: scan the strata and find the lowest intact one --------------------
        band = discriminative(task, overall) * (1 - TOL)                                    # The tolerance floor, on the discriminative scale
        strat = {}                                                                          # Per-stratum record
        for lo, hi in STRATA:                                                               # Walk from most novel to most familiar
            k = np.isfinite(nn) & (nn >= lo) & (nn < hi)                                    # Half-open membership, so no molecule is double-counted
            if k.sum() < MIN_STRATUM:                                                       # Too thin to interpret
                continue                                                                    # Omit rather than report a value a rule might act on
            v = perf(task, y[te][k], pred[k])                                               # Performance within this stratum
            if np.isfinite(v):                                                              # Undefined strata are dropped, not imputed
                strat[f"{lo:.2f}-{hi:.2f}"] = {"n": int(k.sum()), "value": round(v, 4),
                                               "intact": bool(discriminative(task, v) >= band)}
        keys = list(strat)                                                                  # Ordered most novel first, matching STRATA
        boundary = None                                                                     # The lowest stratum from which every stratum upward is intact
        for i, kk in enumerate(keys):                                                       # Scan upward from the most novel stratum
            if all(strat[k2]["intact"] for k2 in keys[i:]):                                 # Every stratum at or above this one holds
                boundary = float(kk.split("-")[0])                                          # The lower edge of that stratum is the boundary
                break                                                                       # The lowest such stratum wins

        # ---- RULE C: is the trend real, or a threshold selected on noise? --------------
        vals = np.array([strat[k2]["value"] for k2 in keys])                                # Stratum values, most novel first
        obs_trend = float(spearmanr(np.arange(len(vals)), vals)[0]) if len(vals) >= 3 else np.nan
        rng = np.random.default_rng(0)                                                      # Seeded, so the null is reproducible
        null = []                                                                           # Trend under a destroyed novelty-to-molecule association
        sizes = [strat[k2]["n"] for k2 in keys]                                             # Stratum sizes, preserved by the permutation
        for _ in range(N_PERM):                                                             # Reassign molecules to strata at random, keeping sizes fixed
            idx = rng.permutation(len(pred))                                                # A random ordering of the test fold
            pos, vs = 0, []                                                                 # Cursor into the shuffled order, and the resulting stratum values
            for n_ in sizes:                                                                # Carve the shuffle into blocks of the original stratum sizes
                sel = idx[pos:pos + n_]; pos += n_                                          # This pseudo-stratum
                vs.append(perf(task, y[te][sel], pred[sel]))                                # Its performance
            vs = np.array(vs)                                                               # Vectorise
            if np.isfinite(vs).all() and len(vs) >= 3:                                      # Contribute only when fully defined
                null.append(float(spearmanr(np.arange(len(vs)), vs)[0]))                    # Its trend
        null = np.array(null)                                                               # The null distribution of trends
        p95 = float(np.percentile(np.abs(null), 95)) if len(null) else np.nan               # Two-sided cutoff
        real = bool(np.isfinite(obs_trend) and abs(obs_trend) > p95)                        # Rule C's verdict

        # ---- RULE B: coverage at the endpoint's OWN boundary ---------------------------
        thr = boundary if (boundary is not None and real) else 0.40                         # Fall back to A9's gate when no boundary is established
        nn_panel = nn_tanimoto(panel, smi[tr])                                              # Panel molecules against this endpoint's training fold
        cov = float(np.mean(nn_panel[np.isfinite(nn_panel)] >= thr))                        # Coverage at that threshold

        res[name] = {"task": task, "n": int(len(smi)), "sha256_16": meta["sha256_16"],
                     "overall": round(overall, 4), "strata": strat,
                     "boundary": boundary, "trend_rho": round(obs_trend, 4) if np.isfinite(obs_trend) else None,
                     "trend_null_p95": round(p95, 4) if np.isfinite(p95) else None,
                     "rule_C": "REAL BOUNDARY" if real else "NO MEASURABLE BOUNDARY",
                     "threshold_used": thr, "coverage_at_boundary": round(cov, 4),
                     "coverage_at_0.40": qual["endpoints"][name]["panel_in_domain"],
                     "rule_B": "USABLE" if cov >= USABLE_THR else "GATED"}
        print(f"{name:26} overall {overall:+.4f} | boundary "
              f"{('%.2f' % boundary) if boundary is not None else '  - '} | {res[name]['rule_C']:22}"
              f" | coverage {qual['endpoints'][name]['panel_in_domain']:5.1%} -> {cov:5.1%}"
              f" -> {res[name]['rule_B']}", flush=True)                                     # One line per endpoint, showing both coverages

    usable = [k for k, v in res.items() if v["rule_B"] == "USABLE"]                         # Endpoints usable ungated
    rule_d = ("ADMET ENTERS THE REWARD" if len(usable) >= 3 else "ADMET BECOMES A HARD FILTER")
    print(f"\nUSABLE at empirical boundary: {len(usable)}/6 {usable}")
    print(f"RULE D -> {rule_d}")

    out = {"endpoints": res, "usable": usable, "rule_D": rule_d, "tolerance": TOL,          # The artifact the reward integration reads
           "note": ("A9 gated all six endpoints at a 0.40 Tanimoto threshold IMPORTED from the "
                    "affinity surrogate, which was calibrated for single-target KRAS chemistry "
                    "on 1,917 molecules. The ADMET models train on 910-12,328 structurally "
                    "diverse compounds and have no reason to share that boundary. A9's verdict "
                    "stands as executed; this is a separate measurement of where each endpoint "
                    "actually stops working, with its own pre-registered rules. Classification "
                    "tolerances are applied to (AUROC - 0.5) so they are comparable to "
                    "correlations.")}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)                                   # Create the artifact directory on demand
    Path(a.out).write_text(json.dumps(out, indent=2))                                       # Serialise last
    print(f"  artifact: {a.out}")                                                           # Echo where this run's evidence landed


if __name__ == "__main__":                                                                  # Standard guard so the module stays importable without running the CLI
    main()                                                                                  # Dispatch to the command-line entry point
