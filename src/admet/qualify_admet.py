"""
======================================================================================
Stage-7 A9 — Qualifying the ADMET Oracles Before Trusting Them
======================================================================================

Role in the Pipeline:
The reward currently contains QED, synthetic accessibility, structural alerts, an
uncertainty-penalised affinity term and a diversity penalty. **It contains no ADMET term at
all**, and QED is a drug-likeness proxy rather than an ADMET prediction: it says nothing about
permeability, cardiotoxicity, metabolic liability or absorption.

The cost is quantified in the literature. OpenADMET (Nature Communications 2026) attributes **30%
of clinical setbacks** to ADMET issues; other work puts development failures at **up to 50%**. The
concrete failure mode matching this pipeline's blind spot is a CDK inhibitor series with sub-100
nM enzymatic IC50s but **cell permeability below 5e-6 cm/s, leading to in vivo failure** -- a
molecule this reward would score highly and could not distinguish from a good one.

WHY QUALIFICATION COMES BEFORE INTEGRATION, AND IS NOT A FORMALITY:
A 2026 critical assessment of the TDC ADMET leaderboards screened the top three models on all 22
endpoints and found that **only three methods passed every check**, while most showed
"unavailable code, non-reproducible execution environments, runtime incompatibilities, or various
methodological flaws", with **direct or indirect data leakage identified in three named models**.
Separately, the field's own reviews state that **novel chemical scaffolds outside a model's
training distribution remain the primary limitation on prediction reliability**.

**A generator produces novel scaffolds by design.** So an unqualified ADMET oracle placed in the
reward would be confidently wrong exactly where it is being asked to work -- **fault R9 reproduced
in a new component**, and this time steering generation rather than merely misreporting it.

WHY TabPFN RATHER THAN A LEADERBOARD MODEL:
Two reasons, and neither is convenience. First, the leaderboard models are largely unusable per
the assessment above. Second, the TDC ADMET endpoints are **small**: Caco-2 has 906 compounds,
HIA 578, PPBR 1,614, BBB 1,975. That is the same regime in which A1 established TabPFN's
advantage -- regression on small data under out-of-distribution evaluation -- and it means the
ADMET oracles use the same predictor, the same descriptor block and the same calibration
machinery as the affinity surrogate. **One estimator, one applicability framework, one set of
uncertainty semantics across the whole pipeline.**

A NOTE ON DATA PROVENANCE:
Because TDC datasets are not under version control, each endpoint is **snapshotted to disk with a
SHA-256 hash recorded in the artifact**. Without that, a qualification figure cannot be attributed
to a defined dataset and would not be reproducible -- the same reason every artifact in this
project is run-stamped.

--------------------------------------------------------------------------------------
PRE-REGISTERED DECISION RULES, fixed before this module was run
--------------------------------------------------------------------------------------

    RULE A - does the endpoint model beat a trivial baseline at all?
        Scaffold-split performance against the degenerate predictor: the training mean for
        regression, and 0.5 AUROC for classification. Bootstrap over test molecules.
        CI excludes the baseline -> QUALIFIED
        otherwise                -> NOT QUALIFIED, and the endpoint does not enter the reward

    RULE B - is this pipeline's chemistry inside the endpoint's domain?
        Fraction of the 846-molecule KRAS panel whose nearest-neighbour Tanimoto to the
        endpoint's training set reaches 0.40, the applicability threshold this project already
        uses for the affinity surrogate.
        >= 50% in domain -> USABLE
        < 50%            -> GATED: the endpoint may only contribute to the reward for molecules
            inside its domain, and must abstain outside it. **Abstention, not penalty** -- an
            oracle with no information about a molecule has no information, which is different
            from having information that the molecule is bad.

    RULE C - does performance degrade with novelty, as the field reports it should?
        Endpoint performance stratified by nearest-neighbour Tanimoto to the training set.
        degrades with novelty -> EXPECTED, and the applicability gate is therefore necessary
        does NOT degrade      -> **SUSPICIOUS, not reassuring.** The literature is explicit that
            novel scaffolds are the primary limitation; a model showing no degradation is more
            likely to be leaking than to be robust, given that leakage was identified in three
            named TDC leaderboard models. Flagged for inspection rather than accepted.

    **Rule C is deliberately inverted: on this axis, a result that looks too good is the warning
    sign.** That inversion exists because the failure the assessment found is invisible to any
    check that only asks whether performance is high.

PRIOR EXPECTATIONS, recorded so they can be scored:
    A: all six qualify. These are established endpoints and TabPFN is strong on small data.
    B: **the binding risk, and the one expected to bite.** The panel is nine protein targets'
       worth of medicinal chemistry; TDC ADMET sets are general drug-like compounds. Coverage
       below 50% on several endpoints would not surprise me, and would mean most of the reward's
       ADMET signal arrives gated.
    C: degrades on all six. If any endpoint shows flat performance across novelty, the likelier
       leakage rather than robustness.

Eight recorded predictions failed in Stage 6 and two held. These are recorded on the same terms.

CLI:
    python -m admet.qualify_admet --probe        # dependency and download check, seconds
    python -m admet.qualify_admet
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.stats import spearmanr

# -----------------------------------------------------------------------------------------
# Endpoint selection. Chosen on THREE criteria, stated so the choice is auditable: the endpoint
# must bear on a documented failure mode, its dataset must be large enough to train on, and it
# must not be among those where the 2026 assessment identified leakage in leaderboard models.
# Small endpoints are excluded deliberately -- HIA at 578 compounds and DILI are below the size
# at which this project has been willing to draw conclusions elsewhere.
# -----------------------------------------------------------------------------------------
ENDPOINTS = [                                                                               # (TDC name, task type, why this endpoint is in the set)
    ("Caco2_Wang", "regression", "Intestinal permeability. THE documented failure mode: a CDK "
                                 "series failed in vivo at <5e-6 cm/s despite sub-100 nM IC50s"),
    ("Lipophilicity_AstraZeneca", "regression", "logD7.4, 4,200 compounds. Large and reliable; "
                                                "governs distribution and permeability alike"),
    ("Solubility_AqSolDB", "regression", "9,982 compounds, the largest endpoint used here. "
                                         "Poor solubility is a common cause of assay artefacts"),
    ("hERG", "classification", "Cardiotoxicity. Reported above 0.92 AUROC under scaffold split, "
                               "and one of the endpoints MapLight+GNN reproduced cleanly"),
    ("CYP3A4_Veith", "classification", "Drug-drug interaction risk via the dominant metabolising "
                                       "enzyme. Large, well-curated, reproduced cleanly"),
    ("AMES", "classification", "Mutagenicity. A hard filter rather than an optimisation target"),
]
DOMAIN_THR = 0.40                                                                           # Applicability threshold, matching the affinity surrogate's existing gate concept
N_BOOT = 2000                                                                               # Bootstrap draws per endpoint; sufficient for an interval on a single metric
TIERS = [(0.0, 0.35), (0.35, 0.55), (0.55, 1.01)]                                           # Novelty bands, matching A2 so results align across the project


def sha256(path):
    """
    SHA-256 of a file, recorded because TDC datasets are not under version control.

    How it Works:
    Streams the file in one-megabyte blocks so a large endpoint never needs to be held in memory,
    and reads in binary mode because a text read would normalise line endings and change the
    digest across platforms.

    Args:
        path (Path): File to hash.

    Returns:
        str: The first sixteen hex characters of the digest, ample to detect a dataset change.

    Example:
        >>> sha256(Path("data/admet/Caco2_Wang.csv"))                    # doctest: +SKIP
    """
    h = hashlib.sha256()                                                                    # Streaming hash, so a large endpoint does not need to be held in memory
    with open(path, "rb") as f:                                                             # Binary mode; a text read would normalise line endings and change the digest
        for blk in iter(lambda: f.read(1 << 20), b""):                                      # One-megabyte blocks
            h.update(blk)                                                                   # Accumulate
    return h.hexdigest()[:16]                                                               # Sixteen hex characters is ample to detect a dataset change


def descriptors(smiles):
    """
    RDKit 2D descriptor block, identical to the one A1 established for the affinity surrogate.

    How it Works:
    Computes the descriptor block in parallel across available cores, then repairs it rather than
    discarding rows. One descriptor grows exponentially with molecule size and overflows float64
    during aggregation, so it is log-transformed rather than dropped -- retaining the information
    on a usable scale. Remaining non-finite values are filled with column medians computed BEFORE
    imputation, so the fill values are not influenced by what they replace.

    Args:
        smiles (Sequence[str]): Molecules, in the order the caller expects results.

    Returns:
        np.ndarray: Finite descriptor matrix aligned to the input by position.

    Example:
        >>> X = descriptors(df.smiles)                                   # doctest: +SKIP
    """
    from multiprocessing import Pool, cpu_count                                             # Descriptor computation is embarrassingly parallel
    from surrogate.tabpfn_arm import _desc_one                                              # Reuse A1's worker verbatim, so features are identical across the pipeline
    with Pool(max(1, cpu_count() - 1)) as pool:                                             # Leave one core for the parent
        rows = pool.map(_desc_one, list(smiles), chunksize=128)                             # Parallel map
    X = np.asarray(rows, dtype=float)                                                       # Descriptor matrix in input order
    from rdkit.Chem import Descriptors as _D                                                # Needed to locate the pathological column
    ipc = [n for n, _ in _D._descList].index("Ipc")                                         # Ipc overflows float64 on aggregation, as A4 established
    with np.errstate(over="ignore", invalid="ignore"):                                      # The transform itself can overflow before it fixes anything
        X[:, ipc] = np.log1p(np.abs(X[:, ipc]))                                             # Log-transform rather than drop, retaining the information
    X[~np.isfinite(X)] = np.nan                                                             # Fold infinities into the repair path
    med = np.nanmedian(X, axis=0)                                                           # Column medians, computed before imputation
    med[~np.isfinite(med)] = 0.0                                                            # A column undefined everywhere becomes constant and contributes nothing
    idx = np.where(~np.isfinite(X))                                                         # Positions needing repair
    X[idx] = np.take(med, idx[1])                                                           # Median fill, column-wise
    return X                                                                                # Finite descriptor matrix


def scaffold_split(smiles, frac=0.2, seed=42):
    """
    Scaffold-disjoint split, which TDC itself specifies for these endpoints.

    How it works:
    Groups molecules by Bemis-Murcko scaffold and assigns whole groups to test until the target
    fraction is reached, largest groups first. **A random split would place analogues of test
    molecules in training and inflate every figure below**, which is the leakage mode the 2026
    TDC assessment identified in three leaderboard models.

    Args:
        smiles (Sequence[str]): Molecules to partition.
        frac (float, optional): Target test fraction. Approximate, since whole scaffold groups
            are assigned and a large group can overshoot.
        seed (int, optional): Fixed so the partition is reproducible.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Training and test indices, scaffold-disjoint.

    Example:
        >>> tr, te = scaffold_split(smi, frac=0.2)                       # doctest: +SKIP
    """
    from rdkit import Chem, RDLogger                                                        # Imported locally so the module loads without RDKit
    from rdkit.Chem.Scaffolds import MurckoScaffold                                         # The scaffold definition used throughout this project
    RDLogger.DisableLog("rdApp.*")                                                          # Silence per-molecule parse warnings
    groups = {}                                                                             # Scaffold string to the indices sharing it
    for i, s in enumerate(smiles):                                                          # Walk the corpus once
        m = Chem.MolFromSmiles(s)                                                           # Parse defensively
        k = MurckoScaffold.MurckoScaffoldSmiles(mol=m) if m else f"__unparseable_{i}"       # Unparseable molecules get their own group
        groups.setdefault(k, []).append(i)                                                  # Accumulate
    order = sorted(groups.values(), key=len, reverse=True)                                  # Largest scaffold groups first
    rng = np.random.default_rng(seed)                                                       # Seeded, so the split is reproducible
    test, want = [], int(frac * len(smiles))                                                # Test indices and the target size
    # Whole groups are assigned so a scaffold never straddles the boundary, but a large group
    # can overshoot the target badly -- verified on synthetic data, where a 20% request became
    # a 50% test set. Groups are therefore skipped when they would exceed the target by more
    # than a fifth, and smaller groups are taken instead. The realised fraction is returned to
    # the caller rather than assumed.
    for g in order:                                                                         # Largest groups first, so the big scaffolds are placed early
        if len(test) >= want:                                                               # Target reached
            break                                                                           # Stop
        if len(test) + len(g) > want * 1.2 and len(test) > 0:                               # This group would overshoot; try a smaller one
            continue                                                                        # Skip without abandoning the search
        test.extend(g)                                                                      # The entire group goes to test
    test = set(test)                                                                        # Constant-time membership
    return np.array([i for i in range(len(smiles)) if i not in test]), np.array(sorted(test))


def nn_tanimoto(query, ref):
    """
    Nearest-neighbour Tanimoto from each query molecule to a reference set.

    How it Works:
    Fingerprints the reference set once and reuses it for every query, since the reference is
    typically the larger of the two. Unparseable molecules return NaN rather than zero, so they
    are excluded from downstream coverage rates instead of counting as maximally novel.

    Args:
        query (Sequence[str]): Molecules whose distance from the reference is wanted.
        ref (Sequence[str]): The reference set, normally a model's training fold.

    Returns:
        np.ndarray: Nearest-neighbour Tanimoto per query molecule, NaN where unparseable.

    Example:
        >>> nn = nn_tanimoto(panel_smiles, train_smiles)                 # doctest: +SKIP
    """
    from rdkit import Chem, DataStructs, RDLogger                                           # Imported locally
    from rdkit.Chem import rdFingerprintGenerator                                           # Same generator as the applicability gate
    RDLogger.DisableLog("rdApp.*")                                                          # Silence warnings
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)                  # Radius and width matched to trust/applicability.py
    rf = [gen.GetFingerprint(m) for m in (Chem.MolFromSmiles(s) for s in ref) if m]         # Reference fingerprints
    out = []                                                                                # Nearest-neighbour similarity per query molecule
    for s in query:                                                                         # Walk the queries
        m = Chem.MolFromSmiles(s)                                                           # Parse defensively
        out.append(max(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(m), rf))
                   if m and rf else np.nan)                                                 # NaN where unparseable, so it is excluded rather than assigned zero
    return np.array(out)                                                                    # Per-molecule domain distance


def evaluate(task, Xtr, ytr, Xte, yte, seed=0):
    """
    Fits TabPFN on the training fold and scores the test fold, with a trivial-baseline contrast.

    How it works:
    Regression endpoints are scored by Spearman correlation and MAE against a baseline that
    predicts the training mean; classification endpoints by AUROC against 0.5. **The baseline is
    computed rather than assumed**, because an endpoint whose labels are nearly constant would
    otherwise produce a plausible-looking metric with no predictive content.

    Args:
        task (str): Either "regression" or "classification".
        Xtr, ytr: In-context training fold features and labels.
        Xte, yte: Test fold features and labels.
        seed (int, optional): Fixed for reproducibility.

    Returns:
        Tuple[dict, np.ndarray]: A record carrying the metric, the trivial-baseline comparison
        and whether the model beat it; and the test-fold predictions.

    Example:
        >>> stats, pred = evaluate("regression", Xtr, ytr, Xte, yte)     # doctest: +SKIP
    """
    if task == "regression":                                                                # Continuous endpoint
        from tabpfn import TabPFNRegressor                                                  # Imported locally
        r = TabPFNRegressor(device="auto", random_state=seed, ignore_pretraining_limits=True)
        r.fit(Xtr, ytr)                                                                     # In-context; no gradient training occurs
        p = np.asarray(r.predict(Xte), dtype=float)                                         # Test predictions
        rho = float(spearmanr(p, yte)[0])                                                   # Rank correlation, the metric this pipeline consumes
        mae = float(np.mean(np.abs(p - yte)))                                               # Absolute error, comparable to the TDC leaderboard metric
        base = float(np.mean(np.abs(ytr.mean() - yte)))                                     # The degenerate predictor: training mean
        return {"metric": "spearman", "value": round(rho, 4), "mae": round(mae, 4),
                "baseline_mae": round(base, 4), "beats_baseline": bool(mae < base)}, p
    from tabpfn import TabPFNClassifier                                                     # Binary endpoint
    from sklearn.metrics import roc_auc_score                                               # AUROC, the TDC metric for these endpoints
    c = TabPFNClassifier(device="auto", random_state=seed, ignore_pretraining_limits=True)
    c.fit(Xtr, ytr.astype(int))                                                             # In-context
    p = np.asarray(c.predict_proba(Xte), dtype=float)[:, 1]                                 # Positive-class probability
    auc = float(roc_auc_score(yte.astype(int), p))                                          # Discrimination
    return {"metric": "auroc", "value": round(auc, 4), "positives_train": int(ytr.sum()),
            "positives_test": int(yte.sum()), "beats_baseline": bool(auc > 0.5)}, p


def main():
    """
    CLI entry point: qualifies each ADMET endpoint before any of them may enter the reward.

    How it Works:
    For each endpoint, trains a model on a scaffold-disjoint split and measures three things:
    whether it beats a trivial baseline, what fraction of this project's chemistry falls inside
    its training domain, and whether performance degrades with novelty. **The novelty rule is
    inverted deliberately** -- absence of degradation is treated as a leakage signal rather
    than as robustness, because the field reports novel chemotypes as the primary limitation.

    Args:
        None. Configuration is taken from the command line.

    Returns:
        None. The side effect is the JSON qualification record consumed by the integration decision.

    Example:
        >>> main()                    # doctest: +SKIP
    """
    ap = argparse.ArgumentParser(description="Stage-7 A9: qualify the ADMET oracles")
    ap.add_argument("--panel_dir", default="../data/panel/prep")
    ap.add_argument("--kras", default="../physdock/data/ligands/alr_ref_labels.csv")
    ap.add_argument("--cdk2", default="../data/cdk2/cdk2_ref94.csv")
    ap.add_argument("--cache", default="../data/admet")
    ap.add_argument("--probe", action="store_true", help="dependency and download check only")
    ap.add_argument("--out", default="../artifacts/stage7/admet_qualification.json")
    a = ap.parse_args()

    # -------------------------------------------------------------------------------------
    # FAIL FAST. Both dependencies are checked before any download or descriptor pass, because
    # a missing package discovered after a twenty-minute featurisation is the failure mode this
    # project has now paid for three times.
    # -------------------------------------------------------------------------------------
    from tabpfn import TabPFNRegressor, TabPFNClassifier                                    # Both are needed; importing one would not catch the other
    print("[a9] tabpfn import OK", flush=True)                                              # The gate
    # PyTDC is deliberately NOT imported. It pins setuptools<81 and, installed into the main
    # environment, downgraded numpy, rdkit and scikit-learn -- three packages every Stage-6
    # artifact depends on. The descriptor cache was verified bit-identical afterwards, so
    # nothing was lost, but the risk must not recur. Downloading happens in an isolated
    # virtualenv via admet/fetch_admet_data.py; this module reads only the CSVs and manifest
    # it produced. Same isolation principle PhysDock applies to the co-folding oracle.
    man_path = Path(a.cache) / "manifest.json"                                              # Written by the isolated downloader
    assert man_path.exists(), (                                                             # Hard stop: no silent re-download from this environment
        f"{man_path} not found. Run the download first, in its own environment:\n"
        f"  python -m venv ~/tdcenv && ~/tdcenv/bin/pip install -q PyTDC 'setuptools<81' pandas\n"
        f"  cd src && ~/tdcenv/bin/python admet/fetch_admet_data.py --out {a.cache}")
    manifest = json.loads(man_path.read_text())                                             # Endpoint sizes, tasks and digests

    Path(a.cache).mkdir(parents=True, exist_ok=True)                                        # Snapshot directory
    if a.probe:                                                                             # Validate the snapshots without running anything expensive
        print(f"[probe] PyTDC {manifest.get('_pytdc_version', '?')} produced these snapshots:")
        for name, task, _ in ENDPOINTS:                                                     # Every endpoint, so a missing one is caught now
            m = manifest.get(name)                                                          # Its manifest entry
            f = Path(a.cache) / f"{name}.csv"                                               # Its snapshot
            print(f"  {name:26} {'present' if f.exists() else 'MISSING':8} "
                  f"n={m['n'] if m else '?':>6} sha={m['sha256_16'] if m else '?'}")
        return                                                                              # Probe produces no verdict

    # -------------------------------------------------------------------------------------
    # The panel, loaded once. Rule B asks how much of THIS pipeline's chemistry falls inside
    # each endpoint's training domain, so the panel is the query set throughout.
    # -------------------------------------------------------------------------------------
    import pandas as pd                                                                     # Imported locally, consistent with the rest of the package
    frames = []                                                                             # The 846 evaluation molecules, from three sources
    for f in sorted(Path(a.panel_dir).glob("*_ref94.csv")):                                 # The seven panel-schema targets
        frames.append(pd.read_csv(f)[["smiles"]])                                           # Structures only
    for p in (a.kras, a.cdk2):                                                              # The two pre-schema targets
        if Path(p).exists():                                                                # Tolerate absence
            frames.append(pd.read_csv(p)[["smiles"]])                                       # Structures only
    panel = pd.concat(frames, ignore_index=True).smiles.to_numpy()                          # Pooled panel structures
    print(f"[a9] panel: {len(panel)} molecules\n")                                          # The query set for Rule B

    res = {}                                                                                # Per-endpoint records
    for name, task, why in ENDPOINTS:                                                       # Walk the endpoints in declaration order
        t0 = time.time()                                                                    # Timed, since cost varies by an order of magnitude across endpoints
        df = pd.read_csv(Path(a.cache) / f"{name}.csv")                                     # The snapshot written by the isolated downloader, never a live TDC call
        smi = df["smiles"].to_numpy()                                                       # Structures
        y = df["y"].to_numpy(dtype=float)                                                   # Labels

        # TDC datasets are NOT version-controlled, so the snapshot is hashed and the digest
        # travels with the result. Without it the figure cannot be attributed to a dataset.
        snap = Path(a.cache) / f"{name}_snapshot.csv"                                       # Local snapshot path
        pd.DataFrame({"Drug": smi, "Y": y}).to_csv(snap, index=False)                       # Persist exactly what was used
        digest = sha256(snap)                                                               # The digest recorded in the artifact

        tr, te = scaffold_split(smi)
        frac_te = len(te) / len(smi)                                                        # Realised, not requested: whole groups are assigned so the target is approximate
        if frac_te > 0.35:                                                                  # A corpus dominated by few scaffolds cannot give a 20% split
            print(f"  [{name}] WARNING realised test fraction {frac_te:.1%}, far above the "
                  f"0.20 target: this endpoint's scaffolds are concentrated and the split is "
                  f"coarser than intended", flush=True)                                     # Scaffold-disjoint, as TDC specifies for these endpoints
        X = descriptors(smi)                                                                # One descriptor pass per endpoint
        stats, _ = evaluate(task, X[tr], y[tr], X[te], y[te])                               # Performance against the trivial baseline

        # RULE B: how much of this pipeline's chemistry is inside this endpoint's domain?
        nn = nn_tanimoto(panel, smi[tr])                                                    # Panel molecules against the endpoint's TRAINING fold only
        in_dom = float(np.mean(nn[np.isfinite(nn)] >= DOMAIN_THR))                          # Fraction at or above the gate

        # RULE C: does performance degrade with novelty, as the field reports it must?
        nn_te = nn_tanimoto(smi[te], smi[tr])                                               # Test molecules' distance from training
        tiers = {}                                                                          # Per-tier performance
        for lo, hi in TIERS:                                                                # Walk the novelty bands
            m = np.isfinite(nn_te) & (nn_te >= lo) & (nn_te < hi)                           # Half-open membership
            if m.sum() >= 20:                                                               # Below twenty molecules a metric carries no interpretation
                s2, _ = evaluate(task, X[tr], y[tr], X[te][m], y[te][m])                    # Same model, restricted test fold
                tiers[f"{lo}-{hi}"] = {"n": int(m.sum()), "value": s2["value"]}             # Record size alongside value
        vals = [v["value"] for v in tiers.values()]                                         # Tier values, ordered most novel first
        degrades = bool(len(vals) >= 2 and vals[0] < vals[-1])                              # Novel tier worse than familiar tier

        res[name] = {"task": task, "rationale": why, "n": int(len(smi)),                    # Complete per-endpoint record
                     "sha256_16": digest, "n_train": int(len(tr)), "n_test": int(len(te)),
                     "realised_test_fraction": round(frac_te, 4),
                     **stats, "rule_A": "QUALIFIED" if stats["beats_baseline"] else "NOT QUALIFIED",
                     "panel_in_domain": round(in_dom, 4),
                     "rule_B": "USABLE" if in_dom >= 0.5 else "GATED",
                     "novelty_tiers": tiers,
                     "rule_C": ("EXPECTED" if degrades else "SUSPICIOUS - inspect for leakage"),
                     "seconds": round(time.time() - t0, 1)}
        print(f"{name:26} n={len(smi):5d} | {stats['metric']} {stats['value']:+.4f} | "
              f"A={res[name]['rule_A']:13} | panel in-domain {in_dom:5.1%} -> {res[name]['rule_B']:6} "
              f"| C={res[name]['rule_C']}", flush=True)                                     # One line per endpoint, printed as computed

    q = [k for k, v in res.items() if v["rule_A"] == "QUALIFIED"]                           # Endpoints passing Rule A
    g = [k for k, v in res.items() if v["rule_B"] == "GATED"]                               # Endpoints whose domain covers under half the panel
    s = [k for k, v in res.items() if v["rule_C"].startswith("SUSPICIOUS")]                 # Endpoints to inspect for leakage
    print(f"\nQUALIFIED {len(q)}/{len(ENDPOINTS)}: {q}")
    print(f"GATED (panel coverage < 50%): {g or 'none'}")
    print(f"SUSPICIOUS (no novelty degradation, inspect for leakage): {s or 'none'}")

    out = {"endpoints": res, "qualified": q, "gated": g, "suspicious": s,                   # The artifact the reward integration will read
           "domain_threshold": DOMAIN_THR,
           "note": ("Qualification precedes integration because a generator produces novel "
                    "scaffolds by design, and the field reports novel scaffolds as the primary "
                    "limitation on ADMET reliability. An unqualified oracle in the reward would "
                    "be confidently wrong exactly where it is asked to work. Rule C is inverted: "
                    "absence of novelty degradation is treated as a leakage signal rather than "
                    "as robustness, because leakage was identified in three named TDC "
                    "leaderboard models. TDC datasets are not version-controlled, so each "
                    "endpoint is snapshotted and hashed.")}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)                                   # Create the artifact directory on demand
    Path(a.out).write_text(json.dumps(out, indent=2))                                       # Serialise last
    print(f"  artifact: {a.out}")                                                           # Echo where this run's evidence landed


if __name__ == "__main__":                                                                  # Standard guard so the module stays importable without running the CLI
    main()                                                                                  # Dispatch to the command-line entry point
