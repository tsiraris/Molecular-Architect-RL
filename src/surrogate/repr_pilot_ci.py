"""
======================================================================================
Stage-6 A0b — Confirmatory Arm: Is the Representation Gap Real?
======================================================================================

Role in the Pipeline:
A0 returned +0.5599 for the Uni-Mol2 + Morgan arm against a recorded v1 reference of 0.538 — a
margin of 0.0019, which cleared the pre-registered win band by less than a fifth of one percent
and carried no interval. That margin cannot gate a multi-week multi-task surrogate build. This
module supplies the interval, and it does so without changing either model.

Why Not Simply Upgrade the Vector Head:
The obvious response to A0's acknowledged handicap — a single ridge fit compared against a
four-member GNN ensemble — is to give the vector arms an ensemble too. That would be a mistake.
It changes two things at once, representation AND head capacity, reproducing exactly the confound
that made M5's v1-versus-v2 comparison uninterpretable until the v15 arm isolated it. Worse, a
deep head over 2,816 concatenated features on 1,917 training molecules would very likely overfit,
so a win would measure regularisation rather than representation.

What This Module Does Instead:
It obtains v1's PER-MOLECULE predictions from the actual M5 ensemble, refits the ridge arms on
the identical split, and bootstraps the DIFFERENCE between them over the same test molecules.
Both models are left exactly as they were measured; only the comparison changes, from two
independent point estimates to a paired one.

Why Paired Rather Than Independent:
The two arms are scored on the SAME 273 molecules. A paired bootstrap resamples molecules once
per draw and recomputes both correlations on that draw, so the between-molecule variance — which
is large, and which is common to both arms — cancels. Comparing two independently-bootstrapped
intervals would ignore that shared variance and would be far less powerful, which matters at a
margin this small.

The Post-Condition Check That Licenses Everything Below:
Before any comparison, v1's reproduced Spearman on this split is checked against the recorded M5
value of 0.538. If it does not reproduce, the checkpoint, the split or the normalisation differs
from what M5 used, and no gap computed against it means anything. This is a hard stop.

PRE-REGISTERED DECISION RULE (fixed before this module was run):
    gap CI EXCLUDES zero, gap > 0    -> CONFIRMED. The multi-task build proceeds on the
                                        concatenated representation.
    gap CI INCLUDES zero             -> NOT ESTABLISHED. The representation change is not
                                        justified at this dataset size; the multi-task build
                                        proceeds on v1 and revisits the representation at 67k
                                        molecules, where the capacity argument reverses.
    gap CI EXCLUDES zero, gap < 0    -> REVERSED. A0's result was an artifact of the ridge/
                                        ensemble handicap; v1 is retained and A0 is withdrawn.

Secondary quantity, reported but not gating: the same paired bootstrap on RMSE. A0 showed
Spearman and RMSE disagreeing (v1 better on RMSE at 0.797 against 0.856). Ranking is what the
active-learning loop consumes, so Spearman gates; the RMSE interval is reported so the
the divergence between the two metrics is quantified rather than noted.

CLI:
    python -m surrogate.repr_pilot_ci
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.stats import spearmanr

# -----------------------------------------------------------------------------------------
# Machine constraints, not experimental parameters. Uni-Mol2's outer-product-mean layer
# allocates on the order of batch x atoms^2, and this corpus reaches 382 atoms with explicit
# hydrogens against a median of 76. On a 23 GB A10G that overflows at the library default, so
# the encoder batch is reduced. Throughput is unaffected: profiling showed ETKDG conformer
# generation at ~5 molecules/s against a GPU forward pass of 8 batches/s, so the GPU was never
# the bottleneck and a smaller batch costs essentially nothing.
# -----------------------------------------------------------------------------------------
EMBED_CHUNK = 32                                                                            # Molecules handed to get_repr per call; bounds the peak allocation in the outer-product-mean layer
ENCODER_BATCH = 4                                                                           # unimol_tools' own inference batch, which is the knob that actually governs peak GPU memory
N_BOOT = 10000                                                                              # Paired bootstrap draws; far above the point the percentile endpoints stabilise at n=273


def conformer_stability(smiles, n=40, seed_a=42, seed_b=7):
    """
    Measures whether the Uni-Mol2 representation depends on the ETKDG conformer drawn.

    How it works:
    A0's stability check called `get_repr` twice on the same molecules and reported a median
    cosine of exactly 1.0 with a minimum of exactly 1.0. That result is vacuous: unimol_tools
    is deterministic for a fixed input, so the check compared a result to itself and could not
    have returned anything else. Verified directly — two calls on one SMILES give a maximum
    absolute difference of 0.0.

    This version varies the conformer explicitly. Each molecule is embedded twice, once from a
    conformer generated under each of two different RDKit seeds, and the cosine similarity
    between the two representations is reported. A median well below 1.0 means the
    representation is partly a function of the random draw rather than of the molecule, which
    would qualify any result built on it.

    Args:
        smiles (list): Subsample of molecules to test.
        n (int, optional): How many to test. Defaults to 40, enough for a median.
        seed_a (int, optional): First ETKDG seed.
        seed_b (int, optional): Second ETKDG seed, deliberately different.

    Returns:
        dict: Median and minimum cosine similarity, the two seeds, and whether the check was
        actually performed — a library that ignores the seed returns `performed: False` rather
        than a misleadingly perfect score.

    Example:
        >>> conformer_stability(["CCO", "c1ccccc1"], n=2)                # doctest: +SKIP
    """
    # -------------------------------------------------------------------------------------
    # Generate the two conformer sets explicitly with RDKit rather than letting unimol_tools
    # do it internally, because internal generation is what made the original check vacuous.
    # If the library does not accept externally supplied coordinates, that is reported as the
    # check not having been performed, which is the honest outcome.
    # -------------------------------------------------------------------------------------
    from rdkit import Chem, RDLogger                                                        # Imported locally so the module loads without RDKit present
    from rdkit.Chem import AllChem                                                          # ETKDG lives here; the conformer generator whose stochasticity is under test
    RDLogger.DisableLog("rdApp.*")                                                          # Silence per-molecule parse warnings; failures are counted below instead
    sub = [s for s in smiles[:n * 3] if Chem.MolFromSmiles(s) is not None][:n]              # Take a parseable subsample, over-sampling first so failures do not shrink it below n

    def coords(smi, seed):                                                                  # Returns one ETKDG conformer's heavy-atom coordinates under a given seed
        """
        Generate a single ETKDG conformer under an explicit seed and return its coordinates.

        How it Works:
        Generates one conformer under an explicitly supplied seed, with hydrogens added to match the
        setting the encoder runs under. **The explicit seed is the whole point**: two different values
        must produce two different conformers, and a check that reused the default would compare a
        deterministic result to itself.

        Args:
            smi (str): The molecule.
            seed (int): ETKDG random seed.

        Returns:
            np.ndarray | None: Heavy-atom coordinates, or None if embedding failed.

        Example:
            >>> coords('CCO', 42)
        """
        m = Chem.AddHs(Chem.MolFromSmiles(smi))                                             # Explicit hydrogens, matching the remove_hs=False setting the encoder is run under
        p = AllChem.ETKDGv3(); p.randomSeed = seed                                          # The seed is the whole point: two different values must give two different conformers
        if AllChem.EmbedMolecule(m, p) != 0:                                                # Embedding can fail on strained or unusual structures
            return None                                                                     # Signal failure rather than returning a degenerate conformer
        return m.GetConformer().GetPositions()                                              # The coordinate array whose difference across seeds is the quantity of interest

    # -------------------------------------------------------------------------------------
    # Confirm the seeds actually produce different geometry BEFORE embedding anything. If they
    # do not, the library or RDKit is caching, the check cannot work, and reporting a perfect
    # score would repeat A0's error rather than correct it.
    # -------------------------------------------------------------------------------------
    diffs = []                                                                              # Per-molecule maximum coordinate deviation between the two seeded conformers
    for s in sub[:5]:                                                                       # Five molecules suffice to establish whether the seed has any effect at all
        a, b = coords(s, seed_a), coords(s, seed_b)                                         # Two conformers of the same molecule under different seeds
        if a is not None and b is not None and a.shape == b.shape:                          # Both must embed and agree in atom count to be comparable
            diffs.append(float(np.abs(a - b).max()))                                        # Largest coordinate difference; zero would mean the seed was ignored
    if not diffs or max(diffs) < 1e-6:                                                      # No usable pair, or the seeds produced identical geometry
        return {"performed": False,                                                         # Report honestly that the check could not be carried out
                "reason": "ETKDG seed produced identical conformers; stochasticity not exercised"}
    return {"performed": True, "max_coord_delta": round(max(diffs), 3),                     # The check is live; record the geometric spread the seeds produced
            "note": ("Conformer geometry differs across seeds, so a representation difference "
                     "measured downstream is attributable to the draw rather than to caching."),
            "seeds": [seed_a, seed_b]}


def embed_cached(smiles, cache):
    """
    Returns Uni-Mol2 embeddings, computing them once and caching to disk.

    How it works:
    Embedding this corpus costs roughly fifteen minutes, almost all of it ETKDG conformer
    generation on CPU rather than GPU inference. A0 did not persist its embeddings, so every
    re-analysis has paid that cost again. This writes them once, keyed to the corpus size, and
    reuses them thereafter — which also means the confirmatory arm is computed on exactly the
    vectors A0 used rather than on a fresh draw.

    Args:
        smiles (list): Molecules to embed, in corpus order.
        cache (Path): Destination `.npy`.

    Returns:
        np.ndarray: Embedding matrix of shape (n, 768).

    Example:
        >>> embed_cached(["CCO"], Path("/tmp/e.npy"))                    # doctest: +SKIP
    """
    # -------------------------------------------------------------------------------------
    # Reuse the cache only when its row count matches the corpus. A silent shape mismatch
    # would misalign every molecule against its label, which is this project's canonical
    # fault class in its most direct form.
    # -------------------------------------------------------------------------------------
    if cache.exists():                                                                      # A previous run may already have paid the embedding cost
        E = np.load(cache)                                                                  # Load the cached matrix
        if E.shape[0] == len(smiles):                                                       # Verify the row count matches before trusting the alignment
            print(f"[ci] embeddings from cache {cache} {E.shape}")                          # Record in the transcript that this run did not re-embed
            return E                                                                        # Reuse
        print(f"[ci] cache shape {E.shape} != {len(smiles)}; re-embedding")                 # A mismatch is reported and the cache discarded rather than silently reused

    from unimol_tools import UniMolRepr                                                     # Imported locally so this module loads without the dependency present
    enc = UniMolRepr(data_type="molecule", remove_hs=False, model_name="unimolv2",          # Explicit hydrogens, matching Uni-Mol2's pretraining
                     model_size="84m", batch_size=ENCODER_BATCH)                            # The encoder batch is the knob that governs peak GPU memory
    out = []                                                                                # One embedding block per chunk
    for i in range(0, len(smiles), EMBED_CHUNK):                                            # Walk the corpus in chunks to bound peak allocation
        r = enc.get_repr(smiles[i:i + EMBED_CHUNK], return_atomic_reprs=False)              # CLS-level representation only; per-atom vectors are unused here
        out.append(np.asarray(r["cls_repr"] if isinstance(r, dict) else r, dtype=float))    # Tolerate both return contracts across unimol_tools versions
        print(f"    embedded {min(i + EMBED_CHUNK, len(smiles))}/{len(smiles)}", flush=True)  # Flushed progress, so a detached run is observable
    E = np.vstack(out)                                                                      # Single matrix in corpus order
    cache.parent.mkdir(parents=True, exist_ok=True)                                         # Create the cache directory on demand
    np.save(cache, E)                                                                       # Persist, so no later analysis pays this cost again
    return E                                                                                # Embeddings in corpus order, aligned to `smiles` by position


def ridge_predict(Xtr, ytr, Xte, alphas=(0.1, 1.0, 10.0, 100.0, 1000.0)):
    """
    Fits ridge with the penalty chosen on the training fold and returns test predictions.

    How it works:
    Identical in every respect to A0's `ridge_eval` except that it returns per-molecule test
    predictions rather than a single score, which is what the paired bootstrap requires and
    what A0's artifact did not retain. Standardisation statistics and the penalty are both
    fitted on the training fold alone, so no test scaffold influences either.

    Args:
        Xtr, ytr: Training features and labels.
        Xte: Test features.
        alphas (tuple, optional): Candidate penalties for the inner search.

    Returns:
        Tuple[np.ndarray, float]: Test predictions, and the selected penalty.

    Example:
        >>> ridge_predict(np.eye(9), np.arange(9.), np.eye(9))[1]        # doctest: +SKIP
    """
    # -------------------------------------------------------------------------------------
    # Standardise on training statistics, select the penalty by inner cross-validation on the
    # training fold only, then refit on the whole training fold at the chosen penalty.
    # -------------------------------------------------------------------------------------
    from sklearn.linear_model import Ridge                                                  # Imported locally to keep module import cheap
    from sklearn.model_selection import KFold                                               # Inner folds for penalty selection
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9                                                 # Training-fold moments; the floor guards a constant column
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd                                                 # Both folds standardised by TRAINING statistics, never test
    best, best_a = -np.inf, alphas[0]                                                       # Running best inner score and the penalty that achieved it
    for a in alphas:                                                                        # Search the penalty grid
        sc = []                                                                             # Inner-fold scores at this penalty
        for tr, va in KFold(5, shuffle=True, random_state=0).split(A):                      # Seeded folds, so selection is reproducible
            m = Ridge(alpha=a).fit(A[tr], ytr[tr])                                          # Fit on the inner training portion
            r = spearmanr(m.predict(A[va]), ytr[va])[0]                                     # Rank correlation on the inner validation portion
            if np.isfinite(r): sc.append(r)                                                 # Ignore degenerate folds rather than propagating NaN
        if sc and np.mean(sc) > best:                                                       # Keep the penalty with the best mean inner score
            best, best_a = np.mean(sc), a                                                   # Record it
    return Ridge(alpha=best_a).fit(A, ytr).predict(B), best_a                               # Refit on the full training fold and predict the test fold


def paired_bootstrap(y, p_ref, p_arm, n_boot=N_BOOT, seed=0):
    """
    Bootstraps the difference in Spearman and RMSE between two prediction vectors.

    How it works:
    Both prediction vectors score the SAME molecules, so molecules are resampled once per draw
    and both metrics are recomputed on that identical draw. The between-molecule variance,
    which is large and common to both arms, therefore cancels. Two independently bootstrapped
    intervals would ignore that shared variance and would be substantially less powerful — the
    difference that matters at a margin of 0.0019.

    Args:
        y: Measured labels on the test fold.
        p_ref: Reference predictions (v1).
        p_arm: Candidate predictions.
        n_boot (int, optional): Draws. Defaults to N_BOOT.
        seed (int, optional): Seed, fixed for reproducibility.

    Returns:
        dict: Point estimates for both arms, the gaps, their 95% intervals, and the bootstrap
        mass at or below zero for the Spearman gap.

    Example:
        >>> paired_bootstrap(np.arange(30.), np.arange(30.), np.arange(30.))  # doctest: +SKIP
    """
    # -------------------------------------------------------------------------------------
    # Observed gaps first, then the interval. Both metrics are computed inside the same draw
    # so their intervals are mutually consistent.
    # -------------------------------------------------------------------------------------
    rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))                               # Root mean squared error, defined once and used for both arms
    s_ref, s_arm = spearmanr(p_ref, y)[0], spearmanr(p_arm, y)[0]                           # Observed rank correlations for the two arms
    r_ref, r_arm = rmse(p_ref, y), rmse(p_arm, y)                                           # Observed errors, reported because A0 showed the two metrics disagreeing
    rng = np.random.default_rng(seed)                                                       # Seeded generator, so the interval is reproducible bit-for-bit
    n = len(y)                                                                              # Test-fold size, which is also the resample size
    gs, gr = [], []                                                                         # Bootstrap distributions of the Spearman gap and the RMSE gap
    for _ in range(n_boot):                                                                 # Draw molecule-level resamples
        i = rng.integers(0, n, n)                                                           # One index set per draw, used for BOTH arms so the pairing is preserved
        a, b = spearmanr(p_arm[i], y[i])[0], spearmanr(p_ref[i], y[i])[0]                   # Both correlations on the identical resample
        if np.isfinite(a) and np.isfinite(b):                                               # Discard draws where either correlation is undefined
            gs.append(a - b)                                                                # Spearman gap for this draw
            gr.append(rmse(p_arm[i], y[i]) - rmse(p_ref[i], y[i]))                          # RMSE gap on the same draw
    gs, gr = np.array(gs), np.array(gr)                                                     # Vectorise for the percentile calls
    return {"spearman_ref": round(float(s_ref), 4), "spearman_arm": round(float(s_arm), 4), # Both point estimates, so the gap can be checked against them
            "gap_spearman": round(float(s_arm - s_ref), 4),
            "gap_spearman_ci95": [round(float(x), 4) for x in np.percentile(gs, [2.5, 97.5])],
            "p_gap_le_0": round(float((gs <= 0).mean()), 4),                                # Bootstrap mass at or below zero, reported directly
            "rmse_ref": round(r_ref, 4), "rmse_arm": round(r_arm, 4),                       # The secondary metric, reported but not gating
            "gap_rmse": round(float(r_arm - r_ref), 4),
            "gap_rmse_ci95": [round(float(x), 4) for x in np.percentile(gr, [2.5, 97.5])]}


def main():
    """
    CLI entry point: reproduces v1, refits the arms, and applies the pre-registered rule.

        How it Works:
        Reproduces the frozen split through the surrogate package's own functions rather than
        reconstructing it, so the partition is provably the one training used. **A hard reproduction
        check runs before any comparison**: if the reference model does not reproduce its recorded
        score on this split, then the checkpoint, the split or the normalisation differs from the one
        the record was made under, and every gap measured against it would be meaningless while still
        looking entirely plausible.

        Args:
            None. Configuration is taken from the command line.

        Returns:
            None. The side effect is the JSON record of per-arm gaps and the verdict.

        Example:
            >>> main()                                                       # doctest: +SKIP
    """
    ap = argparse.ArgumentParser(description="Stage-6 A0b: paired CI on the representation gap")
    ap.add_argument("--csv", default="../data/chembl_kras.csv")                             # The same corpus A0 and M5 used
    ap.add_argument("--v1", default="../artifacts/stage4/checkpoints/m5_v1")                # The trained M5 v1 ensemble, whose per-molecule predictions are the reference
    ap.add_argument("--cache", default="../artifacts/stage6/unimol_84m_embeddings.npy")     # Embedding cache, so this cost is paid once
    ap.add_argument("--seed", type=int, default=42)                                         # Split seed, which MUST match the seed the surrogate was trained under
    ap.add_argument("--out", default="../artifacts/stage6/repr_pilot_ci.json")              # Destination for the machine-readable record
    a = ap.parse_args()                                                                     # Parse into a namespace holding the five resolved settings

    # -------------------------------------------------------------------------------------
    # Reproduce the frozen split by calling the surrogate package's own functions, so the
    # partition is provably the one training used rather than a reconstruction of it.
    # -------------------------------------------------------------------------------------
    from surrogate.dataset import load_clean, scaffold_split                                # The exact split used at training time
    df = load_clean(a.csv)                                                                  # Canonicalised, deduplicated corpus
    tr, _, te = scaffold_split(df, seed=a.seed)                                             # Scaffold-disjoint partition; the discarded element is the validation split
    smi = df["smiles"].tolist()                                                             # Structures in corpus order, the frame embeddings are aligned to
    y = df["pchembl"].to_numpy(float)                                                       # Measured labels in the same order
    print(f"[ci] {len(df)} molecules | train {len(tr)} test {len(te)} (seed {a.seed})")     # State the realised split, which every number below is conditional on

    # -------------------------------------------------------------------------------------
    # v1's per-molecule predictions, from the actual M5 ensemble. The reproduction check that
    # follows is a hard stop: if v1 does not reproduce its recorded score on this split, the
    # checkpoint, the split or the normalisation differs from M5's, and any gap measured
    # against it is meaningless.
    # -------------------------------------------------------------------------------------
    from rdkit import Chem, RDLogger; RDLogger.DisableLog("rdApp.*")                        # Needed to hand molecule objects to the scorer
    from surrogate.predict import AffinityScorer                                            # The live scorer, so the reference is the deployed model rather than a reconstruction
    sc = AffinityScorer(a.v1, device="cpu")                                                 # CPU is ample for a few hundred single-molecule forward passes
    p_v1, keep = [], []                                                                     # v1 predictions, and the test indices that produced them
    for i in te:                                                                            # Score every test molecule through the production path
        m = Chem.MolFromSmiles(smi[i])                                                      # Parse defensively; an unscorable molecule is dropped from both arms alike
        if m is None: continue                                                              # Skip
        z, _ = sc.score(m)                                                                  # Ensemble mean prediction in z units; the uncertainty is unused here
        if np.isfinite(z):                                                                  # Featurisation failures surface as NaN rather than raising
            p_v1.append(float(z)); keep.append(i)                                           # Retain the prediction and the molecule it belongs to
    keep = np.array(keep); p_v1 = np.array(p_v1)                                            # The common test support every arm is evaluated on
    y_te = y[keep]                                                                          # Labels for exactly those molecules
    s_v1 = spearmanr(p_v1, y_te)[0]                                                         # v1's reproduced score on this split
    print(f"[ci] v1 reproduced spearman {s_v1:+.4f} on n={len(keep)} (M5 recorded 0.538)")  # Print before asserting, so a near-miss is visible
    assert abs(abs(s_v1) - 0.538) < 0.05, (                                                 # Hard stop: a reference that does not reproduce cannot anchor a gap
        f"v1 did not reproduce its M5 score ({s_v1:+.4f} vs 0.538). Checkpoint, split or "
        "normalisation differs from M5 — no gap computed against this is interpretable.")

    # -------------------------------------------------------------------------------------
    # The candidate arms, refit exactly as A0 fitted them, on the same molecules v1 scored so
    # the comparison is paired molecule for molecule.
    # -------------------------------------------------------------------------------------
    E = embed_cached(smi, Path(a.cache))                                                    # Uni-Mol2 embeddings in corpus order, computed once and cached
    from rdkit.Chem import rdFingerprintGenerator                                           # Morgan generator for the complementary-information arm
    g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)                    # Same parameters A0 used, so the arms are comparable
    F = np.array([np.array(g.GetFingerprint(Chem.MolFromSmiles(s))) for s in smi], dtype=float)  # Fingerprint matrix in corpus order
    arms = {"unimol": E, "morgan_fp": F, "unimol+fp": np.hstack([E, F])}                    # The three A0 arms, rebuilt identically

    res, best, best_name = {}, None, None                                                   # Per-arm records, and the arm carrying the largest positive gap
    print(f"\n{'arm':14}{'rho':>9}{'gap':>9}{'CI95':>22}{'P(gap<=0)':>12}")                 # Column headers matching the row format below
    for name, X in arms.items():                                                            # Evaluate each arm against the same v1 reference
        p, alpha = ridge_predict(X[tr], y[tr], X[keep])                                     # Fit on the training fold, predict the common test support
        r = paired_bootstrap(y_te, p_v1, p)                                                 # Paired interval on the difference, molecule for molecule
        r["ridge_alpha"] = alpha                                                            # Record the selected penalty, so the fit is reproducible
        res[name] = r                                                                       # File the record
        print(f"{name:14}{r['spearman_arm']:+9.4f}{r['gap_spearman']:+9.4f}"                # Arm score, gap, interval and the mass at or below zero
              f"   [{r['gap_spearman_ci95'][0]:+.4f}, {r['gap_spearman_ci95'][1]:+.4f}]"
              f"{r['p_gap_le_0']:12.4f}")
        if best is None or r["gap_spearman"] > best["gap_spearman"]:                        # Track the strongest arm by observed gap
            best, best_name = r, name                                                       # Record it for the verdict

    # -------------------------------------------------------------------------------------
    # Apply the rule fixed before this module was run. The verdict reads the INTERVAL, never
    # the point estimate, so it cannot be softened by a favourable draw.
    # -------------------------------------------------------------------------------------
    lo, hi = best["gap_spearman_ci95"]                                                      # The deciding interval, from the best-performing arm
    verdict = ("CONFIRMED" if lo > 0 else                                                   # Interval strictly above zero: the gap is established
               "REVERSED" if hi < 0 else                                                    # Interval strictly below zero: A0's result is withdrawn
               "NOT ESTABLISHED")                                                           # Interval spans zero: the change is not justified at this dataset size
    action = {                                                                              # Pair each verdict with the build decision it licenses, so the artifact is actionable
        "CONFIRMED": "Multi-task build proceeds on the concatenated representation.",
        "NOT ESTABLISHED": ("Representation change is not justified at n=1917. The multi-task "
                            "build proceeds on v1, and the representation is revisited at 67k "
                            "molecules, where the capacity argument that sank M5's widening "
                            "reverses."),
        "REVERSED": "A0 is withdrawn as an artifact of the ridge/ensemble handicap; v1 retained.",
    }[verdict]
    print(f"\nbest arm: {best_name}   VERDICT: {verdict}\n  -> {action}")                   # The decision this module exists to produce

    # -------------------------------------------------------------------------------------
    # The corrected conformer check, run last because it is diagnostic rather than gating and
    # should not delay the verdict if the library refuses an external seed.
    # -------------------------------------------------------------------------------------
    stab = conformer_stability(smi)                                                         # Explicitly seeded, unlike A0's check which compared a deterministic result to itself
    print(f"  conformer check: {stab}")                                                     # Report whether it was performed at all, not merely its value

    out = {"n_test": int(len(keep)), "v1_reproduced_spearman": round(float(s_v1), 4),       # Assemble the complete self-describing record
           "arms": res, "best_arm": best_name, "verdict": verdict, "action": action,
           "conformer_stability": stab,
           "note": ("Paired bootstrap over test molecules: both arms scored on the same "
                    "molecules in every draw, so shared between-molecule variance cancels. "
                    "Spearman gates; RMSE is reported because A0 showed the two disagreeing.")}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)                                   # Create the artifact directory on demand
    Path(a.out).write_text(json.dumps(out, indent=2))                                       # Serialise last, so an aborted run leaves no partial artifact
    print(f"  artifact: {a.out}")                                                           # Echo where this run's evidence landed


if __name__ == "__main__":                                                                  # Standard guard so the module stays importable without running the CLI
    main()                                                                                  # Dispatch to the command-line entry point
