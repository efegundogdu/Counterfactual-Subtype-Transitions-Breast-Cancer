"""Stage 5b: is the Basal -> luminal cost asymmetry an artefact of subtype size or model structure?

(a) Model-free: L1 distance (log2 CPM, the fold's 2000 genes) from each held-out tumour to the
    nearest real TRAINING tumour of the target subtype, with the target pool subsampled to the
    size of the smallest training subtype (5 subsamples), so pool size cannot drive the result.
(b) Balanced LR: per fold, the training set is subsampled to equal numbers per subtype (size of
    the smallest training subtype), preprocessing (gene selection, scaling, p01/p99 bounds) and
    the elastic-net LR (same global C) are refitted on it, and the sparse counterfactuals are
    regenerated for the same held-out tumours. 5 subsampling seeds.
(c) Bootstrap (tumours resampled within subtype) CIs for the directional cost difference
    median L1(S->T) - median L1(T->S) and the ratio, for every unordered pair.

Run the heavy part (b) once with `python -m src.asymmetry --fit` (~1 h, cached and resumable);
`python -m src.asymmetry` then only reads caches.
"""

from __future__ import annotations

import argparse
import time

import joblib
import numpy as np
import pandas as pd
import torch

from . import config as C
from .counterfactuals import CF_CACHE, sparse_counterfactuals
from .data import load_dataset, log_cpm
from .models import (CLASSES, FoldPreprocessor, LogCPMClassifier, Standardize, fit_lr,
                     lr_to_torch)
from .transitions import PAIRS, load_cf, usable

UNORDERED = [(a, b) for i, a in enumerate(CLASSES) for b in CLASSES[i + 1:]]
BAL_DIR = C.MODELS_DIR / "lr_balanced"


def _folds(index) -> pd.Series:
    return pd.read_csv(C.MODELS_DIR / "folds.csv", index_col=0)["fold"].reindex(index)


def balanced_subsample(labels: np.ndarray, rng) -> np.ndarray:
    """Indices with every class subsampled (without replacement) to the smallest class size."""
    n_min = np.bincount(labels).min()
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(labels == c), n_min, replace=False)
                                   for c in np.unique(labels)]))


def stratified_subsample(labels: np.ndarray, n_total: int, rng) -> np.ndarray:
    """Indices of a subsample of size ~n_total that keeps the class proportions (size control
    for the balanced subsample)."""
    out = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        out.append(rng.choice(idx, max(1, round(n_total * len(idx) / len(labels))),
                              replace=False))
    return np.sort(np.concatenate(out))


def _lr_c(fs: str) -> float:
    lc = pd.read_csv(C.TABLES / "lr_c_selection.csv")
    return float(lc.loc[lc["feature_set"] == fs, "C_global_pooled_1se"].iloc[0])


# ---------------------------------------------------------------- (b) balanced LR

def balanced_run(fs: str, rep_seed: int, fold: int, lc: pd.DataFrame, samples: pd.DataFrame,
                 folds: pd.Series, mode: str = "balanced") -> pd.DataFrame:
    """Fit the balanced LR of one fold and return the sparse-CF summary of its held-out tumours
    (cached in the CF cache). mode="stratified": size control - same training size as the
    balanced subsample, original subtype proportions."""
    short = {"balanced": "lrbal", "stratified": "lrstrat"}[mode]
    tag = f"sparse_{short}_{fs}_rep{rep_seed}_fold{fold}"
    cache = CF_CACHE / f"{tag}_summary.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    lab = samples["subtype"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    tr_idx = np.flatnonzero((folds != fold).to_numpy())
    te_idx = np.flatnonzero((folds == fold).to_numpy())
    rng = np.random.default_rng(rep_seed * 100 + fold)
    sub = tr_idx[balanced_subsample(lab[tr_idx], rng)]
    if mode == "stratified":
        sub = tr_idx[stratified_subsample(lab[tr_idx], len(sub), rng)]
    pre = FoldPreprocessor(fs).fit(lc.iloc[sub])
    est = fit_lr(pre.transform(lc.iloc[sub]), lab[sub], rep_seed, _lr_c(fs))
    BAL_DIR.mkdir(parents=True, exist_ok=True)
    pre.save(BAL_DIR / f"{short}_{fs}_rep{rep_seed}_fold{fold}_prep.npz")
    joblib.dump(est, BAL_DIR / f"{short}_{fs}_rep{rep_seed}_fold{fold}.joblib")
    clf = LogCPMClassifier(Standardize(pre.mean, pre.std), lr_to_torch(est)).eval()
    X = pre.select(lc).to_numpy(np.float32)
    q_id, q_tgt = [], []
    for i in te_idx:
        for t in range(len(CLASSES)):
            if t != lab[i]:
                q_id.append(i)
                q_tgt.append(t)
    q_id, q_tgt = np.array(q_id), np.array(q_tgt)
    x = X[q_id]
    r = sparse_counterfactuals(clf, x, q_tgt, pre.p01, pre.p99)
    p0 = clf.predict_proba(x)
    summ = pd.DataFrame({
        "model": f"lr_{mode}", "feature_set": fs, "rep_seed": rep_seed, "fold": fold,
        "patient": lc.index[q_id], "target": np.array(CLASSES)[q_tgt],
        "orig_pred": np.array(CLASSES)[p0.argmax(1)], "valid": r["valid"], "l1": r["l1"],
        "n_changed": (np.abs(r["delta"]) > C.CF_CHANGE_THR).sum(1).astype(float),
        "n_train": len(sub), "n_nonzero_genes": int((np.abs(est.coef_).sum(0) > 0).sum())})
    summ.loc[~summ["valid"], "n_changed"] = np.nan
    CF_CACHE.mkdir(parents=True, exist_ok=True)
    summ.to_parquet(cache)
    return summ


def fit_all_balanced(verbose: bool = True) -> None:
    """Balanced LR for sets A and B; stratified size control for set A."""
    import os

    torch.use_deterministic_algorithms(True)
    if os.environ.get("CST_THREADS"):
        torch.set_num_threads(int(os.environ["CST_THREADS"]))
    counts, samples = load_dataset()
    lc = log_cpm(counts)
    folds = _folds(lc.index)
    jobs = [("balanced", fs, r, k) for fs in C.FEATURE_SETS for r in C.ASYM_BALANCED_SEEDS
            for k in range(C.N_FOLDS)]
    jobs += [("stratified", "A", r, k) for r in C.ASYM_BALANCED_SEEDS for k in range(C.N_FOLDS)]
    t_all = time.time()
    for i, (mode, fs, r, k) in enumerate(jobs, 1):
        t0 = time.time()
        balanced_run(fs, r, k, lc, samples, folds, mode)
        if verbose:
            print(f"[{i}/{len(jobs)}] {mode} lr {fs} rep{r} fold{k}: {time.time() - t0:.0f}s "
                  f"(total {time.time() - t_all:.0f}s)", flush=True)


def load_balanced(fs: str, samples: pd.DataFrame, mode: str = "balanced") -> pd.DataFrame:
    short = {"balanced": "lrbal", "stratified": "lrstrat"}[mode]
    parts = []
    for r in C.ASYM_BALANCED_SEEDS:
        for k in range(C.N_FOLDS):
            p = CF_CACHE / f"sparse_{short}_{fs}_rep{r}_fold{k}_summary.parquet"
            if not p.exists():
                raise FileNotFoundError(f"{p} missing - run `python -m src.asymmetry --fit`")
            parts.append(pd.read_parquet(p))
    s = pd.concat(parts, ignore_index=True)
    s["source"] = samples["subtype"].reindex(s["patient"]).to_numpy()
    s["already_target"] = s["orig_pred"] == s["target"]
    return s


# ---------------------------------------------------------------- (a) model-free distances

def nn_distances(fs: str, lc: pd.DataFrame, samples: pd.DataFrame,
                 seeds=C.ASYM_BALANCED_SEEDS) -> pd.DataFrame:
    """Per (held-out tumour, target): L1 distance (log2 CPM, fold genes) to the nearest
    training tumour of the target subtype; `nn_full` uses the full pool, `nn_matched` the mean
    over `seeds` of the nearest distance within a pool subsampled to the smallest training
    subtype size."""
    from .models import model_dir

    folds = _folds(lc.index)
    lab = samples["subtype"].to_numpy()
    rows = []
    for k in range(C.N_FOLDS):
        z = np.load(model_dir("lr", fs, C.SEED) / f"fold{k}_prep.npz", allow_pickle=True)
        X = lc[z["genes"].astype(str)].to_numpy(np.float32)
        tr = (folds != k).to_numpy()
        te = np.flatnonzero(~tr)
        n_min = pd.Series(lab[tr]).value_counts().min()
        pools = {t: np.flatnonzero(tr & (lab == t)) for t in CLASSES}
        for t in CLASSES:
            q = te[lab[te] != t]
            P = X[pools[t]]
            D = np.vstack([np.abs(X[q[i:i + 16]][:, None, :] - P[None]).sum(-1)
                           for i in range(0, len(q), 16)])                      # (nq, npool)
            full = D.min(1)
            matched = np.zeros(len(q))
            for s in seeds:
                rng = np.random.default_rng(s * 100 + k)
                cols = rng.choice(len(pools[t]), n_min, replace=False)
                matched += D[:, cols].min(1)
            matched /= len(seeds)
            rows.append(pd.DataFrame({"feature_set": fs, "fold": k, "patient": lc.index[q],
                                      "source": lab[q], "target": t, "nn_full": full,
                                      "nn_matched": matched, "pool_full": len(pools[t]),
                                      "pool_matched": n_min}))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- (c) bootstrap

def directional_costs(df: pd.DataFrame, value: str) -> pd.DataFrame:
    """Median of `value` per (source, target)."""
    return df.groupby(["source", "target"])[value].median().rename("median").reset_index()


def bootstrap_asymmetry(df: pd.DataFrame, value: str, n_boot: int = C.ASYM_N_BOOT,
                        seed: int = C.SEED) -> pd.DataFrame:
    """df: one row per (patient, target) with `source` and `value`. For each unordered pair
    (a, b): diff = median(a->b) - median(b->a), ratio = median(b->a) / median(a->b), with
    percentile CIs from resampling tumours within each source subtype."""
    rng = np.random.default_rng(seed)
    rows = []
    for a, b in UNORDERED:
        ab = df[(df.source == a) & (df.target == b)][value].dropna().to_numpy()
        ba = df[(df.source == b) & (df.target == a)][value].dropna().to_numpy()
        ia = rng.integers(0, len(ab), (n_boot, len(ab)))
        ib = rng.integers(0, len(ba), (n_boot, len(ba)))
        mab, mba = np.median(ab[ia], 1), np.median(ba[ib], 1)
        d, r = mba - mab, mba / mab
        rows.append({"a": a, "b": b, "n_a_to_b": len(ab), "n_b_to_a": len(ba),
                     "median_a_to_b": np.median(ab), "median_b_to_a": np.median(ba),
                     "diff_b_to_a_minus_a_to_b": np.median(ba) - np.median(ab),
                     "diff_lo95": np.percentile(d, 2.5), "diff_hi95": np.percentile(d, 97.5),
                     "ratio_b_to_a_over_a_to_b": np.median(ba) / np.median(ab),
                     "ratio_lo95": np.percentile(r, 2.5), "ratio_hi95": np.percentile(r, 97.5)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main

def per_query(summ: pd.DataFrame, value: str = "l1") -> pd.DataFrame:
    """Usable queries -> one value per (patient, target); averaged over repeats if present."""
    q = summ[summ["valid"] & ~summ["already_target"]]
    return q.groupby(["patient", "source", "target"], as_index=False)[value].median()


def main() -> None:
    from .plots import fig_asymmetry

    T = C.TABLES
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    counts, samples = load_dataset()
    lc = log_cpm(counts)

    measures, boots, bal_info, perq = [], [], [], []
    for fs in C.FEATURE_SETS:
        main_sm, _ = load_cf("sparse", "lr", fs, C.SEED, samples)
        bal = load_balanced(fs, samples)
        bal_info.append(bal.groupby("rep_seed").agg(
            n_train=("n_train", "first"), n_nonzero_genes_mean=("n_nonzero_genes", "mean"),
            validity=("valid", "mean"), n_already_target=("already_target", "sum"))
            .reset_index().assign(feature_set=fs, training="balanced"))
        nn = nn_distances(fs, lc, samples)
        nn.to_csv(T / f"asymmetry_nn_distances_{fs}.csv.gz", index=False)
        sources = {
            "LR (main, class-weighted)": per_query(main_sm),
            "LR, balanced training (median of 5 subsamples)": per_query(bal),
            "Nearest real tumour, full pool": nn.rename(columns={"nn_full": "v"})[
                ["patient", "source", "target", "v"]].rename(columns={"v": "l1"}),
            "Nearest real tumour, size-matched pool": nn.rename(columns={"nn_matched": "v"})[
                ["patient", "source", "target", "v"]].rename(columns={"v": "l1"}),
        }
        if fs == "A":                       # size control: same n as balanced, original mix
            strat = load_balanced(fs, samples, "stratified")
            name_s = "LR, size-matched stratified training (median of 5 subsamples)"
            sources[name_s] = per_query(strat)
            bal_info.append(strat.groupby("rep_seed").agg(
                n_train=("n_train", "first"), n_nonzero_genes_mean=("n_nonzero_genes", "mean"),
                validity=("valid", "mean"), n_already_target=("already_target", "sum"))
                .reset_index().assign(feature_set=fs, training="stratified, same size"))
        for r in C.ASYM_BALANCED_SEEDS:     # per-repeat balanced matrices
            m = directional_costs(per_query(bal[bal.rep_seed == r]), "l1")
            measures.append(m.assign(feature_set=fs, measure=f"LR balanced, rep {r}"))
        for name, df in sources.items():
            perq.append(df[["patient", "source", "target", "l1"]].assign(feature_set=fs,
                                                                          measure=name))
            measures.append(directional_costs(df, "l1").assign(feature_set=fs, measure=name))
            boots.append(bootstrap_asymmetry(df, "l1").assign(feature_set=fs, measure=name))
    pd.concat(perq, ignore_index=True).to_csv(T / "asymmetry_per_query.csv.gz", index=False)
    meas = pd.concat(measures, ignore_index=True)
    meas.to_csv(T / "asymmetry_cost_matrices.csv", index=False)
    boot = pd.concat(boots, ignore_index=True)
    boot.to_csv(T / "asymmetry_bootstrap.csv", index=False)
    bal_info = pd.concat(bal_info, ignore_index=True)
    bal_info.to_csv(T / "asymmetry_balanced_models.csv", index=False)
    fig_asymmetry(boot)

    print(bal_info.to_string())
    print(boot.round(3).to_string())
    wide = meas.pivot_table(index=["feature_set", "measure"], columns=["source", "target"],
                            values="median")
    print(wide.round(1).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true", help="fit balanced LRs + counterfactuals")
    a = ap.parse_args()
    if a.fit:
        fit_all_balanced()
    else:
        main()
