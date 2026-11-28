"""Stage 3: counterfactual explanations for subtype transitions.

For every tumor x (held-out fold k) and every target subtype t != its PAM50 label,
we search a counterfactual x' with the fold-k model, which never saw x (cross-fitting).

Main method: gradient-based sparse counterfactual (Wachter et al. 2018 style)

    minimise   lambda * max(0, log(margin) - log p_t(x'))  +  ||x' - x||_1
    subject to lo <= x' <= hi  (per gene)

solved by proximal gradient descent (ISTA): a gradient step on the prediction term,
then the exact proximal operator of L1 + box (soft-threshold, then clip). Soft-
thresholding gives exact zeros, i.e. genuinely sparse changes. lambda is tuned
per (tumor, target) by a geometric bisection: the smallest lambda that reaches
p_t >= 0.5 gives the sparsest / closest valid counterfactual. Among all iterates
the valid one with the smallest L1 distance is returned.

Bounds: each gene must stay within the 1st-99th percentile of the TRAINING fold.
If the original tumor already lies outside that range for a gene, the bound is
widened to include its own value (lo = min(p01, x), hi = max(p99, x)); otherwise
the constraint itself would force changes in genes the counterfactual does not
need, inflating sparsity. Moved genes can never leave the training range in the
direction away from it.

All expression values are log2(CPM+1) of the fold's 2000 selected genes.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.neighbors import LocalOutlierFactor

from . import config as C
from .data import load_dataset, log_cpm
from .models import CLASSES, load_fold_model

CF_CACHE = C.PROCESSED / "cf_cache"


# ---------------------------------------------------------------- core algorithm

@dataclass
class SparseCFConfig:
    target_prob: float = 0.5        # validity: p_target >= this
    margin_prob: float = 0.55       # hinge aims a bit above the threshold
    step: float = 0.05              # ISTA step size (log2 units per unit gradient)
    n_steps: int = 2000
    n_rounds: int = 10              # lambda bisection rounds
    lambda_init: float = 10.0
    lambda_factor: float = 10.0     # geometric growth/shrink before bracketing


def prox_l1_box(v: torch.Tensor, thr: float, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """argmin_d 0.5 (d - v)^2 + thr |d|  s.t. lo <= d <= hi, elementwise (needs lo <= 0 <= hi)."""
    return torch.clamp(torch.sign(v) * torch.relu(v.abs() - thr), lo, hi)


def delta_bounds(x: np.ndarray, p01: np.ndarray, p99: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bounds on the change d = x' - x so that x' stays in [min(p01, x), max(p99, x)]."""
    return np.minimum(p01, x) - x, np.maximum(p99, x) - x


def sparse_counterfactuals(clf: torch.nn.Module, x: np.ndarray, targets: np.ndarray,
                           p01: np.ndarray, p99: np.ndarray,
                           cfg: SparseCFConfig = SparseCFConfig()) -> dict:
    """Batched sparse counterfactuals.

    clf: logCPM -> logits torch module. x: (n, g). targets: (n,) class indices.
    Returns dict with delta (n, g), p_target, valid, l1, lambda.
    """
    clf.eval()
    for p in clf.parameters():
        p.requires_grad_(False)
    n, g = x.shape
    xt = torch.tensor(x, dtype=torch.float32)
    t = torch.as_tensor(targets, dtype=torch.long)
    lo_np, hi_np = delta_bounds(x, p01[None, :], p99[None, :])
    lo, hi = torch.tensor(lo_np, dtype=torch.float32), torch.tensor(hi_np, dtype=torch.float32)
    rows = torch.arange(n)
    log_margin = float(np.log(cfg.margin_prob))

    with torch.no_grad():
        p0 = torch.softmax(clf(xt), 1)[rows, t]
    best_delta = torch.zeros(n, g)
    best_l1 = torch.full((n,), float("inf"))
    best_p = p0.clone()
    already = p0 >= cfg.target_prob          # no change needed
    best_l1[already] = 0.0

    lam = torch.full((n,), cfg.lambda_init)
    lam_lo = torch.zeros(n)
    lam_hi = torch.full((n,), float("inf"))
    lam_valid = torch.full((n,), float("nan"))
    for _ in range(cfg.n_rounds):
        delta = torch.zeros(n, g)
        found = torch.zeros(n, dtype=torch.bool)
        for _ in range(cfg.n_steps):
            d = delta.clone().requires_grad_(True)
            logp = torch.log_softmax(clf(xt + d), 1)[rows, t]
            loss = (lam * torch.relu(log_margin - logp)).sum()
            (grad,) = torch.autograd.grad(loss, d)
            delta = prox_l1_box(delta - cfg.step * grad, cfg.step, lo, hi)
            with torch.no_grad():
                p = torch.softmax(clf(xt + delta), 1)[rows, t]
                l1 = delta.abs().sum(1)
                ok = p >= cfg.target_prob
                found |= ok
                better = ok & (l1 < best_l1)
                if better.any():
                    best_delta[better] = delta[better]
                    best_l1[better] = l1[better]
                    best_p[better] = p[better]
                    lam_valid[better] = lam[better]
        # geometric bisection on lambda: smaller lambda -> sparser / closer
        lam_hi = torch.where(found, lam, lam_hi)
        lam_lo = torch.where(found, lam_lo, lam)
        bracketed = torch.isfinite(lam_hi) & (lam_lo > 0)
        lam = torch.where(bracketed, torch.sqrt(lam_lo * lam_hi),
                          torch.where(found, lam / cfg.lambda_factor, lam * cfg.lambda_factor))
    valid = torch.isfinite(best_l1)
    best_l1[~valid] = float("nan")
    return {"delta": best_delta.numpy(), "p_target": best_p.numpy(), "valid": valid.numpy(),
            "l1": best_l1.numpy(), "lambda": lam_valid.numpy(), "already_target": already.numpy()}


# ---------------------------------------------------------------- comparison methods

def nearest_real_neighbor(x: np.ndarray, targets: np.ndarray, ref_x: np.ndarray,
                          ref_label: np.ndarray, ref_pred: np.ndarray, ref_ids: np.ndarray):
    """For each query, the closest (L1) reference tumor whose true label AND model
    prediction equal the target. Returns (neighbor ids, neighbor profiles)."""
    ids, prof = [], np.empty_like(x)
    for i, tgt in enumerate(targets):
        cand = np.flatnonzero((ref_label == tgt) & (ref_pred == tgt))
        d = np.abs(ref_x[cand] - x[i]).sum(1)
        j = cand[d.argmin()]
        ids.append(ref_ids[j])
        prof[i] = ref_x[j]
    return np.array(ids), prof


def top_genes_by_gradient(clf: torch.nn.Module, x_train: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k genes with largest mean |d log p_c / d x| over training tumors and
    classes (model-specific importance, training fold only)."""
    xt = torch.tensor(x_train, dtype=torch.float32, requires_grad=True)
    imp = torch.zeros(x_train.shape[1])
    logp = torch.log_softmax(clf(xt), 1)
    for c in range(logp.shape[1]):
        (gr,) = torch.autograd.grad(logp[:, c].sum(), xt, retain_graph=True)
        imp += gr.abs().mean(0)
    return np.argsort(-imp.numpy(), kind="stable")[:k]


class DiceInitBudgetExceeded(RuntimeError):
    pass


def _patch_dice_random_init(max_tries: int) -> None:
    """dice_ml's DiceGenetic.do_random_init rejection-samples random profiles until enough
    of them are ALREADY classified as the target, in an unbounded while loop. With 200
    varied genes and the MLP this practically never terminates. We replace it (at
    runtime, the installed package is not edited) with the same sampler capped at
    `max_tries` draws; hitting the cap counts as "DiCE found no counterfactual"."""
    from dice_ml.explainer_interfaces.dice_genetic import DiceGenetic

    if getattr(DiceGenetic, "_budget_patched", None) == max_tries:
        return

    def do_random_init(self, num_inits, features_to_vary, query_instance, desired_class,
                       desired_range):
        out = np.zeros((num_inits, self.data_interface.number_of_features))
        prec = self.data_interface.get_decimal_precisions()
        names = self.data_interface.feature_names
        vary = [jx for jx, f in enumerate(names) if f in features_to_vary]
        lo = np.array([self.feature_range[names[j]][0] for j in vary], dtype=float)
        hi = np.array([self.feature_range[names[j]][1] for j in vary], dtype=float)
        kx = tries = 0
        while kx < num_inits:
            if tries >= max_tries:
                raise DiceInitBudgetExceeded(f"{kx}/{num_inits} valid inits in {tries} draws")
            tries += 1
            one = np.array(query_instance, dtype=float).copy()
            draw = np.random.uniform(lo, hi)
            one[vary] = [round(float(v), prec[j]) for v, j in zip(draw, vary)]
            if self.is_cf_valid(self.predict_fn_scores(one)):
                out[kx] = one
                kx += 1
        return out

    DiceGenetic.do_random_init = do_random_init
    DiceGenetic._budget_patched = max_tries


def dice_counterfactuals(clf, x: np.ndarray, targets: np.ndarray, gene_idx: np.ndarray,
                         genes: list, train_x: np.ndarray, train_y: np.ndarray,
                         p01: np.ndarray, p99: np.ndarray, seed: int = C.SEED,
                         method: str = "genetic") -> np.ndarray:
    """DiCE (Mothilal et al. 2020) restricted to `gene_idx`; all other genes are held at
    the query's own values. Returns counterfactual profiles (n, g); rows are NaN when
    DiCE returns nothing. The model is treated as a black box (predict_proba only)."""
    import dice_ml

    _patch_dice_random_init(C.DICE_INIT_MAX_TRIES)
    cols = [genes[j] for j in gene_idx]
    data = dice_ml.Data(
        dataframe=pd.DataFrame(np.column_stack([train_x[:, gene_idx], train_y]),
                               columns=cols + ["subtype"]).astype({"subtype": int}),
        continuous_features=cols, outcome_name="subtype")
    rng = {g: [float(p01[j]), float(p99[j])] for g, j in zip(cols, gene_idx)}

    class _Wrap:
        classes_ = np.arange(len(CLASSES))

        def __init__(self, base):
            self.base = base

        def predict_proba(self, df):
            z = np.tile(self.base, (len(df), 1))
            z[:, gene_idx] = df[cols].to_numpy(float)
            return clf.predict_proba(z)

        def predict(self, df):
            return self.predict_proba(df).argmax(1)

    out = np.full_like(x, np.nan, dtype=float)
    for i in range(len(x)):
        np.random.seed(seed)
        lo_i = np.minimum(p01[gene_idx], x[i, gene_idx])
        hi_i = np.maximum(p99[gene_idx], x[i, gene_idx])
        rng_i = {g: [float(a), float(b)] for g, a, b in zip(cols, lo_i, hi_i)}
        model = dice_ml.Model(model=_Wrap(x[i]), backend="sklearn", model_type="classifier")
        exp = dice_ml.Dice(data, model, method=method)
        q = pd.DataFrame([x[i, gene_idx]], columns=cols)
        try:
            res = exp.generate_counterfactuals(q, total_CFs=1, desired_class=int(targets[i]),
                                               permitted_range=rng_i, verbose=False)
            cf = res.cf_examples_list[0].final_cfs_df
        except Exception:      # DiCE raises when it finds nothing
            cf = None
        if cf is not None and len(cf):
            row = x[i].astype(float).copy()
            row[gene_idx] = cf[cols].iloc[0].to_numpy(float)
            out[i] = row
    return out


# ---------------------------------------------------------------- realism

class RealismScorer:
    """Distance to the nearest real training tumor of the target subtype and Local
    Outlier Factor w.r.t. that subtype's training tumors (in a 30-PC space of the
    standardised training data)."""

    def __init__(self, pre, train_x: np.ndarray, train_label: np.ndarray, n_pcs: int = 30,
                 n_neighbors: int = 20):
        self.pre = pre
        self.train_x = train_x
        self.train_label = train_label
        z = (train_x - pre.mean) / pre.std
        self.pca = PCA(n_components=n_pcs, random_state=C.SEED).fit(z)
        zp = self.pca.transform(z)
        self.lof = {c: LocalOutlierFactor(n_neighbors=n_neighbors, novelty=True).fit(
            zp[train_label == c]) for c in range(len(CLASSES))}

    def score(self, xcf: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dist = np.full(len(xcf), np.nan)
        lof = np.full(len(xcf), np.nan)
        ok = ~np.isnan(xcf).any(1)
        zp = np.full((len(xcf), self.pca.n_components_), np.nan)
        if ok.any():
            zp[ok] = self.pca.transform((xcf[ok] - self.pre.mean) / self.pre.std)
        for c in np.unique(targets):
            m = (targets == c) & ok
            if not m.any():
                continue
            ref = self.train_x[self.train_label == c]
            dist[m] = np.array([np.abs(ref - v).sum(1).min() for v in xcf[m]])
            lof[m] = -self.lof[c].score_samples(zp[m])      # ~1 inlier, >>1 outlier
        return dist, lof


# ---------------------------------------------------------------- per-fold driver

def _queries(test_ids: np.ndarray, test_label: np.ndarray):
    """All (tumor, target != own PAM50 label) pairs."""
    q_id, q_tgt = [], []
    for pid, lab in zip(test_ids, test_label):
        for t in range(len(CLASSES)):
            if t != lab:
                q_id.append(pid)
                q_tgt.append(t)
    return np.array(q_id), np.array(q_tgt)


def _summary(method, model, fs, seed, fold, q_id, q_tgt, x, xcf, clf, realism, extra=None):
    with torch.no_grad():
        p_orig = clf.predict_proba(x)
        ok = ~np.isnan(xcf).any(1)
        p_cf = np.full_like(p_orig, np.nan)
        if ok.any():
            p_cf[ok] = clf.predict_proba(xcf[ok])
    rows = np.arange(len(q_tgt))
    d = xcf - x
    dist, lof = realism.score(xcf, q_tgt)
    dist0, lof0 = realism.score(x, q_tgt)
    df = pd.DataFrame({
        "method": method, "model": model, "feature_set": fs, "seed": seed, "fold": fold,
        "patient": q_id, "target": np.array(CLASSES)[q_tgt],
        "orig_pred": np.array(CLASSES)[p_orig.argmax(1)],
        "p_target_orig": p_orig[rows, q_tgt],
        "p_target_cf": p_cf[rows, q_tgt],
        "found": ok,
        "valid": ok & (p_cf[rows, q_tgt] >= SparseCFConfig.target_prob),
        "l1": np.where(ok, np.abs(d).sum(1), np.nan),
        "n_changed": np.where(ok, (np.abs(d) > C.CF_CHANGE_THR).sum(1), np.nan),
        "n_nonzero": np.where(ok, (np.abs(d) > 1e-6).sum(1), np.nan),
        "dist_nearest_target": dist, "dist_nearest_target_orig": dist0,
        "lof_target": lof, "lof_target_orig": lof0,
    })
    for k, v in (extra or {}).items():
        df[k] = v
    return df


def _long_changes(q_id, q_tgt, genes, x, xcf, min_abs=1e-6):
    d = xcf - x
    i, j = np.nonzero(np.abs(np.nan_to_num(d)) > min_abs)
    return pd.DataFrame({"patient": q_id[i], "target": np.array(CLASSES)[q_tgt[i]],
                         "gene": np.array(genes)[j], "change": d[i, j].astype(np.float32),
                         "x_orig": x[i, j].astype(np.float32),
                         "x_cf": xcf[i, j].astype(np.float32)})


def run_fold(method: str, model: str, fs: str, fold: int, seed: int = C.SEED,
             lc: pd.DataFrame | None = None, samples: pd.DataFrame | None = None,
             folds: pd.Series | None = None, max_queries: int | None = None,
             cfg: SparseCFConfig = SparseCFConfig(), patients=None,
             subset_tag: str = "") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Counterfactuals for the held-out tumors of one fold (optionally only `patients`).
    Cached on disk unless `max_queries` is set (benchmarking)."""
    tag = f"{method}_{model}_{fs}_seed{seed}_fold{fold}{subset_tag}"
    cache_s, cache_c = CF_CACHE / f"{tag}_summary.parquet", CF_CACHE / f"{tag}_changes.parquet"
    if max_queries is None and cache_s.exists() and cache_c.exists():
        return pd.read_parquet(cache_s), pd.read_parquet(cache_c)
    if lc is None:
        counts, samples = load_dataset()
        lc = log_cpm(counts)
    if folds is None:
        folds = pd.read_csv(C.MODELS_DIR / "folds.csv", index_col=0)["fold"].reindex(lc.index)
    lab = samples["subtype"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    pre, clf = load_fold_model(model, fs, fold, seed)
    X = pre.select(lc).to_numpy(np.float32)
    tr = (folds != fold).to_numpy()
    te = ~tr
    q_id, q_tgt = _queries(lc.index[te].to_numpy(), lab[te])
    if patients is not None:
        keep = np.isin(q_id, list(patients))
        q_id, q_tgt = q_id[keep], q_tgt[keep]
    if max_queries is not None:
        q_id, q_tgt = q_id[:max_queries], q_tgt[:max_queries]
    pos = pd.Series(np.arange(len(lc)), index=lc.index)
    x = X[pos[q_id].to_numpy()]
    realism = RealismScorer(pre, X[tr], lab[tr])
    t0 = time.time()
    extra = {}
    if method == "sparse":
        r = sparse_counterfactuals(clf, x, q_tgt, pre.p01, pre.p99, cfg)
        xcf = x + r["delta"]
        xcf[~r["valid"]] = np.nan
        extra = {"lambda": r["lambda"]}
    elif method == "nn":
        ref_pred = clf.predict_proba(X[tr]).argmax(1)
        ids, xcf = nearest_real_neighbor(x, q_tgt, X[tr], lab[tr], ref_pred,
                                         lc.index[tr].to_numpy())
        extra = {"neighbor": ids}
    elif method == "dice":
        idx = top_genes_by_gradient(clf, X[tr], C.DICE_TOP_GENES)
        xcf = dice_counterfactuals(clf, x, q_tgt, idx, pre.genes, X[tr], lab[tr],
                                   pre.p01, pre.p99, seed=seed)
    else:
        raise ValueError(method)
    secs = time.time() - t0
    summ = _summary(method, model, fs, seed, fold, q_id, q_tgt, x, xcf, clf, realism, extra)
    summ["seconds_per_query"] = secs / len(q_id)
    changes = (_long_changes(q_id, q_tgt, pre.genes, x, xcf) if method != "nn"
               else pd.DataFrame(columns=["patient", "target", "gene", "change", "x_orig", "x_cf"]))
    if max_queries is None:
        CF_CACHE.mkdir(parents=True, exist_ok=True)
        summ.to_parquet(cache_s)
        changes.to_parquet(cache_c)
    return summ, changes


# ---------------------------------------------------------------- stability

def changed_sets(changes: pd.DataFrame, thr: float = C.CF_CHANGE_THR) -> pd.Series:
    """(patient, target) -> frozenset of genes with |change| > thr."""
    ch = changes[changes["change"].abs() > thr]
    return ch.groupby(["patient", "target"])["gene"].agg(frozenset)


def jaccard(a: frozenset, b: frozenset) -> float:
    u = len(a | b)
    return len(a & b) / u if u else np.nan


def pairwise_jaccard(sets_a: pd.Series, sets_b: pd.Series) -> pd.Series:
    """Jaccard per (patient, target) present (non-empty) in both."""
    idx = sets_a.index.intersection(sets_b.index)
    return pd.Series([jaccard(sets_a[i], sets_b[i]) for i in idx], index=idx, dtype=float)


# ---------------------------------------------------------------- orchestration

def dice_mlp_patients(samples: pd.DataFrame, n_per_subtype: int = C.DICE_MLP_PER_SUBTYPE,
                      seed: int = C.SEED) -> list:
    """Fixed random subset of tumors (n per PAM50 subtype) for DiCE on the MLP."""
    rng = np.random.default_rng(seed)
    out = []
    for s in C.SUBTYPES:
        ids = np.sort(samples.index[samples["subtype"] == s].to_numpy())
        out += list(rng.choice(ids, size=n_per_subtype, replace=False))
    return out


def ensure_seed_models(seed: int) -> None:
    """Re-train LR and MLP with another model seed (same folds, same LR C)."""
    from .models import model_dir, run_crossfit

    need = [m for m in C.CF_MODELS for fs in C.FEATURE_SETS
            if not (model_dir(m, fs, seed) / f"fold{C.N_FOLDS - 1}.joblib").exists()
            and not (model_dir(m, fs, seed) / f"fold{C.N_FOLDS - 1}.pt").exists()]
    if not need:
        return
    info = pd.read_csv(C.TABLES / "crossfit_fold_info.csv")
    lr_c = info[(info["model"] == "lr") & (info["seed"] == C.SEED)].groupby(
        "feature_set")["C"].first().to_dict()
    oof, _, _ = run_crossfit(models=C.CF_MODELS, seed=seed, lr_c=lr_c, verbose=False)
    oof.to_csv(C.TABLES / f"oof_predictions_seed{seed}.csv", index=False)


def job_list(samples: pd.DataFrame) -> list[dict]:
    fss, ks = tuple(C.FEATURE_SETS), range(C.N_FOLDS)
    jobs = [dict(method="sparse", model=m, fs=f, fold=k, seed=C.SEED)
            for m in C.CF_MODELS for f in fss for k in ks]
    jobs += [dict(method="nn", model=m, fs=f, fold=k, seed=C.SEED)
             for m in C.CF_MODELS for f in fss for k in ks]
    jobs += [dict(method="dice", model="lr", fs=f, fold=k, seed=C.SEED) for f in fss for k in ks]
    sub = dice_mlp_patients(samples)
    jobs += [dict(method="dice", model="mlp", fs=f, fold=k, seed=C.SEED, patients=sub,
                  subset_tag="_subset") for f in fss for k in ks]
    jobs += [dict(method="sparse", model=m, fs=f, fold=k, seed=s)
             for s in C.STABILITY_SEEDS if s != C.SEED for m in C.CF_MODELS for f in fss
             for k in ks]
    return jobs


def run_all(verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    """Run (or load from the on-disk cache) every counterfactual job; resumable."""
    counts, samples = load_dataset()
    lc = log_cpm(counts)
    folds = pd.read_csv(C.MODELS_DIR / "folds.csv", index_col=0)["fold"].reindex(lc.index)
    for s in C.STABILITY_SEEDS:
        if s != C.SEED:
            ensure_seed_models(s)
    summaries, changes = [], {}
    jobs = job_list(samples)
    t_start = time.time()
    for i, j in enumerate(jobs, 1):
        t0 = time.time()
        sm, ch = run_fold(lc=lc, samples=samples, folds=folds, **j)
        summaries.append(sm)
        key = (j["method"], j["model"], j["fs"], j["seed"])
        changes.setdefault(key, []).append(ch.assign(fold=j["fold"]))
        if verbose:
            print(f"[{i}/{len(jobs)}] {j['method']} {j['model']} {j['fs']} seed{j['seed']} "
                  f"fold{j['fold']}: {time.time() - t0:.0f}s "
                  f"(total {time.time() - t_start:.0f}s)", flush=True)
    summ = pd.concat(summaries, ignore_index=True)
    summ["source"] = samples["subtype"].reindex(summ["patient"]).to_numpy()
    summ["correctly_classified"] = summ["orig_pred"] == summ["source"]
    return summ, {k: pd.concat(v, ignore_index=True) for k, v in changes.items()}


# ---------------------------------------------------------------- metrics

def method_metrics(summ: pd.DataFrame) -> pd.DataFrame:
    s = summ[summ["seed"] == C.SEED]
    rows = []
    for (meth, m, fs), g in s.groupby(["method", "model", "feature_set"], sort=False):
        v = g[g["valid"]]
        rows.append({
            "method": meth, "model": m, "feature_set": fs, "n_queries": len(g),
            "n_tumors": g["patient"].nunique(),
            "already_target": int((g["p_target_orig"] >= 0.5).sum()),
            "found_rate": g["found"].mean(), "validity": g["valid"].mean(),
            "n_changed_median": v["n_changed"].median(), "n_changed_mean": v["n_changed"].mean(),
            "l1_median": v["l1"].median(), "l1_mean": v["l1"].mean(),
            "dist_nearest_target_median": v["dist_nearest_target"].median(),
            "dist_nearest_target_orig_median": v["dist_nearest_target_orig"].median(),
            "dist_ratio_median": (v["dist_nearest_target"]
                                  / v["dist_nearest_target_orig"]).median(),
            "lof_median": v["lof_target"].median(),
            "lof_orig_median": v["lof_target_orig"].median(),
            "lof_gt_1_5": (v["lof_target"] > 1.5).mean(),
            "p_target_cf_median": v["p_target_cf"].median(),
            "seconds_per_query": g["seconds_per_query"].mean()})
    return pd.DataFrame(rows)


def stability_table(changes: dict) -> pd.DataFrame:
    rows = []
    seeds = C.STABILITY_SEEDS

    def _row(comparison, method, model, fs, a, b, j):
        rows.append({"comparison": comparison, "method": method, "model": model,
                     "feature_set": fs, "a": a, "b": b, "n_pairs": len(j),
                     "jaccard_mean": j.mean(), "jaccard_median": j.median()})

    for m in C.CF_MODELS:
        for fs in C.FEATURE_SETS:
            sets = {s: changed_sets(changes[("sparse", m, fs, s)]) for s in seeds
                    if ("sparse", m, fs, s) in changes}
            for i, a in enumerate(seeds):
                for b in seeds[i + 1:]:
                    if a in sets and b in sets:
                        _row("seed", "sparse", m, fs, f"seed{a}", f"seed{b}",
                             pairwise_jaccard(sets[a], sets[b]))
    for meth in ("sparse", "dice"):
        for fs in C.FEATURE_SETS:
            ka, kb = (meth, "lr", fs, C.SEED), (meth, "mlp", fs, C.SEED)
            if ka in changes and kb in changes:
                _row("model", meth, "lr vs mlp", fs, "lr", "mlp",
                     pairwise_jaccard(changed_sets(changes[ka]), changed_sets(changes[kb])))
    for m in C.CF_MODELS:
        for fs in C.FEATURE_SETS:
            ka, kb = ("sparse", m, fs, C.SEED), ("dice", m, fs, C.SEED)
            if ka in changes and kb in changes:
                _row("method", "sparse vs dice", m, fs, "sparse", "dice",
                     pairwise_jaccard(changed_sets(changes[ka]), changed_sets(changes[kb])))
    return pd.DataFrame(rows)


def write_outputs(summ: pd.DataFrame, changes: dict) -> dict:
    C.TABLES.mkdir(parents=True, exist_ok=True)
    src = summ.drop_duplicates("patient").set_index("patient")["source"]
    for (meth, m, fs, seed), ch in changes.items():
        if seed != C.SEED or meth == "nn":
            continue
        out = ch.rename(columns={"patient": "tumor"})
        out.insert(1, "source", src.reindex(out["tumor"]).to_numpy())
        name = (f"counterfactuals_{m}_{fs}" if meth == "sparse"
                else f"counterfactuals_dice_{m}_{fs}")
        out.to_parquet(C.TABLES / f"{name}.parquet", index=False)
    summ.to_parquet(C.TABLES / "cf_summary.parquet", index=False)
    met = method_metrics(summ)
    met.to_csv(C.TABLES / "cf_method_metrics.csv", index=False)
    stab = stability_table(changes)
    stab.to_csv(C.TABLES / "cf_stability.csv", index=False)
    from .plots import fig2_cf_methods
    fig2_cf_methods(summ, stab)
    return {"metrics": met, "stability": stab}


def main() -> None:
    summ, changes = run_all()
    res = write_outputs(summ, changes)
    with pd.option_context("display.width", 250, "display.max_columns", 40,
                           "display.precision", 3):
        print(res["metrics"])
        print(res["stability"])


if __name__ == "__main__":
    main()
