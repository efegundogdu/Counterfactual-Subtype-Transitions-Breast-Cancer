"""Stage 2: cross-fitted subtype classifiers.

Everything data dependent (low-expression filter, top-variance gene selection,
standardisation, percentile bounds, model fit, hyper-parameters) is fitted on the
four training folds only; the held-out fold is predicted (and later explained in
Stage 3) by a model that never saw it.

The LR and MLP are exposed as torch modules that take **log2(CPM+1)** input and
contain the standardisation as fixed buffers, so Stage 3 can take gradients with
respect to gene expression directly.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn

from . import config as C
from .data import LowExpressionFilter, load_dataset, log_cpm

CLASSES = list(C.SUBTYPES)


# ---------------------------------------------------------------- folds

def make_folds(y: pd.Series, n_folds: int = C.N_FOLDS, seed: int = C.SEED) -> pd.Series:
    """Stratified fold id (0..k-1) per tumor."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = pd.Series(-1, index=y.index, name="fold")
    for k, (_, te) in enumerate(skf.split(np.zeros(len(y)), y)):
        fold.iloc[te] = k
    assert (fold >= 0).all()
    return fold


# ---------------------------------------------------------------- preprocessing

@dataclass
class FoldPreprocessor:
    """Gene selection + standardisation fitted on training tumors only."""
    feature_set: str
    n_top: int = C.N_TOP_VAR
    genes: list | None = None
    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    p01: np.ndarray | None = None
    p99: np.ndarray | None = None
    n_after_lowexpr: int | None = None

    def fit(self, logcpm_train: pd.DataFrame) -> "FoldPreprocessor":
        x = LowExpressionFilter().fit_transform(logcpm_train)
        self.n_after_lowexpr = x.shape[1]
        if self.feature_set == "B":
            x = x.drop(columns=[g for g in C.PAM50_GENES if g in x.columns])
        elif self.feature_set != "A":
            raise ValueError(self.feature_set)
        var = x.var(axis=0, ddof=1).sort_values(ascending=False, kind="mergesort")
        self.genes = list(var.index[: self.n_top])
        xs = x[self.genes].to_numpy()
        self.mean = xs.mean(axis=0)
        self.std = xs.std(axis=0, ddof=1)
        self.p01 = np.percentile(xs, 1, axis=0)
        self.p99 = np.percentile(xs, 99, axis=0)
        return self

    def select(self, logcpm: pd.DataFrame) -> pd.DataFrame:
        return logcpm[self.genes]

    def transform(self, logcpm: pd.DataFrame) -> np.ndarray:
        return (self.select(logcpm).to_numpy() - self.mean) / self.std

    def save(self, path: Path) -> None:
        np.savez(path, genes=np.array(self.genes), mean=self.mean, std=self.std,
                 p01=self.p01, p99=self.p99, n_after_lowexpr=self.n_after_lowexpr,
                 feature_set=self.feature_set)

    @classmethod
    def load(cls, path: Path) -> "FoldPreprocessor":
        z = np.load(path, allow_pickle=False)
        return cls(feature_set=str(z["feature_set"]), genes=list(z["genes"]), mean=z["mean"],
                   std=z["std"], p01=z["p01"], p99=z["p99"],
                   n_after_lowexpr=int(z["n_after_lowexpr"]))


# ---------------------------------------------------------------- torch modules

class Standardize(nn.Module):
    def __init__(self, mean: np.ndarray, std: np.ndarray):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))

    def forward(self, x):
        return (x - self.mean) / self.std


class MLP(nn.Module):
    def __init__(self, n_in: int, n_hidden: int = C.MLP_HIDDEN, n_out: int = len(CLASSES),
                 dropout: float = C.MLP_DROPOUT):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, n_hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(n_hidden, n_out))

    def forward(self, z):
        return self.net(z)


class LogCPMClassifier(nn.Module):
    """log2(CPM+1) of the fold's genes -> logits. Differentiable end to end."""

    def __init__(self, scaler: Standardize, core: nn.Module):
        super().__init__()
        self.scaler = scaler
        self.core = core

    def forward(self, x):
        return self.core(self.scaler(x))

    @torch.no_grad()
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        self.eval()
        return torch.softmax(self(torch.as_tensor(x, dtype=torch.float32)), dim=1).numpy()


def lr_to_torch(lr: LogisticRegression) -> nn.Module:
    lin = nn.Linear(lr.coef_.shape[1], lr.coef_.shape[0])
    with torch.no_grad():
        lin.weight.copy_(torch.tensor(lr.coef_, dtype=torch.float32))
        lin.bias.copy_(torch.tensor(lr.intercept_, dtype=torch.float32))
    return lin


def balanced_weights(y: np.ndarray, n_classes: int = len(CLASSES)) -> np.ndarray:
    """sklearn's class_weight='balanced': n / (k * n_c)."""
    counts = np.bincount(y, minlength=n_classes)
    return len(y) / (n_classes * counts)


# ---------------------------------------------------------------- fitting

def _make_lr(c: float, seed: int) -> LogisticRegression:
    return LogisticRegression(C=c, l1_ratio=C.LR_L1_RATIO, solver="saga",
                              class_weight="balanced", max_iter=5000, tol=1e-3,
                              random_state=seed)


def fit_lr(z: np.ndarray, y: np.ndarray, seed: int, c: float) -> LogisticRegression:
    """Multinomial elastic-net LR (class_weight='balanced') with a fixed C."""
    return _make_lr(c, seed).fit(z, y)


def lr_inner_cv_scores(z: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """Inner stratified CV macro-F1, shape (LR_INNER_FOLDS, len(LR_CS)). Training fold only."""
    def _score(c, tr, va):
        return f1_score(y[va], _make_lr(c, seed).fit(z[tr], y[tr]).predict(z[va]),
                        average="macro")

    splits = list(StratifiedKFold(C.LR_INNER_FOLDS, shuffle=True, random_state=seed).split(z, y))
    flat = joblib.Parallel(n_jobs=-1)(joblib.delayed(_score)(c, tr, va)
                                      for tr, va in splits for c in C.LR_CS)
    return np.array(flat).reshape(C.LR_INNER_FOLDS, len(C.LR_CS))


def one_se_choice(scores: np.ndarray) -> tuple[int, int]:
    """(index of best mean, index of sparsest C within one SE of it); rows = CV splits,
    columns = C.LR_CS in ascending order (smaller C = stronger penalty = sparser)."""
    mean = scores.mean(0)
    se = scores.std(0, ddof=1) / np.sqrt(scores.shape[0])
    best = int(mean.argmax())
    return best, int(np.flatnonzero(mean >= mean[best] - se[best])[0])


def select_global_lr_c(lc: pd.DataFrame, y: np.ndarray, folds: pd.Series, fs: str,
                       seed: int) -> tuple[float, pd.DataFrame]:
    """One C for all outer folds of a feature set.

    Every outer fold runs its own inner 3-fold CV on its training tumors; the
    5 x 3 = 15 macro-F1 values per C are pooled and the pooled one-SE rule is
    applied. Caveat: pooling means fold k's C is informed by inner CVs whose data
    include fold k's tumors. This touches one scalar hyper-parameter, never the
    gene selection or the coefficients, and it was chosen deliberately so that
    every fold's model has comparable sparsity for the counterfactual analysis.
    The pooled SE treats the 15 values as independent, so it is optimistic.
    """
    rows = []
    for k in range(C.N_FOLDS):
        tr = (folds != k).to_numpy()
        pre = FoldPreprocessor(fs).fit(lc[tr])
        s = lr_inner_cv_scores(pre.transform(lc[tr]), y[tr], seed)
        for i in range(s.shape[0]):
            for j, c in enumerate(C.LR_CS):
                rows.append({"feature_set": fs, "outer_fold": k, "inner_fold": i, "C": c,
                             "macro_f1": s[i, j]})
    df = pd.DataFrame(rows)
    pooled = df.pivot_table(index=["outer_fold", "inner_fold"], columns="C",
                            values="macro_f1")[list(C.LR_CS)].to_numpy()
    _, chosen = one_se_choice(pooled)
    return C.LR_CS[chosen], df


def fit_mlp(z: np.ndarray, y: np.ndarray, seed: int) -> tuple[MLP, dict]:
    """Full-batch Adam, class-weighted CE, early stopping on an inner stratified split."""
    torch.manual_seed(seed)
    tr, va = train_test_split(np.arange(len(y)), test_size=C.MLP_VAL_FRAC, stratify=y,
                              random_state=seed)
    w = torch.tensor(balanced_weights(y[tr]), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    zt, yt = torch.tensor(z[tr], dtype=torch.float32), torch.tensor(y[tr])
    zv, yv = torch.tensor(z[va], dtype=torch.float32), torch.tensor(y[va])
    model = MLP(z.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=C.MLP_LR, weight_decay=C.MLP_WEIGHT_DECAY)
    best, best_state, best_epoch, bad = np.inf, None, 0, 0
    for epoch in range(C.MLP_MAX_EPOCHS):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(zt), yt)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(zv), yv).item()
        if vl < best - 1e-5:
            best, best_epoch, bad = vl, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= C.MLP_PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_epoch": best_epoch, "best_val_loss": best}


def fit_rf(z: np.ndarray, y: np.ndarray, seed: int) -> RandomForestClassifier:
    rf = RandomForestClassifier(n_estimators=C.RF_TREES, class_weight="balanced",
                                n_jobs=-1, random_state=seed)
    return rf.fit(z, y)


def model_dir(model: str, fs: str, seed: int = C.SEED) -> Path:
    suffix = "" if seed == C.SEED else f"_seed{seed}"
    return C.MODELS_DIR / f"{model}_{fs}{suffix}"


def run_crossfit(models=C.MODELS, feature_sets=tuple(C.FEATURE_SETS), seed: int = C.SEED,
                 verbose: bool = True, lr_c: dict | None = None):
    """Fit every (model, feature set, fold); return out-of-fold probabilities, fold info and
    LR inner-CV scores.

    Fold assignment always uses the project seed (42) so every model explains the
    same partition; `seed` only changes model-internal randomness (used for the
    stability analysis in Stage 3). `lr_c` ({feature_set: C}) fixes the LR penalty
    instead of re-selecting it, so re-seeded models differ only in their randomness.
    """
    torch.use_deterministic_algorithms(True)
    counts, samples = load_dataset()
    lc = log_cpm(counts)
    y_all = samples["subtype"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    folds = make_folds(samples["subtype"])
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    folds.to_csv(C.MODELS_DIR / "folds.csv")

    oof_rows, info_rows, inner_rows = [], [], []
    for fs in feature_sets:
        if "lr" in models and lr_c is not None:
            c_fs = lr_c[fs]
        elif "lr" in models:
            c_fs, inner = select_global_lr_c(lc, y_all, folds, fs, seed)
            inner_rows.append(inner.assign(seed=seed, C_global=c_fs))
            if verbose:
                print(f"[{fs}] global LR C = {c_fs}", flush=True)
        for k in range(C.N_FOLDS):
            tr = (folds != k).to_numpy()
            te = ~tr
            pre = FoldPreprocessor(fs).fit(lc[tr])
            ztr, zte = pre.transform(lc[tr]), pre.transform(lc[te])
            for m in models:
                out = model_dir(m, fs, seed)
                out.mkdir(parents=True, exist_ok=True)
                pre.save(out / f"fold{k}_prep.npz")
                t0 = time.time()
                extra = {}
                if m == "lr":
                    est = fit_lr(ztr, y_all[tr], seed, c_fs)
                    joblib.dump(est, out / f"fold{k}.joblib")
                    proba = est.predict_proba(zte)
                    extra = {"C": c_fs,
                             "n_nonzero_genes": int((np.abs(est.coef_).sum(0) > 0).sum())}
                elif m == "mlp":
                    est, extra = fit_mlp(ztr, y_all[tr], seed)
                    torch.save(est.state_dict(), out / f"fold{k}.pt")
                    with torch.no_grad():
                        proba = torch.softmax(est(torch.tensor(zte, dtype=torch.float32)),
                                              1).numpy()
                elif m == "rf":
                    est = fit_rf(ztr, y_all[tr], seed)
                    joblib.dump(est, out / f"fold{k}.joblib", compress=3)
                    proba = est.predict_proba(zte)
                else:
                    raise ValueError(m)
                dt = time.time() - t0
                info_rows.append({"model": m, "feature_set": fs, "fold": k, "seed": seed,
                                  "n_train": int(tr.sum()), "n_test": int(te.sum()),
                                  "n_after_lowexpr": pre.n_after_lowexpr,
                                  "n_pam50_in_features": len(set(pre.genes) & set(C.PAM50_GENES)),
                                  "fit_seconds": round(dt, 1), **extra})
                df = pd.DataFrame(proba, columns=[f"p_{c}" for c in CLASSES],
                                  index=samples.index[te])
                df.insert(0, "fold", k)
                df.insert(0, "feature_set", fs)
                df.insert(0, "model", m)
                df.insert(0, "seed", seed)
                df["true"] = samples["subtype"].to_numpy()[te]
                df["pred"] = np.array(CLASSES)[proba.argmax(1)]
                oof_rows.append(df)
                if verbose:
                    print(f"[{fs}] fold {k} {m}: {dt:.1f}s {extra}", flush=True)
    inner = pd.concat(inner_rows, ignore_index=True) if inner_rows else pd.DataFrame()
    return (pd.concat(oof_rows).rename_axis("patient").reset_index(), pd.DataFrame(info_rows),
            inner)


def summarize_lr_c_selection(inner: pd.DataFrame) -> pd.DataFrame:
    """Per feature set: per-fold 1-SE choice, most frequent of those, pooled 1-SE choice."""
    out = []
    for fs, g in inner.groupby("feature_set"):
        per_fold = {}
        for k, gk in g.groupby("outer_fold"):
            s = gk.pivot(index="inner_fold", columns="C", values="macro_f1")[list(C.LR_CS)]
            per_fold[k] = C.LR_CS[one_se_choice(s.to_numpy())[1]]
        pooled = g.pivot_table(index=["outer_fold", "inner_fold"], columns="C",
                               values="macro_f1")[list(C.LR_CS)]
        mean = pooled.mean(axis=0)
        se = pooled.std(axis=0, ddof=1) / np.sqrt(len(pooled))
        mode = pd.Series(per_fold).mode().min()
        for c in C.LR_CS:
            out.append({"feature_set": fs, "C": c, "pooled_mean_f1": mean[c],
                        "pooled_se": se[c],
                        "n_folds_choosing_C_1se": sum(v == c for v in per_fold.values()),
                        "most_frequent_C": mode, "C_global_pooled_1se": g["C_global"].iloc[0]})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- loading for Stage 3

def load_fold_model(model: str, fs: str, fold: int, seed: int = C.SEED):
    """Return (preprocessor, classifier). LR/MLP: LogCPMClassifier (torch); RF: sklearn
    estimator that expects standardised input (use pre.transform)."""
    d = model_dir(model, fs, seed)
    pre = FoldPreprocessor.load(d / f"fold{fold}_prep.npz")
    scaler = Standardize(pre.mean, pre.std)
    if model == "lr":
        return pre, LogCPMClassifier(scaler, lr_to_torch(joblib.load(d / f"fold{fold}.joblib"))).eval()
    if model == "mlp":
        core = MLP(len(pre.genes))
        core.load_state_dict(torch.load(d / f"fold{fold}.pt"))
        return pre, LogCPMClassifier(scaler, core).eval()
    if model == "rf":
        return pre, joblib.load(d / f"fold{fold}.joblib")
    raise ValueError(model)


# ---------------------------------------------------------------- metrics

def multiclass_brier(y_onehot: np.ndarray, proba: np.ndarray) -> float:
    """Mean over tumors of sum_k (p_k - y_k)^2 (range 0..2)."""
    return float(((proba - y_onehot) ** 2).sum(1).mean())


def expected_calibration_error(y: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> float:
    """Top-label ECE with equal-width confidence bins."""
    conf = proba.max(1)
    correct = (proba.argmax(1) == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, bins[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def evaluate(oof: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    pcols = [f"p_{c}" for c in CLASSES]
    overall, per_class, cms = [], [], {}
    for (m, fs), g in oof.groupby(["model", "feature_set"], sort=False):
        y = g["true"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
        p = g[pcols].to_numpy(dtype=np.float64)
        p = p / p.sum(1, keepdims=True)      # float32 softmax rounding
        yhat = p.argmax(1)
        onehot = np.eye(len(CLASSES))[y]
        overall.append({"model": m, "feature_set": fs, "n": len(y),
                        "accuracy": accuracy_score(y, yhat),
                        "macro_f1": f1_score(y, yhat, average="macro"),
                        "balanced_accuracy": float(np.mean(
                            [(yhat[y == i] == i).mean() for i in range(len(CLASSES))])),
                        "brier": multiclass_brier(onehot, p),
                        "log_loss": log_loss(y, p, labels=range(len(CLASSES))),
                        "ece": expected_calibration_error(y, p)})
        pr, rc, f1, sup = precision_recall_fscore_support(y, yhat, labels=range(len(CLASSES)),
                                                          zero_division=0)
        for i, c in enumerate(CLASSES):
            per_class.append({"model": m, "feature_set": fs, "subtype": c,
                              "precision": pr[i], "recall": rc[i], "f1": f1[i],
                              "support": int(sup[i]),
                              "brier_one_vs_rest": float(((p[:, i] - onehot[:, i]) ** 2).mean())})
        cms[(m, fs)] = confusion_matrix(y, yhat, labels=range(len(CLASSES)))
    return pd.DataFrame(overall), pd.DataFrame(per_class), cms


def main() -> None:
    t0 = time.time()
    oof, info, inner = run_crossfit()
    C.TABLES.mkdir(parents=True, exist_ok=True)
    oof.to_csv(C.TABLES / "oof_predictions.csv", index=False)
    info.to_csv(C.TABLES / "crossfit_fold_info.csv", index=False)
    inner.to_csv(C.TABLES / "lr_inner_cv_scores.csv", index=False)
    csel = summarize_lr_c_selection(inner)
    csel.to_csv(C.TABLES / "lr_c_selection.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 4):
        print(csel)
        print(info[info.model == "lr"][["feature_set", "fold", "C", "n_nonzero_genes"]])
    overall, per_class, cms = evaluate(oof)
    overall.to_csv(C.TABLES / "classification_metrics.csv", index=False)
    per_class.to_csv(C.TABLES / "classification_per_subtype.csv", index=False)
    rows = []
    for (m, fs), cm in cms.items():
        for i, t in enumerate(CLASSES):
            for j, pcls in enumerate(CLASSES):
                rows.append({"model": m, "feature_set": fs, "true": t, "pred": pcls,
                             "n": int(cm[i, j])})
    pd.DataFrame(rows).to_csv(C.TABLES / "confusion_matrices.csv", index=False)
    from .plots import fig1_confusion
    fig1_confusion(cms)
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(overall)
        print(per_class.pivot_table(index=["model", "feature_set"], columns="subtype",
                                    values=["precision", "recall", "f1"]).round(2))
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
