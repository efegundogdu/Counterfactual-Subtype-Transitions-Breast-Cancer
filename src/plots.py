"""Figures (PNG, 300 dpi). Shared style: recessive axes, one-hue sequential ramps."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from . import config as C

DPI = 300
INK = "#1f1f1e"
INK_MUTED = "#6b6a66"
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

MODEL_LABEL = {"lr": "Elastic-net LR", "mlp": "MLP", "rf": "Random forest"}
FS_LABEL = {"A": "A: all genes", "B": "B: PAM50 genes removed"}
SUBTYPE_LABEL = {"LumA": "LumA", "LumB": "LumB", "Her2": "HER2-E", "Basal": "Basal"}


def _style():
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK_MUTED, "axes.labelcolor": INK,
                         "xtick.color": INK_MUTED, "ytick.color": INK_MUTED,
                         "text.color": INK, "font.family": "DejaVu Sans"})


CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
METHOD_ORDER = ["sparse", "dice", "nn"]
METHOD_NAME = {"sparse": "Sparse gradient (main)", "dice": "DiCE (genetic, top-200 genes)",
               "nn": "Nearest real tumour"}
METHOD_COLOR = dict(zip(METHOD_ORDER, CAT))


def _recessive(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color="#e6e5e1", lw=0.6)
    ax.set_axisbelow(True)


def fig2_cf_methods(summ, stab, path=None):
    """Counterfactual method comparison (seed 42): validity, sparsity, proximity,
    realism (distance ratio, LOF) and stability (Jaccard)."""
    import pandas as pd

    _style()
    s = summ[summ["seed"] == C.SEED]
    groups = [(m, fs) for m in ("lr", "mlp") for fs in C.FEATURE_SETS]
    glabel = [f"{MODEL_LABEL[m].replace('Elastic-net ', '')}\nset {fs}" for m, fs in groups]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), constrained_layout=True)
    width = 0.26
    offs = {m: (i - 1) * width for i, m in enumerate(METHOD_ORDER)}

    def box_panel(ax, col, title, ylabel, log=False, ref=None, methods=METHOD_ORDER):
        for meth in methods:
            data, pos = [], []
            for gi, (m, fs) in enumerate(groups):
                v = s[(s.method == meth) & (s.model == m) & (s.feature_set == fs) & s.valid][col]
                v = v.replace([np.inf, -np.inf], np.nan).dropna()
                if log:
                    v = v[v > 0]
                if len(v):
                    data.append(v.to_numpy())
                    pos.append(gi + offs[meth])
            if data:
                bp = ax.boxplot(data, positions=pos, widths=width * 0.8, patch_artist=True,
                                showfliers=False, medianprops=dict(color=INK, lw=1.2),
                                whiskerprops=dict(color=INK_MUTED, lw=0.8),
                                capprops=dict(color=INK_MUTED, lw=0.8))
                for b in bp["boxes"]:
                    b.set(facecolor=METHOD_COLOR[meth], edgecolor="white", lw=1)
        if ref is not None:
            ax.axhline(ref, color=INK_MUTED, lw=0.8, ls="--")
        if log:
            ax.set_yscale("log")
        ax.set_xticks(range(len(groups)), glabel)
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.set_ylabel(ylabel)
        _recessive(ax)

    # 1 validity
    ax = axes[0, 0]
    for meth in METHOD_ORDER:
        for gi, (m, fs) in enumerate(groups):
            g = s[(s.method == meth) & (s.model == m) & (s.feature_set == fs)]
            if len(g):
                val = g["valid"].mean()
                ax.bar(gi + offs[meth], val, width * 0.9, color=METHOD_COLOR[meth],
                       edgecolor="white", lw=1)
                ax.text(gi + offs[meth], val + 0.015, f"{val:.0%}", ha="center", fontsize=6,
                        color=INK)
    ax.set_ylim(0, 1.12)
    n_dm = s[(s.method == "dice") & (s.model == "mlp")]["patient"].nunique()
    ax.text(0.99, -0.2, f"DiCE on MLP: fixed subset of {n_dm} tumours", transform=ax.transAxes,
            ha="right", fontsize=6, color=INK_MUTED)
    ax.set_xticks(range(len(groups)), glabel)
    ax.set_title("Validity (p_target >= 0.5)", loc="left", fontsize=8.5)
    ax.set_ylabel("Share of (tumour, target) pairs")
    _recessive(ax)

    box_panel(axes[0, 1], "n_changed", "Sparsity: genes changed by > 0.1 log2",
              "Genes changed (log scale)", log=True)
    box_panel(axes[0, 2], "l1", "Proximity: L1 distance to original", "L1, log2 units (log scale)",
              log=True)
    s = s.assign(dist_ratio=s["dist_nearest_target"] / s["dist_nearest_target_orig"])
    box_panel(axes[1, 0], "dist_ratio", "Realism: distance to nearest real target tumour",
              "Relative to original tumour (1 = no closer)", ref=1.0,
              methods=("sparse", "dice"))
    axes[1, 0].text(0.99, 0.02, "Nearest real tumour = 0 by construction (not shown)",
                    transform=axes[1, 0].transAxes, ha="right", fontsize=6, color=INK_MUTED)
    box_panel(axes[1, 1], "lof_target", "Realism: Local Outlier Factor in target subtype",
              "LOF (about 1 = inlier)", ref=1.0)

    # 6 stability
    ax = axes[1, 2]
    st = stab.copy()
    lab = {("seed", "lr"): "Seeds\nLR", ("seed", "mlp"): "Seeds\nMLP",
           ("model", "lr vs mlp"): "LR vs MLP", ("method", "lr"): "Sparse vs\nDiCE (LR)",
           ("method", "mlp"): "Sparse vs\nDiCE (MLP)"}
    st["label"] = [lab.get((c, m), f"{c} {m}") for c, m in zip(st["comparison"], st["model"])]
    st = st[~((st["comparison"] == "model") & (st["method"] == "dice"))]
    agg = st.groupby(["label", "feature_set"], sort=False)["jaccard_mean"].mean().reset_index()
    order = list(dict.fromkeys(agg["label"]))
    fs_color = {"A": CAT[0], "B": CAT[6]}
    for i, fs in enumerate(C.FEATURE_SETS):
        a = agg[agg.feature_set == fs].set_index("label").reindex(order)
        x = np.arange(len(order)) + (i - 0.5) * 0.38
        ax.bar(x, a["jaccard_mean"], 0.36, color=fs_color[fs], edgecolor="white", lw=1,
               label=f"set {fs}")
    ax.set_xticks(range(len(order)), order, fontsize=6.5)
    ax.set_ylim(0, 1)
    ax.set_title("Stability: Jaccard of changed-gene sets", loc="left", fontsize=8.5)
    ax.set_ylabel("Mean Jaccard per (tumour, target)")
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    _recessive(ax)

    handles = [plt.Rectangle((0, 0), 1, 1, color=METHOD_COLOR[m]) for m in METHOD_ORDER]
    fig.legend(handles, [METHOD_NAME[m] for m in METHOD_ORDER], loc="outside upper center",
               ncol=3, frameon=False, fontsize=8)
    path = path or C.FIGURES / "fig2_cf_method_comparison.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def fig1_confusion(cms: dict, path=None):
    """Row-normalised confusion matrices (recall per true subtype) with counts.

    cms: {(model, feature_set): (k x k) count matrix, rows = true, cols = predicted}
    """
    _style()
    models = [m for m in C.MODELS if any(k[0] == m for k in cms)]
    fss = [f for f in C.FEATURE_SETS if any(k[1] == f for k in cms)]
    labels = [SUBTYPE_LABEL[s] for s in C.SUBTYPES]
    fig, axes = plt.subplots(len(fss), len(models), figsize=(2.5 * len(models) + 0.8,
                                                            2.5 * len(fss) + 0.4),
                             squeeze=False, constrained_layout=True)
    im = None
    for r, fs in enumerate(fss):
        for c, m in enumerate(models):
            ax = axes[r, c]
            cm = cms[(m, fs)]
            frac = cm / cm.sum(1, keepdims=True)
            im = ax.imshow(frac, cmap=SEQ_BLUE, vmin=0, vmax=1)
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(j, i, f"{cm[i, j]}\n{frac[i, j]:.0%}", ha="center", va="center",
                            fontsize=6.5, color="white" if frac[i, j] > 0.55 else INK)
            ax.set_xticks(range(len(labels)), labels, rotation=0)
            ax.set_yticks(range(len(labels)), labels)
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            acc = np.trace(cm) / cm.sum()
            ax.set_title(f"{MODEL_LABEL[m]} | {FS_LABEL[fs]}\naccuracy {acc:.3f}", fontsize=7.5)
            if c == 0:
                ax.set_ylabel("PAM50 (Pan-Cancer Atlas)")
            if r == len(fss) - 1:
                ax.set_xlabel("Predicted (out-of-fold)")
    cb = fig.colorbar(im, ax=axes, shrink=0.6, label="Fraction of true subtype")
    cb.outline.set_visible(False)
    path = path or C.FIGURES / "fig1_confusion_matrices.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path
