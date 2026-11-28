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


# ---------------------------------------------------------------- Stage 4

DIV_UP, DIV_DOWN = "#eb6834", "#2a78d6"     # diverging pair: increased / decreased


def _cost_heatmap(ax, cm, title, vmax):
    labels = [SUBTYPE_LABEL[s] for s in C.SUBTYPES]
    k = len(C.SUBTYPES)
    M = np.full((k, k), np.nan)
    G = np.full((k, k), np.nan)
    for _, r in cm.iterrows():
        i, j = C.SUBTYPES.index(r["source"]), C.SUBTYPES.index(r["target"])
        M[i, j], G[i, j] = r["l1_median"], r["n_changed_median"]
    im = ax.imshow(np.ma.masked_invalid(M), cmap=SEQ_BLUE, vmin=0, vmax=vmax)
    for i in range(k):
        for j in range(k):
            if i == j:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color="#f1f0ec"))
                ax.text(j, i, "-", ha="center", va="center", color=INK_MUTED)
                continue
            dark = M[i, j] > 0.55 * vmax
            ax.text(j, i, f"{M[i, j]:.0f}\n{G[i, j]:.0f} genes", ha="center", va="center",
                    fontsize=6.5, color="white" if dark else INK)
    ax.set_xticks(range(k), labels)
    ax.set_yticks(range(k), labels)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Target subtype")
    ax.set_ylabel("Source subtype (PAM50)")
    ax.set_title(title, loc="left", fontsize=8.5)
    return im


def _cost_network(ax, cm, title):
    from matplotlib.patches import FancyArrowPatch
    pos = {"LumA": (0.0, 1.0), "LumB": (1.0, 1.0), "Her2": (1.0, 0.0), "Basal": (0.0, 0.0)}
    lo, hi = cm["l1_median"].min(), cm["l1_median"].max()
    rad = 0.18
    for _, r in cm.iterrows():
        (x0, y0), (x1, y1) = pos[r["source"]], pos[r["target"]]
        w = 0.6 + 5.0 * (hi - r["l1_median"]) / (hi - lo)      # cheaper = thicker
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), connectionstyle=f"arc3,rad={rad}",
                                     arrowstyle="-|>", mutation_scale=9, lw=w,
                                     color="#3987e5", alpha=0.85, shrinkA=19, shrinkB=19))
        # arc3 control point: midpoint + rad * (dy, -dx); the curve passes half-way there
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        lx, ly = mx + 0.5 * rad * (y1 - y0), my - 0.5 * rad * (x1 - x0)
        ax.text(lx, ly, f"{r['l1_median']:.0f}", ha="center", va="center", fontsize=6.5,
                color=INK, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    for s, (x, y) in pos.items():
        ax.add_patch(plt.Circle((x, y), 0.13, color="white", ec=INK_MUTED, lw=1, zorder=3))
        ax.text(x, y, SUBTYPE_LABEL[s], ha="center", va="center", fontsize=8, zorder=4)
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(-0.35, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=8.5)


def fig3_transition_cost(cost, path=None):
    """Transition-cost heatmaps (LR, sets A and B; median L1 and median genes changed) and a
    directed network of set A (edge width ~ cheapness, label = median L1)."""
    _style()
    c = cost[(cost["model"] == C.MAIN_CF_MODEL) & (cost["subset"] == "all_usable")]
    vmax = c["l1_median"].max()
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1, 1, 1.05]})
    im = None
    for ax, fs in zip(axes[:2], C.FEATURE_SETS):
        im = _cost_heatmap(ax, c[c["feature_set"] == fs],
                           f"Elastic-net LR | {FS_LABEL[fs]}\n"
                           "median L1 (log2 units), median genes changed", vmax)
    cb = fig.colorbar(im, ax=axes[:2], shrink=0.8, label="Median L1 to reach target")
    cb.outline.set_visible(False)
    _cost_network(axes[2], c[c["feature_set"] == "A"],
                  "Directed transition costs, set A\n(thicker = cheaper; label = median L1)")
    path = path or C.FIGURES / "fig3_transition_cost.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def fig4_top_genes(tg, fs, k=None, path=None):
    """Most frequently changed genes per transition (top k): bar = share of tumours whose
    counterfactual changes the gene; colour = direction; label = median change."""
    _style()
    k = k or C.TOP_GENES_PER_PAIR
    n = len(C.SUBTYPES)
    fig, axes = plt.subplots(n, n, figsize=(12, 12.5), constrained_layout=True)
    for i, s in enumerate(C.SUBTYPES):
        for j, t in enumerate(C.SUBTYPES):
            ax = axes[i, j]
            if s == t:
                ax.axis("off")
                ax.text(0.5, 0.5, SUBTYPE_LABEL[s], ha="center", va="center", fontsize=13,
                        color=INK_MUTED, transform=ax.transAxes)
                continue
            g = tg[(tg["source"] == s) & (tg["target"] == t)].nsmallest(k, "rank")[::-1]
            y = np.arange(len(g))
            ax.barh(y, g["freq"], height=0.72,
                    color=[DIV_UP if d == "up" else DIV_DOWN for d in g["direction"]],
                    edgecolor="white", lw=0.8)
            for yy, f, mc in zip(y, g["freq"], g["median_change"]):
                ax.text(f + 0.02, yy, f"{mc:+.1f}", va="center", fontsize=5.5, color=INK_MUTED)
            lab = [f"{gn}*" if p else gn for gn, p in zip(g["gene"], g["pam50"])]
            ax.set_yticks(y, lab, fontsize=6)
            ax.set_xlim(0, 1.22)
            ax.set_xticks([0, 0.5, 1])
            ax.tick_params(axis="y", length=0)
            n_q = int(g["n_queries"].iloc[0]) if len(g) else 0
            ax.set_title(f"{SUBTYPE_LABEL[s]} -> {SUBTYPE_LABEL[t]}  (n={n_q})", loc="left",
                         fontsize=8)
            _recessive(ax, grid_axis="x")
            if i == n - 1 or (i == n - 2 and j == n - 1):
                ax.set_xlabel("Share of tumours changing the gene")
    handles = [plt.Rectangle((0, 0), 1, 1, color=DIV_UP),
               plt.Rectangle((0, 0), 1, 1, color=DIV_DOWN)]
    fig.legend(handles, ["Increased in counterfactual", "Decreased in counterfactual"],
               loc="outside upper center", ncol=2, frameon=False, fontsize=8)
    axes[n - 1, n - 1].text(
        0.5, 0.22, f"Elastic-net LR\n{FS_LABEL[fs]}\n\nRows: source subtype\n"
        "Columns: target subtype\nNumber = median change (log2)\namong tumours changing "
        "the gene\n* = PAM50 gene", ha="center", va="top", fontsize=7, color=INK_MUTED,
        transform=axes[n - 1, n - 1].transAxes)
    path = path or C.FIGURES / f"fig4_top_transition_genes_{fs}.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def figs_patient_cost(pc, path=None):
    """Supplementary: per-tumour transition cost (cheapest exit, LR) by PAM50 subtype,
    with the overall lowest-10 % cut-off."""
    _style()
    fig, axes = plt.subplots(1, len(C.FEATURE_SETS), figsize=(9, 3.4), sharey=True,
                             constrained_layout=True)
    rng = np.random.default_rng(C.SEED)
    for ax, fs in zip(axes, C.FEATURE_SETS):
        d = pc[pc["feature_set"] == fs]
        ok = d[~d["model_borderline"]]
        cut = ok["cost_l1"].quantile(C.BORDERLINE_FRAC)
        for i, s in enumerate(C.SUBTYPES):
            v = ok[ok["source"] == s]["cost_l1"].to_numpy()
            x = i + rng.uniform(-0.28, 0.28, len(v))
            ax.scatter(x, v, s=5, color=np.where(v <= cut, CAT[1], "#86b6ef"), lw=0)
            ax.hlines(np.median(v), i - 0.33, i + 0.33, color=INK, lw=1.2)
        ax.axhline(cut, color=INK_MUTED, ls="--", lw=0.8)
        ax.text(3.45, cut, f" lowest 10 %\n (L1 <= {cut:.1f})", va="center", fontsize=6,
                color=INK_MUTED)
        ax.set_xticks(range(len(C.SUBTYPES)), [SUBTYPE_LABEL[s] for s in C.SUBTYPES])
        ax.set_yscale("log")
        ax.set_title(f"Elastic-net LR | {FS_LABEL[fs]}", loc="left", fontsize=8.5)
        _recessive(ax)
    axes[0].set_ylabel("Cheapest transition cost, L1 (log scale)")
    fig.supxlabel("Correctly classified tumours only (model-borderline tumours are reported "
                  "separately). Orange = lowest 10 % (low-cost borderline).",
                  fontsize=6.5, color=INK_MUTED)
    path = path or C.FIGURES / "figS1_patient_transition_cost.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- Stage 5

DIV = LinearSegmentedColormap.from_list("div", ["#164a8c", DIV_DOWN, "#a9c8ee", "#efeeea",
                                                "#f5b597", DIV_UP, "#9c3a10"])
NA_GRAY = "#d6d5d0"
VARIANT_STYLE = {("lr", "A"): (CAT[0], "o", "LR, set A"), ("lr", "B"): (CAT[0], "s", "LR, set B"),
                 ("mlp_consensus", "A"): (CAT[1], "o", "MLP consensus, set A"),
                 ("mlp_consensus", "B"): (CAT[1], "s", "MLP consensus, set B")}


def _pair_labels():
    from .transitions import PAIRS
    return PAIRS, [f"{SUBTYPE_LABEL[s]} -> {SUBTYPE_LABEL[t]}" for s, t in PAIRS]


def fig5_de_vs_cf(cmp_, path=None):
    """Agreement of counterfactual transition genes with the Wilcoxon DE baseline, per
    transition direction: Jaccard with DE top-100, share of CF genes that are DE-significant,
    and median DE rank of the CF genes."""
    _style()
    pairs, labels = _pair_labels()
    panels = [("jaccard", "Jaccard: CF top genes vs DE top-100", (0, None)),
              ("share_cf_de_significant", "Share of CF genes DE-significant (BH < 0.05)",
               (0, 1.02)),
              ("cf_median_de_rank", "Median DE rank of CF genes (1 = largest |log2FC|)",
               (0, None))]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.6), constrained_layout=True, sharey=True)
    y = np.arange(len(pairs))[::-1]
    off = dict(zip(VARIANT_STYLE, (-0.27, -0.09, 0.09, 0.27)))
    for ax, (col, title, xlim) in zip(axes, panels):
        for key, (color, marker, lab) in VARIANT_STYLE.items():
            d = cmp_[(cmp_.variant == key[0]) & (cmp_.feature_set == key[1])]
            d = d.set_index(["source", "target"]).reindex(pairs)
            ax.scatter(d[col], y + off[key], s=26, color=color, marker=marker,
                       edgecolor="white", linewidth=0.8, label=lab, zorder=3)
        ax.set_title(title, loc="left", fontsize=8)
        ax.set_xlim(*xlim)
        _recessive(ax, grid_axis="x")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, labels)
    axes[0].set_ylabel("Transition (source -> target)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside upper center", ncol=4, frameon=False)
    fig.supxlabel("LR: all genes its counterfactuals change (29-87 per direction); MLP "
                  "consensus: top 100.  DE restricted to the model gene universe of each set.",
                  fontsize=7, color=INK_MUTED)
    path = path or C.FIGURES / "fig5_de_vs_cf.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def fig6_known_biology(kb, path=None):
    """Known subtype genes x transition directions: DE log2FC next to the signed selection
    frequency of the counterfactuals (LR A, LR B, MLP consensus A). Gray = gene not available
    to that model (not among the fold features)."""
    _style()
    pairs, labels = _pair_labels()
    genes = list(dict.fromkeys(kb["gene"]))
    groups = kb.drop_duplicates("gene").set_index("gene")["group"].reindex(genes)
    k = kb.set_index(["gene", "source", "target"])
    idx = [(g, s, t) for g in genes for s, t in pairs]

    def mat(col):
        return k.loc[idx, col].to_numpy(float).reshape(len(genes), len(pairs))

    panels = [("DE (Wilcoxon): log2FC, target minus source", mat("de_log2fc"), None, 6.5)]
    for fs, var, name in (("A", "lr", "LR, set A"), ("B", "lr", "LR, set B"),
                          ("A", "mlp_consensus", "MLP consensus, set A")):
        f = mat(f"{fs}_{var}_freq") * np.sign(np.nan_to_num(mat(f"{fs}_{var}_median_change")))
        avail = mat(f"{fs}_n_folds_feature") > 0
        panels.append((f"CF {name}: signed share of tumours", f, avail, 1.0))
    fig, axes = plt.subplots(1, 4, figsize=(15, 5.6), constrained_layout=True, sharey=True)
    for ax, (title, M, avail, vmax) in zip(axes, panels):
        ax.add_patch(plt.Rectangle((-0.5, -0.5), len(pairs), len(genes), color=NA_GRAY,
                                   zorder=0))
        mask = np.isnan(M) if avail is None else ~avail
        im = ax.imshow(np.ma.masked_where(mask, M), cmap=DIV, vmin=-vmax, vmax=vmax,
                       aspect="auto", zorder=1)
        if avail is None:
            ns = ~(mat("de_padj") < C.DE_ALPHA)
            for i, j in zip(*np.where(ns)):
                ax.text(j, i, "ns", ha="center", va="center", fontsize=5, color=INK_MUTED,
                        zorder=2)
        ax.set_xticks(range(len(pairs)), labels, rotation=60, ha="right", fontsize=6.5)
        ax.set_title(title, loc="left", fontsize=8)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        gv = groups.to_numpy()
        for b in np.where(gv[1:] != gv[:-1])[0]:
            ax.axhline(b + 0.5, color="white", lw=2.5, zorder=3)
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.8, pad=0.01, aspect=30)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=6)
    axes[0].set_yticks(range(len(genes)),
                       [f"{g}*" if g in C.PAM50_GENES else g for g in genes])
    fig.supxlabel("Rows grouped: luminal | HER2 amplicon | basal.   * = PAM50 gene.   ns = DE "
                  "not significant (BH >= 0.05).   Gray = not among the model's fold features "
                  "(PAM50 genes in set B; STARD3 never in the top-2000 variance genes).   "
                  "CF sign = direction of the median change.", fontsize=7, color=INK_MUTED)
    path = path or C.FIGURES / "fig6_known_biology.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def fig7_enrichment(enr, library="MSigDB_Hallmark_2020", path=None):
    """Hallmark enrichment per transition direction: signed -log10 BH p (up-genes positive,
    down-genes negative) for DE top-100, LR and MLP-consensus transition genes, sets A and B.
    Only cells with BH < 0.05 are coloured."""
    _style()
    pairs, labels = _pair_labels()
    e = enr[(enr["library"] == library) & enr["significant"]]
    terms = e.groupby("Term").size().sort_values(ascending=False).index.tolist()
    srcs = [("DE", "DE top-100"), ("lr", "LR transition genes"),
            ("mlp_consensus", "MLP consensus genes")]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.4), constrained_layout=True, sharey=True,
                             sharex=True)
    vmax = 8
    im = None
    for r, fs in enumerate(C.FEATURE_SETS):
        for c, (var, name) in enumerate(srcs):
            ax = axes[r, c]
            M = np.full((len(terms), len(pairs)), np.nan)
            d = e[(e.variant == var) & (e.feature_set == fs)]
            for _, row in d.iterrows():
                i, j = terms.index(row["Term"]), pairs.index((row["source"], row["target"]))
                v = -np.log10(row["padj"]) * (1 if row["direction"] == "up" else -1)
                if np.isnan(M[i, j]) or abs(v) > abs(M[i, j]):
                    M[i, j] = v
            ax.add_patch(plt.Rectangle((-0.5, -0.5), len(pairs), len(terms), color="#f7f6f3",
                                       zorder=0))
            im = ax.imshow(np.ma.masked_invalid(M), cmap=DIV, vmin=-vmax, vmax=vmax,
                           aspect="auto", zorder=1)
            ax.set_title(f"{name} | {FS_LABEL[fs]}", loc="left", fontsize=8)
            ax.set_xticks(range(len(pairs)), labels, rotation=60, ha="right", fontsize=6.5)
            ax.set_yticks(range(len(terms)), terms, fontsize=7)
            ax.set_xticks(np.arange(-0.5, len(pairs)), minor=True)
            ax.set_yticks(np.arange(-0.5, len(terms)), minor=True)
            ax.grid(which="minor", color="white", lw=1)
            ax.tick_params(which="both", length=0)
            for s in ax.spines.values():
                s.set_visible(False)
    cb = fig.colorbar(im, ax=axes, shrink=0.5,
                      label="signed -log10 BH p  (+ up-genes, - down-genes)")
    cb.outline.set_visible(False)
    fig.supxlabel(f"{library.replace('_', ' ')}; background = model gene universe of the set; "
                  "empty = not significant (BH >= 0.05) or fewer than 5 genes in the list",
                  fontsize=7, color=INK_MUTED)
    path = path or C.FIGURES / "fig7_enrichment_hallmark.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- Stage 5b

def fig_modules(cmp_, path=None):
    """Agreement per transition direction at gene level (Jaccard) and module level (Jaccard
    over core modules >= 5 genes; cosine of the lists' gene counts per core module), for LR vs
    DE, MLP consensus vs DE and LR vs MLP consensus. Dashed lines = the same module-level
    metrics for random gene lists of equal sizes (median over directions)."""
    _style()
    pairs, labels = _pair_labels()
    comps = [("lr", "DE", "LR vs DE"), ("mlp_consensus", "DE", "MLP consensus vs DE"),
             ("lr", "mlp_consensus", "LR vs MLP consensus")]
    metrics = [("gene_jaccard", "Gene Jaccard", CAT[0], "o", None),
               ("core_module_jaccard", "Module Jaccard", CAT[1], "s",
                "core_module_jaccard_random_lists"),
               ("core_composition_cosine", "Module-composition cosine", CAT[2], "D",
                "core_composition_cosine_random")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.8), constrained_layout=True, sharey=True,
                             sharex=True)
    y = np.arange(len(pairs))[::-1]
    for r, fs in enumerate(C.FEATURE_SETS):
        for c, (a, b, title) in enumerate(comps):
            ax = axes[r, c]
            d = cmp_[(cmp_.feature_set == fs) & (cmp_.a == a) & (cmp_.b == b)]
            d = d.set_index(["source", "target"]).reindex(pairs)
            for i, (col, lab, color, mk, null) in enumerate(metrics):
                ax.scatter(d[col], y + (1 - i) * 0.2, s=22, color=color, marker=mk,
                           edgecolor="white", linewidth=0.7, label=lab, zorder=3)
                if null:
                    ax.axvline(d[null].median(), color=color, lw=1, ls="--", zorder=2,
                               label=f"{lab}, random lists")
            ax.set_title(f"{title} | {FS_LABEL[fs]}", loc="left", fontsize=8)
            ax.set_xlim(0, 1.02)
            _recessive(ax, grid_axis="x")
            ax.tick_params(axis="y", length=0)
        axes[r, 0].set_yticks(y, labels)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside upper center", ncol=5, frameon=False, fontsize=7)
    path = path or C.FIGURES / "fig8_module_level_agreement.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def fig_asymmetry(boot, path=None):
    """Directional cost ratio median(B->A) / median(A->B) with bootstrap 95 % CIs for every
    unordered pair, for the main LR, the balanced-training LR and model-free nearest-neighbour
    distances (full and size-matched target pools). Ratio > 1: the second-named direction
    (towards the first-named subtype) is more expensive."""
    _style()
    measures = ["LR (main, class-weighted)", "LR, balanced training (median of 5 subsamples)",
                "LR, size-matched stratified training (median of 5 subsamples)",
                "Nearest real tumour, full pool", "Nearest real tumour, size-matched pool"]
    colors = dict(zip(measures, CAT[:5]))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True, sharey=True)
    for ax, fs in zip(axes, C.FEATURE_SETS):
        d = boot[boot.feature_set == fs]
        pairs = list(dict.fromkeys(zip(d["a"], d["b"])))
        y = np.arange(len(pairs))[::-1]
        for i, m in enumerate(measures):
            dm = d[d.measure == m].set_index(["a", "b"]).reindex(pairs)
            if dm["ratio_b_to_a_over_a_to_b"].isna().all():
                continue
            yy = y + (2 - i) * 0.15
            ax.errorbar(dm["ratio_b_to_a_over_a_to_b"], yy,
                        xerr=[dm["ratio_b_to_a_over_a_to_b"] - dm["ratio_lo95"],
                              dm["ratio_hi95"] - dm["ratio_b_to_a_over_a_to_b"]],
                        fmt="o", ms=4.5, color=colors[m], elinewidth=1.4, capsize=0,
                        label=m, mec="white", mew=0.6)
        ax.axvline(1, color=INK_MUTED, lw=0.9)
        ax.set_yticks(y, [f"{SUBTYPE_LABEL[b]} -> {SUBTYPE_LABEL[a]}  vs  "
                          f"{SUBTYPE_LABEL[a]} -> {SUBTYPE_LABEL[b]}" for a, b in pairs])
        ax.set_title(FS_LABEL[fs], loc="left", fontsize=8.5)
        ax.set_xlabel("Cost ratio (median L1), with bootstrap 95 % CI")
        _recessive(ax, grid_axis="x")
        ax.tick_params(axis="y", length=0)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside upper center", ncol=2, frameon=False)
    path = path or C.FIGURES / "fig9_asymmetry_robustness.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- Stage 6

VERDICT_COLOR = {"holds": "#1baf7a", "uncertain": "#eda100", "reversed": "#e34948"}
DATASET_LABEL = {"tcga": "TCGA", "metabric": "METABRIC"}


def fig_robust_orderings(res, fs="A", path=None):
    """Ordinal claims x (dataset, measure): bootstrap support that the claim holds. Cell colour
    = verdict (holds >= 0.95, reversed <= 0.05, else uncertain); text = support."""
    from .robust import CLAIMS, MEASURE_ORDER

    _style()
    claims = [c for c, _ in CLAIMS]
    d = res[res.feature_set == fs]
    cols = [(ds, m) for ds in ("tcga", "metabric") for m in MEASURE_ORDER]
    fig, ax = plt.subplots(figsize=(11, 6.2), constrained_layout=True)
    for j, (ds, m) in enumerate(cols):
        for i, cl in enumerate(claims):
            x = d[(d.dataset == ds) & (d.measure == m) & (d.claim == cl)]
            if not len(x):
                continue
            v, s = x["verdict"].iloc[0], x["bootstrap_support"].iloc[0]
            ax.add_patch(plt.Rectangle((j - 0.47, i - 0.45), 0.94, 0.9,
                                       color=VERDICT_COLOR[v], alpha=0.85, lw=0))
            ax.text(j, i, f"{s:.2f}", ha="center", va="center", fontsize=7, color="white"
                    if v != "uncertain" else INK)
    ax.set_xlim(-0.5, len(cols) - 0.5)
    ax.set_ylim(len(claims) - 0.5, -0.5)
    ax.set_yticks(range(len(claims)), claims, fontsize=7.5)
    ax.set_xticks(range(len(cols)), [f"{DATASET_LABEL[ds]}\n{m}" for ds, m in cols],
                  fontsize=7)
    ax.xaxis.tick_top()
    ax.axvline(2.5, color="white", lw=4)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=VERDICT_COLOR[k], alpha=0.85)
               for k in VERDICT_COLOR]
    fig.legend(handles, ["holds (support >= 0.95)", "uncertain", "reversed (support <= 0.05)"],
               loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle(f"Which transition-cost orderings are robust? Feature {FS_LABEL[fs]}. "
                 "Number = share of 2,000 bootstrap resamples in which the claim holds",
                 fontsize=8.5, x=0.01, ha="left")
    path = path or C.FIGURES / f"fig10_robust_orderings_{fs}.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def fig_cost_matrices_measures(mt, fs="A", path=None):
    """Median directional cost per dataset (rows) and measure (columns), feature set A. Each
    panel has its own scale (LR L1 in log2 units of the dataset; model-free = whole-profile L1),
    so compare orderings, not values across panels."""
    from .robust import MEASURE_ORDER

    _style()
    labels = [SUBTYPE_LABEL[s] for s in C.SUBTYPES]
    dss = [ds for ds in ("tcga", "metabric") if ds in set(mt.dataset)]
    fig, axes = plt.subplots(len(dss), 3, figsize=(11.5, 3.7 * len(dss)),
                             constrained_layout=True, squeeze=False)
    for r, ds in enumerate(dss):
        for c, m in enumerate(MEASURE_ORDER):
            ax = axes[r, c]
            d = mt[(mt.dataset == ds) & (mt.feature_set == fs) & (mt.measure == m)]
            M = np.full((4, 4), np.nan)
            for _, x in d.iterrows():
                M[C.SUBTYPES.index(x.source), C.SUBTYPES.index(x.target)] = x.median_cost
            lo, hi = np.nanmin(M), np.nanmax(M)
            ax.imshow(np.ma.masked_invalid(M), cmap=SEQ_BLUE, vmin=lo - 0.15 * (hi - lo),
                      vmax=hi)
            for i in range(4):
                for j in range(4):
                    if i == j:
                        ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color="#f1f0ec"))
                        continue
                    dark = M[i, j] > lo + 0.6 * (hi - lo)
                    ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7.5,
                            color="white" if dark else INK)
            ax.set_xticks(range(4), labels)
            ax.set_yticks(range(4), labels)
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(f"{DATASET_LABEL[ds]} | {m}", loc="left", fontsize=8.5)
            if r == len(dss) - 1:
                ax.set_xlabel("Target subtype")
            if c == 0:
                ax.set_ylabel("Source subtype")
    fig.supxlabel(f"Median cost per direction, feature {FS_LABEL[fs]}. Each panel has its own "
                  "scale; compare orderings, not values across panels.", fontsize=7,
                  color=INK_MUTED)
    path = path or C.FIGURES / f"fig11_cost_matrices_by_measure_{fs}.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path
