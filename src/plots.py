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
