"""Stage 2 supplement: what each fold would choose for C on its own.

The main analysis uses one C per feature set (pooled inner CV, one-SE rule; see
src/models.py). This script documents the alternative that motivated that choice: each outer
fold picks the C with the best mean inner-CV macro-F1 (3-fold, no one-SE rule) on its own
training tumours, and an LR with that C is fitted on the fold's training tumours to count
non-zero genes. Same folds, preprocessing, grid and seed as Stage 2.

Writes results/tables/lr_per_fold_c_selection.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .data import load_dataset, log_cpm
from .models import (CLASSES, FoldPreprocessor, fit_lr, lr_inner_cv_scores, make_folds)


def main(seed: int = C.SEED) -> pd.DataFrame:
    counts, samples = load_dataset()
    lc = log_cpm(counts)
    y = samples["subtype"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    folds = make_folds(samples["subtype"])
    saved = pd.read_csv(C.TABLES / "lr_inner_cv_scores.csv")
    rows = []
    for fs in C.FEATURE_SETS:
        for k in range(C.N_FOLDS):
            tr = (folds != k).to_numpy()
            pre = FoldPreprocessor(fs).fit(lc[tr])
            z = pre.transform(lc[tr])
            s = lr_inner_cv_scores(z, y[tr], seed)          # (inner folds, len(LR_CS))
            mean = s.mean(0)
            best = int(mean.argmax())
            c_best = C.LR_CS[best]
            est = fit_lr(z, y[tr], seed, c_best)
            ref = (saved[(saved.feature_set == fs) & (saved.outer_fold == k)]
                   .pivot(index="inner_fold", columns="C", values="macro_f1")[list(C.LR_CS)]
                   .to_numpy())
            rows.append({"feature_set": fs, "outer_fold": k, "C_best_inner_cv": c_best,
                         "inner_cv_macro_f1_best": mean[best],
                         "n_nonzero_genes": int((np.abs(est.coef_).sum(0) > 0).sum()),
                         "max_abs_diff_vs_stage2_inner_scores": float(np.abs(s - ref).max()),
                         **{f"inner_f1_C{c:g}": m for c, m in zip(C.LR_CS, mean)}})
            print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(C.TABLES / "lr_per_fold_c_selection.csv", index=False)
    return out


if __name__ == "__main__":
    main()
