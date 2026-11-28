"""Stage 2 supplement: what each fold would choose for C on its own.

The main analysis uses one C per feature set (pooled inner CV, one-SE rule; see
src/models.py). This script documents the per-fold procedure that was used before the switch
to a global C: each outer fold picks C on its own training tumours from a 3-fold inner CV,
with two rules:
  * "1-SE"   - the sparsest C whose mean inner macro-F1 is within one SE of the best
               (the original Stage 2 per-fold procedure);
  * "max-F1" - the C with the best mean inner macro-F1 (supporting information).
An LR with the chosen C is fitted on the fold's training tumours to count non-zero genes.
Same folds, preprocessing, grid and seed as Stage 2.

Writes results/tables/lr_per_fold_c_selection.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .data import load_dataset, log_cpm
from .models import (CLASSES, FoldPreprocessor, fit_lr, lr_inner_cv_scores, make_folds,
                     one_se_choice)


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
            best, one_se = one_se_choice(s)
            ref = (saved[(saved.feature_set == fs) & (saved.outer_fold == k)]
                   .pivot(index="inner_fold", columns="C", values="macro_f1")[list(C.LR_CS)]
                   .to_numpy())
            for rule, j in (("1-SE", one_se), ("max-F1", best)):
                est = fit_lr(z, y[tr], seed, C.LR_CS[j])
                rows.append({"rule": rule, "feature_set": fs, "outer_fold": k,
                             "C_selected": C.LR_CS[j], "inner_cv_macro_f1": mean[j],
                             "n_nonzero_genes": int((np.abs(est.coef_).sum(0) > 0).sum()),
                             "max_abs_diff_vs_stage2_inner_scores": float(np.abs(s - ref).max()),
                             **{f"inner_f1_C{c:g}": m for c, m in zip(C.LR_CS, mean)}})
                print({k_: v for k_, v in rows[-1].items() if not k_.startswith("inner_f1_")},
                      flush=True)
    out = pd.DataFrame(rows).sort_values(["rule", "feature_set", "outer_fold"],
                                         key=lambda c: c.map({"1-SE": 0, "max-F1": 1})
                                         if c.name == "rule" else c)
    out.to_csv(C.TABLES / "lr_per_fold_c_selection.csv", index=False)
    return out


if __name__ == "__main__":
    main()
