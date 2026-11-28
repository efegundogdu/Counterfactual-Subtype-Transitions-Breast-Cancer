"""Table 1 (Stage 7): one row per dataset x model x feature set -> results/tables/summary.csv.

Columns:
* classification (out-of-fold, cross-fitted): accuracy, macro-F1, balanced accuracy, F1 per
  subtype. For the balanced-training LR (the main model of the cost analysis since Stage 6)
  the held-out predictions of each of the 5 subsamples are scored and the median is shown;
* sparse counterfactuals (seed 42; queries whose tumour the model already assigns to the
  target are excluded): number of queries, validity, median genes changed, median L1
  (log2 CPM in TCGA, log2 intensity in METABRIC, so not comparable across datasets);
* agreement with Wilcoxon DE (medians over the 12 directions): gene Jaccard with the DE
  top-100, share of counterfactual genes that are DE-significant, direction concordance.
  LR rows use the LR lists, MLP rows the 3-seed MLP consensus lists.

Reads only files written by earlier stages; nothing is recomputed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from . import config as C

DATASETS = {
    "TCGA": (C.ROOT / "results" / "tables", C.DATA / "processed"),
    "METABRIC": (C.ROOT / "results" / "metabric" / "tables", C.DATA / "processed_metabric"),
}
L1_UNIT = {"TCGA": "log2 CPM", "METABRIC": "log2 intensity"}
MODEL_LABEL = {"lr": "LR (class-weighted, natural mix)", "lr_balanced":
               "LR (balanced training; main for costs)", "mlp": "MLP", "rf": "Random forest"}


def _cf_cache(proc, tag: str, fs: str, seed_or_rep: str) -> pd.DataFrame:
    files = sorted((proc / "cf_cache").glob(f"sparse_{tag}_{fs}_{seed_or_rep}_fold*_summary.parquet"))
    if len(files) != C.N_FOLDS:
        raise FileNotFoundError(f"{proc}/cf_cache: expected {C.N_FOLDS} files for "
                                f"sparse_{tag}_{fs}_{seed_or_rep}, found {len(files)}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def _cf_metrics(s: pd.DataFrame) -> dict:
    s = s[s["orig_pred"] != s["target"]]
    v = s[s["valid"].astype(bool)]
    return {"cf_n_queries": len(s), "cf_validity": s["valid"].astype(bool).mean(),
            "cf_genes_changed_median": v["n_changed"].median(), "cf_l1_median": v["l1"].median()}


def _cls(y, p) -> dict:
    f1 = f1_score(y, p, labels=list(C.SUBTYPES), average=None)
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro"),
            "balanced_accuracy": balanced_accuracy_score(y, p),
            **{f"f1_{s}": f for s, f in zip(C.SUBTYPES, f1)}}


def build() -> pd.DataFrame:
    rows = []
    for ds, (tab, proc) in DATASETS.items():
        cls = pd.read_csv(tab / "classification_metrics.csv").set_index(["model", "feature_set"])
        per = pd.read_csv(tab / "classification_per_subtype.csv")
        de = pd.read_csv(tab / "de_vs_cf_comparison.csv")
        de = de.groupby(["variant", "feature_set"])[
            ["jaccard", "share_cf_de_significant", "direction_concordance"]].median()
        labels = pd.read_csv(proc / "tumor_samples.csv", index_col=0)["subtype"]
        n = len(labels)
        for fs in C.FEATURE_SETS:
            for m in ("lr", "lr_balanced", "mlp", "rf"):
                r = {"dataset": ds, "n_tumours": n, "model": MODEL_LABEL[m], "feature_set": fs}
                if m == "lr_balanced":
                    reps = []
                    for rep in C.ASYM_BALANCED_SEEDS:
                        s = _cf_cache(proc, "lrbal", fs, f"rep{rep}")
                        p = s.drop_duplicates("patient").set_index("patient")["orig_pred"]
                        reps.append({**_cls(labels[p.index], p), **_cf_metrics(s)})
                    r.update(pd.DataFrame(reps).median().to_dict())
                    r["n_train_per_fold"] = int(s["n_train"].iloc[0])
                else:
                    c = cls.loc[(m, fs)]
                    r.update({k: c[k] for k in ("accuracy", "macro_f1", "balanced_accuracy")})
                    pf = per[(per.model == m) & (per.feature_set == fs)].set_index("subtype")["f1"]
                    r.update({f"f1_{s}": pf[s] for s in C.SUBTYPES})
                    if m != "rf":
                        r.update(_cf_metrics(_cf_cache(proc, m, fs, f"seed{C.SEED}")))
                variant = {"lr": "lr", "mlp": "mlp_consensus"}.get(m)
                if variant and (variant, fs) in de.index:
                    d = de.loc[(variant, fs)]
                    r.update({"de_gene_jaccard_median": d["jaccard"],
                              "cf_share_de_significant_median": d["share_cf_de_significant"],
                              "cf_de_direction_concordance_median": d["direction_concordance"]})
                r["cf_l1_unit"] = L1_UNIT[ds] if m != "rf" else ""
                r["note"] = {"rf": "No counterfactuals (not differentiable).",
                             "lr_balanced": "Median over 5 balanced training subsamples; "
                                            "DE comparison not run for this model."}.get(m, "")
                rows.append(r)
    cols = ["dataset", "n_tumours", "feature_set", "model", "accuracy", "macro_f1",
            "balanced_accuracy"] + [f"f1_{s}" for s in C.SUBTYPES] + [
            "n_train_per_fold", "cf_n_queries", "cf_validity", "cf_genes_changed_median",
            "cf_l1_median", "cf_l1_unit", "de_gene_jaccard_median",
            "cf_share_de_significant_median", "cf_de_direction_concordance_median", "note"]
    return pd.DataFrame(rows).reindex(columns=cols)


def main() -> None:
    t = build()
    t.to_csv(C.ROOT / "results" / "tables" / "summary.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(t.drop(columns=["note", "cf_l1_unit"]).round(3).to_string())


if __name__ == "__main__":
    main()
