"""Stage 6: TCGA vs METABRIC side by side (reads both datasets' result tables).

* classification metrics;
* transition genes: per direction, overlap of the LR transition-gene lists between datasets
  (Jaccard and the share of TCGA top-15 genes found anywhere in METABRIC's list), restricted to
  genes measured in both;
* DE-vs-CF and gene-vs-module agreement metrics (medians over the 12 directions);
* module usage of each list type (proliferation, HER2 amplicon, luminal, basal);
* module structure: adjusted Rand index of the two datasets' consensus modules on shared
  genes, and whether the marker genes keep their module partners.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from . import config as C
from .transitions import PAIRS

TAB = {"tcga": C.ROOT / "results" / "tables", "metabric": C.ROOT / "results" / "metabric" / "tables"}
# marker per programme; the first one present in a dataset's model gene space is used
# (MKI67 is not among METABRIC's top-variance probes, TOP2A is in the same module in TCGA)
MARKERS = {"luminal": ("ESR1",), "basal": ("KRT5",), "HER2 amplicon": ("ERBB2",),
           "proliferation": ("MKI67", "TOP2A")}


def _marker(cands, index):
    return next((g for g in cands if g in index), None)


def _read(ds, name, **kw):
    p = TAB[ds] / name
    if not p.exists():
        raise FileNotFoundError(p)
    return pd.read_csv(p, **kw)


def classification() -> pd.DataFrame:
    return pd.concat([_read(ds, "classification_metrics.csv").assign(dataset=ds)
                      for ds in TAB], ignore_index=True)


def transition_gene_overlap(k: int = 15) -> pd.DataFrame:
    mods = {ds: set(_read(ds, "model_gene_universe.csv")["gene"]) for ds in TAB}
    tg = {ds: _read(ds, "transition_genes.csv") for ds in TAB}
    rows = []
    for fs in C.FEATURE_SETS:
        shared = mods["tcga"] & mods["metabric"]
        for s, t in PAIRS:
            g = {ds: tg[ds][(tg[ds].feature_set == fs) & (tg[ds].source == s)
                            & (tg[ds].target == t)].sort_values("rank") for ds in TAB}
            a = g["tcga"][g["tcga"].gene.isin(shared)]
            b = g["metabric"][g["metabric"].gene.isin(shared)]
            sa, sb = set(a.gene), set(b.gene)
            top_a = a.head(k)
            dir_b = b.set_index("gene")["direction"]
            common = [x for x in top_a.gene if x in dir_b.index]
            rows.append({
                "feature_set": fs, "source": s, "target": t, "n_tcga": len(sa),
                "n_metabric": len(sb), "jaccard": len(sa & sb) / len(sa | sb) if sa | sb else np.nan,
                f"share_tcga_top{k}_in_metabric_list": np.mean([x in sb for x in top_a.gene]),
                f"tcga_top{k}_in_metabric": ", ".join(common),
                "direction_agreement_shared": (np.mean([top_a.set_index("gene").loc[x, "direction"]
                                                        == dir_b[x] for x in common])
                                               if common else np.nan)})
    return pd.DataFrame(rows)


def agreement_side_by_side() -> pd.DataFrame:
    out = []
    for ds in TAB:
        de = _read(ds, "de_vs_cf_comparison.csv")
        de = de[de.variant.isin(["lr", "mlp_consensus"])].groupby(["variant", "feature_set"])[
            ["jaccard", "share_cf_de_significant", "direction_concordance"]].median()
        de.columns = [f"de_{c}" for c in de.columns]
        mo = _read(ds, "module_level_comparison.csv")
        mo = mo.groupby(["feature_set", "a", "b"])[
            ["gene_jaccard", "core_module_jaccard", "core_module_jaccard_random_lists",
             "core_composition_cosine", "core_composition_cosine_random"]].median()
        out.append(mo.reset_index().assign(dataset=ds))
        out.append(de.reset_index().rename(columns={"variant": "a"}).assign(b="DE (gene level)",
                                                                           dataset=ds))
    return pd.concat(out, ignore_index=True)


def module_usage_side_by_side() -> pd.DataFrame:
    rows = []
    for ds in TAB:
        mods = _read(ds, "coexpression_modules_A.csv").set_index("gene")
        use = _read(ds, "module_usage.csv")
        use = use[use.feature_set == "A"]
        for prog, cands in MARKERS.items():
            marker = _marker(cands, mods.index)
            if marker is None:
                continue
            m = mods.loc[marker, "module"]
            for lst in ("DE", "lr", "mlp_consensus"):
                x = use[(use.list == lst) & (use.module == m)]
                rows.append({"dataset": ds, "programme": prog, "marker": marker, "module": m,
                             "module_size": int(mods.loc[marker, "module_size"]), "list": lst,
                             "share_of_list": float(x["share_of_list"].iloc[0]) if len(x) else 0.0,
                             "enrichment": float(x["enrichment"].iloc[0]) if len(x) else 0.0})
    return pd.DataFrame(rows)


def module_structure() -> pd.DataFrame:
    rows = []
    for fs in C.FEATURE_SETS:
        a = _read("tcga", f"coexpression_modules_{fs}.csv").set_index("gene")
        b = _read("metabric", f"coexpression_modules_{fs}.csv").set_index("gene")
        sh = a.index.intersection(b.index)
        core = sh[(a.loc[sh, "module_size"] >= C.MODULE_MIN_SIZE)
                  | (b.loc[sh, "module_size"] >= C.MODULE_MIN_SIZE)]
        r = {"feature_set": fs, "n_shared_genes": len(sh),
             "ari_shared_genes": adjusted_rand_score(a.loc[sh, "module"], b.loc[sh, "module"]),
             "ari_genes_in_a_core_module": adjusted_rand_score(a.loc[core, "module"],
                                                               b.loc[core, "module"])}
        for prog, cands in MARKERS.items():
            marker = _marker(cands, sh)
            if marker is not None:
                ma = set(a.index[a.module == a.loc[marker, "module"]]) & set(sh)
                mb = set(b.index[b.module == b.loc[marker, "module"]]) & set(sh)
                r[f"{prog}_module_jaccard ({marker})"] = len(ma & mb) / len(ma | mb)
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    T = TAB["tcga"]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    cl = classification()
    cl.to_csv(T / "replication_classification.csv", index=False)
    tgo = transition_gene_overlap()
    tgo.to_csv(T / "replication_transition_genes.csv", index=False)
    ag = agreement_side_by_side()
    ag.to_csv(T / "replication_agreement.csv", index=False)
    mu = module_usage_side_by_side()
    mu.to_csv(T / "replication_module_usage.csv", index=False)
    ms = module_structure()
    ms.to_csv(T / "replication_module_structure.csv", index=False)
    print(cl.round(3).to_string())
    print(tgo.groupby("feature_set")[["jaccard", "share_tcga_top15_in_metabric_list",
                                      "direction_agreement_shared"]].median().round(3))
    print(tgo[tgo.feature_set == "A"].round(2).to_string())
    print(ag.round(3).to_string())
    print(mu.round(3).to_string())
    print(ms.round(3).T.to_string())


if __name__ == "__main__":
    main()
