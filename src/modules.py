"""Stage 5b: co-expression modules; LR, MLP-consensus and DE gene lists compared per module.

Modules are built from TRAINING data only and without subtype labels:
  1. per fold k and feature set: Spearman correlation of the fold's 2000 genes over the fold's
     training tumours; distance 1 - |rho|; average-linkage hierarchical clustering;
  2. the cut height h is chosen per fold by the mean silhouette over a grid of heights
     (MODULE_CUT_GRID); h* = median of the 5 fold-wise optima;
  3. consensus over folds: co-membership C_ij = share of folds (where both genes are features)
     that put i and j in the same module; average-linkage on 1 - C cut at 0.5 (together in a
     majority of folds). Genes left alone are singleton modules.
Each gene gets a sign relative to its module hub (the member with the largest mean |rho| to the
rest), so anti-correlated members of a module can be compared on one direction axis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata
from sklearn.metrics import silhouette_score

from . import config as C
from .data import load_dataset, log_cpm
from .de_compare import de_for_transition, de_top, fold_genes, transition_gene_variants
from .transitions import PAIRS


# ---------------------------------------------------------------- module construction

def spearman_matrix(X: np.ndarray) -> np.ndarray:
    return np.corrcoef(rankdata(X, axis=0).T)


def cluster_at(R: np.ndarray, h: float, Z=None) -> np.ndarray:
    D = 1 - np.abs(R)
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), "average") if Z is None else Z
    return fcluster(Z, h, "distance")


def fold_modules(lc: pd.DataFrame, folds: pd.Series, fs: str,
                 grid=C.MODULE_CUT_GRID) -> tuple[list, pd.DataFrame]:
    """Per fold: genes, Spearman matrix (training tumours), silhouette per cut height."""
    out, sil = [], []
    for k, genes in enumerate(fold_genes(fs)):
        X = lc.loc[(folds != k).to_numpy(), genes].to_numpy(float)
        R = spearman_matrix(X)
        D = 1 - np.abs(R)
        np.fill_diagonal(D, 0)
        Z = linkage(squareform(D, checks=False), "average")
        for h in grid:
            lab = fcluster(Z, h, "distance")
            n_mod = len(np.unique(lab))
            s = silhouette_score(D, lab, metric="precomputed") if 1 < n_mod < len(lab) else np.nan
            sizes = np.bincount(lab)[1:]
            sil.append({"feature_set": fs, "fold": k, "cut_height": h, "silhouette": s,
                        "n_modules": n_mod, "n_singletons": int((sizes == 1).sum()),
                        "largest_module": int(sizes.max())})
        out.append({"genes": np.asarray(genes), "R": R, "Z": Z})
    return out, pd.DataFrame(sil)


def consensus_modules(folds_info: list, h: float) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """Consensus module per gene of the union of fold features, gene sign vs hub, fold ARI."""
    from sklearn.metrics import adjusted_rand_score

    genes = sorted(set().union(*[set(f["genes"]) for f in folds_info]))
    pos = {g: i for i, g in enumerate(genes)}
    n = len(genes)
    same, both = np.zeros((n, n)), np.zeros((n, n))
    Rsum, Rn = np.zeros((n, n)), np.zeros((n, n))
    fold_labels = []
    for f in folds_info:
        idx = np.array([pos[g] for g in f["genes"]])
        lab = fcluster(f["Z"], h, "distance")
        fold_labels.append(pd.Series(lab, index=f["genes"]))
        ix = np.ix_(idx, idx)
        same[ix] += lab[:, None] == lab[None, :]
        both[ix] += 1
        Rsum[ix] += f["R"]
        Rn[ix] += 1
    Cm = np.divide(same, both, out=np.zeros_like(same), where=both > 0)
    D = 1 - Cm
    np.fill_diagonal(D, 0)
    lab = fcluster(linkage(squareform(D, checks=False), "average"), 0.5, "distance")
    Rm = np.divide(Rsum, Rn, out=np.zeros_like(Rsum), where=Rn > 0)
    # name modules by size (M1 = largest); singletons get their own id too
    sizes = pd.Series(lab).value_counts()
    order = {old: f"M{i + 1}" for i, old in enumerate(sizes.index)}
    mod = pd.Series([order[x] for x in lab], index=genes, name="module")
    sign = pd.Series(1.0, index=genes)
    hub = pd.Series("", index=genes)
    for m, members in mod.groupby(mod).groups.items():
        ii = np.array([pos[g] for g in members])
        if len(ii) == 1:
            hub[members] = members[0]
            continue
        sub = np.abs(Rm[np.ix_(ii, ii)])
        h_i = ii[np.argmax(sub.sum(1))]
        hub[members] = genes[h_i]
        sign[members] = np.where(Rm[ii, h_i] >= 0, 1.0, -1.0)
    df = pd.DataFrame({"gene": genes, "module": mod.to_numpy(),
                       "module_size": mod.map(mod.value_counts()).to_numpy(),
                       "hub": hub.to_numpy(), "sign_vs_hub": sign.to_numpy()})
    ari = [adjusted_rand_score(fl.reindex(genes).dropna(), mod.reindex(fl.index)
                               .reindex(fl.reindex(genes).dropna().index)) for fl in fold_labels]
    # the fold-averaged correlation matrix is returned separately: stored in DataFrame.attrs it
    # would be deep-copied by pandas into every derived frame (very slow)
    return df, pd.DataFrame(Rm, index=genes, columns=genes), ari


# ---------------------------------------------------------------- module-level lists

def to_modules(genes: list, values: list, weights: list | None, mods: pd.DataFrame) -> pd.Series:
    """Gene list -> module direction score: sum over member genes of
    sign_vs_hub * sign(value) * weight. Returns Series module -> score (genes outside the
    module table are dropped)."""
    m = mods.set_index("gene")
    w = np.ones(len(genes)) if weights is None else np.asarray(weights, float)
    df = pd.DataFrame({"gene": genes, "v": np.sign(values) * w})
    df = df[df["gene"].isin(m.index)]
    df["module"] = m.loc[df["gene"], "module"].to_numpy()
    df["s"] = df["v"] * m.loc[df["gene"], "sign_vs_hub"].to_numpy()
    return df.groupby("module")["s"].sum()


def module_compare(a: pd.Series, b: pd.Series) -> dict:
    sa, sb = set(a.index), set(b.index)
    common = sorted(sa & sb)
    conc = (np.mean(np.sign(a[common]) == np.sign(b[common]))
            if common else np.nan)
    return {"n_modules_a": len(sa), "n_modules_b": len(sb), "n_common": len(common),
            "jaccard": len(common) / len(sa | sb) if sa | sb else np.nan,
            "direction_concordance": conc}


def random_module_jaccard(n_a: int, n_b: int, mods: pd.DataFrame, rng,
                          n_rep: int = C.MODULE_NULL_REPS, min_size: int = 1) -> float:
    """Module Jaccard of two random gene lists of sizes n_a, n_b drawn from the whole
    universe (only modules with >= min_size genes count)."""
    g = mods["gene"].to_numpy()
    m = mods.set_index("gene")
    m = m["module"].where(m["module_size"] >= min_size)
    out = []
    for _ in range(n_rep):
        a = set(m[rng.choice(g, n_a, replace=False)].dropna())
        b = set(m[rng.choice(g, n_b, replace=False)].dropna())
        out.append(len(a & b) / len(a | b) if a | b else np.nan)
    return float(np.nanmean(out))


def composition_cosine(ga, gb, core: pd.Series) -> float:
    """Cosine similarity of the two lists' gene counts per core module."""
    a = core.reindex(list(ga)).dropna().value_counts()
    b = core.reindex(list(gb)).dropna().value_counts()
    a, b = a.align(b, fill_value=0)
    den = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / den) if den > 0 else np.nan


def random_cosine(n_a, n_b, mods, rng, n_rep=C.MODULE_NULL_REPS) -> float:
    g = mods["gene"].to_numpy()
    core = mods.set_index("gene")["module"].where(mods.set_index("gene")["module_size"]
                                                  >= C.MODULE_MIN_SIZE)
    return float(np.nanmean([composition_cosine(rng.choice(g, n_a, replace=False),
                                                rng.choice(g, n_b, replace=False), core)
                              for _ in range(n_rep)]))


def module_usage(tgs, de, mods: dict) -> pd.DataFrame:
    """Share of each list type's genes (summed over the 12 directions) per core module, next
    to the module's share of the universe (enrichment = ratio)."""
    rows = []
    for fs, mm in mods.items():
        core = mm[mm["module_size"] >= C.MODULE_MIN_SIZE].set_index("gene")["module"]
        uni = core.value_counts() / len(mm)
        tot, n = {}, {}
        for s, t in PAIRS:
            for k, (g, _, _) in lists_for_pair(tgs, de, set(mm["gene"]), fs, s, t).items():
                tot[k] = tot.get(k, pd.Series(dtype=float)).add(
                    core.reindex(g).dropna().value_counts(), fill_value=0)
                n[k] = n.get(k, 0) + len(g)
        for k in tot:
            sh = tot[k] / n[k]
            for m, v in sh.items():
                rows.append({"feature_set": fs, "list": k, "module": m, "share_of_list": v,
                             "share_of_universe": uni[m], "enrichment": v / uni[m]})
            rows.append({"feature_set": fs, "list": k, "module": "(any core module)",
                         "share_of_list": tot[k].sum() / n[k],
                         "share_of_universe": len(core) / len(mm),
                         "enrichment": (tot[k].sum() / n[k]) / (len(core) / len(mm))})
    return pd.DataFrame(rows)


def lists_for_pair(tgs, de, universe, fs, s, t, n=C.DE_TOP_N) -> dict:
    out = {}
    d = de_for_transition(de, s, t, universe)
    dt = d[d["gene"].isin(de_top(d, n))]
    out["DE"] = (dt["gene"].tolist(), dt["log2fc"].tolist(), None)
    for var in ("lr", "mlp_consensus"):
        g = tgs[(tgs.variant == var) & (tgs.feature_set == fs) & (tgs.source == s)
                & (tgs.target == t)].nsmallest(n, "rank")
        out[var] = (g["gene"].tolist(), g["median_change"].tolist(), g["freq"].tolist())
    return out


def compare_levels(tgs, de, mods: dict, seed: int = C.SEED) -> pd.DataFrame:
    """Gene-level vs module-level agreement. Module level is computed twice: over all modules
    (singletons included) and over 'core' modules with >= MODULE_MIN_SIZE genes (genes in
    smaller modules dropped), each with a random-gene-list baseline of the same list sizes."""
    rng = np.random.default_rng(seed)
    rows = []
    for fs in C.FEATURE_SETS:
        mm = mods[fs]
        core = mm[mm["module_size"] >= C.MODULE_MIN_SIZE]
        universe = set(mm["gene"])
        for s, t in PAIRS:
            L = lists_for_pair(tgs, de, universe, fs, s, t)
            for a, b in (("lr", "DE"), ("mlp_consensus", "DE"), ("lr", "mlp_consensus")):
                ga, gb = set(L[a][0]), set(L[b][0])
                gc = sorted(ga & gb)
                va, vb = dict(zip(L[a][0], L[a][1])), dict(zip(L[b][0], L[b][1]))
                r = {"feature_set": fs, "source": s, "target": t, "a": a, "b": b,
                     "n_genes_a": len(ga), "n_genes_b": len(gb),
                     "gene_jaccard": len(gc) / len(ga | gb),
                     "gene_direction_concordance": (np.mean([np.sign(va[g]) == np.sign(vb[g])
                                                             for g in gc]) if gc else np.nan)}
                for tag, table, ms in (("module", mm, 1), ("core_module", core,
                                                          C.MODULE_MIN_SIZE)):
                    mc = module_compare(to_modules(*L[a], table), to_modules(*L[b], table))
                    null = random_module_jaccard(len(ga), len(gb), mm, rng, min_size=ms)
                    if tag == "core_module":
                        cm = table["module"]
                        cm.index = table["gene"]
                        r["core_composition_cosine"] = composition_cosine(ga, gb, cm)
                        r["core_composition_cosine_random"] = random_cosine(len(ga), len(gb),
                                                                            mm, rng)
                    r.update({f"{tag}_jaccard": mc["jaccard"],
                              f"{tag}_jaccard_random_lists": null,
                              f"{tag}_jaccard_over_random": mc["jaccard"] / null,
                              f"{tag}_n_a": mc["n_modules_a"], f"{tag}_n_b": mc["n_modules_b"],
                              f"{tag}_n_common": mc["n_common"],
                              f"{tag}_direction_concordance": mc["direction_concordance"]})
                rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- known genes

def known_gene_modules(mods: dict, tgs: pd.DataFrame, de: pd.DataFrame,
                       R: pd.DataFrame) -> pd.DataFrame:
    """For each known gene and each transition direction in which it is DE: its (set-A)
    module, whether the LR (A and B) and MLP consensus (A) select the gene itself, and the
    module member they select most often (representative), with its correlation to the gene."""
    from .de_compare import KNOWN

    mA = mods["A"].set_index("gene")
    rows = []
    for grp, gene in KNOWN:
        for s, t in PAIRS:
            d = de_for_transition(de, s, t, None).set_index("gene")
            if gene not in d.index or not d.loc[gene, "padj"] < C.DE_ALPHA:
                continue
            r = {"group": grp, "gene": gene, "source": s, "target": t,
                 "de_log2fc": d.loc[gene, "log2fc"]}
            if gene not in mA.index:
                r["module"] = "not a feature in any fold"
                rows.append(r)
                continue
            mod = mA.loc[gene, "module"]
            members = mA.index[mA["module"] == mod]
            r.update({"module": mod, "module_size": len(members), "module_hub": mA.loc[gene, "hub"]})
            for fs, var in (("A", "lr"), ("B", "lr"), ("A", "mlp_consensus")):
                g = tgs[(tgs.variant == var) & (tgs.feature_set == fs) & (tgs.source == s)
                        & (tgs.target == t)].nsmallest(C.DE_TOP_N, "rank").set_index("gene")
                tag = f"{fs}_{var}"
                r[f"{tag}_gene_freq"] = float(g["freq"].get(gene, 0.0))
                inmod = g[g.index.isin(members) & (g.index != gene)]
                if len(inmod):
                    rep = inmod["freq"].idxmax()
                    rho = float(R.loc[gene, rep])
                    r[f"{tag}_representative"] = rep
                    r[f"{tag}_rep_freq"] = float(inmod.loc[rep, "freq"])
                    r[f"{tag}_rep_rho_with_gene"] = rho
                    # representative's change, mapped onto the known gene's axis via rho
                    implied = np.sign(inmod.loc[rep, "median_change"]) * np.sign(rho)
                    r[f"{tag}_rep_implies_de_direction"] = bool(implied == np.sign(r["de_log2fc"]))
                    r[f"{tag}_n_module_genes_selected"] = len(inmod)
                else:
                    r[f"{tag}_representative"] = None
                    r[f"{tag}_n_module_genes_selected"] = 0
            rows.append(r)
    return pd.DataFrame(rows)


def known_gene_module_summary(kg: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (grp, gene), g in kg.groupby(["group", "gene"], sort=False):
        r = {"group": grp, "gene": gene, "module": g["module"].iloc[0],
             "module_size": g.get("module_size", pd.Series([np.nan])).iloc[0],
             "module_hub": g.get("module_hub", pd.Series([None])).iloc[0],
             "n_directions_de": len(g)}
        for tag in ("A_lr", "B_lr", "A_mlp_consensus"):
            if f"{tag}_gene_freq" not in g:
                continue
            r[f"{tag}_directions_gene_selected"] = int((g[f"{tag}_gene_freq"] > 0).sum())
            has = g[f"{tag}_representative"].notna()
            r[f"{tag}_directions_module_used"] = int(((g[f"{tag}_gene_freq"] > 0) | has).sum())
            reps = g.loc[has, f"{tag}_representative"]
            r[f"{tag}_top_representatives"] = ", ".join(
                f"{k} ({v})" for k, v in reps.value_counts().head(3).items())
            r[f"{tag}_rep_direction_consistent"] = (float(g.loc[has, f"{tag}_rep_implies_de_direction"]
                                                          .astype(float).mean())
                                                    if has.any() else np.nan)
        out.append(r)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- main

def main() -> None:
    from .plots import fig_modules

    T = C.TABLES
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    counts, samples = load_dataset()
    lc = log_cpm(counts)
    folds = pd.read_csv(C.MODELS_DIR / "folds.csv", index_col=0)["fold"].reindex(lc.index)

    mods, sils, info = {}, [], []
    for fs in C.FEATURE_SETS:
        finfo, sil = fold_modules(lc, folds, fs)
        best = sil.loc[sil.groupby("fold")["silhouette"].idxmax()]
        h = float(np.median(best["cut_height"]))
        mm, R_fs, fold_ari = consensus_modules(finfo, h)
        if fs == "A":
            R_A = R_fs
        mods[fs] = mm
        sils.append(sil)
        sz = mm.drop_duplicates("module")["module_size"]
        info.append({"feature_set": fs, "fold_best_cut_heights": ", ".join(
                         f"{x:.2f}" for x in best["cut_height"]),
                     "cut_height": h, "fold_best_silhouette_mean": best["silhouette"].mean(),
                     "n_genes": len(mm), "n_modules": len(sz), "n_singletons": int((sz == 1).sum()),
                     "n_modules_size_ge5": int((sz >= 5).sum()),
                     "genes_in_modules_size_ge5": int(sz[sz >= 5].sum()),
                     "largest_module": int(sz.max()),
                     "fold_vs_consensus_ari_mean": float(np.mean(fold_ari))})
        mm.to_csv(T / f"coexpression_modules_{fs}.csv", index=False)
    pd.concat(sils).to_csv(T / "module_silhouette.csv", index=False)
    info = pd.DataFrame(info)
    info.to_csv(T / "module_summary.csv", index=False)

    de = pd.read_csv(T / "de_wilcoxon.csv.gz")
    tgs = transition_gene_variants(samples)
    cmp_ = compare_levels(tgs, de, mods)
    cmp_.to_csv(T / "module_level_comparison.csv", index=False)
    use = module_usage(tgs, de, mods)
    use.to_csv(T / "module_usage.csv", index=False)
    kg = known_gene_modules(mods, tgs, de, R_A)
    kg.to_csv(T / "known_gene_modules.csv", index=False)
    kgs = known_gene_module_summary(kg)
    kgs.to_csv(T / "known_gene_modules_summary.csv", index=False)

    # module content of the largest modules (for interpretation)
    top = []
    for fs, mm in mods.items():
        for m, g in mm[mm.module_size >= 10].groupby("module", sort=False):
            pam = [x for x in g["gene"] if x in C.PAM50_GENES]
            top.append({"feature_set": fs, "module": m, "size": len(g), "hub": g["hub"].iloc[0],
                        "pam50_members": ", ".join(pam),
                        "example_members": ", ".join(g["gene"].head(12))})
    pd.DataFrame(top).to_csv(T / "module_contents.csv", index=False)
    fig_modules(cmp_)

    print(info.T.to_string())
    agg = cmp_.groupby(["feature_set", "a", "b"])[
        ["gene_jaccard", "module_jaccard", "module_jaccard_random_lists",
         "core_module_jaccard", "core_module_jaccard_random_lists",
         "core_module_jaccard_over_random", "core_composition_cosine",
         "core_composition_cosine_random", "gene_direction_concordance",
         "core_module_direction_concordance"]].median()
    print(agg.round(3).to_string())
    print(kgs.T.to_string())
    print(pd.DataFrame(top).head(20).to_string())


if __name__ == "__main__":
    main()
