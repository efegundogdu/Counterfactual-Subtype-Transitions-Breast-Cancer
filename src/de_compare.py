"""Stage 5: counterfactual transition genes versus a classical differential-expression baseline.

Baseline: two-sided Wilcoxon rank-sum (Mann-Whitney U) test between the two subtypes of each
pair on log2(CPM+1), BH-corrected per pair, with log2 fold change = difference of group means
of log2(CPM+1). DE is descriptive (no model is fitted), so it uses all 945 labelled tumours.

Fair comparison: a counterfactual can only change genes the fold models were given, so the DE
ranking used for the comparison is restricted to the model gene universe of each feature set
(union of the per-fold top-2000 variance genes; set B excludes PAM50 genes). DE top-N = the N
genes with BH p < alpha and largest |log2FC|. DE is symmetric in a pair, so S->T and T->S share
one DE list, while counterfactual genes are direction-specific.

Variants compared with DE: LR seed 42 (main), LR seeds 43/44, MLP consensus (Stage 4), sets A/B.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from .data import LowExpressionFilter, load_dataset, log_cpm
from .models import model_dir
from .transitions import CLASSES, PAIRS, load_cf, top_genes, transition_genes, usable

UNORDERED = [(a, b) for i, a in enumerate(CLASSES) for b in CLASSES[i + 1:]]
KNOWN = [(grp, g) for grp, genes in C.KNOWN_GENES.items() for g in genes]


# ---------------------------------------------------------------- model gene universe

def fold_genes(fs: str, model: str = "lr", seed: int = C.SEED) -> list[np.ndarray]:
    d = model_dir(model, fs, seed)
    out = []
    for k in range(C.N_FOLDS):
        p = d / f"fold{k}_prep.npz"
        if not p.exists():
            raise FileNotFoundError(p)
        out.append(np.load(p, allow_pickle=True)["genes"].astype(str))
    return out


def model_universe(fs: str) -> pd.DataFrame:
    """Per gene of the union of fold feature lists: in how many folds it was a feature, in
    how many folds the LR (seed 42) gave it a non-zero coefficient for any class, and the median
    (over the folds where it was a feature) rank of its largest |coefficient| (1 = largest)."""
    rows = {}
    d = model_dir("lr", fs, C.SEED)
    for k, genes in enumerate(fold_genes(fs)):
        coef = joblib.load(d / f"fold{k}.joblib").coef_
        mx = np.abs(coef).max(axis=0)
        rank = stats.rankdata(-mx, method="min")
        for g, z, rk in zip(genes, mx > 0, rank):
            r = rows.setdefault(g, [0, 0, []])
            r[0] += 1
            r[1] += int(z)
            r[2].append(rk)
    u = pd.DataFrame({g: {"n_folds_feature": r[0], "n_folds_lr_nonzero": r[1],
                          "lr_coef_rank_median": float(np.median(r[2]))}
                      for g, r in rows.items()}).T.astype(
        {"n_folds_feature": int, "n_folds_lr_nonzero": int, "lr_coef_rank_median": float})
    u.index.name = "gene"
    return u.assign(feature_set=fs).reset_index()


def lr_log2_weight_ranks(fs: str) -> dict:
    """Per (source, target): Series gene -> median over folds of the rank of
    |w_target - w_source| / std (the LR logit change per log2 unit of the gene). The sparse
    counterfactual pays an L1 cost per log2 unit, so this - not the raw z-scale coefficient -
    decides which genes it prefers."""
    from .models import CLASSES as MC

    d = model_dir("lr", fs, C.SEED)
    per = {pair: [] for pair in PAIRS}
    for k, genes in enumerate(fold_genes(fs)):
        W = joblib.load(d / f"fold{k}.joblib").coef_
        std = np.load(d / f"fold{k}_prep.npz", allow_pickle=True)["std"].astype(float)
        for s, t in PAIRS:
            eff = np.abs(W[MC.index(t)] - W[MC.index(s)]) / std
            per[(s, t)].append(pd.Series(stats.rankdata(-eff, method="min"), index=genes))
    return {pair: pd.concat(v, axis=1).median(axis=1) for pair, v in per.items()}


# ---------------------------------------------------------------- DE baseline

def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if ok.any():
        out[ok] = stats.false_discovery_control(p[ok], method="bh")
    return out


def de_baseline(lc: pd.DataFrame, subtype: pd.Series) -> pd.DataFrame:
    """Wilcoxon + BH + log2FC for every unordered subtype pair (a, b); log2fc = mean_b - mean_a."""
    rows = []
    for a, b in UNORDERED:
        xa = lc.loc[subtype.index[subtype == a]].to_numpy(float)
        xb = lc.loc[subtype.index[subtype == b]].to_numpy(float)
        u = stats.mannwhitneyu(xb, xa, axis=0, alternative="two-sided", method="asymptotic")
        p = np.where(np.isnan(u.pvalue), 1.0, u.pvalue)
        rows.append(pd.DataFrame({
            "group_1": a, "group_2": b, "gene": lc.columns, "n_1": len(xa), "n_2": len(xb),
            "mean_1": xa.mean(0), "mean_2": xb.mean(0), "log2fc": xb.mean(0) - xa.mean(0),
            "auc": u.statistic / (len(xa) * len(xb)), "p": p, "padj": bh(p)}))
    return pd.concat(rows, ignore_index=True)


def de_for_transition(de: pd.DataFrame, s: str, t: str, universe=None) -> pd.DataFrame:
    """DE table oriented source -> target (log2fc = mean_target - mean_source), restricted to
    `universe`, ranked: significant genes first, then by |log2FC|."""
    a, b = (s, t) if (s, t) in UNORDERED else (t, s)
    d = de[(de["group_1"] == a) & (de["group_2"] == b)].copy()
    if (s, t) != (a, b):
        d["log2fc"] = -d["log2fc"]
    if universe is not None:
        d = d[d["gene"].isin(universe)]
    d["sig"] = d["padj"] < C.DE_ALPHA
    d["abs_lfc"] = d["log2fc"].abs()
    d = d.sort_values(["sig", "abs_lfc"], ascending=[False, False]).reset_index(drop=True)
    d["de_rank"] = np.arange(1, len(d) + 1)
    return d[["gene", "log2fc", "auc", "p", "padj", "sig", "abs_lfc", "de_rank"]]


def de_top(d: pd.DataFrame, n: int = C.DE_TOP_N) -> list:
    return d[d["sig"]].head(n)["gene"].tolist()


# ---------------------------------------------------------------- DE vs CF

def compare_pair(cf: pd.DataFrame, d: pd.DataFrame, n: int = C.DE_TOP_N) -> dict:
    """cf: transition genes of one ordered pair (rank, gene, freq, median_change);
    d: oriented DE table of the pair (same universe)."""
    cf_top = cf.nsmallest(n, "rank")
    de_list = de_top(d, n)
    a, b = set(cf_top["gene"]), set(de_list)
    m = cf_top.merge(d, on="gene", how="left")
    sig = m[m["sig"].fillna(False).astype(bool)]
    # rank correlations: (i) over the whole model universe, CF score = selection frequency
    # (0 if never selected) vs DE |log2FC|; (ii) among the CF top genes only
    cf_score = cf.set_index("gene")["freq"].reindex(d["gene"]).fillna(0.0).to_numpy()
    rho_u = stats.spearmanr(cf_score, d["abs_lfc"]).statistic
    rho_cf = (stats.spearmanr(m["freq"], m["abs_lfc"]).statistic
              if m["abs_lfc"].notna().sum() > 2 else np.nan)
    return {"n_cf_genes": len(a), "n_de_top": len(b), "n_overlap": len(a & b),
            "jaccard": len(a & b) / len(a | b) if a | b else np.nan,
            "share_cf_in_de_top": len(a & b) / len(a) if a else np.nan,
            "share_cf_de_significant": len(sig) / len(m) if len(m) else np.nan,
            "cf_median_de_rank": float(m["de_rank"].median()),
            "n_universe": len(d),
            "direction_concordance": float((np.sign(sig["median_change"])
                                            == np.sign(sig["log2fc"])).mean()) if len(sig) else np.nan,
            "spearman_universe": float(rho_u), "spearman_within_cf": float(rho_cf)}


def compare_all(tg: pd.DataFrame, de: pd.DataFrame, universes: dict) -> pd.DataFrame:
    """tg: transition genes with columns variant, feature_set, source, target, rank, gene, ..."""
    rows = []
    for (var, fs), g in tg.groupby(["variant", "feature_set"], sort=False):
        for s, t in PAIRS:
            cf = g[(g["source"] == s) & (g["target"] == t)]
            d = de_for_transition(de, s, t, universes[fs])
            rows.append({"variant": var, "feature_set": fs, "source": s, "target": t,
                         **compare_pair(cf, d)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- CF-only genes

def cf_only_genes(tg: pd.DataFrame, de: pd.DataFrame, universes: dict,
                  n: int = C.DE_TOP_N) -> pd.DataFrame:
    rows = []
    for (var, fs), g in tg.groupby(["variant", "feature_set"], sort=False):
        for s, t in PAIRS:
            cf = g[(g["source"] == s) & (g["target"] == t)].nsmallest(n, "rank")
            d = de_for_transition(de, s, t, universes[fs])
            only = cf[~cf["gene"].isin(de_top(d, n))].merge(d, on="gene", how="left")
            only["de_category"] = np.where(only["sig"].fillna(False).astype(bool),
                                           "DE-significant, below top-N", "not DE")
            only["direction_matches_de"] = np.sign(only["median_change"]) == np.sign(only["log2fc"])
            only["variant"], only["feature_set"] = var, fs
            rows.append(only)
    cols = ["variant", "feature_set", "source", "target", "rank", "gene", "freq", "n_selected",
            "n_queries", "direction", "median_change", "pam50", "log2fc", "padj", "de_rank",
            "de_category", "direction_matches_de"]
    return pd.concat(rows, ignore_index=True)[cols]


def stratified_perm_p(y: np.ndarray, G: np.ndarray, g: np.ndarray, strata: np.ndarray) -> float:
    """Two-sided p of the CMH statistic sum_k a_k (y=1 & g=1 in stratum k) against its null
    expectation, by permuting group labels within strata. G: (n_perm, n) permuted copies of g.
    Exact-in-spirit; used because the asymptotic CMH p is unreliable with sparse cells."""
    e = sum(g[strata == k].sum() * y[strata == k].sum() / (strata == k).sum()
            for k in np.unique(strata))
    obs = abs(float(g @ y) - e)
    null = np.abs(G @ y - e)
    return float((1 + np.sum(null >= obs - 1e-9)) / (1 + len(G)))


def _permute_within(g: np.ndarray, strata: np.ndarray, n_perm: int, rng) -> np.ndarray:
    G = np.tile(g, (n_perm, 1))
    for k in np.unique(strata):
        idx = np.flatnonzero(strata == k)
        G[:, idx] = rng.permuted(G[:, idx], axis=1)
    return G


def patient_group_tests(only: pd.DataFrame, summ: pd.DataFrame, changes: pd.DataFrame,
                        groups: pd.DataFrame, fs: str, thr: float = C.CF_CHANGE_THR,
                        n_perm: int = C.GROUP_TEST_PERMUTATIONS, seed: int = C.SEED) -> pd.DataFrame:
    """For each CF-only gene of a pair: is its selection concentrated in a patient group?
    Selection (|change| > thr) vs group membership among the pair's usable queries, stratified
    by tertile of the query's number of changed genes (tumours that are further away need more
    genes, which would otherwise make every gene look group-specific); p from a within-stratum
    permutation test of the CMH statistic. groups: index patient, binary columns (1/0/NaN)."""
    rng = np.random.default_rng(seed)
    q = usable(summ)[["patient", "source", "target", "n_changed"]]
    sel = changes[changes["change"].abs() > thr][["patient", "target", "gene"]]
    rows = []
    for (s, t), genes in only.groupby(["source", "target"])["gene"]:
        qq = q[(q["source"] == s) & (q["target"] == t)].reset_index(drop=True)
        if len(qq) < 10:
            continue
        strata_all = pd.qcut(qq["n_changed"].rank(method="first"), 3, labels=False).to_numpy()
        chosen = sel[sel["target"] == t]
        Y = np.stack([qq["patient"].isin(chosen.loc[chosen["gene"] == gn, "patient"]).to_numpy(int)
                      for gn in genes])
        for col in groups.columns:
            gv = groups[col].reindex(qq["patient"]).to_numpy(float)
            ok = ~np.isnan(gv)
            gg, st = gv[ok].astype(int), strata_all[ok]
            n1, n0 = int(gg.sum()), int((gg == 0).sum())
            G = _permute_within(gg, st, n_perm, rng) if n1 >= 5 and n0 >= 5 else None
            for gene, y in zip(genes, Y):
                yy = y[ok]
                r = {"feature_set": fs, "source": s, "target": t, "gene": gene, "group": col,
                     "n_queries": int(ok.sum()), "n_in_group": n1,
                     "freq_in_group": yy[gg == 1].mean() if n1 else np.nan,
                     "freq_outside": yy[gg == 0].mean() if n0 else np.nan, "p_perm": np.nan}
                if G is not None and 0 < yy.sum() < len(yy):
                    r["p_perm"] = stratified_perm_p(yy, G, gg, st)
                rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- known biology

def known_biology(de: pd.DataFrame, tgs: pd.DataFrame, universes: dict,
                  uni_info: pd.DataFrame) -> pd.DataFrame:
    wr = {fs: lr_log2_weight_ranks(fs) for fs in C.FEATURE_SETS}
    rows = []
    for grp, gene in KNOWN:
        for s, t in PAIRS:
            d = de_for_transition(de, s, t, None).set_index("gene")
            r = {"group": grp, "gene": gene, "pam50": gene in C.PAM50_GENES,
                 "source": s, "target": t,
                 "de_log2fc": d.loc[gene, "log2fc"] if gene in d.index else np.nan,
                 "de_padj": d.loc[gene, "padj"] if gene in d.index else np.nan}
            for fs in C.FEATURE_SETS:
                u = uni_info[(uni_info.feature_set == fs) & (uni_info.gene == gene)]
                r[f"{fs}_n_folds_feature"] = int(u["n_folds_feature"].sum())
                r[f"{fs}_n_folds_lr_nonzero"] = int(u["n_folds_lr_nonzero"].sum())
                r[f"{fs}_lr_coef_rank_median"] = (float(u["lr_coef_rank_median"].iloc[0])
                                                  if len(u) else np.nan)
                r[f"{fs}_lr_log2_weight_rank"] = float(wr[fs][(s, t)].get(gene, np.nan))
                du = de_for_transition(de, s, t, universes[fs]).set_index("gene")
                r[f"{fs}_de_rank"] = du.loc[gene, "de_rank"] if gene in du.index else np.nan
                for var in ("lr", "mlp_consensus"):
                    g = tgs[(tgs.variant == var) & (tgs.feature_set == fs) & (tgs.source == s)
                            & (tgs.target == t) & (tgs.gene == gene)]
                    r[f"{fs}_{var}_freq"] = float(g["freq"].iloc[0]) if len(g) else 0.0
                    r[f"{fs}_{var}_median_change"] = (float(g["median_change"].iloc[0])
                                                      if len(g) else np.nan)
                    r[f"{fs}_{var}_rank"] = int(g["rank"].iloc[0]) if len(g) else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def known_biology_summary(kb: pd.DataFrame) -> pd.DataFrame:
    """One row per known gene: is it DE (in how many of the 12 directions), in the model
    universe, given a non-zero LR coefficient, and selected by the counterfactuals?"""
    out = []
    for (grp, gene), g in kb.groupby(["group", "gene"], sort=False):
        r = {"group": grp, "gene": gene, "pam50": bool(g["pam50"].iloc[0]),
             "n_directions_de": int((g["de_padj"] < C.DE_ALPHA).sum()),
             "max_abs_de_log2fc": float(g["de_log2fc"].abs().max())}
        for fs in C.FEATURE_SETS:
            r[f"{fs}_n_folds_feature"] = int(g[f"{fs}_n_folds_feature"].iloc[0])
            r[f"{fs}_n_folds_lr_nonzero"] = int(g[f"{fs}_n_folds_lr_nonzero"].iloc[0])
            r[f"{fs}_lr_coef_rank_median"] = g[f"{fs}_lr_coef_rank_median"].iloc[0]
            r[f"{fs}_lr_log2_weight_rank_best"] = g[f"{fs}_lr_log2_weight_rank"].min()
            for var in ("lr", "mlp_consensus"):
                f = g[f"{fs}_{var}_freq"]
                r[f"{fs}_{var}_n_directions_selected"] = int((f > 0).sum())
                r[f"{fs}_{var}_max_freq"] = float(f.max())
                sel = g[f > 0]
                r[f"{fs}_{var}_direction_matches_de"] = (
                    float((np.sign(sel[f"{fs}_{var}_median_change"])
                           == np.sign(sel["de_log2fc"])).mean()) if len(sel) else np.nan)
        out.append(r)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- enrichment

def load_libraries(refresh: bool = False) -> dict:
    """Enrichr gene-set libraries via gseapy, cached as JSON under data/external/genesets."""
    import gseapy

    C.GENESET_DIR.mkdir(parents=True, exist_ok=True)
    libs = {}
    for name in C.ENRICHR_LIBRARIES:
        p = C.GENESET_DIR / f"{name}.json"
        if refresh or not p.exists():
            gs = gseapy.get_library(name=name, organism="Human")
            if not gs:
                raise RuntimeError(f"could not download Enrichr library {name}")
            p.write_text(json.dumps(gs))
        libs[name] = json.loads(p.read_text())
    return libs


def enrich(genes: list, libs: dict, background: list) -> pd.DataFrame:
    """Over-representation (hypergeometric, gseapy.enrich offline) against `background`;
    gene sets restricted to the background before testing."""
    import gseapy

    if len(genes) < C.ENRICH_MIN_GENES:
        return pd.DataFrame()
    bg = set(background)
    out = []
    for name, gs in libs.items():
        sets = {k: [g for g in v if g in bg] for k, v in gs.items()}
        sets = {k: v for k, v in sets.items() if len(v) >= 5}
        res = gseapy.enrich(gene_list=list(genes), gene_sets=sets, background=sorted(bg),
                            outdir=None, cutoff=1.0, no_plot=True, verbose=False).results
        if res is None or len(res) == 0:
            continue
        res = res.rename(columns={"Adjusted P-value": "padj", "P-value": "p"})
        res["library"] = name
        out.append(res)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def enrichment_all(tgs: pd.DataFrame, de: pd.DataFrame, universes: dict, libs: dict,
                   variants=("lr", "mlp_consensus"), n: int = C.DE_TOP_N) -> pd.DataFrame:
    rows = []
    for fs in C.FEATURE_SETS:
        bg = sorted(universes[fs])
        for s, t in PAIRS:
            d = de_for_transition(de, s, t, universes[fs])
            dtop = d[d["sig"]].head(n)
            lists = {("DE", "up"): dtop[dtop.log2fc > 0]["gene"].tolist(),
                     ("DE", "down"): dtop[dtop.log2fc < 0]["gene"].tolist()}
            for var in variants:
                g = tgs[(tgs.variant == var) & (tgs.feature_set == fs) & (tgs.source == s)
                        & (tgs.target == t)].nsmallest(n, "rank")
                for direc in ("up", "down"):
                    lists[(var, direc)] = g[g["direction"] == direc]["gene"].tolist()
            for (var, direc), genes in lists.items():
                res = enrich(genes, libs, bg)
                if len(res):
                    res = res.assign(variant=var, feature_set=fs, source=s, target=t,
                                     direction=direc, n_genes_in_list=len(genes))
                    rows.append(res)
    out = pd.concat(rows, ignore_index=True)
    out["significant"] = out["padj"] < C.ENRICH_ALPHA
    key = ["variant", "feature_set", "source", "target", "direction", "library", "Term",
           "Overlap", "p", "padj", "Odds Ratio", "Genes", "n_genes_in_list", "significant"]
    return out[key]


def term_agreement(enr: pd.DataFrame, a: tuple, b: tuple) -> pd.DataFrame:
    """Jaccard of significant terms per (source, target, direction, library) between two
    (variant, feature_set) results."""
    sig = enr[enr["significant"]]
    rows = []
    for lib in C.ENRICHR_LIBRARIES:
        for s, t in PAIRS:
            for direc in ("up", "down"):
                def terms(v, fs):
                    m = ((sig.variant == v) & (sig.feature_set == fs) & (sig.source == s)
                         & (sig.target == t) & (sig.direction == direc) & (sig.library == lib))
                    return set(sig.loc[m, "Term"])
                ta, tb = terms(*a), terms(*b)
                rows.append({"a": "_".join(a), "b": "_".join(b), "library": lib, "source": s,
                             "target": t, "direction": direc, "n_terms_a": len(ta),
                             "n_terms_b": len(tb), "n_common": len(ta & tb),
                             "jaccard": len(ta & tb) / len(ta | tb) if ta | tb else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- set B genes

def set_b_genes(tgs: pd.DataFrame, lc: pd.DataFrame, de: pd.DataFrame, universes: dict,
                variant: str = "lr", n: int = C.DE_TOP_N) -> pd.DataFrame:
    """Set-B transition genes per pair, whether they are already set-A genes, and their most
    correlated PAM50 gene among the pair's set-A transition genes (candidate it stands in for)."""
    rows = []
    for s, t in PAIRS:
        ga = tgs[(tgs.variant == variant) & (tgs.feature_set == "A") & (tgs.source == s)
                 & (tgs.target == t)].nsmallest(n, "rank")
        gb = tgs[(tgs.variant == variant) & (tgs.feature_set == "B") & (tgs.source == s)
                 & (tgs.target == t)].nsmallest(n, "rank")
        pam_a = ga[ga["pam50"]]["gene"].tolist()
        d = de_for_transition(de, s, t, universes["B"]).set_index("gene")
        rank_a = ga.set_index("gene")["rank"]
        if pam_a:
            za = lc[pam_a].to_numpy(float)
            za = (za - za.mean(0)) / za.std(0)
        for _, r in gb.iterrows():
            x = lc[r["gene"]].to_numpy(float)
            x = (x - x.mean()) / x.std()
            row = {"source": s, "target": t, "rank_B": r["rank"], "gene": r["gene"],
                   "freq_B": r["freq"], "direction": r["direction"],
                   "median_change": r["median_change"], "in_A_top": r["gene"] in rank_a.index,
                   "rank_A": rank_a.get(r["gene"], np.nan),
                   "de_rank_B": d.loc[r["gene"], "de_rank"] if r["gene"] in d.index else np.nan,
                   "de_log2fc": d.loc[r["gene"], "log2fc"] if r["gene"] in d.index else np.nan,
                   "closest_A_pam50_gene": None, "r_closest_A_pam50": np.nan}
            if pam_a:
                cor = za.T @ x / len(x)
                i = int(np.argmax(np.abs(cor)))
                row["closest_A_pam50_gene"], row["r_closest_A_pam50"] = pam_a[i], float(cor[i])
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main

def transition_gene_variants(samples: pd.DataFrame) -> pd.DataFrame:
    """LR (seeds 42/43/44) from the Stage-3 cache, MLP consensus from Stage 4."""
    parts = []
    for fs in C.FEATURE_SETS:
        for seed in C.STABILITY_SEEDS:
            sm, ch = load_cf("sparse", "lr", fs, seed, samples)
            var = "lr" if seed == C.SEED else f"lr_seed{seed}"
            parts.append(transition_genes(sm, ch).assign(variant=var, feature_set=fs))
    p = C.TABLES / "transition_genes_mlp_consensus.csv"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing - run `python -m src.transitions` (Stage 4) first")
    mlp = pd.read_csv(p).drop(columns="model").assign(variant="mlp_consensus")
    return pd.concat(parts + [mlp], ignore_index=True)


def main() -> None:
    from .clinical import load_clinical
    from .plots import fig5_de_vs_cf, fig6_known_biology, fig7_enrichment

    T = C.TABLES
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    counts, samples = load_dataset()
    lc_all = log_cpm(counts)
    expressed = LowExpressionFilter().fit(lc_all).genes_
    lc = lc_all[expressed]
    subtype = samples["subtype"]

    uni_info = pd.concat([model_universe(fs) for fs in C.FEATURE_SETS], ignore_index=True)
    uni_info.to_csv(T / "model_gene_universe.csv", index=False)
    universes = {fs: set(uni_info.loc[uni_info.feature_set == fs, "gene"])
                 for fs in C.FEATURE_SETS}
    missing = {fs: sorted(u - set(lc.columns)) for fs, u in universes.items()}
    if any(missing.values()):     # fold features were filtered on training folds only
        lc = lc_all[sorted(set(expressed) | universes["A"] | universes["B"])]

    de = de_baseline(lc, subtype)
    de.to_csv(T / "de_wilcoxon.csv.gz", index=False)

    tgs = transition_gene_variants(samples)
    cmp_ = compare_all(tgs, de, universes)
    cmp_.to_csv(T / "de_vs_cf_comparison.csv", index=False)

    # DE top genes outside the model universe (what the classifier never saw)
    out_uni = []
    for s, t in UNORDERED:
        d_all = de_for_transition(de, s, t, None)
        top = de_top(d_all)
        out_uni.append({"group_1": s, "group_2": t,
                        **{f"share_de_top_in_universe_{fs}": np.mean([g in universes[fs]
                                                                      for g in top])
                           for fs in C.FEATURE_SETS},
                        "n_de_significant_all_genes": int(d_all["sig"].sum()),
                        "n_genes_tested": len(d_all)})
    out_uni = pd.DataFrame(out_uni)
    out_uni.to_csv(T / "de_top_in_model_universe.csv", index=False)

    # CF-only genes and patient groups (main LR)
    only = cf_only_genes(tgs[tgs.variant.isin(["lr", "mlp_consensus"])], de, universes)
    only.to_csv(T / "cf_only_genes.csv", index=False)
    clin = load_clinical()
    pc = pd.read_csv(T / "patient_transition_cost.csv")
    pgt = []
    for fs in C.FEATURE_SETS:
        p = pc[pc.feature_set == fs].set_index("patient")
        groups = pd.DataFrame({
            "low_cost": (p["group_overall"] == "low_cost").astype(float),
            "model_borderline": p["model_borderline"].astype(float),
            "er_positive": clin["er"].reindex(p.index),
            "her2_positive": clin["her2"].reindex(p.index)}, index=p.index)
        sm, ch = load_cf("sparse", "lr", fs, C.SEED, samples)
        pgt.append(patient_group_tests(only[(only.variant == "lr") & (only.feature_set == fs)],
                                       sm, ch, groups, fs))
    pgt = pd.concat(pgt, ignore_index=True)
    pgt["padj"] = bh(pgt["p_perm"])
    pgt["group_specific"] = pgt["padj"] < C.DE_ALPHA
    pgt.to_csv(T / "cf_only_patient_groups.csv", index=False)

    # known biology
    kb = known_biology(de, tgs, universes, uni_info)
    kb.to_csv(T / "known_biology.csv", index=False)
    kbs = known_biology_summary(kb)
    kbs.to_csv(T / "known_biology_summary.csv", index=False)

    # enrichment
    libs = load_libraries()
    enr = enrichment_all(tgs, de, universes, libs)
    enr.to_csv(T / "enrichment.csv.gz", index=False)
    agree = pd.concat([term_agreement(enr, a, b) for a, b in [
        (("lr", "A"), ("lr", "B")), (("lr", "A"), ("mlp_consensus", "A")),
        (("lr", "B"), ("mlp_consensus", "B")), (("lr", "A"), ("DE", "A")),
        (("lr", "B"), ("DE", "B")), (("mlp_consensus", "A"), ("DE", "A"))]], ignore_index=True)
    agree.to_csv(T / "enrichment_term_agreement.csv", index=False)

    # robustness: CF gene lists between variants, and the same DE metrics
    rob = []
    for fs in C.FEATURE_SETS:
        for s, t in PAIRS:
            base = set(top_genes(tgs[(tgs.variant == "lr") & (tgs.feature_set == fs)], s, t,
                                 C.DE_TOP_N))
            for var in ("lr_seed43", "lr_seed44", "mlp_consensus"):
                o = set(top_genes(tgs[(tgs.variant == var) & (tgs.feature_set == fs)], s, t,
                                  C.DE_TOP_N))
                rob.append({"comparison": f"lr vs {var}", "feature_set": fs, "source": s,
                            "target": t, "jaccard": len(base & o) / len(base | o)})
        if fs == "B":
            for s, t in PAIRS:
                a = set(top_genes(tgs[(tgs.variant == "lr") & (tgs.feature_set == "A")], s, t,
                                  C.DE_TOP_N))
                b = set(top_genes(tgs[(tgs.variant == "lr") & (tgs.feature_set == "B")], s, t,
                                  C.DE_TOP_N))
                a_np = {g for g in a if g not in C.PAM50_GENES}
                rob.append({"comparison": "lr A vs lr B", "feature_set": "A/B", "source": s,
                            "target": t, "jaccard": len(a & b) / len(a | b),
                            "jaccard_A_nonpam50": len(a_np & b) / len(a_np | b)})
    rob = pd.DataFrame(rob)
    rob.to_csv(T / "cf_gene_list_robustness.csv", index=False)
    sb = set_b_genes(tgs, lc_all, de, universes)
    sb.to_csv(T / "set_b_transition_genes.csv", index=False)

    # figures
    fig5_de_vs_cf(cmp_)
    fig6_known_biology(kb)
    fig7_enrichment(enr)

    agg = cmp_.groupby(["variant", "feature_set"], sort=False)[
        ["n_cf_genes", "jaccard", "share_cf_in_de_top", "share_cf_de_significant",
         "cf_median_de_rank", "direction_concordance", "spearman_universe", "spearman_within_cf"]].median()
    print("DE vs CF (median over 12 directions)\n", agg.round(3).to_string())
    print(cmp_[cmp_.variant.isin(["lr", "mlp_consensus"])].round(3).to_string())
    print(out_uni.round(3).to_string())
    print(only.groupby(["variant", "feature_set", "de_category"]).size())
    print("CF-only, group-specific:", pgt.groupby(["feature_set", "group"])
          [["group_specific"]].agg(["sum", "size"]).to_string())
    print(kbs.round(2).T.to_string())
    print(agree.groupby(["a", "b", "library"])[["jaccard", "n_terms_a", "n_terms_b"]]
          .mean().round(3).to_string())
    print(rob.groupby(["comparison", "feature_set"]).mean(numeric_only=True).round(3))
    print(sb[~sb.in_A_top].groupby(["source", "target"]).head(5).to_string())


if __name__ == "__main__":
    main()
