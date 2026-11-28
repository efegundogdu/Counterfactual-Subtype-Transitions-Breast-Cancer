"""Stage 4: transition map, transition-cost matrix, borderline tumours, clinical comparison.

Main analysis: sparse counterfactuals of the elastic-net LR (feature sets A and B, seed 42).
Robustness: MLP "consensus" genes (changed in >= 60 % of the model seeds).

Queries whose target the out-of-fold model ALREADY predicts (orig_pred == target; zero or
near-zero change) are excluded from the transition map and the cost matrix; these tumours
are reported separately as model-borderline tumours.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from .counterfactuals import CF_CACHE, changed_sets, jaccard, method_metrics, pairwise_jaccard
from .data import load_dataset, log_cpm

CLASSES = list(C.SUBTYPES)
PAIRS = [(s, t) for s in CLASSES for t in CLASSES if s != t]


# ---------------------------------------------------------------- loading

def load_cf(method: str, model: str, fs: str, seed: int = C.SEED,
            samples: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-query summary and long-format changes of one Stage-3 run (all folds), from the
    on-disk cache. Adds `source` (PAM50 label) and `already_target` (OOF model already
    predicts the target)."""
    tag = f"{method}_{model}_{fs}_seed{seed}_fold"
    sp = sorted(CF_CACHE.glob(f"{tag}[0-9]*_summary.parquet"))
    cp = sorted(CF_CACHE.glob(f"{tag}[0-9]*_changes.parquet"))
    if len(sp) != C.N_FOLDS or len(cp) != C.N_FOLDS:
        raise FileNotFoundError(f"expected {C.N_FOLDS} cached folds for {tag}*, found "
                                f"{len(sp)}/{len(cp)} in {CF_CACHE}")
    summ = pd.concat([pd.read_parquet(p) for p in sp], ignore_index=True)
    ch = pd.concat([pd.read_parquet(p) for p in cp], ignore_index=True)
    if samples is None:
        samples = pd.read_csv(C.DATASET_SAMPLES, index_col="patient")
    summ["source"] = samples["subtype"].reindex(summ["patient"]).to_numpy()
    summ["already_target"] = summ["orig_pred"] == summ["target"]
    summ["correctly_classified"] = summ["orig_pred"] == summ["source"]
    return summ, ch


def usable(summ: pd.DataFrame) -> pd.DataFrame:
    """Queries that enter the transition map: valid and not already-target."""
    return summ[summ["valid"] & ~summ["already_target"]]


# ---------------------------------------------------------------- Stage 3 metrics, both versions

def method_metrics_both(summ: pd.DataFrame) -> pd.DataFrame:
    """Stage-3 metrics on all queries and with already-target queries excluded."""
    s = summ.copy()
    s["already_target"] = s["orig_pred"] == s["target"]
    a = method_metrics(s).assign(query_set="all")
    a["n_already_target_argmax"] = (s[s.seed == C.SEED].groupby(
        ["method", "model", "feature_set"], sort=False)["already_target"].sum().to_numpy())
    b = method_metrics(s[~s["already_target"]]).assign(query_set="excl_already_target")
    b["n_already_target_argmax"] = 0
    out = pd.concat([a, b], ignore_index=True)
    key = ["method", "model", "feature_set", "query_set"]
    return out[key + [c for c in out.columns if c not in key]]


# ---------------------------------------------------------------- transition genes

def transition_genes(summ: pd.DataFrame, changes: pd.DataFrame,
                     thr: float = C.CF_CHANGE_THR) -> pd.DataFrame:
    """Per (source, target, gene): selection frequency among usable queries of the pair,
    direction and median change (over queries where the gene was selected)."""
    q = usable(summ)[["patient", "target", "source"]]
    n_q = q.groupby(["source", "target"]).size().rename("n_queries")
    ch = changes[changes["change"].abs() > thr].merge(q, on=["patient", "target"])
    g = ch.groupby(["source", "target", "gene"])["change"]
    out = pd.DataFrame({"n_selected": g.size(), "n_up": g.apply(lambda v: int((v > 0).sum())),
                        "median_change": g.median(), "mean_change": g.mean()}).reset_index()
    out = out.merge(n_q.reset_index(), on=["source", "target"])
    out["freq"] = out["n_selected"] / out["n_queries"]
    out["frac_up"] = out["n_up"] / out["n_selected"]
    out["direction"] = np.where(out["median_change"] > 0, "up", "down")
    out["pam50"] = out["gene"].isin(C.PAM50_GENES)
    out["abs_med"] = out["median_change"].abs()
    out = out.sort_values(["source", "target", "freq", "abs_med"],
                          ascending=[True, True, False, False])
    out["rank"] = out.groupby(["source", "target"]).cumcount() + 1
    cols = ["source", "target", "rank", "gene", "freq", "n_selected", "n_queries", "direction",
            "frac_up", "median_change", "mean_change", "pam50"]
    return out[cols].reset_index(drop=True)


def top_genes(tg: pd.DataFrame, source: str, target: str, k: int) -> list:
    g = tg[(tg["source"] == source) & (tg["target"] == target)]
    return g.nsmallest(k, "rank")["gene"].tolist()


# ---------------------------------------------------------------- cost matrix

def cost_matrix(summ: pd.DataFrame) -> pd.DataFrame:
    q = usable(summ)
    g = q.groupby(["source", "target"])
    out = pd.DataFrame({
        "n_queries": g.size(),
        "n_excluded_already_target": summ[summ["already_target"]].groupby(
            ["source", "target"]).size(),
        "l1_mean": g["l1"].mean(), "l1_median": g["l1"].median(),
        "l1_q1": g["l1"].quantile(0.25), "l1_q3": g["l1"].quantile(0.75),
        "n_changed_median": g["n_changed"].median(),
        "n_changed_q1": g["n_changed"].quantile(0.25),
        "n_changed_q3": g["n_changed"].quantile(0.75)}).reset_index()
    out["n_excluded_already_target"] = out["n_excluded_already_target"].fillna(0).astype(int)
    return out


# ---------------------------------------------------------------- MLP consensus

def mlp_consensus(fs: str, samples: pd.DataFrame, seeds=C.STABILITY_SEEDS,
                  frac: float = C.MLP_CONSENSUS_FRAC, thr: float = C.CF_CHANGE_THR):
    """Consensus counterfactual of the MLP across model seeds: for each query usable in
    every seed, keep genes changed (|change| > thr) in >= ceil(frac * n_seeds) seeds; the
    consensus change is the median over the seeds that changed the gene.
    Returns (summary of the common queries (seed-42 rows), consensus long changes)."""
    need = math.ceil(frac * len(seeds) - 1e-9)
    runs = {s: load_cf("sparse", "mlp", fs, s, samples) for s in seeds}
    keys = None
    for s, (sm, _) in runs.items():
        k = set(map(tuple, usable(sm)[["patient", "target"]].to_numpy()))
        keys = k if keys is None else keys & k
    keys_df = pd.DataFrame(sorted(keys), columns=["patient", "target"])
    parts = []
    for s, (_, ch) in runs.items():
        c = ch[ch["change"].abs() > thr].merge(keys_df, on=["patient", "target"])
        parts.append(c[["patient", "target", "gene", "change"]].assign(seed=s))
    cons = consensus_changes(parts, need)
    sm42 = runs[C.SEED][0].merge(keys_df, on=["patient", "target"])
    return sm42, cons, runs


def consensus_changes(parts: list[pd.DataFrame], need: int) -> pd.DataFrame:
    """Genes changed in >= `need` of the per-seed change tables (already thresholded);
    consensus change = median over the seeds that changed the gene."""
    allc = pd.concat(parts, ignore_index=True)
    g = allc.groupby(["patient", "target", "gene"])["change"]
    cons = pd.DataFrame({"n_seeds": g.size(), "change": g.median()}).reset_index()
    return cons[cons["n_seeds"] >= need].reset_index(drop=True)


def lr_mlp_overlap(lr_tg: pd.DataFrame, mlp_tg: pd.DataFrame, ks=(15, 50)) -> pd.DataFrame:
    """Per transition pair: Jaccard of the top-k gene lists, direction agreement on shared
    top genes, and the share of MLP top genes the LR ever selects in that pair."""
    rows = []
    for s, t in PAIRS:
        r = {"source": s, "target": t}
        for k in ks:
            a, b = top_genes(lr_tg, s, t, k), top_genes(mlp_tg, s, t, k)
            r[f"jaccard_top{k}"] = jaccard(frozenset(a), frozenset(b))
            r[f"n_shared_top{k}"] = len(set(a) & set(b))
        k = max(ks)
        shared = set(top_genes(lr_tg, s, t, k)) & set(top_genes(mlp_tg, s, t, k))
        da = lr_tg[(lr_tg.source == s) & (lr_tg.target == t)].set_index("gene")["direction"]
        db = mlp_tg[(mlp_tg.source == s) & (mlp_tg.target == t)].set_index("gene")["direction"]
        r[f"direction_agree_top{k}"] = (np.mean([da[g] == db[g] for g in shared])
                                        if shared else np.nan)
        # share of MLP consensus top-15 genes that the LR ever selects in this pair
        lr_any = set(lr_tg[(lr_tg.source == s) & (lr_tg.target == t)]["gene"])
        top_m = top_genes(mlp_tg, s, t, min(ks))
        r[f"mlp_top{min(ks)}_selected_by_lr"] = np.mean([g in lr_any for g in top_m])
        rows.append(r)
    return pd.DataFrame(rows)


def pair_level_seed_stability(model: str, fs: str, samples: pd.DataFrame,
                              seeds=C.STABILITY_SEEDS, k: int = 50) -> pd.DataFrame:
    """Jaccard of each pair's top-k transition genes between model seeds, next to the
    per-query Jaccard (population-level vs tumour-level stability)."""
    tgs, sets = {}, {}
    for s in seeds:
        sm, ch = load_cf("sparse", model, fs, s, samples)
        tgs[s] = transition_genes(sm, ch)
        keys = usable(sm)[["patient", "target"]]
        sets[s] = changed_sets(ch.merge(keys, on=["patient", "target"]))
    rows = []
    for i, a in enumerate(seeds):
        for b in seeds[i + 1:]:
            pq = pairwise_jaccard(sets[a], sets[b]).rename("j").reset_index()
            pq["source"] = samples["subtype"].reindex(pq["patient"]).to_numpy()
            for s_, t_ in PAIRS:
                rows.append({"model": model, "feature_set": fs, "seed_a": a, "seed_b": b,
                             "source": s_, "target": t_,
                             f"jaccard_top{k}": jaccard(frozenset(top_genes(tgs[a], s_, t_, k)),
                                                        frozenset(top_genes(tgs[b], s_, t_, k))),
                             "per_query_jaccard_mean": pq.loc[
                                 (pq.source == s_) & (pq.target == t_), "j"].mean()})
    return pd.DataFrame(rows)


def substitution_check(fs: str, samples: pd.DataFrame, lc: pd.DataFrame,
                       seeds=(42, 43), n_queries: int = 400, seed: int = C.SEED) -> dict:
    """Are the genes that differ between two MLP seeds' counterfactuals co-expressed
    substitutes? For each sampled query: for each gene only in seed a's set, its max |Pearson r|
    (across all 945 tumours, log2 CPM) with the genes only in seed b's set, versus the same
    statistic for a random gene set of equal size drawn from the fold model's genes."""
    a_sm, a_ch = load_cf("sparse", "mlp", fs, seeds[0], samples)
    b_sm, b_ch = load_cf("sparse", "mlp", fs, seeds[1], samples)
    keys = (usable(a_sm)[["patient", "target"]]
            .merge(usable(b_sm)[["patient", "target"]], on=["patient", "target"]))
    rng = np.random.default_rng(seed)
    keys = keys.iloc[rng.choice(len(keys), size=min(n_queries, len(keys)), replace=False)]
    sa = changed_sets(a_ch.merge(keys, on=["patient", "target"]))
    sb = changed_sets(b_ch.merge(keys, on=["patient", "target"]))
    pool = np.array(sorted(set(a_ch["gene"]) | set(b_ch["gene"])))
    genes = sorted(set().union(*sa.to_numpy(), *sb.to_numpy()) | set(pool))
    zz = lc[genes].to_numpy(float)
    zz = (zz - zz.mean(0)) / zz.std(0)
    R = np.abs(zz.T @ zz / len(zz))
    pos = {g: i for i, g in enumerate(genes)}
    obs, rnd = [], []
    for key in sa.index.intersection(sb.index):
        only_a, only_b = sorted(sa[key] - sb[key]), sorted(sb[key] - sa[key])
        if not only_a or not only_b:
            continue
        ia, ib = [pos[g] for g in only_a], [pos[g] for g in only_b]
        ir = [pos[g] for g in rng.choice(pool[~np.isin(pool, only_a)], size=len(ib),
                                         replace=False)]
        obs.append(np.median(R[np.ix_(ia, ib)].max(1)))
        rnd.append(np.median(R[np.ix_(ia, ir)].max(1)))
    obs, rnd = np.array(obs), np.array(rnd)
    w = stats.wilcoxon(obs, rnd)
    return {"feature_set": fs, "n_queries": len(obs), "median_max_abs_r_differing_genes":
            float(np.median(obs)), "median_max_abs_r_random_genes": float(np.median(rnd)),
            "share_queries_obs_gt_random": float((obs > rnd).mean()),
            "wilcoxon_p": float(w.pvalue)}


# ---------------------------------------------------------------- patient-level cost

def patient_costs(summ: pd.DataFrame, frac: float = C.BORDERLINE_FRAC) -> pd.DataFrame:
    """Per tumour: cost = minimum L1 over its usable targets (cheapest exit from its own
    subtype), the cheapest target, OOF prediction and borderline groups.

    group_overall: 'model_borderline' (OOF model already predicts another subtype),
    'low_cost' (lowest `frac` of cost among correctly classified tumours), 'other'.
    group_within: same but the low-cost cut-off is taken within each PAM50 subtype."""
    q = usable(summ)
    idx = q.groupby("patient")["l1"].idxmin()
    pc = q.loc[idx, ["patient", "source", "target", "l1", "n_changed"]].rename(
        columns={"target": "cheapest_target", "l1": "cost_l1", "n_changed": "cost_n_genes"})
    pred = summ.drop_duplicates("patient").set_index("patient")["orig_pred"]
    pc["oof_pred"] = pred.reindex(pc["patient"]).to_numpy()
    pc["model_borderline"] = pc["oof_pred"] != pc["source"]
    ok = ~pc["model_borderline"]
    cut = pc.loc[ok, "cost_l1"].quantile(frac)
    pc["group_overall"] = np.where(pc["model_borderline"], "model_borderline",
                                   np.where(pc["cost_l1"] <= cut, "low_cost", "other"))
    cut_ws = pc[ok].groupby("source")["cost_l1"].quantile(frac)
    low_ws = pc["cost_l1"] <= cut_ws.reindex(pc["source"]).to_numpy()
    pc["group_within"] = np.where(pc["model_borderline"], "model_borderline",
                                  np.where(low_ws, "low_cost", "other"))
    pc.attrs["cut_overall"] = float(cut)
    return pc.reset_index(drop=True)


def borderline_shifts(oof: pd.DataFrame) -> pd.DataFrame:
    """Counts of tumours the OOF model places in another subtype (source -> predicted)."""
    mis = oof[oof["true"] != oof["pred"]]
    tab = mis.groupby(["model", "feature_set", "true", "pred"]).size().rename("n_tumours")
    tot = oof.groupby(["model", "feature_set", "true"]).size().rename("n_source")
    out = tab.reset_index().merge(tot.reset_index(), on=["model", "feature_set", "true"])
    out["share_of_source"] = out["n_tumours"] / out["n_source"]
    return out.rename(columns={"true": "source", "pred": "oof_pred"})


# ---------------------------------------------------------------- clinical comparison

def _cmh(y: np.ndarray, g: np.ndarray, strata: np.ndarray) -> float:
    """Cochran-Mantel-Haenszel test (2 x 2 x K, no continuity correction); returns p."""
    num, var = 0.0, 0.0
    for s in np.unique(strata):
        m = strata == s
        a = np.sum((g[m] == 1) & (y[m] == 1))
        n1, m1, n = np.sum(g[m] == 1), np.sum(y[m] == 1), m.sum()
        if n < 2:
            continue
        num += a - n1 * m1 / n
        var += n1 * (n - n1) * m1 * (n - m1) / (n ** 2 * (n - 1))
    return float(stats.chi2.sf(num ** 2 / var, 1)) if var > 0 else np.nan


def _age_adjusted_p(age, g, strata) -> float:
    """OLS age ~ group + subtype dummies; p of the group coefficient."""
    X = pd.get_dummies(pd.Series(strata), drop_first=True, dtype=float)
    X.insert(0, "group", g.astype(float))
    X.insert(0, "const", 1.0)
    Xv, yv = X.to_numpy(), np.asarray(age, float)
    beta, *_ = np.linalg.lstsq(Xv, yv, rcond=None)
    res = yv - Xv @ beta
    dof = len(yv) - Xv.shape[1]
    cov = (res @ res / dof) * np.linalg.inv(Xv.T @ Xv)
    t = beta[1] / np.sqrt(cov[1, 1])
    return float(2 * stats.t.sf(abs(t), dof))


def clinical_comparison(pc: pd.DataFrame, clin: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Each borderline group vs 'other': age, stage, ER, PR, HR, HER2 (unadjusted tests and
    tests stratified by PAM50 subtype)."""
    d = pc.set_index("patient").join(clin, how="left")
    d["stage_III_IV"] = d["stage_group"].isin(["III", "IV"]).astype(float).where(
        d["stage_group"].notna())
    rows = []
    for grp in ("low_cost", "model_borderline"):
        sub = d[d[group_col].isin([grp, "other"])]
        g = (sub[group_col] == grp).astype(int).to_numpy()
        base = {"definition": group_col.replace("group_", ""), "group": grp,
                "n_group": int(g.sum()), "n_other": int((g == 0).sum())}
        a = sub["age"].to_numpy(float)
        ok = ~np.isnan(a)
        rows.append({**base, "variable": "age (median)",
                     "value_group": np.median(a[ok & (g == 1)]),
                     "value_other": np.median(a[ok & (g == 0)]),
                     "n_known_group": int((ok & (g == 1)).sum()),
                     "n_known_other": int((ok & (g == 0)).sum()),
                     "test": "Mann-Whitney U",
                     "p": stats.mannwhitneyu(a[ok & (g == 1)], a[ok & (g == 0)]).pvalue,
                     "p_subtype_adjusted": _age_adjusted_p(a[ok], g[ok],
                                                           sub["source"].to_numpy()[ok]),
                     "test_adjusted": "OLS with subtype"})
        st = sub["stage_group"]
        okst = st.notna().to_numpy()
        ct = pd.crosstab(g[okst], st[okst]).reindex(columns=["I", "II", "III", "IV"],
                                                     fill_value=0)
        rows.append({**base, "variable": "stage I/II/III/IV (counts)",
                     "value_group": "/".join(map(str, ct.loc[1])) if 1 in ct.index else "",
                     "value_other": "/".join(map(str, ct.loc[0])),
                     "n_known_group": int((okst & (g == 1)).sum()),
                     "n_known_other": int((okst & (g == 0)).sum()),
                     "test": "chi-square", "p": stats.chi2_contingency(
                         ct.loc[:, ct.sum(0) > 0]).pvalue,
                     "p_subtype_adjusted": np.nan, "test_adjusted": ""})
        for var in ("stage_III_IV", "er", "pr", "hr", "her2"):
            y = sub[var].to_numpy(float)
            ok = ~np.isnan(y)
            t2 = np.array([[np.sum((g[ok] == 1) & (y[ok] == 1)), np.sum((g[ok] == 1) & (y[ok] == 0))],
                           [np.sum((g[ok] == 0) & (y[ok] == 1)), np.sum((g[ok] == 0) & (y[ok] == 0))]])
            rows.append({**base, "variable": f"{var} (% positive)",
                         "value_group": 100 * y[ok & (g == 1)].mean(),
                         "value_other": 100 * y[ok & (g == 0)].mean(),
                         "n_known_group": int((ok & (g == 1)).sum()),
                         "n_known_other": int((ok & (g == 0)).sum()),
                         "test": "Fisher exact", "p": stats.fisher_exact(t2).pvalue,
                         "p_subtype_adjusted": _cmh(y[ok], g[ok], sub["source"].to_numpy()[ok]),
                         "test_adjusted": "CMH by subtype"})
    out = pd.DataFrame(rows)
    out["p_bh"] = stats.false_discovery_control(out["p"].to_numpy(), method="bh")
    adj = out["p_subtype_adjusted"].notna()
    out.loc[adj, "p_subtype_adjusted_bh"] = stats.false_discovery_control(
        out.loc[adj, "p_subtype_adjusted"].to_numpy(), method="bh")
    return out


def subtype_composition(pc: pd.DataFrame, group_col: str) -> pd.DataFrame:
    t = pd.crosstab(pc[group_col], pc["source"]).reindex(columns=CLASSES, fill_value=0)
    t.insert(0, "definition", group_col.replace("group_", ""))
    return t.reset_index().rename(columns={group_col: "group"})


def survival_analysis(pc: pd.DataFrame, clin: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Overall survival, each borderline group vs 'other'. Run only if both groups have
    >= MIN_SURVIVAL_EVENTS deaths. Log-rank (unadjusted) and Cox adjusted for age (per 10 y),
    stage III/IV and PAM50 subtype."""
    from .clinical import cox_ph, logrank_test
    d = pc.set_index("patient").join(clin, how="left")
    d = d[d["os_days"].notna() & (d["os_days"] > 0) & d["os_event"].notna()]
    rows = []
    for grp in ("low_cost", "model_borderline"):
        sub = d[d[group_col].isin([grp, "other"])].copy()
        sub["g"] = (sub[group_col] == grp).astype(float)
        ev_g = int(sub.loc[sub.g == 1, "os_event"].sum())
        ev_o = int(sub.loc[sub.g == 0, "os_event"].sum())
        r = {"definition": group_col.replace("group_", ""), "group": grp,
             "n_group": int((sub.g == 1).sum()), "n_other": int((sub.g == 0).sum()),
             "events_group": ev_g, "events_other": ev_o}
        if min(ev_g, ev_o) < C.MIN_SURVIVAL_EVENTS:
            r["status"] = f"not run: < {C.MIN_SURVIVAL_EVENTS} events in a group"
            rows.append(r)
            continue
        chi, p = logrank_test(sub["os_days"], sub["os_event"], sub["g"])
        r.update({"status": "run", "logrank_chi2": chi, "logrank_p": p})
        cv = sub.dropna(subset=["age", "stage_group"]).copy()
        X = pd.DataFrame({"group": cv["g"], "age_per10": cv["age"] / 10,
                          "stage_III_IV": cv["stage_group"].isin(["III", "IV"]).astype(float)},
                         index=cv.index)
        X = X.join(pd.get_dummies(cv["source"], prefix="sub", drop_first=True, dtype=float))
        X = X.loc[:, X.std() > 0]
        cx = cox_ph(cv["os_days"], cv["os_event"], X)
        r.update({"cox_n": len(cv), "cox_events": int(cv["os_event"].sum()),
                  "cox_hr": cx.loc["group", "hr"], "cox_hr_lo95": cx.loc["group", "hr_lo95"],
                  "cox_hr_hi95": cx.loc["group", "hr_hi95"], "cox_p": cx.loc["group", "p"]})
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Table 1

def table1(met_both: pd.DataFrame) -> pd.DataFrame:
    """Table 1 draft (finalised in Stage 7): classification performance and counterfactual
    metrics per model, feature set and method, on all queries and excluding already-target
    queries."""
    cls = pd.read_csv(C.TABLES / "classification_metrics.csv")
    per = pd.read_csv(C.TABLES / "classification_per_subtype.csv")
    her2 = per[per["subtype"] == "Her2"][["model", "feature_set", "f1"]].rename(
        columns={"f1": "her2_f1"})
    cls = cls[["model", "feature_set", "accuracy", "macro_f1", "brier"]].merge(
        her2, on=["model", "feature_set"])
    m = met_both[["model", "feature_set", "method", "query_set", "n_queries", "n_tumors",
                  "validity", "n_changed_median", "l1_median", "lof_median",
                  "dist_ratio_median"]]
    out = cls.merge(m, on=["model", "feature_set"], how="left")
    note = (f"DiCE on the MLP was run only on a fixed random subset of "
            f"{C.DICE_MLP_PER_SUBTYPE} tumours per subtype "
            f"({C.DICE_MLP_PER_SUBTYPE * len(CLASSES)} tumours); see README.")
    out["footnote"] = np.where((out["model"] == "mlp") & (out["method"] == "dice"), note, "")
    out.loc[out["model"] == "rf", "footnote"] = "No counterfactuals (not differentiable)."
    order = {"sparse": 0, "dice": 1, "nn": 2}
    out = out.sort_values(["model", "feature_set", "method", "query_set"],
                          key=lambda s: s.map(order) if s.name == "method" else s)
    return out.reset_index(drop=True)


# ---------------------------------------------------------------- main

def main() -> None:
    from .clinical import load_clinical
    from .plots import fig3_transition_cost, fig4_top_genes, figs_patient_cost

    counts, samples = load_dataset()
    T = C.TABLES
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    # Stage 3 metrics, both versions + Table 1 draft
    summ_all = pd.read_parquet(T / "cf_summary.parquet")
    met_both = method_metrics_both(summ_all)
    met_both.to_csv(T / "cf_method_metrics_both.csv", index=False)
    t1 = table1(met_both)
    t1.to_csv(T / "cf_method_table.csv", index=False)   # Table 1 is src.summary

    # main LR transition map and cost matrix
    tgs, costs, pcs, lr_runs = [], [], {}, {}
    for fs in C.FEATURE_SETS:
        sm, ch = load_cf("sparse", C.MAIN_CF_MODEL, fs, C.SEED, samples)
        lr_runs[fs] = (sm, ch)
        tgs.append(transition_genes(sm, ch).assign(model=C.MAIN_CF_MODEL, feature_set=fs))
        cm = cost_matrix(sm).assign(model=C.MAIN_CF_MODEL, feature_set=fs, subset="all_usable")
        cm_cc = cost_matrix(sm[sm["correctly_classified"]]).assign(
            model=C.MAIN_CF_MODEL, feature_set=fs, subset="correctly_classified_only")
        costs += [cm, cm_cc]
        pcs[fs] = patient_costs(sm).assign(feature_set=fs)
    tg = pd.concat(tgs, ignore_index=True)
    front = ["model", "feature_set"]
    tg = tg[front + [c for c in tg.columns if c not in front]]
    tg.to_csv(T / "transition_genes.csv", index=False)
    cost = pd.concat(costs, ignore_index=True)
    cost = cost[front + ["subset"] + [c for c in cost.columns if c not in front + ["subset"]]]

    # MLP: seed-42 cost (robustness) and consensus genes
    mlp_cost, cons_tg, overlap, cons_info = [], [], [], []
    for fs in C.FEATURE_SETS:
        sm42, cons, runs = mlp_consensus(fs, samples)
        mlp_cost.append(cost_matrix(runs[C.SEED][0]).assign(
            model="mlp", feature_set=fs, subset="all_usable"))
        ctg = transition_genes(sm42, cons, thr=0.0).assign(model="mlp_consensus",
                                                            feature_set=fs)
        cons_tg.append(ctg)
        lr_sm, lr_ch = lr_runs[fs]
        lr_sets = changed_sets(lr_ch.merge(usable(lr_sm)[["patient", "target"]],
                                           on=["patient", "target"]))
        cons_sets = cons.groupby(["patient", "target"])["gene"].agg(frozenset)
        lr_tg = tg[tg["feature_set"] == fs]
        ov = lr_mlp_overlap(lr_tg, ctg).assign(feature_set=fs)
        pq = pairwise_jaccard(lr_sets, cons_sets).rename("j").reset_index()
        pq["source"] = samples["subtype"].reindex(pq["patient"]).to_numpy()
        ov["per_query_jaccard_mean"] = ov.apply(
            lambda r: pq[(pq.source == r.source) & (pq.target == r.target)]["j"].mean(), axis=1)
        overlap.append(ov)
        size = cons.groupby(["patient", "target"]).size().reindex(
            pd.MultiIndex.from_frame(sm42[["patient", "target"]]), fill_value=0)
        cons_info.append({"feature_set": fs, "n_common_queries": len(sm42),
                          "consensus_rule": f">= {math.ceil(C.MLP_CONSENSUS_FRAC * 3 - 1e-9)}"
                                            f" of {len(C.STABILITY_SEEDS)} seeds",
                          "consensus_genes_per_query_median": float(size.median()),
                          "share_queries_empty_consensus": float((size == 0).mean()),
                          "lr_genes_per_query_median": float(usable(lr_sm)["n_changed"].median()),
                          "per_query_jaccard_lr_vs_consensus_mean": float(pq["j"].mean())})
    cost = pd.concat([cost] + mlp_cost, ignore_index=True)
    cost.to_csv(T / "transition_cost_matrix.csv", index=False)
    cons_tg = pd.concat(cons_tg, ignore_index=True)
    cons_tg = cons_tg[front + [c for c in cons_tg.columns if c not in front]]
    cons_tg.to_csv(T / "transition_genes_mlp_consensus.csv", index=False)
    overlap = pd.concat(overlap, ignore_index=True)
    overlap.to_csv(T / "lr_vs_mlp_consensus_overlap.csv", index=False)
    cons_info = pd.DataFrame(cons_info)

    # MLP instability as a finding: population-level vs tumour-level stability, substitution
    lc = log_cpm(counts)
    stab = pd.concat([pair_level_seed_stability(m, fs, samples)
                      for m in C.CF_MODELS for fs in C.FEATURE_SETS], ignore_index=True)
    stab.to_csv(T / "seed_stability_pair_level.csv", index=False)
    subst = pd.DataFrame([substitution_check(fs, samples, lc) for fs in C.FEATURE_SETS])
    cons_info = cons_info.merge(subst, on="feature_set")
    cons_info.to_csv(T / "mlp_consensus_summary.csv", index=False)

    # borderline tumours
    oof = pd.read_csv(T / "oof_predictions.csv")
    oof = oof[oof["model"].isin(C.CF_MODELS) & (oof["seed"] == C.SEED)]
    shifts = borderline_shifts(oof)
    shifts.to_csv(T / "borderline_shift_counts.csv", index=False)
    pc = pd.concat(pcs.values(), ignore_index=True)
    pc.to_csv(T / "patient_transition_cost.csv", index=False)
    mb = pc[pc["model_borderline"]][["feature_set", "patient", "source", "oof_pred",
                                     "cost_l1", "cheapest_target"]]
    p = oof[oof["model"] == C.MAIN_CF_MODEL].set_index(["feature_set", "patient"])
    mb = mb.join(p[[f"p_{c}" for c in CLASSES]], on=["feature_set", "patient"])
    mb.to_csv(T / "borderline_tumours.csv", index=False)

    # clinical comparison and survival
    clin = load_clinical()
    comps, comp_sub, survs = [], [], []
    for fs in C.FEATURE_SETS:
        for gc in ("group_overall", "group_within"):
            comps.append(clinical_comparison(pcs[fs], clin, gc).assign(feature_set=fs))
            comp_sub.append(subtype_composition(pcs[fs], gc).assign(feature_set=fs))
            survs.append(survival_analysis(pcs[fs], clin, gc).assign(feature_set=fs))
    comp = pd.concat(comps, ignore_index=True)
    comp.to_csv(T / "borderline_clinical_comparison.csv", index=False)
    pd.concat(comp_sub, ignore_index=True).to_csv(T / "borderline_subtype_composition.csv",
                                                  index=False)
    surv = pd.concat(survs, ignore_index=True)
    surv.to_csv(T / "borderline_survival.csv", index=False)

    # figures
    fig3_transition_cost(cost)
    for fs in C.FEATURE_SETS:
        fig4_top_genes(tg[tg["feature_set"] == fs], fs)
    figs_patient_cost(pc)

    print(met_both[["method", "model", "feature_set", "query_set", "n_queries", "validity",
                    "n_changed_median", "l1_median"]].to_string())
    print(cost.to_string())
    print(overlap.to_string())
    print(cons_info.T.to_string())
    print(stab.groupby(["model", "feature_set"])[["jaccard_top50",
                                                   "per_query_jaccard_mean"]].mean())
    print(shifts.to_string())
    print(pd.concat(comp_sub).to_string())
    print(comp.to_string())
    print(surv.to_string())


if __name__ == "__main__":
    main()
