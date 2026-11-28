import numpy as np
import pandas as pd

from src.de_compare import (_permute_within, compare_pair, de_baseline, de_for_transition,
                            de_top, stratified_perm_p)


def _toy_expression():
    rng = np.random.default_rng(0)
    idx = [f"p{i}" for i in range(80)]
    sub = pd.Series(["LumA"] * 20 + ["LumB"] * 20 + ["Her2"] * 20 + ["Basal"] * 20, index=idx)
    lc = pd.DataFrame(rng.normal(5, 1, (80, 4)), index=idx, columns=["up", "down", "flat", "x"])
    lc.loc[sub == "Basal", "up"] += 3
    lc.loc[sub == "Basal", "down"] -= 2
    return lc, sub


def test_de_orientation_and_ranking():
    lc, sub = _toy_expression()
    de = de_baseline(lc, sub)
    d = de_for_transition(de, "LumA", "Basal").set_index("gene")
    assert d.loc["up", "log2fc"] > 2.5 and d.loc["down", "log2fc"] < -1.5
    assert d.loc["up", "sig"] and not d.loc["flat", "sig"]
    assert d.loc["up", "de_rank"] == 1 and d.loc["down", "de_rank"] == 2
    rev = de_for_transition(de, "Basal", "LumA").set_index("gene")
    assert np.isclose(rev.loc["up", "log2fc"], -d.loc["up", "log2fc"])
    assert de_top(de_for_transition(de, "LumA", "Basal", universe={"down", "flat"})) == ["down"]


def test_compare_pair_metrics():
    lc, sub = _toy_expression()
    d = de_for_transition(de_baseline(lc, sub), "LumA", "Basal")
    cf = pd.DataFrame({"rank": [1, 2], "gene": ["up", "flat"], "freq": [0.9, 0.4],
                       "median_change": [2.0, 1.0]})
    r = compare_pair(cf, d)
    assert r["n_overlap"] == 1 and r["n_de_top"] == 2
    assert np.isclose(r["jaccard"], 1 / 3)
    assert r["share_cf_de_significant"] == 0.5
    assert r["direction_concordance"] == 1.0


def test_stratified_permutation_null_and_signal():
    rng = np.random.default_rng(1)
    n = 300
    strata = np.repeat([0, 1, 2], n // 3)
    g = rng.integers(0, 2, n)
    G = _permute_within(g, strata, 2000, rng)
    assert all((G[:, strata == k].sum(1) == g[strata == k].sum()).all() for k in range(3))
    y_null = rng.integers(0, 2, n)
    assert stratified_perm_p(y_null, G, g, strata) > 0.01
    y_sig = np.where(g == 1, rng.random(n) < 0.8, rng.random(n) < 0.2).astype(int)
    assert stratified_perm_p(y_sig, G, g, strata) < 0.001


def test_stratified_permutation_removes_confounding_by_stratum():
    # selection and group both depend only on the stratum -> no within-stratum association
    rng = np.random.default_rng(2)
    strata = np.repeat([0, 1], 200)
    g = np.where(strata == 1, rng.random(400) < 0.8, rng.random(400) < 0.2).astype(int)
    y = np.where(strata == 1, rng.random(400) < 0.9, rng.random(400) < 0.1).astype(int)
    G = _permute_within(g, strata, 2000, rng)
    assert stratified_perm_p(y, G, g, strata) > 0.01
