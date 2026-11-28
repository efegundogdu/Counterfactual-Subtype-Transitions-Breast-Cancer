import numpy as np
import pandas as pd
import pytest

from src.clinical import cox_ph, logrank_test, stage_group
from src.transitions import (_cmh, consensus_changes, cost_matrix, patient_costs,
                             transition_genes)


def _summ():
    """3 tumours; p2 is misclassified (OOF predicts LumB = one of its targets)."""
    rows = []
    spec = {"p1": ("LumA", "LumA", {"LumB": 10, "Her2": 30, "Basal": 50}),
            "p2": ("LumA", "LumB", {"LumB": 0, "Her2": 20, "Basal": 40}),
            "p3": ("LumA", "LumA", {"LumB": 2, "Her2": 25, "Basal": 45})}
    for p, (src, pred, costs) in spec.items():
        for t, l1 in costs.items():
            rows.append({"patient": p, "source": src, "orig_pred": pred, "target": t,
                         "valid": True, "l1": float(l1), "n_changed": l1 / 5})
    s = pd.DataFrame(rows)
    s["already_target"] = s["orig_pred"] == s["target"]
    s["correctly_classified"] = s["orig_pred"] == s["source"]
    return s


def test_already_target_excluded_from_cost_matrix_and_map():
    s = _summ()
    cm = cost_matrix(s).set_index(["source", "target"])
    assert cm.loc[("LumA", "LumB"), "n_queries"] == 2          # p2 -> LumB excluded
    assert cm.loc[("LumA", "LumB"), "n_excluded_already_target"] == 1
    assert cm.loc[("LumA", "LumB"), "l1_median"] == 6.0
    ch = pd.DataFrame({"patient": ["p1", "p2", "p3", "p3"], "target": ["LumB"] * 4,
                       "gene": ["g1", "g1", "g1", "g2"], "change": [1.0, 5.0, -2.0, 0.05]})
    tg = transition_genes(s, ch).set_index("gene")
    assert tg.loc["g1", "n_queries"] == 2 and tg.loc["g1", "n_selected"] == 2
    assert tg.loc["g1", "freq"] == 1.0
    assert "g2" not in tg.index                                  # below 0.1 threshold


def test_patient_costs_groups():
    pc = patient_costs(_summ(), frac=0.5).set_index("patient")
    assert pc.loc["p2", "group_overall"] == "model_borderline"
    assert pc.loc["p2", "cost_l1"] == 20.0 and pc.loc["p2", "cheapest_target"] == "Her2"
    assert pc.loc["p3", "group_overall"] == "low_cost"           # cost 2 <= median(2, 10)
    assert pc.loc["p1", "group_overall"] == "other"


def test_consensus_needs_two_of_three_seeds():
    k = {"patient": "p", "target": "LumB"}
    parts = [pd.DataFrame([{**k, "gene": "a", "change": 1.0}, {**k, "gene": "b", "change": 2.0}]),
             pd.DataFrame([{**k, "gene": "a", "change": 3.0}]),
             pd.DataFrame([{**k, "gene": "c", "change": 1.0}])]
    c = consensus_changes(parts, need=2).set_index("gene")
    assert list(c.index) == ["a"]
    assert c.loc["a", "change"] == 2.0 and c.loc["a", "n_seeds"] == 2


def test_stage_group():
    s = pd.Series(["Stage IIA", "Stage IV", "Stage X", "Stage 0", None, "Stage IIIC", "Stage I"])
    out = stage_group(s).tolist()
    assert out[:2] == ["II", "IV"] and out[5:] == ["III", "I"]
    assert all(pd.isna(v) for v in out[2:5])


def test_logrank_null_and_separated():
    rng = np.random.default_rng(0)
    t = rng.exponential(10, 400)
    e = np.ones(400)
    g = np.r_[np.zeros(200), np.ones(200)]
    assert logrank_test(t, e, g)[1] > 0.01
    t2 = np.where(g == 1, t / 4, t)
    assert logrank_test(t2, e, g)[1] < 1e-6


def test_cox_recovers_hazard_ratio():
    rng = np.random.default_rng(1)
    x = rng.integers(0, 2, 3000).astype(float)
    t = rng.exponential(1 / np.exp(np.log(2.0) * x))        # true HR = 2
    res = cox_ph(t, np.ones_like(t), pd.DataFrame({"x": x}))
    assert res.loc["x", "hr"] == pytest.approx(2.0, rel=0.1)


def test_cmh_no_association_within_strata():
    # association only through strata (Simpson setup) -> CMH not significant
    y = np.r_[np.ones(90), np.zeros(10), np.ones(10), np.zeros(90)]
    g = np.r_[np.ones(45), np.zeros(45), np.ones(5), np.zeros(5),
              np.ones(5), np.zeros(5), np.ones(45), np.zeros(45)]
    strata = np.r_[np.zeros(100), np.ones(100)]
    assert _cmh(y, g, strata) > 0.5
