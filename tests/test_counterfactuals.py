import numpy as np
import pandas as pd
import torch
from torch import nn

from src.counterfactuals import (SparseCFConfig, changed_sets, delta_bounds, jaccard,
                                 nearest_real_neighbor, pairwise_jaccard, prox_l1_box,
                                 sparse_counterfactuals)


def _linear_clf(n_genes=20, informative=(0, 1, 2), seed=0):
    """4-class linear model where only a few genes matter."""
    torch.manual_seed(seed)
    lin = nn.Linear(n_genes, 4)
    with torch.no_grad():
        lin.weight.zero_()
        lin.bias.zero_()
        for c, g in enumerate(informative):
            lin.weight[c + 1, g] = 2.0
        lin.bias[0] = 3.0           # class 0 is the default prediction
    return lin.eval()


def test_prox_soft_threshold_and_clip():
    v = torch.tensor([[1.0, -1.0, 0.05, 5.0]])
    lo = torch.tensor([[-2.0, -0.5, -1.0, -1.0]])
    hi = torch.tensor([[2.0, 2.0, 1.0, 3.0]])
    out = prox_l1_box(v, 0.1, lo, hi)
    torch.testing.assert_close(out, torch.tensor([[0.9, -0.5, 0.0, 3.0]]))


def test_delta_bounds_keep_zero_feasible():
    x = np.array([0.0, 5.0, 10.0])
    p01, p99 = np.array([1.0, 1.0, 1.0]), np.array([8.0, 8.0, 8.0])
    lo, hi = delta_bounds(x, p01, p99)
    assert (lo <= 0).all() and (hi >= 0).all()
    np.testing.assert_allclose(x + lo, [0.0, 1.0, 1.0])
    np.testing.assert_allclose(x + hi, [8.0, 8.0, 10.0])


def test_sparse_cf_valid_sparse_and_in_bounds():
    g = 20
    clf = _linear_clf(g)
    x = np.zeros((3, g), dtype=np.float32)
    targets = np.array([1, 2, 3])
    p01, p99 = np.full(g, -5.0), np.full(g, 5.0)
    r = sparse_counterfactuals(clf, x, targets, p01, p99,
                               SparseCFConfig(n_steps=800, n_rounds=8, lambda_init=1.0))
    assert r["valid"].all()
    assert (r["p_target"] >= 0.5).all()
    xcf = x + r["delta"]
    assert (xcf >= p01 - 1e-6).all() and (xcf <= p99 + 1e-6).all()
    for i, t in enumerate(targets):
        moved = np.flatnonzero(np.abs(r["delta"][i]) > 0.1)
        assert list(moved) == [t - 1]            # only the one informative gene moves


def test_sparse_cf_reports_invalid_when_bounds_too_tight():
    g = 20
    clf = _linear_clf(g)
    x = np.zeros((1, g), dtype=np.float32)
    r = sparse_counterfactuals(clf, x, np.array([1]), np.full(g, -0.1), np.full(g, 0.1),
                               SparseCFConfig(n_steps=200, n_rounds=4, lambda_init=1.0))
    assert not r["valid"][0]
    assert np.isnan(r["l1"][0])


def test_sparse_cf_zero_change_when_already_target():
    g = 20
    clf = _linear_clf(g)
    x = np.zeros((1, g), dtype=np.float32)
    r = sparse_counterfactuals(clf, x, np.array([0]), np.full(g, -5.0), np.full(g, 5.0),
                               SparseCFConfig(n_steps=50, n_rounds=2))
    assert r["already_target"][0] and r["valid"][0]
    assert np.abs(r["delta"][0]).sum() == 0


def test_nearest_real_neighbor_requires_label_and_prediction():
    ref = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 5.0]])
    label = np.array([1, 1, 1])
    pred = np.array([0, 1, 1])                   # closest one is mispredicted
    ids, prof = nearest_real_neighbor(np.array([[0.0, 0.0]]), np.array([1]), ref, label, pred,
                                      np.array(["a", "b", "c"]))
    assert ids[0] == "b"
    np.testing.assert_allclose(prof[0], [1.0, 0.0])


def test_jaccard_and_changed_sets():
    ch = pd.DataFrame({"patient": ["p", "p", "p", "q"], "target": ["A", "A", "A", "A"],
                       "gene": ["g1", "g2", "g3", "g1"], "change": [0.5, -0.2, 0.05, 1.0]})
    s = changed_sets(ch)
    assert s[("p", "A")] == frozenset({"g1", "g2"})       # g3 below 0.1 threshold
    assert jaccard(frozenset({"a", "b"}), frozenset({"b", "c"})) == 1 / 3
    j = pairwise_jaccard(s, s)
    assert (j == 1).all()
