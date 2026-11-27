import numpy as np
import pandas as pd
import torch

from src import config as C
from src.models import (FoldPreprocessor, LogCPMClassifier, MLP, Standardize,
                        balanced_weights, expected_calibration_error, make_folds,
                        multiclass_brier, one_se_choice)


def _toy_logcpm(n=60, g=30, seed=0):
    rng = np.random.default_rng(seed)
    cols = [f"G{i}" for i in range(g - 2)] + ["ESR1", "ERBB2"]   # two PAM50 genes
    return pd.DataFrame(rng.normal(5, 1, (n, g)) * rng.uniform(0.2, 2, g), columns=cols)


def test_folds_stratified_and_disjoint():
    y = pd.Series(["a"] * 50 + ["b"] * 20 + ["c"] * 10)
    f = make_folds(y)
    assert set(f) == set(range(C.N_FOLDS))
    for k in range(C.N_FOLDS):
        counts = y[f == k].value_counts()
        assert counts["a"] == 10 and counts["b"] == 4 and counts["c"] == 2


def test_preprocessor_uses_training_rows_only():
    x = _toy_logcpm()
    p1 = FoldPreprocessor("A", n_top=10).fit(x.iloc[:40])
    x2 = x.copy()
    x2.iloc[40:] = x2.iloc[40:] * 100      # perturb test rows only
    p2 = FoldPreprocessor("A", n_top=10).fit(x2.iloc[:40])
    assert p1.genes == p2.genes
    np.testing.assert_allclose(p1.mean, p2.mean)


def test_feature_set_b_excludes_pam50():
    x = _toy_logcpm()
    pre = FoldPreprocessor("B", n_top=100).fit(x)
    assert not set(pre.genes) & set(C.PAM50_GENES)
    assert len(pre.genes) == x.shape[1] - 2


def test_torch_classifier_is_differentiable_in_logcpm_space():
    pre = FoldPreprocessor("A", n_top=10).fit(_toy_logcpm())
    clf = LogCPMClassifier(Standardize(pre.mean, pre.std), MLP(10)).eval()
    x = torch.tensor(_toy_logcpm()[pre.genes].to_numpy()[:3], dtype=torch.float32,
                     requires_grad=True)
    torch.softmax(clf(x), 1)[:, 0].sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_balanced_weights_match_sklearn_formula():
    y = np.array([0] * 6 + [1] * 3 + [2] * 1 + [3] * 2)
    w = balanced_weights(y)
    np.testing.assert_allclose(w, 12 / (4 * np.array([6, 3, 1, 2])))


def test_one_se_picks_sparsest_within_one_se():
    # columns = C ascending; best mean is the last column, the 2nd is within 1 SE
    scores = np.array([[0.80, 0.89, 0.91, 0.91],
                       [0.82, 0.91, 0.92, 0.93],
                       [0.81, 0.90, 0.92, 0.92]])
    best, chosen = one_se_choice(scores)
    assert best == 3
    # SE of best = 0.01/sqrt(3) = 0.00577 -> threshold 0.9142; col 2 mean 0.9167 passes,
    # col 1 mean 0.90 does not
    assert chosen == 2


def test_brier_and_ece_bounds():
    y = np.array([0, 1])
    perfect = np.eye(4)[y]
    assert multiclass_brier(perfect, perfect) == 0
    assert expected_calibration_error(y, perfect) == 0
    assert multiclass_brier(perfect, np.eye(4)[[1, 0]]) == 2
