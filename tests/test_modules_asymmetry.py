import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from src.asymmetry import balanced_subsample, bootstrap_asymmetry
from src.modules import consensus_modules, module_compare, spearman_matrix, to_modules


def _block_data(seed=0, n=300):
    """Two modules: g0-g3 (g3 anti-correlated with g0-g2) and g4-g6; g7 noise."""
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=n), rng.normal(size=n)
    cols = [a, a, a, -a, b, b, b]
    X = np.column_stack([c + 0.3 * rng.normal(size=n) for c in cols] + [rng.normal(size=n)])
    return X, [f"g{i}" for i in range(8)]


def _fold_info(X, genes):
    R = spearman_matrix(X)
    D = 1 - np.abs(R)
    np.fill_diagonal(D, 0)
    return {"genes": np.array(genes), "R": R, "Z": linkage(squareform(D, checks=False), "average")}


def test_consensus_modules_recover_blocks_and_signs():
    X, genes = _block_data()
    folds = [_fold_info(X[i::2], genes) for i in range(2)]
    m = consensus_modules(folds, h=0.5)[0].set_index("gene")
    assert len({m.loc[g, "module"] for g in ["g0", "g1", "g2", "g3"]}) == 1
    assert len({m.loc[g, "module"] for g in ["g4", "g5", "g6"]}) == 1
    assert m.loc["g0", "module"] != m.loc["g4", "module"]
    assert m.loc["g7", "module_size"] == 1
    assert m.loc["g3", "sign_vs_hub"] == -m.loc["g0", "sign_vs_hub"]


def test_module_direction_uses_sign_vs_hub():
    mods = pd.DataFrame({"gene": ["a", "b", "c"], "module": ["M1", "M1", "M2"],
                         "sign_vs_hub": [1.0, -1.0, 1.0]})
    # 'a' up and its anti-correlated partner 'b' down -> same module direction
    s1 = to_modules(["a"], [1.0], None, mods)
    s2 = to_modules(["b"], [-1.0], None, mods)
    r = module_compare(s1, s2)
    assert r["jaccard"] == 1.0 and r["direction_concordance"] == 1.0
    assert module_compare(s1, to_modules(["c"], [1.0], None, mods))["jaccard"] == 0.0


def test_balanced_subsample_equal_classes():
    y = np.array([0] * 50 + [1] * 10 + [2] * 30)
    idx = balanced_subsample(y, np.random.default_rng(0))
    assert np.bincount(y[idx]).tolist() == [10, 10, 10]
    assert len(set(idx)) == 30


def test_bootstrap_asymmetry_detects_ratio():
    rng = np.random.default_rng(0)
    df = pd.concat([
        pd.DataFrame({"source": "LumA", "target": "Basal", "l1": rng.normal(50, 5, 300)}),
        pd.DataFrame({"source": "Basal", "target": "LumA", "l1": rng.normal(75, 5, 150)})])
    rows = []
    for a in ["LumA", "LumB", "Her2", "Basal"]:      # fill the other pairs with symmetric noise
        for b in ["LumA", "LumB", "Her2", "Basal"]:
            if a != b and {a, b} != {"LumA", "Basal"}:
                rows.append(pd.DataFrame({"source": a, "target": b, "l1": rng.normal(40, 5, 50)}))
    df = pd.concat([df] + rows, ignore_index=True)
    bt = bootstrap_asymmetry(df, "l1", n_boot=500).set_index(["a", "b"])
    r = bt.loc[("LumA", "Basal")]
    assert 1.4 < r["ratio_b_to_a_over_a_to_b"] < 1.6 and r["ratio_lo95"] > 1.3
    s = bt.loc[("LumA", "LumB")]
    assert s["ratio_lo95"] < 1 < s["ratio_hi95"]
