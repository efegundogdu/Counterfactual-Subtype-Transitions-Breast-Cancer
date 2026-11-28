import numpy as np
import pandas as pd

from src.robust import CLAIMS, evaluate


def _df(M, n=60, noise=1.0, seed=0):
    """Per-query table whose directional medians are ~M."""
    rng = np.random.default_rng(seed)
    cls = ["LumA", "LumB", "Her2", "Basal"]
    rows = []
    for i, s in enumerate(cls):
        for p in range(n):
            for j, t in enumerate(cls):
                if i != j:
                    rows.append({"patient": f"{s}{p}", "source": s, "target": t,
                                 "l1": M[i][j] + noise * rng.normal()})
    return pd.DataFrame(rows)


# LumA, LumB, Her2, Basal
M = [[0, 20, 40, 55],
     [12, 0, 28, 50],
     [38, 27, 0, 37],
     [75, 65, 36, 0]]


def test_claims_on_clear_matrix():
    e = evaluate(_df(M), n_boot=200).set_index("claim")
    holds = {c for c in e.index if e.loc[c, "verdict"] == "holds"}
    assert "LumA <-> LumB is the cheapest pair" in holds
    assert "Basal is the most distant subtype (mean pair cost)" in holds
    assert "Basal's cheapest exit is HER2-E" in holds
    assert "Asymmetry: Basal -> LumA costs more than LumA -> Basal" in holds
    assert len(e) == len(CLAIMS)


def test_reversed_and_uncertain():
    M2 = [row[:] for row in M]
    M2[3][0] = 40                         # Basal -> LumA now cheaper than LumA -> Basal
    M2[1][0] = M2[0][1] = 20              # luminal pair symmetric -> asymmetry uncertain
    e = evaluate(_df(M2, noise=3.0), n_boot=300).set_index("claim")
    assert e.loc["Asymmetry: Basal -> LumA costs more than LumA -> Basal", "verdict"] == "reversed"
    assert e.loc["Asymmetry: LumB -> LumA costs less than LumA -> LumB", "verdict"] == "uncertain"
