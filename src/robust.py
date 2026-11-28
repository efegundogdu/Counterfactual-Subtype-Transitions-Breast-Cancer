"""Which transition-cost orderings are robust? (TCGA and METABRIC; Stage 6)

Measures (per dataset and feature set):
  * balanced LR   - MAIN analysis from Stage 6 on: LR retrained on equal numbers per subtype
                    (median over 5 subsamples per query);
  * original LR   - sensitivity: LR trained on the natural (LumA-dominated) subtype mix;
  * model-free    - L1 distance to the nearest real training tumour of the target subtype,
                    target pool subsampled to the smallest subtype (size-matched).
For each ordinal claim (e.g. "LumA <-> LumB is the cheapest pair") the support is the share
of bootstrap resamples (tumours resampled within subtype; each tumour keeps all its targets)
in which the claim holds. Verdict: holds (support >= 0.95), reversed (<= 0.05), else
uncertain. A claim is "robust" if it holds under every measure in both datasets.

Reads asymmetry_per_query.csv.gz of each dataset (written by src.asymmetry).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

CLASSES = list(C.SUBTYPES)
IDX = {c: i for i, c in enumerate(CLASSES)}
MEASURES = {
    "LR, balanced training (median of 5 subsamples)": "balanced LR (main)",
    "LR (main, class-weighted)": "original LR (sensitivity)",
    "Nearest real tumour, size-matched pool": "model-free distance",
}
MEASURE_ORDER = list(MEASURES.values())


def _pair(M, a, b):
    return (M[IDX[a], IDX[b]] + M[IDX[b], IDX[a]]) / 2


def _pairs_all(M):
    return {(a, b): _pair(M, a, b) for i, a in enumerate(CLASSES) for b in CLASSES[i + 1:]}


def _exit(M, s):
    row = M[IDX[s]].copy()
    row[IDX[s]] = np.inf
    return CLASSES[int(np.nanargmin(row))]


def _mean_dist(M, s):
    return np.mean([_pair(M, s, t) for t in CLASSES if t != s])


CLAIMS = [
    ("LumA <-> LumB is the cheapest pair",
     lambda M: min(_pairs_all(M), key=_pairs_all(M).get) == ("LumA", "LumB")),
    ("Each luminal subtype's cheapest exit is the other luminal subtype",
     lambda M: _exit(M, "LumA") == "LumB" and _exit(M, "LumB") == "LumA"),
    ("Basal is the most distant subtype (mean pair cost)",
     lambda M: max(CLASSES, key=lambda s: _mean_dist(M, s)) == "Basal"),
    ("Basal <-> LumA is the most expensive pair",
     lambda M: max(_pairs_all(M), key=_pairs_all(M).get) == ("LumA", "Basal")),
    ("Basal's cheapest exit is HER2-E", lambda M: _exit(M, "Basal") == "Her2"),
    ("HER2-E is closer to Basal than either luminal subtype is",
     lambda M: _pair(M, "Her2", "Basal") < min(_pair(M, "LumA", "Basal"),
                                               _pair(M, "LumB", "Basal"))),
    ("LumB is closer to Basal than LumA is",
     lambda M: _pair(M, "LumB", "Basal") < _pair(M, "LumA", "Basal")),
    ("HER2-E's cheapest exit is LumB", lambda M: _exit(M, "Her2") == "LumB"),
    ("From each luminal subtype, Basal costs more than HER2-E",
     lambda M: all(M[IDX[s], IDX["Basal"]] > M[IDX[s], IDX["Her2"]] for s in ("LumA", "LumB"))),
    ("Asymmetry: Basal -> LumA costs more than LumA -> Basal",
     lambda M: M[IDX["Basal"], IDX["LumA"]] > M[IDX["LumA"], IDX["Basal"]]),
    ("Asymmetry: Basal -> LumB costs more than LumB -> Basal",
     lambda M: M[IDX["Basal"], IDX["LumB"]] > M[IDX["LumB"], IDX["Basal"]]),
    ("Asymmetry: LumB -> LumA costs less than LumA -> LumB",
     lambda M: M[IDX["LumB"], IDX["LumA"]] < M[IDX["LumA"], IDX["LumB"]]),
]


def per_source_arrays(df: pd.DataFrame) -> dict:
    """source -> (n_patients x 4) array of values (NaN for own subtype / unusable query)."""
    out = {}
    for s, g in df.groupby("source"):
        w = g.pivot_table(index="patient", columns="target", values="l1", aggfunc="median")
        out[s] = w.reindex(columns=CLASSES).to_numpy(float)
    return out


def median_matrix(arrs: dict, idx: dict | None = None) -> np.ndarray:
    M = np.full((4, 4), np.nan)
    for s, A in arrs.items():
        a = A if idx is None else A[idx[s]]
        M[IDX[s]] = np.nanmedian(a, axis=0)
    return M


def evaluate(df: pd.DataFrame, n_boot: int = C.ASYM_N_BOOT, seed: int = C.SEED) -> pd.DataFrame:
    arrs = per_source_arrays(df)
    M0 = median_matrix(arrs)
    rng = np.random.default_rng(seed)
    hits = np.zeros(len(CLAIMS))
    for _ in range(n_boot):
        idx = {s: rng.integers(0, len(A), len(A)) for s, A in arrs.items()}
        M = median_matrix(arrs, idx)
        hits += [bool(f(M)) for _, f in CLAIMS]
    sup = hits / n_boot
    return pd.DataFrame({"claim": [c for c, _ in CLAIMS],
                         "holds_point_estimate": [bool(f(M0)) for _, f in CLAIMS],
                         "bootstrap_support": sup,
                         "verdict": np.where(sup >= 0.95, "holds",
                                             np.where(sup <= 0.05, "reversed", "uncertain"))})


def load_per_query(dataset: str) -> pd.DataFrame:
    base = C.ROOT / "results" / ("" if dataset == "tcga" else "metabric") / "tables"
    p = base / "asymmetry_per_query.csv.gz"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing - run src.asymmetry for {dataset}")
    return pd.read_csv(p)


def matrices_table(datasets=("tcga", "metabric")) -> pd.DataFrame:
    rows = []
    for ds in datasets:
        pq = load_per_query(ds)
        for (fs, meas), g in pq.groupby(["feature_set", "measure"]):
            if meas not in MEASURES:
                continue
            M = median_matrix(per_source_arrays(g))
            for s in CLASSES:
                for t in CLASSES:
                    if s != t:
                        rows.append({"dataset": ds, "feature_set": fs, "measure": MEASURES[meas],
                                     "source": s, "target": t, "median_cost": M[IDX[s], IDX[t]]})
    return pd.DataFrame(rows)


def main(datasets=("tcga", "metabric")) -> None:
    from .plots import fig_cost_matrices_measures, fig_robust_orderings

    out = []
    for ds in datasets:
        pq = load_per_query(ds)
        for (fs, meas), g in pq.groupby(["feature_set", "measure"]):
            if meas in MEASURES:
                out.append(evaluate(g).assign(dataset=ds, feature_set=fs,
                                              measure=MEASURES[meas]))
    res = pd.concat(out, ignore_index=True)
    T = C.ROOT / "results" / "tables"
    res.to_csv(T / "robust_orderings_long.csv", index=False)
    wide = res.pivot_table(index="claim", columns=["feature_set", "dataset", "measure"],
                           values="bootstrap_support", sort=False)
    summ = []
    for claim, g in res.groupby("claim", sort=False):
        r = {"claim": claim}
        for fs in C.FEATURE_SETS:
            gg = g[g.feature_set == fs]
            for ds in datasets:
                for m in MEASURE_ORDER:
                    x = gg[(gg.dataset == ds) & (gg.measure == m)]
                    r[f"{fs}|{ds}|{m}"] = (f"{x['verdict'].iloc[0]} ({x['bootstrap_support'].iloc[0]:.2f})"
                                           if len(x) else "")
            v = gg["verdict"]
            r[f"{fs}|robust"] = ("robust" if (v == "holds").all() and len(v) == 6 else
                                 "not robust" if (v != "holds").any() else "")
        summ.append(r)
    summ = pd.DataFrame(summ)
    summ.to_csv(T / "robust_orderings.csv", index=False)
    mt = matrices_table(datasets)
    mt.to_csv(T / "cost_matrices_by_measure.csv", index=False)
    fig_robust_orderings(res)
    fig_cost_matrices_measures(mt)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    print(wide.round(2).to_string())
    print(summ[["claim", "A|robust", "B|robust"]].to_string())


if __name__ == "__main__":
    main()
