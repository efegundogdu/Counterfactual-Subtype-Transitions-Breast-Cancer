"""Clinical covariates for the labelled tumours (stage, age, ER/PR/HER2, overall survival).

Source: the GDC clinical cart of the previous project (clinical.tsv, follow_up.tsv), copied
into data/raw/clinical/ (the old project is never modified).
"""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd

from . import config as C

GDC_NA = ["'--"]


def copy_clinical(overwrite: bool = False) -> list[str]:
    C.CLINICAL_DIR.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in C.CLINICAL_FILES:
        src, dst = C.OLD_CLINICAL_TSV.parent / name, C.CLINICAL_DIR / name
        if not src.exists():
            raise FileNotFoundError(f"missing clinical file in old project: {src}")
        if dst.exists() and not overwrite:
            continue
        shutil.copy2(src, dst)
        copied.append(name)
    return copied


def stage_group(s: pd.Series) -> pd.Series:
    """AJCC pathologic stage -> I / II / III / IV (Stage 0, Stage X, missing -> NaN)."""
    return s.astype("string").str.extract(r"^Stage (IV|III|II|I)[ABC]?$", expand=False)


def _receptor(mt: pd.DataFrame, gene: str) -> pd.Series:
    """Per-patient IHC result for ER (ESR1) or PR (PGR): 1 positive, 0 negative,
    NaN if missing, equivocal or conflicting."""
    r = mt[(mt["gene"] == gene) & (mt["method"] == "IHC")
           & mt["result"].isin(["Positive", "Negative"])]
    agg = r.groupby("patient")["result"].agg(lambda v: v.iloc[0] if v.nunique() == 1 else None)
    return agg.map({"Positive": 1.0, "Negative": 0.0})


def _her2(mt: pd.DataFrame) -> pd.Series:
    """Clinical HER2: FISH result when available, otherwise IHC (positive/negative only;
    equivocal, missing or conflicting -> NaN)."""
    r = mt[(mt["gene"] == "ERBB2") & mt["result"].isin(["Positive", "Negative"])]

    def call(v):
        s = set(v)
        return np.nan if len(s) > 1 else (1.0 if "Positive" in s else 0.0)
    fish = r[r["method"] == "FISH"].groupby("patient")["result"].agg(call)
    ihc = r[r["method"] == "IHC"].groupby("patient")["result"].agg(call)
    return fish.combine_first(ihc)


def load_clinical() -> pd.DataFrame:
    """One row per patient: age, stage, stage_group, er, pr, hr, her2, os_days, os_event."""
    copy_clinical()
    c = pd.read_csv(C.CLINICAL_DIR / "clinical.tsv", sep="\t", low_memory=False,
                    na_values=GDC_NA)
    f = pd.read_csv(C.CLINICAL_DIR / "follow_up.tsv", sep="\t", low_memory=False,
                    na_values=GDC_NA)
    prim = c[c["diagnoses.diagnosis_is_primary_disease"].astype(str).str.lower() == "true"]
    per = prim.groupby("cases.submitter_id").agg(
        age=("demographic.age_at_index", "first"),
        stage=("diagnoses.ajcc_pathologic_stage", "first"))
    surv = c.groupby("cases.submitter_id").agg(
        vital=("demographic.vital_status", "first"),
        d_death=("demographic.days_to_death", "max"),
        d_lfu=("diagnoses.days_to_last_follow_up", "max"))
    fu = f.groupby("cases.submitter_id")["follow_ups.days_to_follow_up"].max().rename("d_fu")
    out = per.join(surv, how="outer").join(fu)
    out["stage_group"] = stage_group(out["stage"])
    out["os_event"] = (out["vital"] == "Dead").astype(float).where(out["vital"].notna())
    censor = out[["d_lfu", "d_fu"]].max(axis=1)
    out["os_days"] = np.where(out["os_event"] == 1, out["d_death"], censor)
    out.loc[out["os_days"] < 0, "os_days"] = np.nan
    mt = f.rename(columns={"cases.submitter_id": "patient",
                           "molecular_tests.gene_symbol": "gene",
                           "molecular_tests.molecular_analysis_method": "method",
                           "molecular_tests.test_result": "result"})[
        ["patient", "gene", "method", "result"]]
    out["er"] = _receptor(mt, "ESR1")
    out["pr"] = _receptor(mt, "PGR")
    out["hr"] = np.where((out["er"] == 1) | (out["pr"] == 1), 1.0,
                         np.where((out["er"] == 0) & (out["pr"] == 0), 0.0, np.nan))
    out["her2"] = _her2(mt)
    out.index.name = "patient"
    return out[["age", "stage", "stage_group", "er", "pr", "hr", "her2", "os_days", "os_event"]]


# ---------------------------------------------------------------- survival statistics
# Implemented here because lifelines requires pandas < 3; cross-checked against
# lifelines 0.30 on this cohort (see README).

def logrank_test(time, event, group) -> tuple[float, float]:
    """Two-group log-rank test (group coded 0/1). Returns (chi2, p)."""
    from scipy.stats import chi2
    time, event, group = (np.asarray(a, float) for a in (time, event, group))
    o_minus_e, var = 0.0, 0.0
    for t in np.unique(time[event == 1]):
        at_risk = time >= t
        n, n1 = at_risk.sum(), (at_risk & (group == 1)).sum()
        dead = (time == t) & (event == 1)
        d, d1 = dead.sum(), (dead & (group == 1)).sum()
        o_minus_e += d1 - d * n1 / n
        if n > 1:
            var += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    stat = o_minus_e ** 2 / var
    return float(stat), float(chi2.sf(stat, 1))


def cox_ph(time, event, X: pd.DataFrame, max_iter: int = 50, tol: float = 1e-9) -> pd.DataFrame:
    """Cox proportional hazards, Breslow ties, Newton-Raphson.
    Returns coef, hr, se, z, p and 95 % CI of the HR per covariate."""
    from scipy.stats import norm
    t, e = np.asarray(time, float), np.asarray(event, float)
    Z = X.to_numpy(float)
    order = np.argsort(-t, kind="stable")          # descending time: cumulative sums = risk sets
    t, e, Z = t[order], e[order], Z[order]
    last = np.searchsorted(-t, -t, side="right") - 1   # last index of each tied-time block
    ev = e == 1
    beta = np.zeros(Z.shape[1])
    hess = None
    for _ in range(max_iter):
        w = np.exp(Z @ beta)
        s0 = np.cumsum(w)[last]
        s1 = np.cumsum(w[:, None] * Z, 0)[last]
        s2 = np.cumsum(w[:, None, None] * Z[:, :, None] * Z[:, None, :], 0)[last]
        mean = s1[ev] / s0[ev, None]
        grad = (Z[ev] - mean).sum(0)
        hess = -(s2[ev] / s0[ev, None, None] - mean[:, :, None] * mean[:, None, :]).sum(0)
        step = np.linalg.solve(hess, grad)
        beta = beta - step
        if np.abs(step).max() < tol:
            break
    se = np.sqrt(np.diag(np.linalg.inv(-hess)))
    z = beta / se
    return pd.DataFrame({"coef": beta, "hr": np.exp(beta), "se": se, "z": z,
                         "p": 2 * norm.sf(np.abs(z)),
                         "hr_lo95": np.exp(beta - 1.96 * se),
                         "hr_hi95": np.exp(beta + 1.96 * se)}, index=X.columns)
