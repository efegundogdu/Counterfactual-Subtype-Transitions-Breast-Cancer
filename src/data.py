"""Stage 1: copy inputs, fetch PAM50 labels, build the labelled tumor dataset, normalise.

Leakage note
------------
* log2(CPM+1) is a per-sample transform (each sample divided by its own library
  size), so it uses no information from other samples and can be applied to the
  whole cohort up front.
* The low-expression gene filter IS data dependent and is therefore a
  fit/transform object (`LowExpressionFilter`) that must be fitted on the
  training fold only. Stage 1 reports the number of genes it keeps when fitted
  on all labelled tumors, purely as a descriptive figure.
"""

from __future__ import annotations

import shutil
from datetime import date

import numpy as np
import pandas as pd
import requests

from . import config as C


# ---------------------------------------------------------------- copy inputs

def copy_inputs(overwrite: bool = False) -> list[str]:
    """Copy counts/genes/samples from the old project (read-only there)."""
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in C.COPIED_FILES:
        src = C.OLD_PROCESSED / name
        dst = C.PROCESSED / name
        if not src.exists():
            raise FileNotFoundError(f"missing input in old project: {src}")
        if dst.exists() and not overwrite:
            continue
        shutil.copy2(src, dst)
        copied.append(name)
    return copied


# ---------------------------------------------------------------- PAM50 labels

def fetch_pam50_labels(timeout: int = 60) -> pd.DataFrame:
    """Download TCGA Pan-Cancer Atlas BRCA subtypes from cBioPortal."""
    url = f"{C.CBIOPORTAL_API}/studies/{C.CBIOPORTAL_STUDY}/clinical-data"
    params = {"clinicalDataType": "PATIENT", "attributeId": C.CBIOPORTAL_ATTRIBUTE,
              "projection": "SUMMARY"}
    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    recs = r.json()
    if not recs:
        raise RuntimeError("cBioPortal returned no SUBTYPE records")
    df = pd.DataFrame(recs)[["patientId", "value"]].rename(
        columns={"patientId": "patient", "value": "subtype_raw"})
    unknown = set(df["subtype_raw"]) - set(C.SUBTYPE_MAP)
    if unknown:
        raise ValueError(f"unexpected subtype values: {unknown}")
    if df["patient"].duplicated().any():
        raise ValueError("duplicate patients in cBioPortal SUBTYPE data")
    df["subtype"] = df["subtype_raw"].map(C.SUBTYPE_MAP)
    df["source"] = f"cBioPortal {C.CBIOPORTAL_STUDY} clinical attribute {C.CBIOPORTAL_ATTRIBUTE}"
    df["retrieved"] = date.today().isoformat()
    return df.sort_values("patient").reset_index(drop=True)


def get_pam50_labels(refresh: bool = False) -> pd.DataFrame:
    if C.PAM50_LABELS_CSV.exists() and not refresh:
        return pd.read_csv(C.PAM50_LABELS_CSV)
    df = fetch_pam50_labels()
    df.to_csv(C.PAM50_LABELS_CSV, index=False)
    return df


# ---------------------------------------------------------------- samples / counts

def load_primary_tumors() -> pd.DataFrame:
    """Primary tumors from the old samples.csv (already one aliquot per patient)."""
    s = pd.read_csv(C.PROCESSED / "samples.csv")
    t = s[(s["condition"] == "tumor") & (s["sample_type_code"] == 1)].copy()
    if t["patient"].duplicated().any():
        raise ValueError("more than one primary tumor per patient")
    return t.reset_index(drop=True)


def protein_coding_counts(file_ids: list[str]) -> pd.DataFrame:
    """samples x protein-coding gene symbols (raw integer counts).

    PAR_Y copies are dropped (they duplicate the X copy). The few symbols that map
    to two Ensembl IDs are summed, which is valid for counts and data independent.
    """
    genes = pd.read_parquet(C.PROCESSED / "genes.parquet")
    pc = genes[(genes["gene_type"] == C.GENE_TYPE) & ~genes.index.str.endswith("_PAR_Y")]
    counts = pd.read_parquet(C.PROCESSED / "counts.parquet", columns=list(file_ids))
    counts = counts.loc[pc.index]
    counts = counts.groupby(pc["gene_name"].to_numpy()).sum()
    return counts.T.astype(np.int64)   # rows = file_id


def build_dataset(refresh_labels: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Labelled primary tumors (Normal-like excluded) and their protein-coding counts."""
    rep: dict = {}
    tumors = load_primary_tumors()
    rep["n_primary_tumors"] = len(tumors)

    labels = get_pam50_labels(refresh=refresh_labels)
    rep["n_label_records"] = len(labels)
    tumors["patient12"] = tumors["aliquot_barcode"].str[:12]
    assert (tumors["patient12"] == tumors["patient"]).all()
    m = tumors.merge(labels[["patient", "subtype"]], left_on="patient12",
                     right_on="patient", how="left", suffixes=("", "_lab")).drop(
        columns=["patient_lab", "patient12"])
    rep["n_unlabelled"] = int(m["subtype"].isna().sum())
    rep["subtype_counts_all"] = m["subtype"].value_counts().to_dict()
    rep["labels_without_tumor"] = int((~labels["patient"].isin(tumors["patient"])).sum())

    keep = m["subtype"].isin(C.SUBTYPES)
    rep["n_excluded_normal_like"] = int(m["subtype"].isin(C.EXCLUDED_SUBTYPES).sum())
    samples = m[keep].reset_index(drop=True)
    rep["n_analysis"] = len(samples)
    rep["subtype_counts_analysis"] = samples["subtype"].value_counts().reindex(C.SUBTYPES).to_dict()

    counts = protein_coding_counts(samples["file_id"].tolist())
    counts.index = samples["patient"].to_numpy()
    counts.index.name = "patient"
    samples = samples.set_index("patient")
    rep["n_protein_coding_genes"] = counts.shape[1]
    return counts, samples, rep


def save_dataset(counts: pd.DataFrame, samples: pd.DataFrame) -> None:
    counts.to_parquet(C.DATASET_COUNTS)
    samples.to_csv(C.DATASET_SAMPLES)


def load_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    counts = pd.read_parquet(C.DATASET_COUNTS)
    samples = pd.read_csv(C.DATASET_SAMPLES, index_col="patient")
    assert counts.index.equals(samples.index)
    return counts, samples


# ---------------------------------------------------------------- normalisation

def cpm(counts: pd.DataFrame) -> pd.DataFrame:
    """Counts per million, library size = sum over all protein-coding genes."""
    lib = counts.sum(axis=1)
    return counts.div(lib, axis=0) * 1e6


def log_cpm(counts: pd.DataFrame) -> pd.DataFrame:
    """log2(CPM + 1); per-sample, so no cross-sample leakage."""
    return np.log2(cpm(counts) + 1.0)


class LowExpressionFilter:
    """Keep genes with CPM >= min_cpm in >= min_frac of the samples it is fitted on.

    Works on log2(CPM+1) input: CPM >= c  <=>  logCPM >= log2(c+1).
    Fit on training samples only.
    """

    def __init__(self, min_cpm: float = C.LOWEXPR_MIN_CPM, min_frac: float = C.LOWEXPR_MIN_FRAC):
        self.min_cpm = min_cpm
        self.min_frac = min_frac
        self.genes_: pd.Index | None = None

    def fit(self, logcpm: pd.DataFrame) -> "LowExpressionFilter":
        thr = np.log2(self.min_cpm + 1.0)
        frac = (logcpm >= thr).mean(axis=0)
        self.genes_ = logcpm.columns[frac >= self.min_frac]
        return self

    def transform(self, logcpm: pd.DataFrame) -> pd.DataFrame:
        if self.genes_ is None:
            raise RuntimeError("fit first")
        return logcpm[self.genes_]

    def fit_transform(self, logcpm: pd.DataFrame) -> pd.DataFrame:
        return self.fit(logcpm).transform(logcpm)


def main() -> dict:
    copy_inputs()
    counts, samples, rep = build_dataset()
    save_dataset(counts, samples)
    lc = log_cpm(counts)
    rep["n_genes_after_lowexpr_filter_all_labelled"] = len(LowExpressionFilter().fit(lc).genes_)
    for k, v in rep.items():
        print(f"{k}: {v}")
    return rep


if __name__ == "__main__":
    main()
