"""Stage 6: METABRIC external replication (run with CST_DATASET=metabric).

Data: cBioPortal datahub `brca_metabric` (Illumina HT-12 v3 log2 intensities; PAM50 calls in
CLAUDIN_SUBTYPE). The TCGA models cannot be applied to microarray data directly (different
platform and scale), so the whole pipeline is re-run INSIDE METABRIC with the same design:
5-fold cross-fitting, per-fold top-2000 variance genes, sets A/B, elastic-net LR (global C by
pooled inner CV) and MLP, sparse counterfactuals, MLP consensus over seeds 42/43/44, balanced
and size-matched stratified LR retraining, model-free nearest-tumour distances.
Costs are in log2-intensity units, so only orderings and ratios are compared with TCGA.

Steps (each cached / resumable):
  python -m src.metabric build      # parse expression + labels + clinical
  python -m src.metabric models     # classifiers (seed 42) + seeds 43/44 for LR and MLP
  python -m src.metabric cf [--part lr42|lr_other|lr|mlp42|mlp_other|all]
  python -m src.asymmetry --fit     # balanced / stratified LR (with CST_DATASET=metabric)
  python -m src.metabric analyze    # transition genes, costs, DE, modules, asymmetry
"""

from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np
import pandas as pd

from . import config as C

assert C.DATASET == "metabric", "set CST_DATASET=metabric before running src.metabric"

SUBTYPE_MAP = {"LumA": "LumA", "LumB": "LumB", "Her2": "Her2", "Basal": "Basal"}
# PAM50 symbols that the Illumina annotation may carry under an older name
PAM50_ALIASES = {"NUF2": "CDCA1", "NDC80": "KNTC2", "ORC6": "ORC6L"}


# ---------------------------------------------------------------- build

def _read_table(name: str) -> pd.DataFrame:
    p = C.METABRIC_RAW / name
    if not p.exists():
        raise FileNotFoundError(f"{p} missing - download {C.METABRIC_URL}{name}")
    return pd.read_csv(p, sep="\t", comment="#", low_memory=False)


def build() -> dict:
    expr = _read_table("data_mrna_illumina_microarray.txt")
    expr = expr.dropna(subset=["Hugo_Symbol"])
    expr = expr.drop(columns=[c for c in ("Entrez_Gene_Id",) if c in expr.columns])
    # rename old PAM50 symbols to current HGNC names if only the old one is present
    sym = set(expr["Hugo_Symbol"])
    for new, old in PAM50_ALIASES.items():
        if new not in sym and old in sym:
            expr.loc[expr["Hugo_Symbol"] == old, "Hugo_Symbol"] = new
    n_dup = int(expr["Hugo_Symbol"].duplicated().sum())
    expr = expr.groupby("Hugo_Symbol").mean(numeric_only=True)     # duplicate symbols: mean
    X = expr.T
    X.index.name = "patient"
    pat = _read_table("data_clinical_patient.txt").set_index("PATIENT_ID")
    smp = _read_table("data_clinical_sample.txt").set_index("PATIENT_ID")
    lab = pat["CLAUDIN_SUBTYPE"].map(SUBTYPE_MAP)
    keep = lab.dropna().index.intersection(X.index)
    X = X.loc[keep]
    na_frac = X.isna().mean()
    drop_genes = na_frac[na_frac > 0.05].index          # genes missing in > 5 % of tumours
    X = X.drop(columns=drop_genes)
    n_imputed = int(X.isna().sum().sum())
    X = X.fillna(X.median())                            # rare remaining gaps: gene median
    X = X.loc[:, X.std() > 0]
    samples = pd.DataFrame({"patient": keep, "subtype": lab[keep].to_numpy()}).set_index("patient")
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    X.astype(np.float32).to_parquet(C.DATASET_COUNTS)
    samples.to_csv(C.DATASET_SAMPLES)
    clin = pd.DataFrame({
        "age": pat["AGE_AT_DIAGNOSIS"], "stage_num": smp["TUMOR_STAGE"].groupby(level=0).first(),
        "er": smp["ER_STATUS"].groupby(level=0).first().map({"Positive": 1.0, "Negative": 0.0}),
        "pr": smp["PR_STATUS"].groupby(level=0).first().map({"Positive": 1.0, "Negative": 0.0}),
        "her2": smp["HER2_STATUS"].groupby(level=0).first().map({"Positive": 1.0,
                                                                 "Negative": 0.0}),
        "os_days": pat["OS_MONTHS"] * 30.4375,
        "os_event": pat["OS_STATUS"].astype(str).str.startswith("1").astype(float)
                    .where(pat["OS_STATUS"].notna())}).reindex(keep)
    clin.to_csv(C.PROCESSED / "clinical.csv")
    rep = {"n_expression_samples": int(expr.shape[1]), "n_labelled_4_subtypes": int(len(keep)),
           "subtype_counts": samples["subtype"].value_counts().to_dict(),
           "n_genes": int(X.shape[1]), "n_duplicate_symbol_rows_averaged": n_dup,
           "n_genes_dropped_missing": int(len(drop_genes)), "n_values_imputed": n_imputed,
           "pam50_present": int(sum(g in X.columns for g in C.PAM50_GENES)),
           "pam50_missing": [g for g in C.PAM50_GENES if g not in X.columns],
           "value_range": [float(np.nanmin(X.to_numpy())), float(np.nanmax(X.to_numpy()))]}
    pd.Series(rep).to_json(C.PROCESSED / "build_report.json", indent=1)
    return rep


# ---------------------------------------------------------------- models and counterfactuals

def models() -> None:
    from . import models as M
    from .counterfactuals import ensure_seed_models

    if not (M.model_dir("lr", "B") / f"fold{C.N_FOLDS - 1}.joblib").exists():
        M.main()
    for s in C.STABILITY_SEEDS:
        if s != C.SEED:
            ensure_seed_models(s)


def cf(part: str = "all") -> None:
    import torch

    from .counterfactuals import run_fold
    from .data import load_dataset, log_cpm

    torch.use_deterministic_algorithms(True)
    if os.environ.get("CST_THREADS"):
        torch.set_num_threads(int(os.environ["CST_THREADS"]))
    counts, samples = load_dataset()
    lc = log_cpm(counts)
    folds = pd.read_csv(C.MODELS_DIR / "folds.csv", index_col=0)["fold"].reindex(lc.index)
    parts = {"lr": [("lr", s) for s in C.STABILITY_SEEDS],
             "lr42": [("lr", C.SEED)],
             "lr_other": [("lr", s) for s in C.STABILITY_SEEDS if s != C.SEED],
             "mlp42": [("mlp", C.SEED)],
             "mlp_other": [("mlp", s) for s in C.STABILITY_SEEDS if s != C.SEED]}
    todo = sum(parts.values(), []) if part == "all" else parts[part]
    jobs = [(m, s, fs, k) for m, s in todo for fs in C.FEATURE_SETS for k in range(C.N_FOLDS)]
    t_all = time.time()
    for i, (m, s, fs, k) in enumerate(jobs, 1):
        t0 = time.time()
        run_fold("sparse", m, fs, k, seed=s, lc=lc, samples=samples, folds=folds)
        print(f"[{i}/{len(jobs)}] sparse {m} {fs} seed{s} fold{k}: {time.time() - t0:.0f}s "
              f"(total {time.time() - t_all:.0f}s)", flush=True)


# ---------------------------------------------------------------- analysis

def analyze() -> None:
    from .de_compare import (compare_all, de_baseline, model_universe)
    from .data import load_dataset, log_cpm
    from .transitions import (cost_matrix, load_cf, lr_mlp_overlap, mlp_consensus,
                              transition_genes)

    T = C.TABLES
    T.mkdir(parents=True, exist_ok=True)
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    counts, samples = load_dataset()
    lc = log_cpm(counts)

    # transition genes, cost matrix (original training), MLP consensus
    tgs, costs, cons_tgs, ov = [], [], [], []
    for fs in C.FEATURE_SETS:
        sm, ch = load_cf("sparse", "lr", fs, C.SEED, samples)
        tg = transition_genes(sm, ch).assign(model="lr", feature_set=fs)
        tgs.append(tg)
        costs.append(cost_matrix(sm).assign(model="lr", feature_set=fs, training="original"))
        sm42, cons, runs = mlp_consensus(fs, samples)
        ctg = transition_genes(sm42, cons, thr=0.0).assign(model="mlp_consensus", feature_set=fs)
        cons_tgs.append(ctg)
        costs.append(cost_matrix(runs[C.SEED][0]).assign(model="mlp", feature_set=fs,
                                                         training="original"))
        ov.append(lr_mlp_overlap(tg, ctg).assign(feature_set=fs))
    front = ["model", "feature_set"]
    tg = pd.concat(tgs, ignore_index=True)
    tg[front + [c for c in tg.columns if c not in front]].to_csv(T / "transition_genes.csv",
                                                                 index=False)
    ctg = pd.concat(cons_tgs, ignore_index=True)
    ctg[front + [c for c in ctg.columns if c not in front]].to_csv(
        T / "transition_genes_mlp_consensus.csv", index=False)
    pd.concat(costs, ignore_index=True).to_csv(T / "transition_cost_matrix.csv", index=False)
    pd.concat(ov, ignore_index=True).to_csv(T / "lr_vs_mlp_consensus_overlap.csv", index=False)

    # DE baseline and gene-level comparison
    uni = pd.concat([model_universe(fs) for fs in C.FEATURE_SETS], ignore_index=True)
    uni.to_csv(T / "model_gene_universe.csv", index=False)
    universes = {fs: set(uni.loc[uni.feature_set == fs, "gene"]) for fs in C.FEATURE_SETS}
    genes = sorted(universes["A"] | universes["B"] | set(C.PAM50_GENES) & set(lc.columns))
    de = de_baseline(lc[sorted(set(genes) | _known_present(lc))], samples["subtype"])
    de.to_csv(T / "de_wilcoxon.csv.gz", index=False)
    from .de_compare import transition_gene_variants
    tgv = transition_gene_variants(samples)
    compare_all(tgv, de, universes).to_csv(T / "de_vs_cf_comparison.csv", index=False)

    # modules (gene-level vs module-level) and asymmetry
    from . import asymmetry, modules
    modules.main()
    asymmetry.main()


def _known_present(lc) -> set:
    return {g for genes in C.KNOWN_GENES.values() for g in genes if g in lc.columns}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build", "models", "cf", "analyze"])
    ap.add_argument("--part", default="all", choices=["all", "lr", "lr42", "lr_other", "mlp42", "mlp_other"])
    a = ap.parse_args()
    if a.step == "build":
        print(build())
    elif a.step == "models":
        models()
    elif a.step == "cf":
        cf(a.part)
    else:
        analyze()
