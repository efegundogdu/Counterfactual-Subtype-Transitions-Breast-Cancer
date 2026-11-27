"""Project-wide constants: paths, seed, label sources."""

from __future__ import annotations

from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"

# Previous project (tumor vs normal DE on TCGA-BRCA). We only COPY from here,
# never modify. counts.parquet / genes.parquet / samples.csv were built by its
# src/load.py from GDC STAR "augmented_star_gene_counts" files (unstranded).
OLD_PROJECT = Path(
    r"C:\Users\gundo\Desktop\SPECİAL PROJECT"
    r"\Gene-Expression-Analysis-of-Tumor-and-Normal-Tissue-in-Breast-Cancer-TCGA-BRCA"
)
OLD_PROCESSED = OLD_PROJECT / "data" / "processed"
OLD_CLINICAL_TSV = OLD_PROJECT / "data" / "raw" / "clinical" / "clinical.tsv"
COPIED_FILES = ("counts.parquet", "genes.parquet", "samples.csv")

# PAM50 labels: TCGA Pan-Cancer Atlas subtypes via the cBioPortal REST API.
CBIOPORTAL_API = "https://www.cbioportal.org/api"
CBIOPORTAL_STUDY = "brca_tcga_pan_can_atlas_2018"
CBIOPORTAL_ATTRIBUTE = "SUBTYPE"
PAM50_LABELS_CSV = PROCESSED / "pam50_labels.csv"

# cBioPortal value -> short name used throughout the project
SUBTYPE_MAP = {
    "BRCA_LumA": "LumA",
    "BRCA_LumB": "LumB",
    "BRCA_Her2": "Her2",
    "BRCA_Basal": "Basal",
    "BRCA_Normal": "Normal",
}
# Normal-like is excluded from the main analysis (see README).
SUBTYPES = ("LumA", "LumB", "Her2", "Basal")
EXCLUDED_SUBTYPES = ("Normal",)

# Normalisation / filtering
GENE_TYPE = "protein_coding"
LOWEXPR_MIN_CPM = 1.0       # a gene is "expressed" in a sample if CPM >= this
LOWEXPR_MIN_FRAC = 0.10     # ...and must be expressed in >= this fraction of TRAINING samples

DATASET_COUNTS = PROCESSED / "tumor_counts_pc.parquet"   # samples x protein-coding genes (raw counts)
DATASET_SAMPLES = PROCESSED / "tumor_samples.csv"        # one row per labelled tumor
