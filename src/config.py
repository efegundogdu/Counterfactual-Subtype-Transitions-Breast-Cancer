"""Project-wide constants: paths, seed, label sources."""

from __future__ import annotations

import os
from pathlib import Path

SEED = 42

# Dataset switch: "tcga" (default, RNA-seq counts) or "metabric" (Illumina HT-12 log2
# intensities; Stage 6). Set CST_DATASET=metabric before importing src.* to point every path
# (processed data, models, counterfactual cache, result tables and figures) at METABRIC.
DATASET = os.environ.get("CST_DATASET", "tcga").lower()
if DATASET not in ("tcga", "metabric"):
    raise ValueError(f"CST_DATASET must be tcga or metabric, got {DATASET!r}")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROCESSED = DATA / ("processed" if DATASET == "tcga" else "processed_metabric")
RESULTS = ROOT / "results" / ("" if DATASET == "tcga" else "metabric")
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
TCGA_TABLES = ROOT / "results" / "tables"         # for cross-dataset comparisons
TCGA_PROCESSED = DATA / "processed"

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

DATASET_COUNTS = PROCESSED / ("tumor_counts_pc.parquet" if DATASET == "tcga"  # raw counts
                              else "expression_log2.parquet")    # METABRIC: log2 intensity
DATASET_SAMPLES = PROCESSED / "tumor_samples.csv"        # one row per labelled tumor
UNLABELLED_COUNTS = PROCESSED / "unlabelled_counts_pc.parquet"  # primary tumors w/o subtype
UNLABELLED_SAMPLES = PROCESSED / "unlabelled_samples.csv"       # (optional application set)

# ---------------------------------------------------------------- PAM50 genes
# The 50 classifier genes of Parker JS et al., "Supervised risk predictor of breast
# cancer based on intrinsic subtypes", J Clin Oncol 2009;27(8):1160-1167, Table/Data
# Supplement (also distributed as pam50_annotation.txt with the genefu R package).
# Three symbols are given with their current HGNC names (original name in comment).
PAM50_GENES = (
    "ACTR3B", "ANLN", "BAG1", "BCL2", "BIRC5", "BLVRA", "CCNB1", "CCNE1", "CDC20", "CDC6",
    "NUF2",    # CDCA1
    "CDH3", "CENPF", "CEP55", "CXXC5", "EGFR", "ERBB2", "ESR1", "EXO1", "FGFR4",
    "FOXA1", "FOXC1", "GPR160", "GRB7", "KIF2C",
    "NDC80",   # KNTC2
    "KRT14", "KRT17", "KRT5", "MAPT", "MDM2", "MELK", "MIA", "MKI67", "MLPH", "MMP11",
    "MYBL2", "MYC", "NAT1",
    "ORC6",    # ORC6L
    "PGR", "PHGDH", "PTTG1", "RRM2", "SFRP1", "SLC39A6", "TMEM45B", "TYMS", "UBE2C", "UBE2T",
)
assert len(PAM50_GENES) == 50 and len(set(PAM50_GENES)) == 50

# ---------------------------------------------------------------- Stage 2
N_FOLDS = 5
N_TOP_VAR = 2000                 # most variable genes, chosen inside each training fold
FEATURE_SETS = {"A": "all genes", "B": "PAM50 genes removed"}
MODELS = ("lr", "mlp", "rf")
LR_CS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)   # inner-CV grid for elastic-net LR
LR_L1_RATIO = 0.5
LR_INNER_FOLDS = 3
MLP_HIDDEN = 64
MLP_DROPOUT = 0.3
MLP_WEIGHT_DECAY = 1e-3
MLP_LR = 1e-3
MLP_MAX_EPOCHS = 500
MLP_PATIENCE = 30
MLP_VAL_FRAC = 0.15
RF_TREES = 500
MODELS_DIR = PROCESSED / "models"   # fitted fold models (git-ignored, reproducible)

# ---------------------------------------------------------------- Stage 3
CF_MODELS = ("lr", "mlp")           # differentiable models explained
CF_CHANGE_THR = 0.1                 # |change| > 0.1 log2 counts as a changed gene
DICE_TOP_GENES = 200                # DiCE varies only the model's top-200 genes
DICE_INIT_MAX_TRIES = 2000          # cap on DiCE genetic random-init rejection sampling
STABILITY_SEEDS = (42, 43, 44)      # model re-training seeds for the stability analysis
DICE_MLP_PER_SUBTYPE = 10           # DiCE on the MLP: fixed random subset (see README)

# ---------------------------------------------------------------- Stage 4
CLINICAL_DIR = DATA / "raw" / "clinical"   # copies of the old project's GDC clinical files
CLINICAL_FILES = ("clinical.tsv", "follow_up.tsv")
MAIN_CF_MODEL = "lr"                # transition map / cost matrix (Stage 3 decision)
MLP_CONSENSUS_FRAC = 0.6            # MLP consensus gene: changed in >= 60 % of model seeds
BORDERLINE_FRAC = 0.10              # "borderline" = lowest-cost 10 % of tumours
TOP_GENES_PER_PAIR = 15             # Fig 4
MIN_SURVIVAL_EVENTS = 10            # survival analysis only if each group has >= this many deaths

# ---------------------------------------------------------------- Stage 5
DE_ALPHA = 0.05                     # BH-adjusted Wilcoxon p for "differentially expressed"
DE_TOP_N = 100                      # top-N DE genes / CF genes compared per pair
KNOWN_GENES = {                     # known-biology table
    "luminal": ("ESR1", "PGR", "FOXA1", "GATA3", "XBP1"),
    "HER2 amplicon": ("ERBB2", "GRB7", "STARD3"),
    "basal": ("FOXC1", "KRT5", "KRT14", "KRT17", "SOX10", "EN1"),
}
ENRICHR_LIBRARIES = ("MSigDB_Hallmark_2020", "GO_Biological_Process_2025")
GENESET_DIR = DATA / "external" / "genesets"   # Enrichr libraries, downloaded once (gseapy)
ENRICH_MIN_GENES = 5                # skip enrichment for gene lists shorter than this
ENRICH_ALPHA = 0.05                 # BH-adjusted p for a significant term
GROUP_TEST_PERMUTATIONS = 5000      # within-stratum permutations, CF-only gene x patient group

# ---------------------------------------------------------------- Stage 5b
ASYM_BALANCED_SEEDS = (42, 43, 44, 45, 46)   # balanced-training subsamples (and NN pool subsamples)
ASYM_N_BOOT = 2000                           # bootstrap resamples for directional cost differences
MODULE_CUT_GRID = tuple(round(0.30 + 0.05 * i, 2) for i in range(11))   # 1-|rho| cut heights 0.30..0.80
MODULE_NULL_REPS = 200                       # random gene lists for the module-Jaccard baseline
MODULE_MIN_SIZE = 5                          # "core" modules for the module-level comparison

# ---------------------------------------------------------------- Stage 6 (METABRIC)
METABRIC_RAW = DATA / "raw" / "metabric"
METABRIC_URL = ("https://media.githubusercontent.com/media/cBioPortal/datahub/master/public/"
                "brca_metabric/")
METABRIC_FILES = ("data_mrna_illumina_microarray.txt", "data_clinical_patient.txt",
                  "data_clinical_sample.txt")
