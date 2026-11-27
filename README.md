# Counterfactual Mapping of Subtype Transitions in Breast Cancer

**Question.** For a given breast tumor, which genes would have to change, and by how much,
for a PAM50 subtype classifier to assign it to a different subtype (Luminal A, Luminal B,
HER2-enriched, Basal-like)?

**Approach.** Train subtype classifiers, generate per-tumor counterfactual explanations
(the smallest realistic gene-expression change that moves the tumor to another subtype),
aggregate them into a subtype "transition map", and compare with classical differential
expression.

> All findings are **model-based hypotheses**. A counterfactual describes how a
> *classifier's* decision changes, not how a tumor would biologically change. No causal
> claims are made.

*Status: Stages 1-2 (data, labels, classifiers) complete. Later sections are filled in stage by stage.*

## Data

| Item | Source |
|---|---|
| RNA-seq counts | TCGA-BRCA, GDC STAR `augmented_star_gene_counts` (unstranded). Copied as `counts.parquet`, `genes.parquet`, `samples.csv` from a previous project of ours (path in `src/config.py`); raw data are not copied. |
| PAM50 labels | TCGA Pan-Cancer Atlas subtypes, `SUBTYPE` patient attribute of cBioPortal study `brca_tcga_pan_can_atlas_2018`, retrieved via the REST API (`https://www.cbioportal.org/api/studies/brca_tcga_pan_can_atlas_2018/clinical-data?clinicalDataType=PATIENT&attributeId=SUBTYPE`). Saved to `data/processed/pam50_labels.csv` with retrieval date. Matched on the first 12 characters of the TCGA barcode. |

### Cohort (Stage 1)

| Step | n |
|---|---|
| Primary tumors (one per patient) | 1095 |
| With a Pan-Cancer Atlas subtype | 981 |
| Without a subtype label (dropped) | 114 |
| Normal-like (excluded, see below) | 36 |
| **Analysis cohort** | **945** |
| &nbsp;&nbsp;Luminal A | 499 |
| &nbsp;&nbsp;Luminal B | 197 |
| &nbsp;&nbsp;HER2-enriched | 78 |
| &nbsp;&nbsp;Basal-like | 171 |

**Why Normal-like is excluded.** Only 36 tumors carry this label, too few for stable
classification and counterfactual statistics. More importantly, the Normal-like call is
widely considered to reflect contamination of the sample by normal breast tissue (low tumor
purity) rather than a distinct tumor biology (Parker et al. 2009; Weigelt et al. 2010;
Prat & Perou 2011). A "transition to Normal-like" would therefore mostly describe adding
normal tissue signal, which is not the question here.

### Normalisation

* Protein-coding genes only (19,938 symbols; PAR_Y copies dropped, 6 symbols mapping to
  two Ensembl IDs summed).
* log2(CPM + 1), library size = total protein-coding counts of the sample. This is a
  per-sample transform and uses no information from other samples.
* Low-expression filter: keep genes with CPM >= 1 in >= 10 % of samples. This is fitted
  **on the training fold only** inside cross-fitting. Fitted on all 945 tumors (descriptive
  only) it keeps 15,190 genes.

The 114 primary tumors without a subtype label are saved separately
(`data/processed/unlabelled_*`). They are not used in the main analysis and are kept as an
optional application set.

## Classifiers (Stage 2)

**Cross-fitting.** 5-fold stratified split (seed 42). For each fold, everything is fitted
on the other four folds only: the low-expression filter, the 2000 most variable genes
(variance computed on training tumors), z-score parameters, the 1st/99th expression
percentiles (used as counterfactual bounds in Stage 3), hyper-parameters and the model.
The held-out fold is predicted, and later explained, by a model that never saw it.

**Circularity control.** PAM50 labels are computed from 50 genes, so a classifier can
simply rediscover them. Every analysis is therefore run with two feature sets:
(A) all genes and (B) the 50 PAM50 genes removed *before* gene selection. The list
(`src/config.py`) is from Parker et al. 2009, *J Clin Oncol* 27:1160; three symbols are
given under current HGNC names (CDCA1 -> NUF2, KNTC2 -> NDC80, ORC6L -> ORC6). All 50 are
present in the data; 35-36 of them fall in set A's top-2000 genes in each fold.

**Models.** All are class-weighted (`class_weight='balanced'`, i.e. n / (k * n_c); for the
MLP the same weights are used in the cross-entropy loss).

* *Elastic-net multinomial LR* (scikit-learn, saga, l1_ratio 0.5), with **one C shared by
  all five folds** of a feature set. A counterfactual can only move genes with a non-zero
  coefficient, so if each fold chose its own C the sparsity and stability metrics of
  Stage 3 would mostly reflect which fold a tumor fell into. Per-fold choices had given
  C = 0.03-1.0 and 177-1215 non-zero genes.

  How C is chosen: each outer fold runs an inner stratified 3-fold CV (macro-F1, grid
  0.01-10) on its own training tumors. The 5 x 3 = 15 scores per C are pooled, and the
  **one-standard-error rule** picks the sparsest C whose pooled mean is within one SE of
  the best (`results/tables/lr_c_selection.csv`). Result: **C = 0.1 for both A and B**.
  This gives 312-335 (A) and 330-364 (B) non-zero genes per fold. The pooled macro-F1
  curve is flat for C >= 0.1 (A: 0.893 at C = 0.1 vs best 0.896 at C = 0.3). The
  alternative, the most frequent per-fold 1-SE choice, would have been 0.03, but that
  came from a 2-2 tie with 0.1 in set A.

  *Caveat:* pooling means the C used for fold k is informed by inner CVs whose data
  include fold k's tumors. This affects one scalar hyper-parameter only; gene selection,
  scaling and coefficients stay strictly within the training fold. The pooled SE treats
  the 15 overlapping scores as independent, so it is optimistic.
* *MLP* (PyTorch, CPU): 2000 -> 64 (ReLU, dropout 0.3) -> 4, Adam (lr 1e-3, weight
  decay 1e-3), full batch, early stopping on an inner stratified 15 % split (patience 30).
* *Random forest*: 500 trees, used only as a model-agnostic reference (not differentiable).

LR and MLP are wrapped as torch modules that take log2(CPM+1) of the selected genes and
contain the standardisation, so gradients are taken directly in expression space.

**Out-of-fold performance** (n = 945; `results/tables/classification_metrics.csv`,
per-subtype precision/recall/F1 in `classification_per_subtype.csv`, Fig. 1):

| Model | Set | Accuracy | Macro-F1 | Balanced acc. | Brier | ECE |
|---|---|---|---|---|---|---|
| LR | A | 0.924 | 0.912 | 0.932 | 0.116 | 0.043 |
| MLP | A | 0.893 | 0.882 | 0.895 | 0.159 | 0.041 |
| RF | A | 0.907 | 0.893 | 0.896 | 0.181 | 0.163 |
| LR | B | 0.914 | 0.899 | 0.913 | 0.128 | 0.039 |
| MLP | B | 0.891 | 0.880 | 0.895 | 0.163 | 0.049 |
| RF | B | 0.907 | 0.899 | 0.902 | 0.194 | 0.174 |

Per-subtype F1 (precision / recall for HER2-enriched, n = 78):

| Model | Set | LumA | LumB | HER2-E | Basal | HER2-E P / R |
|---|---|---|---|---|---|---|
| LR | A | 0.941 | 0.859 | 0.864 | 0.985 | 0.80 / 0.94 |
| LR | B | 0.937 | 0.835 | 0.847 | 0.979 | 0.81 / 0.88 |
| MLP | A | 0.915 | 0.783 | 0.843 | 0.985 | 0.80 / 0.90 |
| MLP | B | 0.911 | 0.786 | 0.838 | 0.985 | 0.79 / 0.90 |
| RF | A | 0.928 | 0.818 | 0.842 | 0.985 | 0.87 / 0.82 |
| RF | B | 0.926 | 0.813 | 0.868 | 0.988 | 0.89 / 0.85 |

Brier = multiclass Brier score (sum over classes, range 0-2); ECE = top-label expected
calibration error (10 bins). Class weighting shifts probabilities toward minority classes,
which slightly worsens calibration; this is accepted because Stage 3 needs every class to
be reachable.

Removing the PAM50 genes costs only ~1 point of macro-F1: the subtype signal is spread over
many co-expressed genes. Basal-like is almost perfectly separated (F1 0.98-0.99); most
errors are LumA <-> LumB (8-16 % of each), the known continuum between the two luminal
subtypes.

## How to run

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv -r requirements.txt
.venv/Scripts/python -m src.data          # Stage 1 (Windows path; use .venv/bin/python on Linux/macOS)
.venv/Scripts/python -m src.models        # Stage 2, ~6 min on a laptop CPU
.venv/Scripts/python -m pytest -q
```

## References

* Parker JS et al. Supervised risk predictor of breast cancer based on intrinsic subtypes.
  *J Clin Oncol* 2009;27:1160-1167.
* Hoadley KA et al. Cell-of-origin patterns dominate the molecular classification of 10,000
  tumors from 33 types of cancer. *Cell* 2018;173:291-304.
* Cerami E et al. The cBio Cancer Genomics Portal. *Cancer Discov* 2012;2:401-404.
* Weigelt B et al. Breast cancer molecular profiling with single sample predictors: a
  retrospective analysis. *Lancet Oncol* 2010;11:339-349.
* Prat A, Perou CM. Deconstructing the molecular portraits of breast cancer. *Mol Oncol*
  2011;5:5-23.
