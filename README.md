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

*Status: Stage 1 (data and labels) complete. Later sections are filled in stage by stage.*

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

## How to run

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv -r requirements.txt
.venv/Scripts/python -m src.data          # Stage 1 (Windows path; use .venv/bin/python on Linux/macOS)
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
