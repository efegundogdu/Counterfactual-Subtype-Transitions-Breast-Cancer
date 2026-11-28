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

## Counterfactuals (Stage 3)

Every tumour gets a query for each subtype other than its own PAM50 label (945 x 3 = 2835
queries per model and feature set). Each query is answered by the fold model that did
**not** see that tumour (cross-fitting from Stage 2). Only the differentiable models
(LR, MLP) are explained. All changes are in log2(CPM+1) units, over the fold's 2000
selected genes.

**Main method: sparse gradient counterfactual.** The loss is a Wachter-style objective,
`max(0, log 0.55 - log p_target) + lambda * ||delta||_1`, minimised by proximal gradient
(ISTA). The proximal step soft-thresholds delta and then clips it to box bounds.

* **Bounds.** Each gene must stay inside the training fold's 1st-99th percentile.
  If a tumour is already outside that range, the bound is widened to its own value, so
  that delta = 0 is always feasible.
* **Choosing lambda.** lambda is chosen per query by geometric bisection over 10 rounds
  and is the largest value whose solution reaches p_target >= 0.5. The 0.55 margin keeps
  the solutions just over the 0.5 line.
* **Optimiser settings.** Step 0.05 with 2000 steps. With 300 steps the L1 norm had not
  converged on a benchmark fold.

Results are written to `results/tables/counterfactuals_<model>_<set>.parquet`, with
columns tumor, source, target, gene, change, x_orig, x_cf, fold. Only genes with a
non-zero change are kept.

**Comparison methods.**

* **DiCE** (dice-ml 0.12, genetic). Varying 2000 genes is not practical, so DiCE varies
  only each fold model's **top-200 genes**, ranked by mean |d log p / d x| on training
  tumours. The other genes stay at the query's values. DiCE gets the same bounds as the
  main method.
  * In dice-ml 0.12 the genetic random initialisation can loop forever: its rejection
    sampling never stops when no random draw reaches the target class, which happens with
    the MLP. A runtime patch (`_patch_dice_random_init`) caps it at 2000 tries.
  * For the MLP, DiCE takes ~8 s per query and rarely succeeds. It was therefore run on a
    fixed random subset of 10 tumours per subtype (40 tumours, 120 queries; rng seed 42).
* **Nearest real tumour.** The training tumour closest in L1 distance whose PAM50 label is
  the target **and** that the fold model also predicts as the target.

**Metrics.**

* **Validity:** p_target >= 0.5.
* **Sparsity:** number of genes with |change| > 0.1.
* **Proximity:** L1 distance between the counterfactual and the original tumour.
* **Realism:**
  * L1 distance to the nearest real training tumour of the target subtype, also shown as
    a ratio to the original tumour's distance;
  * Local Outlier Factor (k = 20, novelty mode) against the target subtype's training
    tumours, in a 30-PC space of the standardised training data.
* **Stability:** Jaccard index of the changed-gene sets, compared across model seeds
  (42/43/44, with LR and MLP retrained), across models (LR vs MLP) and across methods.

Some tumours are already predicted as a query's target subtype (the misclassified ones,
60-96 queries depending on the model). Their counterfactual is the zero change and they
count as valid.

| method | model | set | validity | genes changed (median) | L1 (median) | LOF (median) | Jaccard across seeds |
|---|---|---|---|---|---|---|---|
| sparse | LR | A | 1.000 | 11 | 39.3 | 1.29 | 0.98 |
| sparse | LR | B | 1.000 | 11 | 38.4 | 1.28 | 0.98 |
| sparse | MLP | A | 1.000 | 98 | 300.7 | 1.18 | 0.16 |
| sparse | MLP | B | 1.000 | 93 | 281.2 | 1.18 | 0.15 |
| DiCE (top-200) | LR | A | 0.823 | 183 | 283.4 | 1.17 | - |
| DiCE (top-200) | LR | B | 0.813 | 182 | 274.4 | 1.17 | - |
| DiCE (top-200), 40 tumours | MLP | A | 0.117 | 183 | 241.5 | 1.06 | - |
| DiCE (top-200), 40 tumours | MLP | B | 0.142 | 183 | 228.3 | 1.05 | - |
| nearest real | LR | A | 0.990 | 1858 | 2700 | 1.03 | - |
| nearest real | LR | B | 0.992 | 1856 | 2674 | 1.03 | - |

Median LOF of the original tumours against the target subtype is about 1.31. Full tables:
`cf_method_metrics.csv` and `cf_stability.csv`. Figure:
`results/figures/fig2_cf_method_comparison.png`.

**Reading the results.**

* **Sparse LR.** It is valid for every query and needs a median of only ~11 genes. Its
  gene sets are nearly identical across seeds (Jaccard 0.98), so it is the basis for
  Stages 4-5.
  * Sparse counterfactuals do not move tumours closer to real target tumours (distance
    ratio ~1.00). This is expected: they stop just past the decision boundary
    (p_target ~ 0.50), so they describe a minimal boundary crossing, not a typical member
    of the target subtype.
* **Sparse MLP.** It is also always valid, but it changes ~10x more genes. Its gene sets
  are **unstable** across retraining seeds (Jaccard ~0.15). It agrees with the LR sets
  only at Jaccard ~0.04-0.05. MLP-based gene lists should therefore not be read on their
  own.
* **DiCE.** On the LR, 18-19 % of its solutions are argmax-valid but stay below
  p_target 0.5 (median 0.43). On the MLP it rarely finds a solution. Its random-search
  solutions change almost all 200 allowed genes.
* **Nearest real tumour.** It is the most realistic (LOF ~1.03) but changes ~1850 genes.
  Its ~1 % invalid cases are neighbours that the model predicts as the target only by
  plurality (p_target < 0.5).

Runtime on a laptop CPU was about 4.7 h, including retraining the seed-43/44 models.
DiCE on the LR took ~1.2 s per query, about 2x the benchmark estimate. The run checkpoints
each (method, model, set, seed, fold) job to `data/processed/cf_cache/` and resumes from
there.

## How to run

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv -r requirements.txt
.venv/Scripts/python -m src.data          # Stage 1 (Windows path; use .venv/bin/python on Linux/macOS)
.venv/Scripts/python -m src.models        # Stage 2, ~6 min on a laptop CPU
.venv/Scripts/python -m src.counterfactuals  # Stage 3, ~4.7 h (resumable)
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
