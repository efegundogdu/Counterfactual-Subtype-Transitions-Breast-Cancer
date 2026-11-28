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

*Status: complete (Stages 1-7). The walk-through with Turkish explanations is
`notebooks/analysis.ipynb`.*

## Main findings

Everything below is a hypothesis about how classifiers separate the subtypes, not a claim
about tumour biology.

1. **Classifiers.** In TCGA-BRCA (945 tumours) an elastic-net LR reaches macro-F1 0.91. It
   still reaches 0.90 without the PAM50 genes. In METABRIC (1,608 tumours) it reaches 0.85.
   Table 1 has all models: [`results/tables/summary.csv`](results/tables/summary.csv).
2. **Sparse counterfactuals.** They move every LR decision with a median of 11 genes.
   * DiCE changes about 180 genes and finds a valid counterfactual for 82 % of queries.
   * The nearest real tumour differs in about 1,860 genes.
   * MLP counterfactuals change about 100 genes and are unstable across seeds (Jaccard
     0.15, against 0.98 for the LR), so a 3-seed consensus is used.
3. **Counterfactual genes are not the DE genes.**
   * The LR lists overlap the Wilcoxon top-100 only weakly (Jaccard 0.08 in TCGA, 0.05 in
     METABRIC).
   * But 88-90 % of the counterfactual genes are DE, and 91-97 % move in the DE direction.
   * DE emphasises the ER/luminal and basal programmes. The classifiers move tumours mainly
     through proliferation (19 % of LR genes in both cohorts, 7-9x enriched) and, in TCGA,
     the HER2 amplicon.
   * This also holds at the level of co-expression modules, so it is not an artefact of
     picking different members of one module.
4. **Robust cost orderings.** These hold under balanced-training LR (the main analysis),
   original-training LR and a model-free distance, in both TCGA and METABRIC:
   * LumA <-> LumB is the cheapest transition.
   * Basal is the most distant subtype.
   * HER2-E lies between the luminal subtypes and Basal: it is Basal's cheapest exit, and
     closer to Basal than either luminal subtype is.
5. **Not robust.** Directional asymmetries depend on the subtype mix of the training data.
   * Leaving Basal for LumA costs 1.45x the reverse move with the original TCGA LR. It costs
     0.73x after balancing in TCGA and 1.36x after balancing in METABRIC.
   * Without a model the ratio is 1.12-1.21.
   * Also not robust: which luminal subtype is further from Basal, and HER2-E's nearest
     subtype.

## Limitations

* **No causal claims.** A counterfactual is the cheapest change that flips a classifier.
  It does not show that a tumour could or would change in that way.
* **Circular labels.** The PAM50 labels are themselves computed from expression data that
  overlap the features. Set B (PAM50 genes removed) reduces this circularity but does not
  remove it.
* **Model dependence.** Costs depend on the model and its training mix. Only orderings that
  hold under every measure in both cohorts are reported as robust findings.
* **Platforms.** TCGA (RNA-seq) and METABRIC (microarray) differ in platform, so raw costs
  are not compared. Only orderings, ratios and gene/module overlaps are.
* **Not modelled.** Tumour purity and stromal/immune content are not modelled. Some
  modules (stroma, immune) may reflect sample composition.
* **Small groups.** Normal-like and claudin-low tumours are excluded. HER2-E is the smallest
  and hardest class, and the clinical and survival comparisons rest on small groups.
* **Limited DiCE baseline.** DiCE on the MLP was run only on a 40-tumour subset.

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
  Stage 3 would mostly reflect which fold a tumor fell into.
  * **Before the switch to a global C,** each fold chose its own C. It used the one-SE rule
    on its own 3-fold inner CV: the sparsest C within one SE of the best mean macro-F1.
    This gave C = 0.03-1.0 and 177-1,177 non-zero genes in set A, and C = 0.03-1.0 and
    190-1,215 in set B.
  * **For comparison,** taking the best mean inner macro-F1 without the one-SE rule gives
    C = 0.1-1.0 (316-1,177 genes) in A and C = 0.3-3.0 (574-1,859 genes) in B.
  * **Source:** `results/tables/lr_per_fold_c_selection.csv`, column `rule`; reproduced by
    `src/lr_per_fold_c.py`.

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
| RF | A | 0.928 | 0.818 | 0.842 | 0.985 | 0.86 / 0.82 |
| RF | B | 0.926 | 0.813 | 0.868 | 0.988 | 0.89 / 0.85 |

Brier = multiclass Brier score (sum over classes, range 0-2); ECE = top-label expected
calibration error (10 bins). Class weighting shifts probabilities toward minority classes,
which slightly worsens calibration; this is accepted because Stage 3 needs every class to
be reachable.

Removing the PAM50 genes costs only ~1 point of macro-F1: the subtype signal is spread over
many co-expressed genes. Basal-like is almost perfectly separated (F1 0.98-0.99); most
errors are LumA <-> LumB (6-16 % of each), the known continuum between the two luminal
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
  differ strongly between retraining seeds (Jaccard ~0.15) and agree with the LR sets
  only at Jaccard ~0.04-0.05. We treat this as a result in itself (see "MLP seed
  instability is a finding" in Stage 4), not as noise to be averaged away.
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

## Transition map (Stage 4)

**Design decisions.**

* The main analysis uses the sparse counterfactuals of the elastic-net **LR**
  (feature sets A and B, seed 42).
* The MLP is used only as a robustness check, through **consensus genes**. For each query
  that is usable in all three model seeds, a gene counts as consensus if it changed in at
  least 60 % of the seeds (>= 2 of 3). Its consensus change is the median over those seeds.
* Some queries already have their target predicted by the out-of-fold model
  (`orig_pred == target`; zero or near-zero change). These are **excluded** from the
  transition map and the cost matrix. There are 72 such queries for LR-A and 81 for LR-B,
  one per misclassified tumour. Those tumours are reported separately as
  **model-borderline tumours**.
* For the queries that remain, the "source" subtype is always the PAM50 label.

**Stage 3 metrics with and without already-target queries.** Full table:
`cf_method_metrics_both.csv`.

| method | model | set | queries (all / excl.) | validity (all / excl.) | genes changed, median (all / excl.) | L1, median (all / excl.) |
|---|---|---|---|---|---|---|
| sparse | LR | A | 2835 / 2763 | 1.000 / 1.000 | 11 / 11 | 39.3 / 40.0 |
| sparse | LR | B | 2835 / 2754 | 1.000 / 1.000 | 11 / 12 | 38.4 / 39.2 |
| sparse | MLP | A | 2835 / 2734 | 1.000 / 1.000 | 98 / 101 | 300.7 / 308.7 |
| sparse | MLP | B | 2835 / 2732 | 1.000 / 1.000 | 93 / 95 | 281.2 / 289.5 |
| DiCE (top-200) | LR | A | 2835 / 2763 | 0.823 / 0.818 | 183 / 183 | 283.4 / 286.1 |
| DiCE (top-200) | LR | B | 2835 / 2754 | 0.813 / 0.809 | 182 / 183 | 274.4 / 277.8 |
| DiCE (top-200) | MLP<sup>a</sup> | A | 120 / 115 | 0.117 / 0.078 | 183 / 183 | 241.5 / 251.3 |
| DiCE (top-200) | MLP<sup>a</sup> | B | 120 / 115 | 0.142 / 0.104 | 183 / 183.5 | 228.3 / 235.7 |
| nearest real | LR | A | 2835 / 2763 | 0.990 / 0.990 | 1858 / 1858 | 2700 / 2708 |
| nearest real | LR | B | 2835 / 2754 | 0.992 / 0.992 | 1856 / 1857 | 2674 / 2688 |

<sup>a</sup> DiCE on the MLP was run only on a fixed random subset of 10 tumours per
subtype (40 tumours, 120 queries). The same footnote is carried in the `footnote` column
of the Stage 4 method table (`results/tables/cf_method_table.csv`). The final Table 1 is
`results/tables/summary.csv` (Stage 7, `src/summary.py`).

Excluding the already-target queries changes almost nothing for the sparse LR. For the
MLP, the median gene count rises by 2-3.

**Transition genes.** `results/tables/transition_genes.csv` has one row per (set, source,
target, gene), with these columns:

* selection frequency: the share of the pair's tumours whose counterfactual changes the
  gene by more than 0.1 log2;
* direction and the share of increases;
* median and mean change among the tumours that change the gene;
* a PAM50 flag.

Fig 4 (`fig4_top_transition_genes_A.png`, `_B.png`) shows the top 15 genes per pair.

* **Set A.** The top genes recover known biology. GRB7 and ERBB2 rise for every move
  into HER2-E. For every move into Basal, FOXC1 rises and GPR160 falls; the reverse holds
  for moves out of Basal. Proliferation genes (BIRC5, NUF2, ASPM, KIF14, TPX2) rise for
  LumA -> LumB and fall for LumB -> LumA.
* **Set B.** Without the PAM50 genes, the model uses substitutes from the same programmes:
  * MIEN1 and PGAP3 (the ERBB2 amplicon) for HER2-E;
  * TPX2, KIF14, ASPM and AURKB (proliferation) for the luminal pair;
  * CPA4, FBN3, ROPN1 and SIDT1 for Basal.
* **Sparsity masks some known markers.** The elastic net keeps one representative of each
  correlated module, so classical markers such as ESR1, PGR, GATA3 and KRT5 are rare or
  absent. In set A, ESR1 appears in only 3 pairs. This is a property of sparse
  explanations; Stage 5 compares it with differential expression.

**Transition-cost matrix** (`transition_cost_matrix.csv`; Fig 3). Values are the median L1
in log2 units, with the median number of genes changed in brackets, LR, set A:

| source \ target | LumA | LumB | HER2-E | Basal |
|---|---|---|---|---|
| LumA | - | 21 (7) | 41 (12) | 53 (14) |
| LumB | 12 (5) | - | 29 (8) | 50 (13) |
| HER2-E | 39 (11) | 28 (8) | - | 37 (9) |
| Basal | 77 (20) | 66 (20) | 38 (11) | - |

* **Cheapest moves.** The luminal pair is the cheapest (LumB -> LumA 12, LumA -> LumB 21).
* **Basal.** Basal is the most isolated subtype. Its cheapest exit is to HER2-E (38);
  leaving Basal for a luminal subtype costs 66-77, about 1.3-1.5x more than the reverse
  direction (50-53).
  *Stage 5b: this 1.3-1.5x asymmetry is largely an effect of the LumA-dominated training
  mix. It reverses after balanced retraining, and model-free distances show only ~1.1x;
  see "Is the Basal -> luminal cost asymmetry real?".*
* **HER2-E.** HER2-E sits in the middle, at 28-39 to every subtype.
* **Robustness.**
  * Set B gives the same ordering, with Basal -> luminal moves slightly dearer (74-87).
  * Restricting to correctly classified tumours changes the medians by at most 1.3.
  * The MLP's costs are ~10x higher in absolute terms but keep the same ordering (Basal ->
    LumA most expensive, LumB -> LumA cheapest).

**Robustness: MLP consensus genes** (`transition_genes_mlp_consensus.csv`,
`lr_vs_mlp_consensus_overlap.csv`, `mlp_consensus_summary.csv`).

* **Consensus sets.** A consensus set has a median of 55 genes in set A and 53 in set B
  (LR: 11-12), and only 0.07 % of queries end up with an empty consensus.
* **Agreement with the LR on direction.** Whenever a gene is among the top 50 of both
  models for a pair, its direction agrees in **100 %** of cases.
* **Agreement with the LR on gene identity.** This part is partial:
  * top-50 Jaccard 0.13 in set A (range 0.03-0.27) and 0.16 in set B;
  * across pairs, 32 % (A) and 38 % (B) of the MLP's top-15 consensus genes are selected
    by the LR at least once;
  * per-query Jaccard is ~0.06.
* **Where they agree most.** Agreement is highest for the luminal pair (top-15 Jaccard
  0.30-0.36; 60-80 % of the MLP's top-15 genes are also used by the LR). It is lowest
  for moves into Basal or HER2-E (set A top-15 Jaccard 0-0.07; set B 0-0.20).

**MLP seed instability is a finding** (`seed_stability_pair_level.csv`). The LR
reproduces itself across seeds, but the MLP does not:

* LR: per-tumour Jaccard 0.98 and pair-level top-50 Jaccard 0.97.
* MLP: per-tumour Jaccard 0.15-0.16. Aggregating over tumours helps only partly: the
  pair-level top-50 Jaccard is 0.27-0.28 (range 0.12-0.59).

We checked whether the seeds simply swap co-expressed genes for one another. For 400
sampled queries per set, each gene used by only one seed was compared with the genes used
only by the other seed. Its highest correlation with them was only slightly above that
with random genes:

* median max |r| 0.43 vs 0.42 in set A, and 0.41 vs 0.40 in set B;
* Wilcoxon p < 0.001, but a negligible effect size.

So a different MLP seed does not reach the same boundary through correlated proxies. It
learns a different, dense decision surface that can be crossed through many unrelated
small changes.

The practical conclusion is that a counterfactual explanation is a property of the
fitted model, not of the tumour alone. Only a sparse, well-regularised model gives
per-tumour explanations that reproduce, and agreement with the MLP should be read at the
level of direction and pathway, not of exact genes.

**Borderline tumours.**

* **Model-borderline tumours** (`borderline_tumours.csv`, `borderline_shift_counts.csv`)
  are those that the out-of-fold LR already places in another subtype: 72 in set A and 81
  in set B. Shifts in set A:

  | from | to | count |
  |---|---|---|
  | LumA | LumB | 37 |
  | LumB | LumA | 12 |
  | LumA | HER2-E | 7 |
  | LumB | HER2-E | 6 |
  | Basal | HER2-E | 5 |
  | HER2-E | LumB | 4 |
  | HER2-E | LumA | 1 |

* **Low-cost borderline tumours.** Among correctly classified tumours, the per-tumour cost
  is the cheapest exit, i.e. the minimum L1 over the tumour's targets
  (`patient_transition_cost.csv`; `figS1_patient_transition_cost.png`). The lowest 10 % of
  this cost (L1 <= 4.4 in set A) define the low-cost borderline group: 88 tumours in set A
  (41 LumA, 35 LumB, 12 HER2-E, 0 Basal).
* **Within-subtype version.** Because the overall cut-off contains no Basal tumours, a
  second version takes the lowest 10 % within each subtype.

**Clinical comparison** (`borderline_clinical_comparison.csv`, `borderline_subtype_composition.csv`).

* **Data.** Clinical data are the GDC clinical cart of the previous project
  (`clinical.tsv`, `follow_up.tsv`, copied to `data/raw/clinical/`), described in
  `src/clinical.py`:
  * age at index;
  * AJCC pathologic stage, grouped as I-IV;
  * ER and PR by IHC;
  * HER2 by FISH, otherwise IHC.
* **Tests.** Each borderline group is compared with all other correctly classified
  tumours, unadjusted (Mann-Whitney U, chi-square, Fisher) and adjusted for PAM50 subtype
  (OLS for age, Cochran-Mantel-Haenszel for binary variables). BH correction is applied
  within each table.
* **Low-cost group.** It is more often ER+ or HR+ than the rest (set A: ER+ 93 % vs 74 %,
  unadjusted BH p < 0.001). Most of this reflects its luminal composition:
  * after subtype adjustment the difference is not significant in set A (BH p >= 0.20);
  * in set B it is borderline (BH p = 0.04);
  * with the within-subtype definition it disappears (set A: ER+ 76 % vs 76 %).

  Age and stage do not differ.
* **Model-borderline group.** It is more often clinically HER2-positive (set A: 32 % vs
  18 %; subtype-adjusted CMH p = 0.003, BH p = 0.04). This fits LumA, LumB and Basal
  tumours drifting toward HER2-E. However, the effect is weaker and not significant in set
  B (28 % vs 18 %, BH p = 0.47), so it is a hypothesis, not a result.

**Survival** (overall survival, `borderline_survival.csv`).

* **Events.** There are 126 deaths among the 945 tumours (943 with follow-up). The low-cost groups have 13-15 deaths, so the
  analysis was run for them. The model-borderline group has only 7-9 deaths, below the
  pre-set minimum of 10, so no survival test was run for it.
* **Results.** No association survives adjustment. The log-rank p-values are 0.08 and
  0.46 (set A, overall and within-subtype definitions) and 0.10 and 0.04 (set B). Cox
  models adjusted for age, stage III/IV and subtype give HRs of 1.18-1.69, all with 95 %
  CIs including 1 (p >= 0.086).
* **Power.** With ~15 events, the analysis has power only for large effects.
* **Implementation.** The log-rank and Cox (Breslow ties) code is our own, because
  lifelines requires pandas < 3. It was checked against lifelines 0.30 on this cohort:
  the log-rank statistic is identical, and the Cox coefficients agree to 3 decimals
  (lifelines uses Efron ties).

## Counterfactual genes versus differential expression (Stage 5)

Code: `src/de_compare.py` (~40 s; reads the Stage 3 cache and the Stage 4 tables).

### Method

* **DE baseline.**
  * Test: two-sided Wilcoxon rank-sum test on log2(CPM+1) for each subtype pair, using all 945
    tumours and the 15,190 expressed genes. This is descriptive: no model is fitted, so
    cross-fitting is not needed.
  * BH correction within each pair.
  * log2FC = difference of the group means of log2(CPM+1), target minus source.
  * Output: `de_wilcoxon.csv.gz`.
* **Fair comparison.** A counterfactual can only change genes its fold model was given. The DE
  ranking is therefore restricted to the model gene universe of each set: the union of the
  per-fold top-2000 variance genes (2,126 genes in A, 2,124 in B).
  * DE top-100 = the 100 genes with BH p < 0.05 and the largest |log2FC|.
  * Restricting matters most for LumA vs LumB: 18 % of the unrestricted DE top-100 lies
    outside the set-A universe, against 0 % for every other pair
    (`de_top_in_model_universe.csv`).
* **Counterfactual (CF) lists.**
  * Per transition direction: the genes ranked by selection frequency (Stage 4).
  * The LR changes only 29-87 genes per direction, so its whole list is used. The MLP
    consensus contributes its top 100.
  * DE is symmetric within a pair, so S->T and T->S share one DE list. CF lists are
    direction-specific.
* **Metrics** (`de_vs_cf_comparison.csv`):
  * Jaccard with the DE top-100;
  * the share of CF genes that are DE-significant;
  * the median DE rank of the CF genes;
  * direction concordance (sign of the CF change vs sign of the log2FC);
  * two Spearman correlations:
    * over the whole universe, CF selection frequency (0 if never selected) vs DE |log2FC|;
    * within the CF list.

### DE and the counterfactuals answer different questions

Values are medians over the 12 transition directions, with the range in brackets.

| | LR A | LR B | MLP consensus A | MLP consensus B |
|---|---|---|---|---|
| Jaccard with DE top-100 | 0.08 (0.04-0.14) | 0.07 (0.04-0.14) | 0.01 (0-0.14) | 0.01 (0-0.10) |
| Share of CF genes in DE top-100 | 0.21 | 0.18 | 0.02 | 0.02 |
| Share of CF genes DE-significant | 0.88 | 0.89 | 0.94 | 0.93 |
| Median DE rank of CF genes (of ~2,125) | 322 | 363 | 699 | 698 |
| Direction concordance with DE | 0.97 | 0.95 | 1.00 | 1.00 |
| Spearman, whole universe | 0.13 | 0.12 | 0.12 | 0.11 |

* **Mostly DE, rarely top DE.** Almost all counterfactual genes are DE between the two
  subtypes (88-94 %), and they move in the DE direction (95-100 %). Few of them are among the
  100 most strongly changed genes.
* **Why.**
  * DE ranks genes by the size of the mean difference.
  * The counterfactual ranks genes by how cheaply they move the classifier. For the LR this is
    the logit change per log2 unit, |w_target - w_source| / sd. The L1 cost is paid per log2
    unit, so a gene with a strong but widely spread signal is expensive to use.
  * Correlated genes also share or lose their weight in the elastic net.
* **Best and worst agreement.**
  * Best for the luminal pair: LR A Jaccard 0.13-0.14; 52 % of the LumB->LumA CF genes are
    in the DE top-100.
  * Worst for moves from Basal to the luminal subtypes (Jaccard 0.04-0.06), which are also
    the most expensive transitions (Stage 4).
* **MLP consensus.** Its genes overlap the DE top-100 even less (median 1-2 %), although 94 %
  of them are DE-significant. The MLP spreads the change over many moderately DE genes.

![DE vs CF](results/figures/fig5_de_vs_cf.png)

### Counterfactual-only genes

`cf_only_genes.csv` lists the CF-list genes that are not in the DE top-100. For the LR there
are 529 such gene-direction entries in set A and 559 in set B.

* **DE but below the top 100.** 465 (A) and 495 (B) of them are DE-significant, only
  lower-ranked. Their direction matches DE in 92-93 %.
* **Not DE at all.** 64 entries in each set (35 distinct genes) are not DE (BH >= 0.05). Only
  66-72 % of these move in the DE direction, so they act as model-specific adjusters.
  * 45 of the 64 occur in transitions into or out of LumB.
  * Example: FADS1 rises in 98 % of Basal->LumB counterfactuals with no mean difference
    (log2FC 0.07, BH p = 0.35).

**Do CF-only genes matter in specific patient groups?** (`cf_only_patient_groups.csv`)

* **Test.** For each CF-only gene of the main LR, selection (|change| > 0.1) was compared
  between a patient group and the other tumours of the same transition direction. The groups
  are clinical ER+, clinical HER2+, Stage 4 low-cost, and Stage 4 model-borderline.
* **Adjustment.** Analyses were stratified by tertile of the number of genes the
  counterfactual changes. Tumours that are further away need more genes, which would
  otherwise make every gene look group-specific.
* **p-values.** From 5,000 within-stratum permutations of the CMH statistic. The asymptotic
  CMH p was unreliable with the sparse cells here; it reached 1e-37 for 12/37 vs 0. BH
  correction was applied over the 3,608 testable tests (of 4,352; a test needs at least
  5 tumours in and out of the group, and at least one selected and one unselected tumour).

Results:

* **Clinical HER2+ luminal tumours.**
  * 7 group-specific genes in set A and 8 in set B, all biologically coherent.
  * To leave their subtype towards Basal or LumA, their counterfactuals lower the HER2
    amplicon. In set A this is ERBB2 or GRB7. Example: LumB->Basal, ERBB2 is selected in 27 %
    of HER2+ vs 0 % of HER2- tumours (BH p = 0.009).
  * In set B, where ERBB2 and GRB7 are absent, the same role is taken by the amplicon
    neighbours MIEN1 and PGAP3. Example: LumB->Basal, MIEN1 38 % vs 5 %.
  * So, for this subgroup the counterfactual reports a patient-specific HER2-amplicon
    component that a pooled subtype-vs-subtype DE does not single out.
* **Low-cost and model-borderline tumours.** 20-49 group-specific genes per set. These are
  mostly proliferation genes (TPX2, KIF14, ASPM, UBE2C, NUF2), chosen less often by tumours
  that are already close to the target. For example, LumA->Basal: TPX2 in 32 % of low-cost
  vs 71 % of other tumours.
* **ER status.** 0 group-specific genes in set A and 1 in set B (PPP1R14C, Her2->Basal),
  so ER status adds nothing beyond subtype.

### Known biology

`known_biology.csv` gives, per gene and direction:

* DE log2FC and BH p;
* whether the gene is a fold feature, whether it has a non-zero LR coefficient, and its LR
  log2-unit weight rank;
* LR and MLP-consensus selection frequency and median change.

`known_biology_summary.csv` gives one row per gene.

| Gene | DE in directions (of 12) | Set-A feature / LR non-zero (folds) | LR A: directions selected (max share) | Note |
|---|---|---|---|---|
| ESR1* | 12 | 5 / 5 | 3 (0.03) | log2-unit weight rank >= 19, so it is outcompeted by cheaper genes |
| PGR* | 12 | 5 / 5 | 0 | |
| FOXA1* | 10 | 5 / 5 | 3 (0.09) | |
| GATA3 | 10 | 5 / 4 | 0 | |
| XBP1 | 10 | 5 / 5 | 0 | |
| ERBB2* | 10 | 5 / 5 | 12 (0.89) | |
| GRB7* | 6 | 5 / 5 | 12 (1.00) | |
| STARD3 | 10 | 0 / 0 | - | never among the top-2000 variance genes |
| FOXC1* | 12 | 5 / 5 | 7 (1.00) | all Basal transitions |
| KRT5* | 12 | 5 / 5 | 0 | |
| KRT14* | 10 | 5 / 5 | 0 | |
| KRT17* | 12 | 5 / 5 | 4 (0.74) | Basal->LumB |
| SOX10 | 10 | 5 / 0 | 0 | zero LR coefficient |
| EN1 | 12 | 5 / 0 | 0 | zero LR coefficient |

\* PAM50 gene (not available in set B).

* **Every known gene is a strong DE gene** (|log2FC| up to 6.4). Wherever the
  counterfactuals select one, the direction agrees with DE and biology:
  * ERBB2 and GRB7 rise into HER2-E and fall out of it;
  * FOXC1 rises into Basal and falls out of it.
* **Most luminal and basal markers are DE but not used by the counterfactuals.** This is
  explained by what a sparse counterfactual minimises, not by missing signal:
  * Across the 156 set-A gene x direction cells (STARD3 excluded), LR selection
    frequency correlates with the log2-unit weight rank (Spearman rho = -0.43).
  * A typical LR counterfactual changes only 5-20 genes. Only genes near the top of that
    ranking are used.
  * ESR1 ranks 19th or lower in every direction. In LumB->HER2-E, GRB7 ranks 1st and ERBB2
    6th.
* **Set B.** GATA3, XBP1, SOX10 and EN1 remain available but are never selected by the LR.
  The MLP consensus picks XBP1 in 5 directions, with share <= 0.12.

![Known biology](results/figures/fig6_known_biology.png)

### Enrichment

* **Setup.**
  * Libraries: Enrichr MSigDB_Hallmark_2020 and GO_Biological_Process_2025, downloaded once
    with gseapy 1.3.2 and cached under `data/external/genesets/`.
  * Test: over-representation (hypergeometric, `gseapy.enrich`) with the model gene universe
    as background.
  * Gene lists: up and down genes separately, per direction, for DE top-100, LR and MLP
    consensus.
  * Significance: BH < 0.05. Outputs: `enrichment.csv.gz` and
    `enrichment_term_agreement.csv`.
* **DE is dominated by estrogen response.** Estrogen Response Early/Late are significant in
  18/16 of the DE lists; proliferation (E2F, G2-M, mitotic spindle) only for LumA vs LumB.
* **Counterfactuals are dominated by proliferation.**
  * LR lists: E2F Targets, G2-M Checkpoint or Mitotic Spindle in 18 lists (10 in A, 8 in B);
    estrogen response in only 3.
  * Proliferation is up for LumA->LumB, LumA->HER2-E and LumA->Basal, and down for
    LumB/HER2-E/Basal->LumA. The MLP consensus shows the same pattern.
  * For HER2-E, GO BP adds ERBB signalling / peptidyl-tyrosine phosphorylation
    (Basal->HER2-E up).
* **Interpretation (hypothesis).** The classifiers separate subtypes most cheaply through the
  proliferation axis, while the largest mean differences lie on the estrogen axis.
* **Agreement of significant Hallmark terms** (mean Jaccard per list):
  * LR A vs LR B: 0.55;
  * LR vs MLP consensus: 0.31 (A) and 0.35 (B);
  * LR vs DE: 0.14-0.16.

  GO BP terms agree less (0.05-0.33), because the term sets are larger and more specific.

![Hallmark enrichment](results/figures/fig7_enrichment_hallmark.png)

### Robustness

All in `cf_gene_list_robustness.csv` unless noted.

* **LR seeds.** Gene lists of seeds 43/44 vs 42 have a median Jaccard of 0.98 (min 0.90). All
  DE-comparison metrics are unchanged to two decimals (`de_vs_cf_comparison.csv`, variants
  `lr_seed43` and `lr_seed44`).
* **LR vs MLP consensus.** Median Jaccard 0.11 (A) and 0.12 (B). The two models use different
  genes from the same programmes (shared Hallmark terms, 100 % direction agreement on shared
  genes; Stage 4).
* **Set A vs set B (LR).**
  * Median Jaccard 0.55. Excluding the PAM50 genes of set A, it is 0.66 (range 0.38-0.74).
  * 218 of the 690 set-B gene-direction entries (97 distinct genes) are new in set B.
  * Half of the new entries correlate at |r| > 0.7 with a PAM50 gene in the same direction's
    set-A list (median |r| 0.70; `set_b_transition_genes.csv`).
* **Which genes take over in set B:**
  * HER2 amplicon: PGAP3 for ERBB2 (r 0.86), shown in 67-82 % of HER2-E exits; GSDMB for
    GRB7 (r 0.64);
  * proliferation: AURKB for UBE2C, PLK1 for CDC20, MCM10/DEPDC1/KIF20A/PRR11 for CEP55,
    KIF18B for BIRC5, TPX2 for MELK;
  * basal keratins: KRT6B for KRT17 (r 0.81);
  * FOXC1: RGMA and L3MBTL4 (r 0.70-0.79).

  The PAM50 genes are replaced by co-expressed neighbours, not by new biology. This is why
  set B keeps the same cost ordering (Stage 4) and the same enrichment.

## Modules and the cost asymmetry (Stage 5b)

Code:

* `src/modules.py` (~2.5 min);
* `src/asymmetry.py`: `--fit` once (~1.7 h, cached and resumable), then a summary run
  (~15 s).

### Co-expression modules

* **Gene space.** The modules use the same genes the models use: the per-fold top-2000
  variance genes (union 2,126 in set A, 2,124 in set B).
* **Data.** Training tumours of each fold only; no subtype labels are used.
* **Clustering.**
  * In each fold: Spearman correlation, distance 1 - |rho|, average-linkage hierarchical
    clustering.
  * Cut height: chosen per fold by the mean silhouette over 1 - |rho| = 0.30-0.80 (step 0.05).
    The fold optima were 0.60 in every set-A fold and 0.55-0.60 in set B. The median, 0.60,
    is used: inside a module the average |rho| is at least 0.4.
* **Consensus.** Two genes share a consensus module if they are together in a majority of
  the folds that have both. The fold-to-consensus adjusted Rand index is 0.85 (A) and
  0.83 (B).
* **Direction.** Each gene gets a sign relative to its module hub, so anti-correlated
  members of a module are compared on one axis.
* **Separation is weak.** The silhouette is low (0.09): gene-gene correlation in a tumour
  cohort is a continuum. It is used only to choose the cut height.
* **Outputs:** `coexpression_modules_{A,B}.csv`, `module_summary.csv`,
  `module_silhouette.csv`, `module_contents.csv`.

Result (set A): 919 modules. Of these, 671 are singletons and 41 are "core" modules with
at least 5 genes; core modules hold 949 genes. The large modules are clearly biological:

| Module | Genes | Content |
|---|---|---|
| M1 | 144 | stroma / ECM (COL3A1 hub) |
| M2 | 134 | luminal / ER: ESR1, PGR, FOXA1, GATA3, XBP1, BCL2, NAT1, AR |
| M3 | 117 | immune (CD2 hub) |
| M4 | 116 | basal: KRT5, KRT14, KRT17, FOXC1, SFRP1, EGFR, CDH3, SOX10 |
| M5 | 60 | adipose |
| M6 | 47 | proliferation: MKI67, TOP2A, BIRC5, UBE2C, TPX2, AURKB, ... |
| M7 | 27 | interferon |
| M13 | 14 | luminal secretory: TFF1, AGR2, SPDEF, MLPH |
| M40 | 5 | HER2 amplicon: ERBB2, GRB7, MIEN1, PGAP3, PNMT |

### Gene-level vs module-level agreement

`module_level_comparison.csv`, `module_usage.csv`. Values are medians over the 12
directions:

* **Gene Jaccard:** the Stage 5 lists.
* **Module Jaccard:** the sets of core modules the lists touch.
* **Composition cosine:** cosine similarity of the lists' gene counts per core module.
* **Random baseline:** the same statistics for random gene lists of equal sizes.

| Set | Comparison | Gene Jaccard | Module Jaccard (random) | Composition cosine (random) | Module direction agreement |
|---|---|---|---|---|---|
| A | LR vs DE | 0.08 | 0.22 (0.36) | 0.61 (0.75) | 1.00 |
| A | MLP consensus vs DE | 0.01 | 0.31 (0.42) | 0.57 (0.81) | 1.00 |
| A | LR vs MLP consensus | 0.11 | 0.38 (0.37) | 0.80 (0.75) | 1.00 |
| B | LR vs DE | 0.07 | 0.22 (0.37) | 0.61 (0.74) | 1.00 |
| B | MLP consensus vs DE | 0.01 | 0.27 (0.42) | 0.61 (0.82) | 1.00 |
| B | LR vs MLP consensus | 0.12 | 0.32 (0.37) | 0.85 (0.75) | 1.00 |

* **Agreement rises at module level, but against DE it stays below chance.**
  * Module-level Jaccard is higher than gene-level Jaccard, as expected.
  * Counterfactual and DE lists agree less than random lists of the same size. This is
    because both are concentrated, but in different modules. Random lists spread over the
    large modules and overlap by default.
  * Where a counterfactual list and DE share a module, they agree on its direction (100 %).
* **Which modules each list uses** (share of list genes per module, set A; enrichment over
  the module's share of the universe in brackets):
  * **DE top-100:** luminal M2 25 % (3.9x), basal M4 18 % (3.2x), luminal-secretory M13 5 %.
  * **LR:** proliferation M6 19 % (8.7x), luminal M2 9 %, basal M4 9 %, HER2 amplicon
    M40 6 % (25x).
  * **MLP consensus:** proliferation M6 11 % (4.9x). Only 36 % of its genes lie in any core
    module, against 45 % of the universe. The MLP spreads its changes over weakly
    co-expressed genes.
* **The two models agree at programme level.** LR and MLP consensus share few genes (gene
  Jaccard 0.11-0.12) but have similar module compositions (cosine 0.80-0.85, above the
  random 0.75).

So the Stage 5 conclusion holds at module level: the classifiers and DE emphasise different
programmes (proliferation/HER2 amplicon vs ER/basal). The difference is not a gene-level
artefact of choosing different members of the same module.

![Module-level agreement](results/figures/fig8_module_level_agreement.png)

### Known genes that the counterfactuals do not select: their module representative

Sources: `known_gene_modules.csv` (per gene and direction) and
`known_gene_modules_summary.csv`. The representative is the most frequently changed module
member in each direction; rho is the fold-averaged Spearman correlation with the known gene.

| Known gene | Module | LR A: gene itself selected / module used (directions) | LR A representative (rho) | LR B representative (rho) |
|---|---|---|---|---|
| ESR1, PGR, FOXA1, GATA3, XBP1 | M2 luminal | ESR1 3/12, FOXA1 3/10, others 0 / module 10-12 | IGF1R (0.50-0.63), BCL2 (0.52-0.62), CCDC170 (0.62-0.81) | IGF1R, CCDC170, PRLR (0.43-0.51) |
| KRT5, KRT14 | M4 basal | 0 / 7-8 | FOXC1 (0.64 / 0.54), KRT17 (0.86-0.89) | ROPN1 (0.66-0.69), STAC2, CHODL |
| SOX10 | M4 basal | 0 / 7 | FOXC1 | ROPN1, STAC2 |
| ERBB2, GRB7 | M40 HER2 amplicon | 10 / 10, 6 / 6 | the other gene (0.67) | MIEN1 (0.53), PGAP3 (0.75) |
| EN1 | M21 (9 genes) | 0 / 0 | - | - |
| STARD3 | not a model feature | - | - | - |

* **The modules are used even where the marker genes are not.**
  * The LR uses the luminal module in every direction in which ESR1 is DE, through IGF1R,
    BCL2 or CCDC170.
  * It uses the basal module in 7-8 directions, mainly through FOXC1.
* **Direction.**
  * The representative's change, mapped onto the marker through the sign of rho, points the
    DE way in 75-100 % of directions (luminal module in set A: 67-83 %).
  * The exceptions are the directions with small DE differences, such as LumA <-> LumB for
    ESR1 (log2FC 0.24).
* **MLP consensus.** It uses the luminal module in only 5 directions, through
    single-direction genes. It uses the basal module in 10 directions (L3MBTL4, ANXA8).

### Is the Basal -> luminal cost asymmetry real?

Stage 4 found leaving Basal for a luminal subtype 1.3-1.5x more expensive than the reverse
move. Three checks were run (`asymmetry_bootstrap.csv`, `asymmetry_cost_matrices.csv`,
`asymmetry_balanced_models.csv`, `asymmetry_nn_distances_{A,B}.csv.gz`).

1. **Model-free distance.** For each held-out tumour: the L1 distance (log2 CPM, the fold's
   2000 genes) to the nearest training tumour of the target subtype. This was computed with
   the full pool and with the pool subsampled to the smallest training subtype (5
   subsamples), so pool size cannot drive it.
2. **Balanced retraining.** In every fold the training set was subsampled to 62 tumours per
   subtype (248 in total; 5 seeds). Gene selection, scaling, bounds and the LR (same
   C = 0.1) were refitted, and the sparse counterfactuals regenerated for the same held-out
   tumours.
   * **Size control (set A).** The same training size of 248, but with the original subtype
     proportions. This separates "fewer tumours" from "balanced subtypes".
3. **Bootstrap CIs.** 95 % CIs for the ratio and difference of the two directional medians,
   with tumours resampled within subtype (2,000 resamples).

Ratio = median L1 of the move out of Basal / median L1 of the reverse move (95 % CI); set A
unless stated:

| Measure | Basal -> LumA vs LumA -> Basal | Basal -> LumB vs LumB -> Basal |
|---|---|---|
| LR, main (756 training tumours, class-weighted) | 1.45 (1.35-1.57) | 1.34 (1.23-1.42) |
| LR, 248 tumours, original proportions | 1.32 (1.21-1.40) | 1.18 (1.11-1.27) |
| LR, 248 tumours, balanced subtypes | **0.73 (0.68-0.79)** | 1.05 (0.99-1.12) |
| LR, balanced subtypes, set B | 0.77 (0.72-0.83) | 0.96 (0.90-1.03) |
| Nearest real tumour, full pool | 1.12 (1.11-1.15) | 1.04 (1.01-1.07) |
| Nearest real tumour, size-matched pool | 1.12 (1.10-1.15) | 1.03 (1.00-1.05) |

* **The large LR asymmetry is a property of the trained classifier, driven by the subtype
  mix of the training data.**
  * Shrinking the training set to 248 tumours with the original mix keeps it (1.32).
  * Balancing the subtypes at the same size removes or reverses it (Basal -> LumA becomes
    cheaper, 0.73).
  * The main LR already uses class weights, so the loss is balanced. The sample composition
    still shapes the fitted boundary, the variance-based gene selection and the p01/p99
    bounds.
  * The same applies to the luminal pair: LumB -> LumA is cheaper than LumA -> LumB in the
    main LR (0.58), but much less so after balancing (0.82, set B 0.93).
* **A small asymmetry exists without any model.** Basal tumours are on average 1.12x further
  from their nearest LumA tumour than LumA tumours are from their nearest Basal tumour. This
  holds with a size-matched pool, so it is not caused by the larger LumA pool. For LumB vs
  Basal the model-free asymmetry is negligible (1.03).
* **Revised conclusion.**
  * Basal is the most distant subtype from the luminal ones; this holds in every measure.
  * Leaving Basal is somewhat harder than entering it in the data geometry (~1.1x for LumA).
  * The 1.3-1.5x figure of the main LR is mostly a consequence of training on the natural,
    LumA-dominated mix. It should not be read as a biological property.

![Asymmetry robustness](results/figures/fig9_asymmetry_robustness.png)

## External replication in METABRIC (Stage 6)

Code:

* `src/metabric.py`: build, models, counterfactuals, analysis;
* `src/robust.py`: which cost orderings are robust (both datasets);
* `src/replication.py`: TCGA vs METABRIC side by side.

All steps run with `CST_DATASET=metabric`, which redirects every input and output path
(`data/processed_metabric/`, `results/metabric/`).

### Data and design

* **Source.** cBioPortal datahub `brca_metabric`: Illumina HT-12 v3 log2 intensities,
  PAM50 calls in `CLAUDIN_SUBTYPE` (about 690 MB).
* **Cohort.** 1,608 tumours with one of the four subtypes: LumA 700, LumB 475, HER2-E 224,
  Basal 209.
  * Normal-like and claudin-low tumours are left out, as in TCGA.
  * 20,384 genes; all 50 PAM50 genes are present.
  * Duplicate probes per symbol are averaged.
  * Genes missing in more than 5 % of tumours are dropped; the 11 remaining missing values
    are imputed with the gene median.
* **The TCGA models are not transferred.** RNA-seq counts and microarray intensities have
  different scales, so a TCGA model cannot be applied to METABRIC tumours. Instead the
  whole pipeline is re-run inside METABRIC with the same design:
  * 5-fold cross-fitting, per-fold top-2000 variance genes, sets A and B;
  * elastic-net LR with a global C from pooled inner CV (C = 0.1 in A, 0.03 in B), and the
    MLP and RF;
  * sparse counterfactuals for LR and MLP, with MLP consensus over seeds 42/43/44;
  * co-expression modules;
  * balanced and size-matched stratified LR retraining, with 167 tumours per subtype (the
    smallest training subtype) and 5 subsamples;
  * model-free nearest-tumour distances.
* **What is compared.** Costs are in log2-intensity units, not log2 CPM, so only orderings,
  ratios and gene/module overlaps are compared with TCGA, never raw values.
* **Runtime.** About 7 h on a laptop CPU, run as one sequential process (cached and
  resumable). Parallel processes were about 6x slower per job on this machine.

### Classification

| Dataset | Set | LR macro-F1 | MLP macro-F1 | RF macro-F1 | LR F1 LumA / LumB / HER2-E / Basal |
|---|---|---|---|---|---|
| TCGA | A | 0.91 | 0.88 | 0.89 | see Stage 2 |
| METABRIC | A | 0.85 | 0.83 | 0.85 | 0.90 / 0.83 / 0.76 / 0.90 |
| METABRIC | B | 0.84 | 0.82 | 0.85 | 0.89 / 0.82 / 0.76 / 0.89 |

METABRIC is harder to classify. The METABRIC PAM50 calls were made on the same
microarray, but the LumB and HER2-E boundaries are less sharp.

### Transition costs: balanced training is the main analysis

* **Main analysis.** The Stage 5b checks showed that the LR cost asymmetry depends on the
  subtype mix of the training data. From this stage on, transition-cost comparisons use the
  LR retrained on **equal numbers per subtype** (median over 5 subsamples).
* **Sensitivity analyses.**
  * the LR trained on the natural mix ("original LR"; the Stage 4 numbers);
  * the model-free distance to the nearest real tumour of the target subtype, with a
    size-matched pool.

![Cost matrices by measure](results/figures/fig11_cost_matrices_by_measure_A.png)

Ratio of the median cost of the move out of Basal to that of the reverse move (95 %
bootstrap CI), set A:

| Measure | TCGA Basal->LumA / LumA->Basal | METABRIC | TCGA Basal->LumB / LumB->Basal | METABRIC |
|---|---|---|---|---|
| **Balanced LR (main)** | **0.73 (0.68-0.79)** | **1.36 (1.25-1.45)** | **1.05 (0.99-1.12)** | **1.22 (1.12-1.31)** |
| Original LR (sensitivity) | 1.45 (1.35-1.57) | 2.35 (2.21-2.55) | 1.34 (1.23-1.42) | 1.85 (1.70-1.95) |
| Stratified LR, balanced-run size | 1.32 (1.21-1.40) | 2.17 (2.07-2.27) | 1.18 (1.11-1.27) | 1.69 (1.58-1.84) |
| Model-free, size-matched pool | 1.12 (1.10-1.15) | 1.21 (1.17-1.23) | 1.03 (1.00-1.05) | 1.08 (1.06-1.10) |

* **Balancing shrinks the asymmetry in both datasets.** It goes from 1.45 to 0.73 in TCGA
  and from 2.35 to 1.36 in METABRIC. The same-size stratified control keeps most of it, so
  the change comes from the subtype mix, not from the smaller training set.
* **The datasets disagree on the balanced direction.**
  * In TCGA, balancing reverses the Basal -> LumA asymmetry.
  * In METABRIC, balancing reduces it but keeps it (1.36).
  * The model-free distance shows a small asymmetry in both (1.12 and 1.21), and METABRIC's
    balanced value is close to it.
* **Interpretation.** Leaving Basal for LumA is somewhat harder than the reverse in the data
  geometry of both cohorts (model-free, ~1.1-1.2x). The size of the LR asymmetry is a
  property of the training mix. Its direction under balanced training is not stable across
  cohorts.

### Robust findings: which cost orderings survive every measure in both datasets?

Each ordinal claim was tested under the three measures in both datasets.

* **Bootstrap.** Tumours were resampled within subtype, 2,000 times. Each resampled tumour
  keeps all its target directions.
* **Support.** The share of resamples in which the claim holds.
* **Verdicts.** Holds: support >= 0.95. Reversed: support <= 0.05. Otherwise uncertain.
* **Robust.** A claim is robust only if it holds in all 6 columns.

Sources: `results/tables/robust_orderings.csv` (verdict and support per cell),
`robust_orderings_long.csv`, `cost_matrices_by_measure.csv`.

Set A (set B gives the same verdicts, with the exceptions below):

| Claim | TCGA balanced (main) | TCGA original | TCGA model-free | METABRIC balanced (main) | METABRIC original | METABRIC model-free | Robust |
|---|---|---|---|---|---|---|---|
| LumA <-> LumB is the cheapest pair | holds (1.00) | holds (1.00) | holds (1.00) | holds (1.00) | holds (1.00) | holds (1.00) | **yes** |
| Each luminal subtype's cheapest exit is the other luminal subtype | holds (1.00) | holds (1.00) | holds (1.00) | holds (1.00) | holds (1.00) | holds (1.00) | **yes** |
| Basal is the most distant subtype (mean pair cost) | holds (1.00) | holds (1.00) | holds (1.00) | holds (1.00) | holds (1.00) | holds (1.00) | **yes** |
| Basal's cheapest exit is HER2-E | holds (0.99) | holds (1.00) | holds (1.00) | holds (1.00) | holds (1.00) | holds (1.00) | **yes** |
| HER2-E is closer to Basal than either luminal subtype is | holds (1.00) | holds (1.00) | holds (1.00) | holds (1.00) | holds (1.00) | holds (1.00) | **yes** |
| From each luminal subtype, Basal costs more than HER2-E | holds (1.00) | holds (1.00) | holds (1.00) | holds (1.00) | uncertain (0.89) | holds (1.00) | A: no; **B: yes** |
| Basal <-> LumA is the most expensive pair | reversed (0.00) | holds (1.00) | uncertain (0.25) | holds (1.00) | holds (1.00) | uncertain (0.77) | no |
| LumB is closer to Basal than LumA is | reversed (0.00) | holds (1.00) | uncertain (0.25) | holds (1.00) | holds (1.00) | uncertain (0.77) | no |
| HER2-E's cheapest exit is LumB | uncertain (0.40) | holds (1.00) | holds (1.00) | uncertain (0.26) | reversed (0.01) | reversed (0.00) | no |
| Asymmetry: Basal -> LumA costs more than LumA -> Basal | reversed (0.00) | holds (1.00) | holds (1.00) | holds (1.00) | holds (1.00) | holds (1.00) | no |
| Asymmetry: Basal -> LumB costs more than LumB -> Basal | uncertain (0.93) | holds (1.00) | holds (0.99) | holds (1.00) | holds (1.00) | holds (1.00) | no |
| Asymmetry: LumB -> LumA costs less than LumA -> LumB | holds (0.99) | holds (1.00) | reversed (0.00) | holds (0.99) | holds (1.00) | reversed (0.00) | no |

Set B differences: "From each luminal subtype, Basal costs more than HER2-E" holds
everywhere. Under TCGA balanced training, set B is uncertain for the Basal -> LumB asymmetry (support
0.09) and for LumB -> LumA (0.85).

![Robust orderings](results/figures/fig10_robust_orderings_A.png)

* **Robust in both cohorts and under every measure.** These five claims are the basis of
  the "robust findings":
  1. LumA and LumB are each other's nearest subtype, and their pair is the cheapest.
  2. Basal is the most distant subtype.
  3. HER2-E sits between the luminal subtypes and Basal: Basal's cheapest exit is HER2-E,
     and HER2-E is closer to Basal than either luminal subtype is.
  4. From LumA or LumB, Basal costs more than HER2-E. This is robust in set B; in set A it
     is uncertain only under METABRIC's original LR.
* **Depend on the measure.**
  * Whether Basal is furthest from LumA or from LumB.
  * Whether HER2-E's nearest neighbour is LumB. It is in TCGA; in METABRIC it is LumA or
    Basal.
  * All three directional asymmetries:
    * Basal -> LumA flips under TCGA balanced training.
    * LumB -> LumA "cheaper than the reverse" holds in every classifier but is reversed in
      the model-free distance of both cohorts. It is a classifier property, not a data
      property.

### Genes and modules across cohorts

Sources: `results/tables/replication_*.csv`. Comparisons are restricted to genes in both
cohorts' model gene spaces (1,098 shared genes in set A).

* **Transition genes.**
  * Per direction, the LR lists of the two cohorts share a Jaccard of 0.12 (set A median;
    B 0.14).
  * 30 % of TCGA's top-15 genes appear in METABRIC's list for the same direction.
  * Every shared gene moves in the same direction (100 %).
  * Recurrent genes: GRB7/ERBB2/PMAIP1/FGFR4 towards HER2-E; GPR160/PPP1R14C/RCOR2 towards
    Basal; proliferation genes (CEP55, MELK, TPX2, ASPM, UBE2C); FOXC1 and KRT17 for
    Basal -> LumB.
* **DE vs counterfactuals.** The Stage 5 pattern replicates (medians over 12 directions,
  set A):

  | | TCGA | METABRIC |
  |---|---|---|
  | LR vs DE gene Jaccard | 0.08 | 0.05 |
  | Share of LR genes that are DE | 0.88 | 0.90 |
  | Direction concordance with DE | 0.97 | 0.91 |
  | LR vs DE core-module Jaccard (random lists) | 0.22 (0.36) | 0.31 (0.43) |
  | LR vs DE composition cosine (random) | 0.61 (0.75) | 0.56 (0.66) |

* **Module usage replicates.** METABRIC modules (set A): 1,074 modules, 42 core; cut height
  0.55; fold-to-consensus ARI 0.85. Share of list genes in each programme module, with
  enrichment over the module's share of the universe in brackets:

  | Programme (marker) | List | TCGA | METABRIC |
  |---|---|---|---|
  | Proliferation (MKI67 / TOP2A) | DE | 4 % (2.0x) | 9 % (3.3x) |
  | | LR | **19 % (8.7x)** | **19 % (7.3x)** |
  | | MLP consensus | 11 % (4.9x) | 12 % (4.7x) |
  | Luminal (ESR1) | DE | **25 % (3.9x)** | **11 % (8.0x)** |
  | | LR | 9 % (1.5x) | 4 % (2.9x) |
  | Basal (KRT5) | DE | 18 % (3.2x) | 7 % (5.8x) |
  | | LR | 9 % (1.6x) | 7 % (6.2x) |
  | HER2 amplicon (ERBB2) | DE | 2 % (8.5x) | 2 % (7.0x) |
  | | LR | 6 % (25x) | 2 % (5.7x) |

  * MKI67 is not among METABRIC's top-variance probes, so TOP2A marks the proliferation
    module there. TOP2A is in the same proliferation module as MKI67 in TCGA.
  * In both cohorts the LR concentrates on proliferation and DE on the luminal/ER module.
    The HER2-amplicon emphasis of the LR is weaker in METABRIC.
* **Module structure is only partly shared.**
  * The adjusted Rand index of the two cohorts' modules on shared genes is 0.39 (A) and
    0.49 (B).
  * Module Jaccard: HER2 amplicon 0.80, proliferation 0.66, basal 0.32, luminal 0.17.
  * METABRIC splits the large TCGA luminal module (134 genes) into a smaller ESR1 core (30
    genes: ESR1, FOXA1, GATA3, BCL2, CA12, CCDC170) and a PGR/IGF1R/MYB module.

### Stage 6 summary

* **Replicates in METABRIC:**
  * the cost geometry: LumA <-> LumB nearest, Basal most distant, HER2-E between the
    luminal subtypes and Basal;
  * the DE-vs-counterfactual pattern: low gene overlap, but DE-significant genes moving in
    the DE direction;
  * the proliferation emphasis of the classifiers.
* **Does not replicate, or depends on the measure:**
  * the direction of the Basal <-> luminal asymmetry under balanced training;
  * whether LumA or LumB is further from Basal;
  * HER2-E's nearest subtype;
  * the luminal asymmetry, which disappears in model-free distances.

## How to run

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv -r requirements.txt
.venv/Scripts/python -m src.data          # Stage 1 (Windows path; use .venv/bin/python on Linux/macOS)
.venv/Scripts/python -m src.models        # Stage 2, ~6 min on a laptop CPU
.venv/Scripts/python -m src.lr_per_fold_c  # Stage 2 supplement: per-fold C, 1-SE and max-F1 (~7 min)
.venv/Scripts/python -m src.counterfactuals  # Stage 3, ~4.7 h (resumable)
.venv/Scripts/python -m src.transitions     # Stage 4, ~1 min (reads the Stage 3 cache)
.venv/Scripts/python -m src.de_compare      # Stage 5, ~40 s (downloads 2 Enrichr libraries once)
.venv/Scripts/python -m src.modules         # Stage 5b, ~2.5 min
.venv/Scripts/python -m src.asymmetry --fit # Stage 5b, ~1.7 h once (balanced/stratified LR + CFs)
.venv/Scripts/python -m src.asymmetry       # Stage 5b summary, ~15 s
.venv/Scripts/python -m src.robust          # Stage 6: robust orderings, TCGA + METABRIC (~1 min)
.venv/Scripts/python -m src.replication     # Stage 6: TCGA vs METABRIC tables (~10 s)
.venv/Scripts/python -m src.summary         # Stage 7: Table 1 -> results/tables/summary.csv (~10 s)
.venv/Scripts/python -m pytest -q
```

METABRIC (Stage 6): download `data_mrna_illumina_microarray.txt`, `data_clinical_patient.txt`
and `data_clinical_sample.txt` from the cBioPortal datahub (`brca_metabric`) into
`data/raw/metabric/`, then run with `CST_DATASET=metabric` (bash syntax shown):

```bash
export CST_DATASET=metabric
.venv/Scripts/python -m src.metabric build     # ~2 min
.venv/Scripts/python -m src.metabric models    # classifiers + seeds 43/44
.venv/Scripts/python -m src.metabric cf        # sparse CFs, LR + MLP x 3 seeds (~3.5 h)
.venv/Scripts/python -m src.asymmetry --fit    # balanced/stratified LR (~3 h)
.venv/Scripts/python -m src.metabric analyze   # transition genes, DE, modules, asymmetry (~10 min)
```

### Table 1 and the notebook (Stage 7)

* **Table 1** is `results/tables/summary.csv` (written by `src/summary.py`). It has one row
  per dataset x model x feature set:
  * out-of-fold classification metrics: accuracy, macro-F1, balanced accuracy and F1 per
    subtype;
  * a sparse-counterfactual summary: seed 42, already-target queries excluded;
  * agreement with Wilcoxon DE: medians over the 12 directions.
* **Balanced-training LR.** Its row gives the median over its 5 training subsamples. Each
  subsample's held-out predictions are scored separately.
* **L1 units.** TCGA costs are in log2 CPM and METABRIC costs in log2 intensity, so they
  are not comparable across datasets.
* **The notebook.** `notebooks/analysis.ipynb` walks through all results with Turkish
  explanations.
  * With `RERUN_HEAVY = False` (default) it only reads `results/` and runs in seconds.
  * With `RERUN_HEAVY = True` it reruns the whole pipeline: about 14 h on a laptop CPU,
    cached and resumable.

  To execute it:

  ```bash
  .venv/Scripts/python -m jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb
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
* Curtis C et al. The genomic and transcriptomic architecture of 2,000 breast tumours
  reveals novel subgroups. *Nature* 2012;486:346-352.
* Pereira B et al. The somatic mutation profiles of 2,433 breast cancers refine their genomic
  and transcriptomic landscapes. *Nat Commun* 2016;7:11479.
