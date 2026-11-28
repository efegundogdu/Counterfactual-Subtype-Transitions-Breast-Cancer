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
of Table 1 (`results/tables/summary.csv`, draft; finalised in Stage 7).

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

* **Events.** There are 152 deaths in total. The low-cost groups have 13-15 deaths, so the
  analysis was run for them. The model-borderline group has only 7-9 deaths, below the
  pre-set minimum of 10, so no survival test was run for it.
* **Results.** No association survives adjustment. The log-rank p-values are 0.08 and
  0.46 (set A, overall and within-subtype definitions) and 0.10 and 0.04 (set B). Cox
  models adjusted for age, stage III/IV and subtype give HRs of 1.18-1.69, all with 95 %
  CIs including 1 (p >= 0.09).
* **Power.** With ~15 events, the analysis has power only for large effects.
* **Implementation.** The log-rank and Cox (Breslow ties) code is our own, because
  lifelines requires pandas < 3. It was checked against lifelines 0.30 on this cohort:
  the log-rank statistic is identical, and the Cox coefficients agree to 3 decimals
  (lifelines uses Efron ties).

## How to run

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv -r requirements.txt
.venv/Scripts/python -m src.data          # Stage 1 (Windows path; use .venv/bin/python on Linux/macOS)
.venv/Scripts/python -m src.models        # Stage 2, ~6 min on a laptop CPU
.venv/Scripts/python -m src.counterfactuals  # Stage 3, ~4.7 h (resumable)
.venv/Scripts/python -m src.transitions     # Stage 4, ~1 min (reads the Stage 3 cache)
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
