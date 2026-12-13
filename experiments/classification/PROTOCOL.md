# Experimental Protocol — Topic-level Emerging-Topic Classification (Phase 1)

**Protocol version:** v3 (2026-12-12) — DRAFT, awaiting approval. Nothing below has been run.
**Project title:** *A Comparative Study of Semantic and Temporal Machine Learning Approaches for Early Detection of Emerging Scientific Research Trends.*
**Scope of this phase:** baseline classifiers and ranking baselines on the existing 60-topic feature table. STT, EmergeDETR, LSTM, DLinear and TFT are **out of scope** until baseline results exist and a separate feasibility note is approved (§15).

### Change log
| Version | Changes |
|---|---|
| v1 | initial draft |
| **v2** | **[v2-1]** bootstrap interpretation clarified; 3-of-4 rule re-described as a robustness criterion (§9). **[v2-2]** noise ceiling removed; replaced by a separately reported label-stability (Poisson label-flip) sensitivity analysis with exact definition, assumptions and limitations (§10). **[v2-3]** feature availability audit added, with empirical recomputation results (§5.1). **[v2-4]** exact threshold-selection algorithm, edge cases and isolation tests (§7.2, §12). **[v2-5]** reproducibility manifest specified (§13). Sections touched by v2 are tagged **[v2]**. |
| **v3** | **[v3-1]** §9 rewritten: paired topic-bootstrap intervals are unadjusted (marginal) percentile intervals; two-sided bootstrap p-values defined exactly; Holm applied to the nine p-values only; no interval is called Holm-adjusted; exact decision table. **[v3-2]** random-ranking null defined as the exact convolution of four Hypergeometric(60, 15, 15) distributions, with assumptions, limitations and verification tests (§9.2, §12). **[v3-3]** "independent test years" replaced by "four held-out test years, with possible temporal dependence" (§3, §9). Sections touched by v3 are tagged **[v3]**. |

---

## 1. Integrity rules (binding)

1. Existing files are **read-only**: `src/`, `run_pipeline.py`, `app.py`, `config.py`, `results/`, `data/`, `notebooks/`, `docs/`. All new code and outputs live under `experiments/classification/`.
2. No new data collection; the 5 % sample, the 60 topics and the frozen (≤ 2021) topic model are not changed.
3. Only chronological (rolling-origin) evaluation. No random train/test splits anywhere, including threshold selection.
4. Test years (origins 2021–2024) are never used for any choice: hyper-parameters, thresholds, feature sets, label rules or model selection. Hyper-parameters are fixed in advance (§6).
5. Every reported number is produced by code from saved predictions; no manual edits. Training-set performance is never reported as test performance.
6. All results are reported, including unfavourable ones. A model is described as *better* only under §9.
7. Input files are verified against the SHA-256 hashes in §2 at the start of every run; a mismatch aborts the run.
8. **[v2]** Outputs are written only to a new run directory (§13); a run never overwrites an earlier run's outputs.

## 2. Inputs (read-only)

| File | SHA-256 | Use |
|---|---|---|
| `results/dashboard/topic_counts.csv` | `5f50907a7dcd672b090c6dd6982228737e0d6c6702a756bf9ad6160b3d7b7caa` | labels, count-based baselines |
| `results/dashboard/year_totals.csv` | `86d8c7c279da6fa9e1de224366827f7c15d3f3cda5b027534a45ff9a8a58da8c` | labels |
| `results/dashboard/topic_year_features.csv` | `b9df289aea3354fae2424525881e0475f6255e94cdaa74a312fb412e96eb3de7` | model inputs |
| `results/dashboard/topics.json` | `c39b4942e319e944a20c611da9ffed57b5f3cdcb54288bafa7ad051a0f9ff2a0` | topic labels (reporting), neighbour lists (audit test) |

The Emergence Score is recomputed at each origin *t* by importing the existing `src.emergence_scoring.emergence_score` (not modified), which uses years ≤ *t* only.

## 3. Unit of analysis and folds

* **Row:** (topic *i* ∈ 0..59, origin year *t*). Inputs: features at year *t*. Label: growth from *t* to *t+1*.
* **Usable origins:** 2015–2024 (2013–14 lack feature history; 2025 has no future year) → 600 labelled rows.
* **Outer rolling-origin folds (identical for every model):**

| Test origin *t* | Label year | Training origins | n_train | n_test |
|---|---|---|---|---|
| 2021 | 2022 | 2015–2020 | 360 | 60 |
| 2022 | 2023 | 2015–2021 | 420 | 60 |
| 2023 | 2024 | 2015–2022 | 480 | 60 |
| 2024 | 2025 | 2015–2023 | 540 | 60 |

  A training row with origin *s* is admissible for test origin *t* only if *s* + 1 ≤ *t* (its label is observed by the end of year *t*).
* **Dependence caveat (reported with every result) [v3]:** the 240 test rows come from **four held-out test years, with possible temporal dependence**, and 60 topic series. The years are consecutive and share topics, field-wide shocks and a common frozen topic model, so they are not assumed to be statistically independent. Within a year rows are strongly dependent (exactly 15 positives; shares sum to 1). Claims are never based on 240 i.i.d. rows.

## 4. Labels

Let *c<sub>i,t</sub>* be the topic's sampled paper count and *N<sub>t</sub>* the year total.

```
s_i,t  = c_i,t / N_t
g_i,t  = ln(s_i,t+1 + 0.5/N_t+1) − ln(s_i,t + 0.5/N_t)          # smoothed log share growth (= existing regression target)
r_i,t  = rank of g_i,t among the 60 topics of origin t (1 = largest; ties broken by topic id, ascending)

y_main(i,t)    = 1  iff  g_i,t > 0  AND  r_i,t ≤ 15              # approved definition: positive AND top-quartile
y_share20(i,t) = 1  iff  s_i,t+1 / s_i,t − 1 ≥ 0.20              # sensitivity S1 (unsmoothed share ratio)
```

* The quartile is computed **within each origin year only**, never pooled across years. K = round(0.25 × 60) = 15.
* **Reported fact (re-verified in code, not assumed):** the 75th percentile of *g* is positive in every origin year (min 0.072, 2023), so the positive-growth condition does not change any label in this dataset; `y_main` has exactly 15 positives per year (25 %).
* No ties occur at rank 15/16 in any year (verified); the tie rule exists for determinism.
* `y_share20`: the minimum count for origins 2015–2024 is 2, so there are no zero denominators (asserted in code). Prevalence varies by year (train 28.9 %, test 15.8 %) and is reported as a prevalence shift.

## 5. Feature sets

| Name | Columns | Role |
|---|---|---|
| `T` (temporal) | log_count, log_share, growth_1, growth_2, share_growth_1, share_growth_2, share_growth_mean3, acceleration, volatility3, recent_vs_hist, log_cum_count, topic_age | primary |
| `TS` (temporal + semantic) | `T` + novelty, cohesion, neighbor_share_growth | **primary** |
| `TS+oa` | `TS` + oa_diversity | sensitivity S2 only |

`count` and `share` are excluded as redundant with log_count/log_share. Known caveat: novelty and cohesion are correlated with topic size (novelty vs log_count r = −0.65), so `TS` vs `T` tests these aggregate features, not semantics in general.

### 5.1 Feature availability audit [v2]

**Notation:** *c<sub>i,y</sub>* count, *N<sub>y</sub>* total, *s* share, ℓ<sub>y</sub> = ln(*s<sub>i,y</sub>* + 0.5/*N<sub>y</sub>*), Δℓ<sub>y</sub> = ℓ<sub>y</sub> − ℓ<sub>y−1</sub>. Source code: `src/temporal_features.py:44-86` (temporal), `run_pipeline.py:206-238` (semantic), `src/temporal_features.py:112-123` (neighbour).

**How this was checked.** The 12 temporal features and `neighbor_share_growth` were **recomputed independently** from `topic_counts.csv`, `year_totals.csv` and `topics.json`, using only years ≤ *t* in each window. They matched the saved table for all 780 rows (max |diff| ≤ 1.3e-15; identical NaN pattern). `novelty`, `cohesion` and `oa_diversity` **cannot be recomputed**: the paper embeddings and paper-level OpenAlex labels are not in the repository. For these three the audit relies on reading the code plus checking that the NaN pattern matches the code's rules exactly (it does: cohesion/oa_diversity NaN ⇔ *c* < 3; novelty NaN ⇔ *c* < 3 or no earlier papers).

| Feature | Definition at origin *t* | Latest data used | Available at end of *t*? |
|---|---|---|---|
| log_count | ln(*c<sub>t</sub>* + 0.5) | year *t* | Yes (A) |
| log_share | ℓ<sub>t</sub> | year *t* | Yes (A) |
| growth_1 | ln(*c<sub>t</sub>*+.5) − ln(*c<sub>t−1</sub>*+.5) | *t*−1..*t* | Yes (A) |
| growth_2 | ln(*c<sub>t</sub>*+.5) − ln(*c<sub>t−2</sub>*+.5) | *t*−2..*t* | Yes (A) |
| share_growth_1 | Δℓ<sub>t</sub> | *t*−1..*t* | Yes (A) |
| share_growth_2 | ℓ<sub>t</sub> − ℓ<sub>t−2</sub> | *t*−2..*t* | Yes (A) |
| share_growth_mean3 | mean(Δℓ<sub>t−2</sub>, Δℓ<sub>t−1</sub>, Δℓ<sub>t</sub>), ≥ 2 values | *t*−3..*t* | Yes (A) |
| acceleration | Δℓ<sub>t</sub> − Δℓ<sub>t−1</sub> | *t*−2..*t* | Yes (A) |
| volatility3 | sd(Δℓ<sub>t−2</sub>..Δℓ<sub>t</sub>), ≥ 2 values | *t*−3..*t* | Yes (A) |
| recent_vs_hist | ℓ<sub>t</sub> − ln(mean(*s<sub>2013</sub>*..*s<sub>t−1</sub>*) + 0.5/*N<sub>t</sub>*) | 2013..*t* | Yes (A) |
| log_cum_count | ln(1 + Σ<sub>y≤t</sub> *c<sub>y</sub>*) | 2013..*t* | Yes (A) |
| topic_age | years since first *c* ≥ 5 (−1 if never; left-censored at 2013) | 2013..*t* | Yes (A) |
| **novelty** | 1 − cos(mean embedding of the topic's year-*t* papers, sum of embeddings of all its papers in years < *t*); NaN if *c<sub>t</sub>* < 3 or no earlier papers | year-*t* and earlier paper texts; MiniLM encoder; topic membership | Yes for the data window (A, B, C). Verified by code and NaN pattern only |
| **cohesion** | ‖mean of unit embeddings of the topic's year-*t* papers‖; NaN if *c<sub>t</sub>* < 3 | year-*t* paper texts; encoder; membership | Yes for the data window (A, B, C). Verified by code and NaN pattern only. Biased upward for small *c<sub>t</sub>* |
| **neighbor_share_growth** | mean of share_growth_1 at year *t* over the topic's 5 nearest topics by centroid cosine similarity (self excluded; list from `topics.json`) | *t*−1..*t* counts; centroids fitted on papers ≤ 2021 | Year-*t* data: yes (A). Neighbour lists: yes for test origins ≥ 2021; **not for training origins 2015–2020** (C) |
| oa_diversity *(S2 only)* | normalised entropy of OpenAlex topic labels among the topic's year-*t* papers | year-*t* papers' OpenAlex labels | **No.** Labels come from OpenAlex's current classifier applied retrospectively. Excluded from the primary set |

**Caveats referenced in the table (apply to every row marked):**

* **(A) Retrospective snapshot.** All counts are from the OpenAlex snapshot of 2026-12-01, filtered by OpenAlex's *current* subfield classification. An analyst at the end of year *t* would have seen an earlier, less complete version (indexing lag, later re-classification). No real-time ("as-of") data are available, so this cannot be corrected; it applies equally to all features, baselines and labels.
* **(B) Encoder vintage.** all-MiniLM-L6-v2 was trained on corpora collected up to about 2021. For training origins 2015–2020 the encoder may encode knowledge from after the origin. For test origins 2021–2024 it predates or coincides with the origin.
* **(C) Topic partition.** Every feature depends on which topic each paper is assigned to, and the K-Means centroids were fitted on papers ≤ 2021. **For test origins (≥ 2021) the partition uses only data ≤ origin, so test inputs are available at the end of *t*.** For training origins 2015–2020 the partition (and the neighbour lists) uses later papers. This is look-ahead **inside the training rows only**: it cannot leak test labels into test predictions, but it may make training rows more regular than real-time data, which can distort what the models learn. Reported as a limitation; not correctable without re-fitting topics, which is out of scope (Decision 6).
* **k selection** (audit finding): k = 60 was chosen using texts from 2013–2025. Reported as a limitation.

**Conclusion of the audit:** for every test row, all `T` and `TS` features use only data from years ≤ *t*, subject to caveats A–C. `oa_diversity` is not genuinely available at the end of *t* and stays excluded from the primary analysis.

## 6. Methods (hyper-parameters fixed in advance; no tuning)

**Non-learned baselines (score → ranking; also thresholded per §7.2):**

| Name | Score at origin *t* | Note |
|---|---|---|
| Majority | constant 0 | accuracy floor 0.75; no ranking |
| Random **[v3]** | exact null distribution of top-15 hits (§9.2); expected P@15 = 0.25 per year | not a fitted method; used only as the null reference |
| Persistence / momentum | share_growth_1 at *t* | top-15 by this score **equals** last year's `y_main` label (verified for every year), so persistence and momentum are one method, reported once |
| Trend3 | share_growth_mean3 | existing baseline |
| Count rank | log_count | existing baseline |
| Emergence Score | `emergence_score(counts ≤ t)` | existing heuristic, weights unchanged |
| ES share_change | its share_change component | strongest existing single ranker |

**Learned classifiers** (each a `Pipeline` with `SimpleImputer(strategy="median")`; `random_state = 42`):

| Model | Settings |
|---|---|
| Logistic Regression | `StandardScaler`, L2, C = 1.0, lbfgs, max_iter 2000 |
| Random Forest | 300 trees, min_samples_leaf 5, max_features 0.5, n_jobs 1 (deterministic) |
| HistGradientBoosting | max_depth 3, learning_rate 0.05, max_iter 200, min_samples_leaf 20, l2_regularization 1.0, early_stopping False |

Tree settings mirror the existing regression models. Each is run with `T` and `TS`.

**Regression rankers (continuity with the existing study):** Ridge (RidgeCV, alphas logspace(−2, 3, 20)), RF and HGB regressors trained on *g* with the same features, folds and settings as `src/modeling.py`. Their predicted *g* is the ranking score, and they supply the regression metrics.

**Class imbalance:** no resampling (synthetic topic-years would fabricate time series) and no class weights in the primary analysis. Prevalence is 25 %, top-15 decisions do not depend on calibration, and the threshold rule (§7.2) sets the operating point.

## 7. Decision rules

### 7.1 Top-15 classification (primary)
For each test year, the 15 highest-scoring topics are predicted positive (ties by topic id).
Because predicted and true positive sets both have size 15, **precision = recall = F1 = TP/15 = Precision@15**, and accuracy = 1 − 2(15 − TP)/60. These are one quantity, reported once with the identity stated; they are not independent achievements.

### 7.2 Threshold classification (secondary) [v2]

**Purpose:** choose a single decision threshold τ for test origin *t* using only information available at the end of year *t*.

**Algorithm, for each method *m* and each test origin *t* ∈ {2021, 2022, 2023, 2024}:**

1. **Validation origins.** V(*t*) = {*t*−3, *t*−2, *t*−1}. For example V(2021) = {2018, 2019, 2020} and V(2024) = {2021, 2022, 2023}. Every *v* ∈ V(*t*) has its label year *v*+1 ≤ *t*, so all validation labels are observed by the end of *t*.
2. **Validation predictions (one rolling step per *v*).** For each *v* ∈ V(*t*), in increasing order:
   * training set: all rows with origin *s* where 2015 ≤ *s* ≤ *v*−1 (so labels up to year *v*);
   * fit a **fresh** copy of *m*: same hyper-parameters, `random_state` 42, imputer/scaler fitted on this training set only;
   * score the 60 rows of origin *v*. Learned classifiers give the predicted probability of class 1; regression rankers give predicted *g*; non-learned baselines give their raw score (no fitting).
   * Training-set sizes: *v* = 2018 → 180 rows (2015–17) … *v* = 2023 → 480 rows.
3. **Pooling.** Pool the 180 (score, label) pairs from the three validation origins. Raw scores are used without rescaling.
4. **Candidate thresholds.** C = the distinct pooled validation scores, plus +∞ (predict nothing). The rule is "positive ⇔ score ≥ τ".
5. **Selection.** For each τ ∈ C compute pooled F1 (F1 = 0 when TP = 0). Let F* = max F1. Among the τ with F1 = F*:
   1. keep those whose predicted-positive rate is closest to the pooled validation prevalence;
   2. if several remain, take the **largest** τ (most conservative).

   The selected τ, F*, and the validation precision/recall at τ are saved per (method, *t*).
6. **Final model and test decision.** Fit a fresh copy of *m* on all rows with origin 2015 … *t*−1, score origin *t*, and predict positive ⇔ score ≥ τ. The test labels of origin *t* are first accessed **after** τ is fixed and the test scores are computed.

**Edge cases (each is logged in the outputs with a flag):**

| Case | Handling |
|---|---|
| Pooled validation scores are all equal (degenerate model) | C has one finite value; τ = that value (all predicted positive) unless +∞ gives equal F1; flag `degenerate_validation` |
| A validation origin has no positives (possible only for S1 `y_share20`; the minimum observed is 8 per year, so not expected) | Pool the remaining origins. If no positives at all, τ = the (1 − training prevalence) quantile of pooled scores; flag `no_val_positives` |
| A validation fold has fewer than 2 classes in its training set | Not possible for `y_main` (15 positives/year); for S1, skip that *v* and flag `val_fold_skipped` |
| NaN score | Not expected (imputation; non-learned scores are non-null for origins ≥ 2015, asserted). If it occurs, the run aborts |
| Test scores tied at τ | "≥" rule; all tied rows predicted positive |
| Majority / Random | Not thresholded (no informative score) |

**Known limitation.** τ is chosen on scores from models trained on fewer years than the final model, so the final model's score distribution may differ (e.g. probabilities become better calibrated as training grows). This favours no particular method, because all are treated identically, but it is reported. Selected τ values and validation/test predicted-positive rates are saved so the shift can be inspected.

### 7.3 Threshold-free
ROC-AUC per year (15 positives vs 45 negatives) and mean over years; not computed for constant scorers.

## 8. Metrics

| Group | Metrics | Applies to |
|---|---|---|
| Top-15 | P@15 (= R@15 = F1@15), accuracy, confusion matrix | all rankers |
| Threshold | accuracy, precision, recall, F1, confusion matrix, τ | all except Majority/Random |
| Ranking | Precision@K, Recall@K, NDCG@K for K = 5, 10, 15; ROC-AUC; Spearman ρ with *g* | all rankers |
| Regression | R², MAE, MSE, RMSE on *g* | regression rankers, no-change (ŷ = 0), trend3 |

* **NDCG primary:** binary relevance = `y_main`. **Secondary (graded):** gain = max(*g*, 0), so only topics that gained share earn relevance; ideal ordering by true *g*. Reported as secondary because gains are noisy and dominated by a few large movers.
* Recall@K uses 15 relevant items, so Recall@5 ≤ 1/3 and Recall@10 ≤ 2/3 by construction (stated in tables).
* Every metric is computed **per test year**, then summarised as mean, SD and min–max over the 4 years. Confusion matrices are saved per year and summed. Regression metrics are also pooled over the 240 rows.

## 9. Uncertainty and the comparison criteria [v2, rewritten in v3]

### 9.1 Scope of all uncertainty statements [v3]
The test set consists of **four held-out test years, with possible temporal dependence** (2021–2024). No procedure below resamples or models variation across years, so every p-value and interval is **conditional on these four years**. None is evidence of temporal generalisation, and none is described as such. Across-year behaviour is reported descriptively: the four per-year values, their mean, SD and min–max, and the number of years in which each method wins.

### 9.2 Test against random ranking [v3]

**Statistic.** For method *m*, *H<sub>m</sub>* = Σ<sub>y ∈ {2021..2024}</sub> TP<sub>m,y</sub>, the total number of true positives among the method's top-15 selections over the four test years (0 ≤ *H<sub>m</sub>* ≤ 60). Mean P@15 = *H<sub>m</sub>* / 60.

**Null hypothesis H₀(random).** In each test year the method's 15 selected topics are a uniformly random 15-subset of the 60 topics, drawn independently of the labels and independently across years. The labels are held fixed at their observed values.

**Null distribution (exact).** Under H₀, TP<sub>y</sub> ~ Hypergeometric(population 60, successes 15, draws 15) in each year, because each year has exactly 15 positives (§4). The four draws are independent **because the null rankings are drawn independently by construction**. This is an assumption about the reference procedure, not about the data. Therefore

  *P*(*H* = *h*) = (*f* ∗ *f* ∗ *f* ∗ *f*)(*h*), where *f*(*k*) = C(15, *k*) · C(45, 15 − *k*) / C(60, 15), *k* = 0..15,

which is the 4-fold discrete convolution of the per-year pmf. It is computed exactly with integer/rational arithmetic, then converted to float. Moments: E[*H*] = 15, Var[*H*] = 4 × 2.14513 = 8.58051.

**p-value (one-sided, the question is "better than random").** *p*<sub>rand</sub>(*m*) = *P*(*H* ≥ *H<sub>m</sub>*) under the convolution. Reported for every ranking method. For reference (computed during protocol preparation, not a result): *P*(*H* ≥ 20) = 0.0639, *P*(*H* ≥ 22) = 0.0146, *P*(*H* ≥ 25) = 0.0008.

**Not adjusted for multiplicity.** This is a screening comparison against a weak null, reported for each method separately. It is not part of the nine-comparison family in §9.3.

**Assumptions and limitations:**
* The test does **not** treat the 240 topic-year rows as independent. Dependence among topics within a year is handled exactly by the hypergeometric law (fixed 15 positives, sampling without replacement). Independence across years is a property of the null rankings only.
* Temporal dependence of the *labels* (e.g. a topic that is positive in consecutive years) does not invalidate the test. The null rankings ignore the labels, so the per-year conditional distributions are exactly hypergeometric whatever the labels are.
* Rejecting H₀(random) only shows that selections overlap the true top-15 more than chance did **in these four years**. It says nothing about future years or about any meaningful baseline.
* For S1 (`y_share20`, variable positives *P<sub>y</sub>*), the per-year law becomes Hypergeometric(60, *P<sub>y</sub>*, *K*) with the decision size *K* used, and the same convolution applies.
* **Verification:** an independent Monte Carlo simulation (1,000,000 draws, seed 42) is computed alongside. The run aborts if any tail probability reported differs from the exact value by more than 4 Monte Carlo standard errors (§12).

### 9.3 Pre-specified primary comparisons [v3]

**Primary metric:** mean P@15 over the four test years. The family contains exactly nine comparisons; each is method A vs method B, with Δ = mean P@15(A) − mean P@15(B):

| ID | A | B |
|---|---|---|
| C1 | LR (`TS`) | Trend3 |
| C2 | RF (`TS`) | Trend3 |
| C3 | HGB (`TS`) | Trend3 |
| C4 | LR (`TS`) | Persistence |
| C5 | RF (`TS`) | Persistence |
| C6 | HGB (`TS`) | Persistence |
| C7 | LR (`TS`) | LR (`T`) |
| C8 | RF (`TS`) | RF (`T`) |
| C9 | HGB (`TS`) | HGB (`T`) |

#### 9.3.1 Paired topic bootstrap (point estimate and interval)

1. **Per-topic contributions.** For each method and test year, the top-15 selections and the labels are fixed as produced by the experiment. Let *h<sub>m,i,y</sub>* = 1 if topic *i* is in method *m*'s top-15 **and** `y_main(i,y)` = 1, else 0. Then mean P@15(*m*) = (1/60) Σ<sub>i</sub> Σ<sub>y</sub> *h<sub>m,i,y</sub>*. Define the per-topic paired difference *d<sub>i</sub>* = Σ<sub>y</sub> (*h<sub>A,i,y</sub>* − *h<sub>B,i,y</sub>*), so Δ = (1/60) Σ<sub>i</sub> *d<sub>i</sub>*.
2. **Resampling.** For *b* = 1 … B, with B = **10,000**, rng `numpy.random.default_rng(42)` and the same index draws for all nine comparisons: draw 60 topic ids with replacement, *i*\*<sub>1</sub> … *i*\*<sub>60</sub>, and compute Δ\*<sub>b</sub> = (1/60) Σ<sub>j</sub> *d*<sub>*i*\*<sub>j</sub></sub>.

   Each topic carries all four of its test years together, so the within-topic dependence across years is preserved. Selections are **not** recomputed inside the bootstrap: the analysis is conditional on the models' outputs and on the four test years. Models are not refitted.
3. **Interval.** The 95 % **percentile interval** [*q*<sub>0.025</sub>, *q*<sub>0.975</sub>] of {Δ\*<sub>b</sub>}. It is **unadjusted (marginal)** and is labelled "unadjusted 95 % topic-bootstrap interval" in every output. **No interval is called Holm-adjusted**, and no simultaneous-interval procedure is used. Multiplicity is controlled only through the adjusted p-values in §9.3.3.

#### 9.3.2 Two-sided bootstrap p-value

Null-centred bootstrap (Hall & Wilson 1991). Under H₀: Δ = 0, the centred replicates Δ\*<sub>b</sub> − Δ approximate the null sampling distribution of Δ:

  *p*<sub>k</sub> = (1 + #{ *b* : |Δ\*<sub>b</sub> − Δ| ≥ |Δ| }) / (B + 1)

* The "+1" makes the p-value strictly positive and valid for a finite B. The smallest attainable value is 1/10,001 ≈ 1.0 × 10⁻⁴, below the strictest Holm threshold 0.05/9 ≈ 0.0056.
* If Δ = 0 exactly, *p*<sub>k</sub> = 1.
* If all *d<sub>i</sub>* = 0 (identical selections), *p*<sub>k</sub> = 1 and the case is flagged `identical_selections`.
* **Assumption:** the centred bootstrap distribution approximates the null distribution of Δ; approximately valid for 60 topic clusters. **Limitations:** the clusters are topics, not years (§9.1), and the p-value is conditional on the fitted models.

#### 9.3.3 Holm correction (step-down, across the nine p-values only)

1. Order the nine raw p-values ascending: *p*<sub>(1)</sub> ≤ … ≤ *p*<sub>(9)</sub>. Ties are ordered by comparison ID (C1 before C2 …).
2. Adjusted values: *p̃*<sub>(j)</sub> = max<sub>k ≤ j</sub> min(1, (9 − k + 1) · *p*<sub>(k)</sub>), which enforces monotonicity.
3. Family-wise error rate α = 0.05. A comparison is **statistically significant after Holm** iff *p̃* ≤ 0.05.

Holm controls the family-wise error rate under arbitrary dependence among the nine tests, which is required here because the comparisons share methods and test rows. Both raw *p* and Holm-adjusted *p̃* are saved.

#### 9.3.4 Pre-specified robustness criterion across years

*W* = number of test years (of 4) in which A has a **strictly** higher P@15 than B. *L* = number in which B is strictly higher. Ties count for neither.
* Criterion R⁺ (A robustly better): *W* ≥ 3.
* Criterion R⁻ (B robustly better): *L* ≥ 3.

This is a **pre-specified robustness criterion, not a statistical test**. As a calibration only: if the four years were independent coin flips with no ties, *P*(*W* ≥ 3) = 5/16 ≈ 0.31. Because the years may be temporally dependent, this probability is not exact either way.

#### 9.3.5 Final decision rules (exact wording)

For each comparison C1–C9, exactly one outcome applies:

| Δ | Holm-adjusted *p̃* | Years criterion | Reported outcome (verbatim) |
|---|---|---|---|
| > 0 | ≤ 0.05 | *W* ≥ 3 | **"Supported improvement of A over B in the observed test years (Holm-adjusted p = …; A better in W of 4 years)."** |
| > 0 | ≤ 0.05 | *W* < 3 | "A scored higher than B across topics (Holm-adjusted p = …), but the difference was not consistent across years (A better in W of 4 years); not a supported improvement." |
| > 0 | > 0.05 | *W* ≥ 3 | "A was higher than B in W of 4 years, but the difference was not statistically significant after Holm correction (adjusted p = …); not a supported improvement." |
| < 0 | ≤ 0.05 | *L* ≥ 3 | **"Supported advantage of B over A in the observed test years (Holm-adjusted p = …; B better in L of 4 years)."** |
| < 0 | ≤ 0.05 | *L* < 3 | "B had a statistically significant average advantage over A across topics (Holm-adjusted p = …), but the advantage was not consistent across years and did not meet the pre-specified robustness criterion." |
| any other case (including Δ = 0) | | | "No supported difference between A and B (Holm-adjusted p = …; A better in W, B better in L of 4 years)." |

Every outcome is reported with:
* Δ;
* the unadjusted 95 % topic-bootstrap interval;
* raw *p* and Holm-adjusted *p̃*;
* the four per-year differences;
* the sentence: *"All inferences are conditional on the four held-out test years (2021–2024), which may be temporally dependent; they are not evidence of performance in other years."*

**"Best model" rule.** A model is described as the best, or as superior to a baseline, only through a supported-improvement outcome above. Otherwise the text uses descriptive language: "highest mean P@15 among the evaluated methods; no supported difference from …".

### 9.4 Secondary and exploratory comparisons [v3]

* ROC-AUC, NDCG@K, threshold-based F1 and all sensitivity analyses: the same paired topic bootstrap is used, with B = 10,000 and the same indices. ROC-AUC is recomputed per year on the resampled topics (Mann–Whitney form, duplicates allowed); a replicate year with no positives or no negatives is dropped from that replicate and counted.
* These report the unadjusted interval and raw p only, are **not** Holm-adjusted, and are labelled exploratory.
* Any comparison not listed in §9.3 (e.g. STT or EmergeDETR later, or regression rankers) needs a new pre-specified family **before** its results are seen; otherwise it is exploratory.

## 10. Label-stability (Poisson label-flip) sensitivity analysis [v2]

**Decision on the noise ceiling: removed.** A defensible ceiling needs the true underlying topic rates, which cannot be estimated from one 5 % sample. Using observed counts as the truth double-counts sampling noise and overstates the spread of true growth, so any "ceiling" would be biased in an unknown direction. The untracked independent sample (`data/raw/openalex_ai_works_independent.jsonl`) could give an empirical estimate, but it cannot be mapped to the 60 topics without the missing embeddings and centroids (Decision 6). The label-flip analysis is therefore reported **separately, as a descriptive noise sensitivity analysis, never as a bound on model performance and never combined with model scores**.

**Procedure:**
1. For *b* = 1 … B (B = 1,000; seed 42): draw *c\*<sub>i,y</sub>* ~ Poisson(*c<sub>i,y</sub>*) independently for every topic-year 2015–2025; set *N\*<sub>y</sub>* = Σ<sub>i</sub> *c\*<sub>i,y</sub>*.
2. Recompute *g\** and `y_main*` with exactly the §4 formula.
3. Report, per origin year and pooled over test origins:
   * agreement rate P(`y_main*` = `y_main`);
   * positive retention P(`y_main*` = 1 | `y_main` = 1) (inspection estimate: about 0.66);
   * for each test-year positive topic, the fraction of draws in which it stays positive (distribution and table).
4. **Variant (robustness of the analysis itself):** multinomial resampling with fixed *N<sub>y</sub>*, *c\*<sub>·,y</sub>* ~ Multinomial(*N<sub>y</sub>*, *c<sub>·,y</sub>*/*N<sub>y</sub>*), which matches the fixed-size sampling design. Both variants are reported.

**Assumptions:**
* Sampled counts behave like independent Poisson (or multinomial) draws around their expected values. Sampling is 5 % without replacement, so variance is overstated by about 5 %, which is negligible.
* Observed counts are used as the expected values.

**Limitations:**
* (i) Using observed counts as the expected values adds noise on top of noise, so this measures **how reproducible the labels would be under a fresh sample of the same size, approximately**. It does not measure true label error.
* (ii) It ignores uncertainty from topic assignment (K-Means boundaries) and from retrospective OpenAlex reclassification.
* (iii) It ignores possible overdispersion.
* (iv) The draws for different years are independent, although real topic-years share topic-level effects.

## 11. Sensitivity analyses (each reported separately, never mixed into primary tables)

| ID | Change |
|---|---|
| S1 | label `y_share20` instead of `y_main` (same folds, models, decision rules; top-K uses K = 15 for comparability **and** the per-year true prevalence) |
| S2 | feature set `TS+oa` (adds oa_diversity; see §5.1) |
| S3 | exclude test origin 2024 (2025 counts may be affected by OpenAlex indexing lag) |
| S4 | RF over seeds 0–9 (mean ± SD), to separate model differences from seed noise |
| S5 **[v2]** | label-stability analysis (§10) |

## 12. Leakage controls and tests (`experiments/classification/tests/`)

| Test | Asserts |
|---|---|
| `test_labels.py` | formula on hand-computed toy data; within-year quartile; exactly 15 positives per real year; positive-growth condition non-binding on real data (reported); `y_share20` formula and no zero denominators; deterministic tie rule |
| `test_features_availability.py` **[v2]** | recomputes the 12 temporal features and `neighbor_share_growth` from counts/topics.json using only years ≤ *t* and matches the saved table; checks the novelty/cohesion NaN rules; asserts `oa_diversity` ∉ primary feature sets |
| `test_folds.py` | every training row satisfies origin + 1 ≤ test origin; identical test rows across models; V(*t*) = {*t*−3, *t*−2, *t*−1}; every validation fit uses origins ≤ *v*−1 |
| `test_threshold_isolation.py` **[v2]** | (1) replace all features and labels of the test origin *t*, and all counts of year *t*+1, with random values → τ, the validation scores and the selected-τ diagnostics are **bit-identical**; (2) the same perturbation for every year > *t* → identical; (3) the selection function never receives arrays containing test-origin rows (checked by row ids); (4) toy cases for the tie-breaking rules and every edge case in §7.2 |
| `test_leakage.py` | perturbing all counts/features for years > *t* changes no feature, training label, threshold or prediction for test origin *t*; Emergence Score at *t* unchanged by future data |
| `test_preprocessing.py` | imputer/scaler statistics equal those fitted on the training fold alone (test rows never influence them), for both outer and inner (validation) fits |
| `test_metrics.py` | P@K, R@K, NDCG@K (binary and graded), ROC-AUC, confusion matrix on hand-checked cases; the top-15 identity P = R = F1 |
| `test_random_null.py` **[v3]** | **hand-computed example:** two years of Hypergeometric(N = 4, K = 2, n = 2) have per-year pmf (1/6, 4/6, 1/6); their convolution must equal exactly (1/36, 8/36, 18/36, 8/36, 1/36), with *P*(*T* ≥ 3) = 1/4. **Full size:** the 4-fold Hypergeometric(60, 15, 15) convolution sums to 1, has mean 15 and variance 8.580508…, *P*(*H* = 60) = C(60,15)⁻⁴ exactly, the per-year pmf matches `scipy.stats.hypergeom` to 1e-12, and the tails at *h* = 20, 22, 25 match a 1,000,000-draw simulation within 4 Monte Carlo SE (protocol-preparation check: exact 0.014647 vs simulated 0.014716 at *h* = 22) |
| `test_comparisons.py` **[v3]** | per-topic decomposition reproduces Δ exactly; bootstrap with identical methods gives p = 1 and flag `identical_selections`; a toy case where every topic has the same *d<sub>i</sub>* > 0 (so every Δ\* = Δ) gives p = 1/(B+1); p-value formula on a hand-made replicate vector; **Holm** on hand-computed p-values (e.g. raw (0.01, 0.04, 0.03, 0.20) with m = 4 → adjusted (0.04, 0.09, 0.09, 0.20)) including the monotonicity step and ID tie order; the decision table returns the right verbatim outcome for every row of §9.3.5; no output column or label contains "Holm-adjusted interval" |
| `test_integrity.py` | input hashes match; no file outside the run's output directory is written; existing project files' hashes unchanged before/after a run |

All tests must pass before any result is produced. The test log is saved with the outputs.

## 13. Outputs and reproducibility [v2]

Each run writes to a new directory `experiments/classification/outputs/run_<UTC timestamp>/`; earlier runs are never overwritten.

```
run_manifest.json            see below
predictions.parquet          every (method, feature_set, label, test origin, topic): score, prob, top15_pred, thr_pred, tau, label, g
validation_predictions.parquet  every inner-validation score used for threshold selection (method, t, v, topic, score, label)
thresholds.csv               per (method, t): tau, pooled validation F1/precision/recall, val and test predicted-positive rate, edge-case flags
metrics_per_year.csv         every metric × method × year
metrics_aggregate.csv        mean, SD, min, max over years (+ pooled regression metrics)
confusion_matrices.json      per year and summed, top-15 and threshold rules
comparisons.csv              per comparison C1–C9 (+ exploratory rows flagged): Δ, unadjusted 95 % topic-bootstrap interval, raw p, Holm-adjusted p (primary family only), per-year differences, W, L, verbatim outcome (§9.3.5)
random_null.json             exact null pmf of H (§9.2), per-method H and one-sided p, Monte Carlo verification values
label_stability.json         §10 results (Poisson and multinomial variants)
sensitivity/S1..S4/          same files per sensitivity analysis
test_log.txt                 pytest output for this run
```

**`run_manifest.json` contains:**
* `protocol_version` ("v3") and the SHA-256 of `PROTOCOL.md` at run time;
* Python version, platform/OS, and versions of every imported package (numpy, pandas, scipy, scikit-learn, pyarrow), plus a full `pip freeze` of `.venv`;
* every random seed and resampling size (models 42; RF seeds 0–9 for S4; topic bootstrap seed 42, B = 10,000; random-null Monte Carlo verification seed 42, 1,000,000 draws; label-stability seed 42, B = 1,000);
* SHA-256 of all inputs (§2), and verification that they match;
* git commit hash and the working-tree status (`git status --porcelain`) at run start;
* the command line, start and end times (UTC), and SHA-256 of every output file;
* SHA-256 of all pre-existing project files under `src/`, `results/`, `app.py`, `run_pipeline.py`, `config.py`, taken before and after the run, with a check that they are unchanged.

Every CSV/Parquet output also carries a `protocol_version` column.

**Software (current `.venv`):** Python 3.13.5; scikit-learn 1.10.0; scipy 1.18.1; pandas 3.1.2; numpy 2.5.5; pyarrow 26.0.1.

## 14. Layout

```
experiments/classification/
  PROTOCOL.md      this file
  config.py        paths, hashes, protocol version, folds, fixed hyper-parameters, seeds
  data.py          load inputs (read-only), build labels and the classification table
  models.py        baselines, classifiers, regression rankers
  threshold.py     §7.2 algorithm
  evaluate.py      metrics, random-ranking null (§9.2), paired topic bootstrap, p-values, Holm, decision table (§9.3), label stability
  manifest.py      reproducibility manifest
  run.py           single entry point: python -m experiments.classification.run
  tests/
  outputs/
```

## 15. Deferred work (requires separate approval)

1. **Title-embedding feasibility study** (separate experiment, not part of this phase). `papers_light.parquet` has 42,051 non-empty titles (median 10 words; 5th–95th percentile 5–17), each assigned to one of the 60 frozen topics. The plan would:
   * embed the titles with all-MiniLM-L6-v2 (needs sentence-transformers/torch and a one-time ~90 MB model download);
   * aggregate them per topic-year into backward-looking representations.

   Limitations will be documented before implementation:
   * titles are **not equivalent** to the title+abstract embeddings used to define the topics, so they are a weaker, different view of the same partition;
   * some topic-years contain a single paper;
   * caveats A–C of §5.1 apply.
2. **STT / EmergeDETR / LSTM / DLinear / TFT feasibility note**, written only after Phase-1 baseline results exist. It will cover the parameter budget against 60 series × ≤ 10 origins, the same folds and comparison criteria (§9), and multi-seed reporting. STT is the primary proposed architecture; EmergeDETR is a controlled ablation.
