# Phase-1 run outputs (protocol v3)

* Top-15 rule: because exactly 15 topics are labelled positive per year and exactly 15 are
  predicted positive, top-15 precision = recall = F1 = P@15. These are one quantity, not
  independent results.
* Recall@K uses 15 relevant topics per year, so Recall@5 <= 1/3 and Recall@10 <= 2/3 by
  construction.
* The pre-specified ranking metrics are P@K, R@K and NDCG@K for K = 5, 10, 15 (all analyses).
  In S1 only, `topkprev_*` columns are the additional prevalence-matched top-K rule of
  protocol §11 (K = observed number of positives in each test year); they use the observed
  test-label count to set K and are exploratory.
* `comparisons.csv` in `primary/`: the nine pre-specified comparisons (§9.3). Intervals are
  unadjusted 95 % topic-bootstrap intervals; only p-values are Holm-adjusted (`p_holm`).
* Everything under `sensitivity/` and every `comparisons_exploratory.csv` is exploratory
  (raw p only, not Holm-adjusted).
* All inferences are conditional on the four held-out test years (2021–2024), which may be temporally dependent; they are not evidence of performance in other years.
