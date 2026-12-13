"""Fixed configuration for the Phase-1 classification experiment (PROTOCOL.md v3).

Everything here was fixed before any result was produced. Nothing is tuned.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

PROTOCOL_VERSION = "v3"

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[1]
PROTOCOL_FILE = EXP_DIR / "PROTOCOL.md"
OUTPUT_ROOT = EXP_DIR / "outputs"
TEST_DIR = EXP_DIR / "tests"

# ---------------------------------------------------------------- inputs (§2), read-only
INPUTS = {
    "topic_counts": ("results/dashboard/topic_counts.csv",
                     "5f50907a7dcd672b090c6dd6982228737e0d6c6702a756bf9ad6160b3d7b7caa"),
    "year_totals": ("results/dashboard/year_totals.csv",
                    "86d8c7c279da6fa9e1de224366827f7c15d3f3cda5b027534a45ff9a8a58da8c"),
    "features": ("results/dashboard/topic_year_features.csv",
                 "b9df289aea3354fae2424525881e0475f6255e94cdaa74a312fb412e96eb3de7"),
    "topics": ("results/dashboard/topics.json",
               "c39b4942e319e944a20c611da9ffed57b5f3cdcb54288bafa7ad051a0f9ff2a0"),
}

# ---------------------------------------------------------------- folds and labels (§3, §4)
FIRST_ORIGIN = 2015
LAST_ORIGIN = 2024
TEST_ORIGINS = (2021, 2022, 2023, 2024)
N_VAL_ORIGINS = 3
N_TOPICS = 60
K_TOP = 15                       # round(0.25 * 60)
SMOOTH = 0.5
SHARE20_THRESHOLD = 0.20
LABELS = ("y_main", "y_share20")

# ---------------------------------------------------------------- features (§5)
FEATURES_T = [
    "log_count", "log_share", "growth_1", "growth_2", "share_growth_1", "share_growth_2",
    "share_growth_mean3", "acceleration", "volatility3", "recent_vs_hist", "log_cum_count",
    "topic_age",
]
SEMANTIC = ["novelty", "cohesion", "neighbor_share_growth"]
FEATURE_SETS = {
    "T": FEATURES_T,
    "TS": FEATURES_T + SEMANTIC,
    "TS+oa": FEATURES_T + SEMANTIC + ["oa_diversity"],   # sensitivity S2 only
}
PRIMARY_FEATURE_SETS = ("T", "TS")

# ---------------------------------------------------------------- methods (§6)
BASELINE_SCORE_COLUMNS = {           # non-learned rankers: name -> score column
    "Persistence": "share_growth_1",
    "Trend3": "share_growth_mean3",
    "CountRank": "log_count",
    "EmergenceScore": "es_score",
    "ES_share_change": "es_share_change",
}
SEED = 42
# Protocol: L2, C = 1.0, lbfgs, max_iter 2000. scikit-learn 1.10 deprecates `C` in favour of
# alpha = 1/C ("gives the same results"), and expresses L2 as l1_ratio = 0 (its default).
LR_PARAMS = dict(alpha=1.0, solver="lbfgs", max_iter=2000)
RF_PARAMS = dict(n_estimators=300, min_samples_leaf=5, max_features=0.5, n_jobs=1)
HGB_PARAMS = dict(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20,
                  l2_regularization=1.0, early_stopping=False)
RIDGE_ALPHAS = np.logspace(-2, 3, 20)

# ---------------------------------------------------------------- evaluation (§8, §9, §10)
K_LIST = (5, 10, 15)
ALPHA = 0.05
BOOT_B = 10_000
MC_DRAWS = 1_000_000
MC_SE_TOL = 4.0
LABEL_STAB_B = 1_000
RF_SEEDS = tuple(range(10))

# Nine pre-specified primary comparisons (§9.3): id, method A, method B
PRIMARY_COMPARISONS = [
    ("C1", "LR[TS]", "Trend3"),
    ("C2", "RF[TS]", "Trend3"),
    ("C3", "HGB[TS]", "Trend3"),
    ("C4", "LR[TS]", "Persistence"),
    ("C5", "RF[TS]", "Persistence"),
    ("C6", "HGB[TS]", "Persistence"),
    ("C7", "LR[TS]", "LR[T]"),
    ("C8", "RF[TS]", "RF[T]"),
    ("C9", "HGB[TS]", "HGB[T]"),
]

CONDITIONAL_SENTENCE = (
    "All inferences are conditional on the four held-out test years (2021–2024), which may be "
    "temporally dependent; they are not evidence of performance in other years.")

# ---------------------------------------------------------------- integrity (§13)
# Everything in the repository except these is snapshotted before and after a run and must
# be unchanged. The run's own output directory is the only place a run may write.
SNAPSHOT_EXCLUDE_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache"}
