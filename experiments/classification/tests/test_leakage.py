"""§12 leakage: data after origin t cannot change anything used for origin t. Synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from .. import config as C
from .. import data, models, run
from . import synth

FEATS = sorted(set(C.FEATURE_SETS["TS+oa"]))


@pytest.fixture(scope="module")
def pair():
    counts, sem = synth.synth_counts(seed=3), synth.synth_semantic(seed=4)
    return counts, sem, synth.synth_table(counts, sem)


@pytest.mark.parametrize("t", [2021, 2022, 2024])
def test_future_data_changes_nothing_for_origin_t(pair, t):
    counts, sem, table = pair
    c2 = synth.perturb_counts_after(counts, t)
    s2 = synth.perturb_semantic_from(sem, t + 1)
    table2 = synth.synth_table(c2, s2)

    # features of every origin <= t are identical
    a = table[table["year"] <= t].set_index(["topic", "year"])[FEATS + ["es_score"]]
    b = table2[table2["year"] <= t].set_index(["topic", "year"])[FEATS + ["es_score"]]
    pd.testing.assert_frame_equal(a, b, check_exact=True)

    # training labels (origins <= t-1) are identical
    for col in ("y_main", "y_share20", "g"):
        pd.testing.assert_series_equal(data.train_rows(table, t, col)[col].reset_index(drop=True),
                                       data.train_rows(table2, t, col)[col].reset_index(drop=True),
                                       check_exact=True)

    # thresholds and held-out scores/decisions are identical (labels of origin t may differ)
    for m in (models.Method("Trend3", "baseline"), models.Method("LR", "classifier", "TS"),
              models.Method("HGBReg", "regressor", "T")):
        pa, _, ta = run.method_predictions(table, m, "y_main", test_origins=(t,))
        pb, _, tb = run.method_predictions(table2, m, "y_main", test_origins=(t,))
        cols = ["topic", "score", "top15_pred", "thr_pred", "tau"]
        pd.testing.assert_frame_equal(pa[cols], pb[cols], check_exact=True)


def test_emergence_score_unchanged_by_future_counts(pair):
    counts, _, _ = pair
    a = data.emergence_columns(counts, counts.sum(axis=0), [2020])
    c2 = synth.perturb_counts_after(counts, 2020)
    b = data.emergence_columns(c2, c2.sum(axis=0), [2020])
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert data.emergence_columns(counts, counts.sum(axis=0), [2015])["es_score"].isna().all()
