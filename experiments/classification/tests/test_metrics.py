"""§8 metrics on hand-checked cases."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from .. import evaluate as E

Y = np.array([1, 0, 1, 0])
S = np.array([0.9, 0.8, 0.1, 0.7])
TOP = np.arange(4)


def test_precision_recall_at_k():
    # top-2 by score = items 0, 1 -> one hit
    assert E.precision_at_k(Y, S, TOP, 2) == 0.5
    assert E.recall_at_k(Y, S, TOP, 2) == 0.5
    assert E.precision_at_k(Y, S, TOP, 1) == 1.0


def test_topk_tie_broken_by_topic_id():
    assert E.topk_mask([1, 2, 2, 0], [0, 1, 2, 3], 1).tolist() == [False, True, False, False]


def test_ndcg_binary_and_graded():
    # order 0,1,3,2 ; k=2: DCG = 1/log2(2) + 0 = 1 ; IDCG = 1 + 1/log2(3)
    assert E.ndcg_at_k(Y, S, TOP, 2) == pytest.approx(1 / (1 + 1 / np.log2(3)))
    gains = np.array([0.5, 0.0, 2.0, 0.1])
    dcg = 0.5 + 0.0 / np.log2(3)
    idcg = 2.0 + 0.5 / np.log2(3)
    assert E.ndcg_at_k(gains, S, TOP, 2) == pytest.approx(dcg / idcg)
    assert np.isnan(E.ndcg_at_k(np.zeros(4), S, TOP, 2))


def test_roc_auc():
    assert E.roc_auc(Y, S) == pytest.approx(0.5)
    assert E.roc_auc([1, 0, 1], [0.5, 0.5, 0.9]) == pytest.approx(0.75)
    rng = np.random.default_rng(0)
    y, s = rng.integers(0, 2, 60), rng.normal(size=60).round(1)
    assert E.roc_auc(y, s) == pytest.approx(roc_auc_score(y, s))
    assert np.isnan(E.roc_auc([1, 0], [1, 1]))
    assert np.isnan(E.roc_auc([1, 1], [1, 2]))


def test_confusion_and_classification_metrics():
    m = E.classification_metrics([1, 1, 0, 0, 0], [True, False, True, False, False])
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 2)
    assert m["accuracy"] == 0.6 and m["precision"] == 0.5 and m["recall"] == 0.5 and m["f1"] == 0.5
    none = E.classification_metrics([1, 0], [False, False])
    assert np.isnan(none["precision"]) and none["recall"] == 0 and none["f1"] == 0


def test_top15_identity_precision_recall_f1():
    rng = np.random.default_rng(1)
    for _ in range(20):
        y = np.zeros(60, int)
        y[rng.choice(60, 15, replace=False)] = 1
        s = rng.normal(size=60)
        pred = E.topk_mask(s, np.arange(60), 15)
        m = E.classification_metrics(y, pred)
        assert m["precision"] == m["recall"] == m["f1"] == E.precision_at_k(y, s, np.arange(60), 15)
        assert m["accuracy"] == pytest.approx(1 - 2 * (15 - m["tp"]) / 60)


def test_regression_metrics():
    r = E.regression_metrics([0.0, 1.0, 2.0], [0.0, 1.0, 4.0])
    assert r["mae"] == pytest.approx(2 / 3) and r["mse"] == pytest.approx(4 / 3)
    assert r["rmse"] == pytest.approx(np.sqrt(4 / 3)) and r["r2"] == pytest.approx(1 - 4 / 2)


def test_fixed_k_metrics_always_present_variable_k_only_on_request():
    rng = np.random.default_rng(2)
    y = np.zeros(60, int)
    y[:9] = 1
    s = rng.normal(size=60)
    rows = pd.DataFrame({"topic": np.arange(60), "score": s, "label": y, "g": rng.normal(size=60),
                         "top15_pred": E.topk_mask(s, np.arange(60), 15), "thr_pred": s > 0,
                         "tau": 0.0, "topkprev_pred": E.topk_mask(s, np.arange(60), 9)})
    plain = E.year_metrics(rows, "classifier")
    assert all(f"{m}@{k}" in plain for m in ("P", "R", "NDCG", "NDCGg") for k in (5, 10, 15))
    assert not any(k.startswith("topkprev") for k in plain)
    s1 = E.year_metrics(rows, "classifier", k_prev=9)
    assert s1["k_prev"] == 9 and s1["P@15"] == plain["P@15"]
    assert s1["topkprev_precision"] == s1["topkprev_recall"]


def test_aggregate_mean_sd_over_years():
    py = pd.DataFrame({"method": "m", "family": "f", "feature_set": "-", "year": [1, 2, 3, 4],
                       "P@15": [0.2, 0.4, 0.6, 0.8]})
    a = E.aggregate(py, keys=("method", "family", "feature_set")).iloc[0]
    assert a["P@15_mean"] == pytest.approx(0.5) and a["P@15_std"] == pytest.approx(np.std([.2, .4, .6, .8], ddof=1))
    assert a["n_years"] == 4
