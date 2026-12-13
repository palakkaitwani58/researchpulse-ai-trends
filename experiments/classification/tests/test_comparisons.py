"""§9.3 paired topic bootstrap, two-sided p-values, Holm and the verbatim decision table."""
import numpy as np
import pandas as pd
import pytest

from .. import config as C
from .. import evaluate as E
from .. import run


def _preds(seed=0, years=(2021, 2022, 2023, 2024)):
    """Synthetic prediction rows for methods A, B, C (C identical to A)."""
    rng = np.random.default_rng(seed)
    rows = []
    for y in years:
        lab = np.zeros(60, int)
        lab[rng.choice(60, 15, replace=False)] = 1
        g = rng.normal(size=60)
        for name, noise in (("A", 0.5), ("B", 3.0)):
            s = lab + rng.normal(0, noise, 60)
            rows.append(pd.DataFrame({"method": name, "family": "classifier", "feature_set": "TS",
                                      "year": y, "topic": np.arange(60), "score": s, "label": lab,
                                      "g": g, "tau": 0.5, "thr_pred": s >= 0.5,
                                      "top15_pred": E.topk_mask(s, np.arange(60), 15)}))
    p = pd.concat(rows, ignore_index=True)
    return pd.concat([p, p[p["method"] == "A"].assign(method="C")], ignore_index=True)


@pytest.fixture(scope="module")
def idx():
    return E.bootstrap_indices(B=2000)


def test_decomposition_reproduces_delta(idx):
    p = _preds()
    out = run.comparisons(p, [("X", "A", "B")], idx, primary=False)
    pa = p[p.method == "A"].groupby("year").apply(lambda g: (g.top15_pred & (g.label == 1)).sum() / 15)
    pb = p[p.method == "B"].groupby("year").apply(lambda g: (g.top15_pred & (g.label == 1)).sum() / 15)
    assert out["delta"].iloc[0] == pytest.approx((pa - pb).mean(), abs=1e-12)


def test_identical_methods_p_one(idx):
    out = run.comparisons(_preds(), [("X", "A", "C")], idx, primary=False)
    assert out["p_raw"].iloc[0] == 1.0 and "identical_selections" in out["flags"].iloc[0]
    assert out["delta"].iloc[0] == 0


def test_constant_positive_difference_gives_minimum_p(idx):
    r = E.paired_topic_bootstrap(np.ones(60), idx, scale=1 / 60)
    assert r["p_raw"] == pytest.approx(1 / (len(idx) + 1))
    assert r["ci_low_unadjusted"] == r["ci_high_unadjusted"] == pytest.approx(1.0)


def test_p_value_formula_hand_example():
    # |r - 2| = [0, 2, 2, 1, 1] >= 2 -> 2 hits -> (1 + 2) / (5 + 1)
    assert E.bootstrap_p(2.0, np.array([2.0, 4.0, 0.0, 1.0, 3.0])) == pytest.approx(0.5)
    assert E.bootstrap_p(0.0, np.array([1.0, -1.0])) == 1.0


def test_holm_hand_example():
    adj = E.holm([0.01, 0.04, 0.03, 0.20])
    np.testing.assert_allclose(adj, [0.04, 0.09, 0.09, 0.20])
    # monotonicity and tie order by position
    np.testing.assert_allclose(E.holm([0.02, 0.02, 0.5]), [0.06, 0.06, 0.5])
    np.testing.assert_allclose(E.holm([0.5, 0.001, 0.4]), [0.8, 0.003, 0.8])


@pytest.mark.parametrize("delta,p,W,L,code", [
    (0.1, 0.01, 3, 1, "supported_improvement_A"),
    (0.1, 0.01, 2, 1, "significant_not_robust_A"),
    (0.1, 0.20, 4, 0, "robust_not_significant_A"),
    (-0.1, 0.01, 0, 3, "supported_advantage_B"),
    (-0.1, 0.01, 1, 2, "significant_not_robust_B"),
    (0.1, 0.20, 2, 2, "no_supported_difference"),
    (-0.1, 0.20, 0, 4, "no_supported_difference"),
    (0.0, 1.0, 1, 1, "no_supported_difference"),
])
def test_decision_table(delta, p, W, L, code):
    got, text = E.decision(delta, p, W, L)
    assert got == code
    assert "Holm" in text and "interval" not in text.lower()


def test_decision_wording_verbatim():
    _, t = E.decision(-0.1, 0.01, 1, 2)
    assert t == ("B had a statistically significant average advantage over A across topics "
                 "(Holm-adjusted p = 0.0100), but the advantage was not consistent across years "
                 "and did not meet the pre-specified robustness criterion.")
    _, t = E.decision(0.1, 0.01, 3, 1)
    assert t == ("Supported improvement of A over B in the observed test years "
                 "(Holm-adjusted p = 0.0100; A better in 3 of 4 years).")


def test_primary_output_never_calls_an_interval_holm_adjusted(idx):
    pairs = [(f"C{i}", "A", "B") for i in range(1, 10)]
    out = run.comparisons(_preds(), pairs, idx, primary=True)
    assert {"ci_low_unadjusted", "ci_high_unadjusted", "p_raw", "p_holm"} <= set(out.columns)
    text = " ".join(out.columns) + " " + " ".join(out["wording"]) + " " + " ".join(out["scope"])
    assert "holm-adjusted interval" not in text.lower()
    assert not any("holm" in c.lower() and "ci" in c.lower() for c in out.columns)
    assert (out["conditional_statement"] == C.CONDITIONAL_SENTENCE).all()


def test_exploratory_auc_bootstrap_runs_and_is_unadjusted(idx):
    p = _preds()
    r = E.exploratory_bootstrap(p[p.method == "A"], p[p.method == "B"], "roc_auc", idx)
    a = np.mean([E.roc_auc(g.label, g.score) for _, g in p[p.method == "A"].groupby("year")])
    b = np.mean([E.roc_auc(g.label, g.score) for _, g in p[p.method == "B"].groupby("year")])
    assert r["delta"] == pytest.approx(a - b, abs=1e-12)
    assert r["ci_low_unadjusted"] <= r["delta"] <= r["ci_high_unadjusted"]
    n = E.exploratory_bootstrap(p[p.method == "A"], p[p.method == "B"], "NDCG@15", idx)
    a = np.mean([E.ndcg_at_k(g.label, g.score, g.topic, 15) for _, g in p[p.method == "A"].groupby("year")])
    b = np.mean([E.ndcg_at_k(g.label, g.score, g.topic, 15) for _, g in p[p.method == "B"].groupby("year")])
    assert n["delta"] == pytest.approx(a - b, abs=1e-12)
