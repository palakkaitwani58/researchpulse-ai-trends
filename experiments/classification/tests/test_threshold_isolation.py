"""§7.2: the held-out year can never influence threshold selection. Synthetic data only."""
import numpy as np
import pandas as pd
import pytest

from .. import data, models, threshold
from . import synth

METHODS = [models.Method("Trend3", "baseline"), models.Method("EmergenceScore", "baseline"),
           models.Method("LR", "classifier", "TS"), models.Method("HGB", "classifier", "T"),
           models.Method("Ridge", "regressor", "TS")]


@pytest.fixture(scope="module")
def base():
    counts, sem = synth.synth_counts(), synth.synth_semantic()
    return counts, sem, synth.synth_table(counts, sem)


def _same(a, b):
    ia, va = a
    ib, vb = b
    assert ia == ib                                      # tau and every diagnostic, exactly
    pd.testing.assert_frame_equal(va, vb, check_exact=True)


@pytest.mark.parametrize("t", [2021, 2024])
def test_perturbing_heldout_year_and_label_year_changes_nothing(base, t):
    counts, sem, table = base
    # (1) every feature of origin t, every label of origin t, all counts of year t+1 (and later)
    c2 = synth.perturb_counts_after(counts, t)
    feat = synth.synth_features(counts, sem)
    feat2 = synth.synth_features(c2, sem)
    m_t = feat2["year"] == t
    rng = np.random.default_rng(7)
    for col in [c for c in feat2.columns if c not in ("topic", "year")]:
        feat2.loc[m_t, col] = rng.normal(size=int(m_t.sum()))
    table2 = synth.synth_table(c2, sem, features=feat2)
    assert not table2.loc[table2["year"] == t, "y_main"].equals(table.loc[table["year"] == t, "y_main"]) \
        or not table2.loc[table2["year"] == t, "log_share"].equals(table.loc[table["year"] == t, "log_share"])
    for m in METHODS:
        _same(threshold.threshold_for_origin(table, m, t, "y_main"),
              threshold.threshold_for_origin(table2, m, t, "y_main"))


@pytest.mark.parametrize("t", [2021, 2023])
def test_perturbing_all_later_years_changes_nothing(base, t):
    """(2) every year > t. (Year-t counts are legitimately known at the end of t: they are
    the label year of validation origin t-1, so they are NOT perturbed here.)"""
    counts, sem, table = base
    c2 = synth.perturb_counts_after(counts, t)           # every year > t
    s2 = synth.perturb_semantic_from(sem, t + 1)
    table2 = synth.synth_table(c2, s2)
    for m in METHODS:
        _same(threshold.threshold_for_origin(table, m, t, "y_main"),
              threshold.threshold_for_origin(table2, m, t, "y_main"))


def test_selection_never_sees_heldout_rows(base):
    _, _, table = base
    for t in (2021, 2024):
        info, val = threshold.threshold_for_origin(table, METHODS[2], t, "y_main")
        assert set(val["val_origin"]) == set(data.validation_origins(t))
        assert (val["val_origin"] <= t - 1).all()
        assert (val["train_max_origin"] == val["val_origin"] - 1).all()
    with pytest.raises(AssertionError):
        threshold.validation_predictions(table[table["year"] <= 2021], METHODS[2], 2021, "y_main")


def test_validation_origin_without_positives_is_left_out(base):
    """§7.2 edge case: 'Pool the remaining origins'."""
    _, _, table = base
    t2 = table.copy()
    pos = t2.groupby("year")["y_main"].sum()
    assert pos[2018] > 0 and pos[2020] > 0                    # the other two origins have positives
    t2.loc[t2["year"] == 2019, "y_main"] = 0.0              # validation origin 2019 of t=2021
    m = models.Method("Trend3", "baseline")
    info, val = threshold.threshold_for_origin(t2, m, 2021, "y_main")
    assert "val_origin_no_positives:2019" in info["flags"]
    assert info["val_origins"] == "2018,2020"
    used = val[val["val_origin"].isin([2018, 2020])]
    ref = threshold.select_threshold(used["score"], used["label"])
    assert info["tau"] == ref["tau"]
    assert not val.loc[val["val_origin"] == 2019, "used_for_threshold"].any()


def test_all_validation_origins_without_positives_use_quantile_fallback(base):
    _, _, table = base
    t2 = table.copy()
    t2.loc[t2["year"].between(2018, 2020), "y_share20"] = 0.0
    info, val = threshold.threshold_for_origin(t2, models.Method("Trend3", "baseline"),
                                               2021, "y_share20")
    assert "no_val_positives" in info["flags"] and val["used_for_threshold"].all()


# ------------------------------------------------------------- toy cases for the selection rule
def test_select_basic():
    r = threshold.select_threshold([0.9, 0.8, 0.7, 0.1], [1, 1, 0, 0])
    assert r["tau"] == 0.8 and r["val_f1"] == 1.0 and r["flags"] == []


def test_tie_on_f1_goes_to_rate_closest_to_prevalence():
    # tau=4 -> F1 2/3 (rate .25); tau=1 -> F1 2/3 (rate 1.0); prevalence .5 -> tau=4
    r = threshold.select_threshold([4, 3, 2, 1], [1, 0, 0, 1])
    assert r["tau"] == 4 and r["val_f1"] == pytest.approx(2 / 3)


def test_remaining_tie_goes_to_largest_tau():
    cands = [(0.2, 0.5, 0.25), (0.7, 0.5, 0.75), (0.9, 0.4, 0.5)]   # rates equidistant from 0.5
    assert threshold.break_ties(cands, 0.5)[0] == 0.7


def test_degenerate_validation_scores():
    r = threshold.select_threshold([0.3, 0.3, 0.3, 0.3], [1, 0, 0, 1])
    assert r["tau"] == 0.3 and "degenerate_validation" in r["flags"]


def test_no_validation_positives_fallback():
    s = np.arange(1, 101, dtype=float)
    r = threshold.select_threshold(s, np.zeros(100), train_prevalence=0.25)
    assert "no_val_positives" in r["flags"] and r["tau"] == pytest.approx(np.quantile(s, 0.75))


def test_ties_at_tau_are_positive():
    r = threshold.select_threshold([0.5, 0.5, 0.1], [1, 1, 0])
    assert r["tau"] == 0.5 and r["val_recall"] == 1.0
