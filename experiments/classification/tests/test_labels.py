"""§4 label construction."""
import numpy as np
import pandas as pd
import pytest

from .. import config as C
from .. import data


def _toy():
    counts = pd.DataFrame([[10, 20, 20], [30, 30, 60], [60, 50, 20]], columns=[2013, 2014, 2015])
    return counts, counts.sum(axis=0)


def test_growth_formula_hand_computed():
    counts, totals = _toy()
    g = data.growth(counts, totals)
    # topic 0, 2013 -> 2014: totals 100 -> 100
    exp = np.log(20 / 100 + 0.5 / 100) - np.log(10 / 100 + 0.5 / 100)
    assert g.loc[0, 2013] == pytest.approx(exp)
    assert g[2015].isna().all()


def test_main_label_requires_top_k_and_positive_growth():
    g = pd.DataFrame({2020: [0.5, -0.1, -0.2], 2021: [-0.3, -0.1, -0.2]})
    lab = data.main_labels(g, k=1)
    assert lab[2020].tolist() == [1, 0, 0]
    # top-1 in 2021 has negative growth -> no positive (condition binds on this toy)
    assert lab[2021].tolist() == [0, 0, 0]


def test_tie_rule_lower_topic_id_wins():
    g = pd.DataFrame({2020: [0.1, 0.3, 0.3, 0.2]})
    assert data.main_labels(g, k=1)[2020].tolist() == [0, 1, 0, 0]
    assert data.main_labels(g, k=2)[2020].tolist() == [0, 1, 1, 0]


def test_quartile_is_within_year_only():
    rng = np.random.default_rng(0)
    g = pd.DataFrame(rng.normal(size=(60, 3)), columns=[2020, 2021, 2022])
    a = data.main_labels(g)
    g2 = g.copy()
    g2[[2020, 2022]] = rng.normal(5, 1, size=(60, 2))     # change other years only
    b = data.main_labels(g2)
    pd.testing.assert_series_equal(a[2021], b[2021])


def test_share20_formula():
    counts, totals = _toy()
    lab = data.share20_labels(counts, totals)
    s = counts / totals
    ratio = s[2014] / s[2013] - 1
    assert lab[2013].tolist() == (ratio >= 0.20).astype(float).tolist()
    assert lab[2015].isna().all()


@pytest.fixture(scope="module")
def real():
    inp = data.load_inputs()
    g = data.growth(inp.counts, inp.totals)
    return inp, g


def test_real_exactly_15_positives_per_year(real):
    inp, g = real
    lab = data.main_labels(g)
    for t in range(C.FIRST_ORIGIN, C.LAST_ORIGIN + 1):
        assert int(lab[t].sum()) == C.K_TOP


def test_real_positive_growth_condition_is_non_binding(real):
    """Protocol §4: verified and reported, not assumed."""
    inp, g = real
    rep = data.positive_growth_report(g, range(C.FIRST_ORIGIN, C.LAST_ORIGIN + 1))
    assert (rep["q75_g"] > 0).all()
    assert not rep["positive_growth_changes_labels"].any()
    assert rep["q75_g"].min() == pytest.approx(0.072, abs=5e-4)   # 2023, as reported


def test_real_no_ties_at_rank_boundary(real):
    _, g = real
    for t in range(C.FIRST_ORIGIN, C.LAST_ORIGIN + 1):
        v = np.sort(g[t].to_numpy())[::-1]
        assert v[C.K_TOP - 1] != v[C.K_TOP]


def test_real_share20_has_no_zero_denominators(real):
    inp, _ = real
    assert int(inp.counts.loc[:, C.FIRST_ORIGIN:C.LAST_ORIGIN].to_numpy().min()) >= 1
    lab = data.share20_labels(inp.counts, inp.totals)
    assert lab.loc[:, C.FIRST_ORIGIN:C.LAST_ORIGIN].notna().all().all()


def test_real_persistence_top15_equals_last_years_label(real):
    """§6: top-15 by share_growth_1 at t equals y_main of origin t-1 (no model fitting)."""
    inp, g = real
    lab = data.main_labels(g)
    f = inp.features.set_index(["topic", "year"])["share_growth_1"]
    for t in range(C.FIRST_ORIGIN + 1, C.LAST_ORIGIN + 1):
        s = f.xs(t, level="year").sort_index()
        top = data.top_k_mask(s.to_numpy(), s.index.to_numpy(), C.K_TOP)
        assert np.array_equal(top.astype(float), lab[t - 1].sort_index().to_numpy())


def test_real_table_structure(real):
    inp, _ = real
    t = data.build_table(inp.counts, inp.totals, inp.features)
    assert len(t) == 600 and not t.duplicated(["topic", "year"]).any()
    assert (t.groupby("year").size() == 60).all()
    assert (t["label_year"] == t["year"] + 1).all()
    assert t["y_main"].notna().all() and t["y_share20"].notna().all()
