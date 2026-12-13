"""§5.1 feature availability audit, re-run as a test.

The 12 temporal features and neighbor_share_growth are recomputed here with an
INDEPENDENT implementation that, for each year y, sees only counts truncated to years <= y.
They must equal the saved table.
"""
import json

import numpy as np
import pandas as pd
import pytest

from .. import config as C
from .. import data

S = 0.5


def _asof_features(c: pd.DataFrame, N: pd.Series) -> pd.Series:
    """Features at the LAST year of `c` (which contains only years <= that year)."""
    years = list(c.columns)
    y = years[-1]
    cf = c.astype(float)
    sh = cf / N.loc[years].to_numpy()
    ls = np.log(sh + S / N.loc[years].to_numpy())
    lc = np.log(cf + S)
    sg = ls.diff(axis=1)

    def win(k):
        return [z for z in years if y - k + 1 <= z <= y]

    out = {
        "log_count": lc[y], "log_share": ls[y],
        "growth_1": lc[y] - lc[y - 1] if y - 1 in years else np.nan,
        "growth_2": lc[y] - lc[y - 2] if y - 2 in years else np.nan,
        "share_growth_1": sg[y],
        "share_growth_2": ls[y] - ls[y - 2] if y - 2 in years else np.nan,
        "acceleration": sg[y] - sg[y - 1] if y - 1 in years else np.nan,
        "log_cum_count": np.log1p(cf.sum(axis=1)),
    }
    w = sg[win(3)]
    enough = w.notna().sum(axis=1).min() >= 2
    out["share_growth_mean3"] = w.mean(axis=1) if enough else np.nan
    out["volatility3"] = w.std(axis=1) if enough else np.nan
    out["recent_vs_hist"] = (ls[y] - np.log(sh[years[:-1]].mean(axis=1) + S / N[y])
                             if len(years) > 1 else np.nan)
    reached = (cf >= 5)
    first = reached.idxmax(axis=1).where(reached.any(axis=1))
    out["topic_age"] = (y - first).fillna(-1)
    return pd.DataFrame({k: (v if isinstance(v, pd.Series) else pd.Series(v, index=c.index))
                         for k, v in out.items()})


@pytest.fixture(scope="module")
def real():
    return data.load_inputs()


def test_temporal_features_use_only_years_up_to_t(real):
    saved = real.features.set_index(["topic", "year"]).sort_index()
    for y in real.counts.columns:
        c = real.counts.loc[:, :y]                      # truncation: nothing after y exists
        mine = _asof_features(c, real.totals)
        ref = saved.xs(y, level="year").loc[mine.index, C.FEATURES_T]
        a, b = mine[C.FEATURES_T].to_numpy(float), ref.to_numpy(float)
        assert np.array_equal(np.isnan(a), np.isnan(b)), y
        assert np.nanmax(np.abs(a - b)) < 1e-9 if (~np.isnan(a)).any() else True, y


def test_neighbor_share_growth_matches_same_year_neighbours(real):
    nb = {t["topic"]: t["neighbors"] for t in real.topics}
    assert all(len(v) == 5 and k not in v for k, v in nb.items())
    piv = real.features.pivot(index="topic", columns="year", values="share_growth_1")
    saved = real.features.set_index(["topic", "year"])["neighbor_share_growth"]
    for (t, y), v in saved.items():
        exp = piv.loc[nb[t], y].mean()
        assert (np.isnan(v) and np.isnan(exp)) or v == pytest.approx(exp, abs=1e-12)


def test_semantic_nan_rules_match_code(real):
    f = real.features.set_index(["topic", "year"]).sort_index()
    cnt = real.counts.stack().sort_index()
    earlier = real.counts.cumsum(axis=1).shift(1, axis=1).fillna(0).stack().sort_index()
    assert (f["cohesion"].isna() == (cnt < 3)).all()
    assert (f["novelty"].isna() == ((cnt < 3) | (earlier == 0))).all()


def test_oa_diversity_excluded_from_primary_sets():
    for fs in C.PRIMARY_FEATURE_SETS:
        assert "oa_diversity" not in C.FEATURE_SETS[fs]
    assert "oa_diversity" in C.FEATURE_SETS["TS+oa"]
    assert set(C.FEATURE_SETS["TS"]) - set(C.FEATURES_T) == {"novelty", "cohesion",
                                                               "neighbor_share_growth"}
