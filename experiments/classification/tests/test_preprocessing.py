"""§12: imputer/scaler statistics come from the training fold alone. Synthetic data only."""
import numpy as np
import pytest

from .. import models, run
from . import synth


@pytest.fixture(scope="module")
def table():
    t = synth.synth_table(synth.synth_counts(seed=5), synth.synth_semantic(seed=6))
    rng = np.random.default_rng(0)
    for col in ("novelty", "cohesion", "recent_vs_hist"):         # inject missing values
        t.loc[rng.choice(len(t), 40, replace=False), col] = np.nan
    t.loc[t["year"] == 2024, "novelty"] = 1e6                      # extreme held-out values
    return t


def _check(est, train, cols):
    imp, scaler = est.named_steps["simpleimputer"], est.named_steps["standardscaler"]
    X = train[cols].to_numpy(float)
    med = np.nanmedian(X, axis=0)
    np.testing.assert_allclose(imp.statistics_, med)
    Xi = np.where(np.isnan(X), med, X)
    np.testing.assert_allclose(scaler.mean_, Xi.mean(axis=0))
    np.testing.assert_allclose(scaler.scale_, Xi.std(axis=0))


def test_outer_fit_statistics_come_from_training_rows_only(table):
    from .. import data
    m = models.Method("LR", "classifier", "TS")
    train = data.train_rows(table, 2024, "y_main")
    est = models.fit(m, train, "y_main")
    _check(est, train, m.columns)
    # including held-out rows would have changed the statistics
    both = table[table["year"] <= 2024]
    assert not np.allclose(est.named_steps["simpleimputer"].statistics_,
                           np.nanmedian(both[m.columns].to_numpy(float), axis=0)) \
        or not np.allclose(est.named_steps["standardscaler"].mean_,
                           np.nanmean(both[m.columns].to_numpy(float), axis=0))


def test_inner_and_outer_fits_use_their_own_training_rows(table, monkeypatch):
    seen = []
    real_fit = models.fit

    def recording_fit(m, train, label_col):
        est = real_fit(m, train, label_col)
        _check(est, train, m.columns)
        seen.append(int(train["year"].max()))
        return est

    monkeypatch.setattr(models, "fit", recording_fit)
    run.method_predictions(table, models.Method("Ridge", "regressor", "TS"), "y_main",
                           test_origins=(2024,))
    assert seen == [2020, 2021, 2022, 2023]
