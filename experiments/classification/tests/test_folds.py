"""§3 folds and §7.2 validation origins. Model fits use synthetic data only."""
import pytest

from .. import config as C
from .. import data, models, run
from . import synth


@pytest.fixture(scope="module")
def real_table():
    inp = data.load_inputs()
    return data.build_table(inp.counts, inp.totals, inp.features)


@pytest.fixture(scope="module")
def syn_table():
    return synth.synth_table(synth.synth_counts(), synth.synth_semantic())


def test_training_rows_are_admissible(real_table):
    expected_n = {2021: 360, 2022: 420, 2023: 480, 2024: 540}
    for t in C.TEST_ORIGINS:
        tr = data.train_rows(real_table, t, "y_main")
        assert (tr["year"] + 1 <= t).all() and tr["year"].min() == C.FIRST_ORIGIN
        assert len(tr) == expected_n[t]
        assert len(data.holdout_rows(real_table, t)) == 60


def test_validation_origins():
    assert data.validation_origins(2021) == [2018, 2019, 2020]
    assert data.validation_origins(2024) == [2021, 2022, 2023]
    for t in C.TEST_ORIGINS:
        assert all(v + 1 <= t for v in data.validation_origins(t))


def test_every_fit_uses_only_admissible_origins(syn_table, monkeypatch):
    calls = []
    real_fit = models.fit

    def recording_fit(m, train, label_col):
        calls.append(int(train["year"].max()))
        return real_fit(m, train, label_col)

    monkeypatch.setattr(models, "fit", recording_fit)
    m = models.Method("LR", "classifier", "TS")
    run.method_predictions(syn_table, m, "y_main", test_origins=(2022,))
    # 3 inner fits (v = 2019, 2020, 2021 -> max origin v-1) + 1 outer fit (max origin t-1)
    assert calls == [2018, 2019, 2020, 2021]


def test_identical_holdout_rows_across_methods(syn_table):
    keys = []
    for m in (models.Method("Trend3", "baseline"), models.Method("LR", "classifier", "T"),
              models.Method("Majority", "majority")):
        p, _, _ = run.method_predictions(syn_table, m, "y_main", test_origins=(2021, 2024))
        keys.append(sorted(zip(p["year"], p["topic"])))
    assert keys[0] == keys[1] == keys[2]
    assert len(keys[0]) == 120
