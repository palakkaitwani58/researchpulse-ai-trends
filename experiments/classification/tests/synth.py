"""Synthetic data for tests. Every test that FITS a model uses these synthetic data, never
the real dataset, so no real result is produced by the test suite."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import temporal_features as tf  # existing feature code, used only to build synthetic inputs

from .. import config as C
from .. import data

YEARS = list(range(2013, 2026))


def synth_counts(seed: int = 0, n_topics: int = C.N_TOPICS) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = rng.uniform(20, 120, n_topics)
    trend = rng.normal(0, 0.12, n_topics)
    field = np.exp(0.12 * np.arange(len(YEARS)))
    lam = base[:, None] * np.exp(trend[:, None] * np.arange(len(YEARS))[None, :]) * field[None, :]
    return pd.DataFrame(rng.poisson(lam), index=range(n_topics), columns=YEARS)


def synth_semantic(seed: int = 1, n_topics: int = C.N_TOPICS) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product([range(n_topics), YEARS], names=["topic", "year"])
    return pd.DataFrame({"novelty": rng.uniform(0, .3, len(idx)),
                         "cohesion": rng.uniform(.5, .9, len(idx)),
                         "oa_diversity": rng.uniform(0, 1, len(idx))}, index=idx).reset_index()


def neighbors(n_topics: int = C.N_TOPICS) -> dict[int, list[int]]:
    return {t: [(t + k) % n_topics for k in range(1, 6)] for t in range(n_topics)}


def synth_features(counts: pd.DataFrame, sem: pd.DataFrame) -> pd.DataFrame:
    totals = counts.sum(axis=0)
    feat = tf.topic_year_features(counts, totals)
    feat = feat.merge(sem, on=["topic", "year"], how="left")
    return tf.neighbor_feature(feat, neighbors(len(counts)))


def synth_table(counts: pd.DataFrame, sem: pd.DataFrame, features: pd.DataFrame | None = None):
    features = synth_features(counts, sem) if features is None else features
    return data.build_table(counts, counts.sum(axis=0), features)


def perturb_counts_after(counts: pd.DataFrame, year: int, seed: int = 99) -> pd.DataFrame:
    """Replace all counts for years > `year` by unrelated random counts."""
    rng = np.random.default_rng(seed)
    c = counts.copy()
    cols = [y for y in c.columns if y > year]
    c[cols] = rng.integers(1, 500, size=(len(c), len(cols)))
    return c


def perturb_semantic_from(sem: pd.DataFrame, year: int, seed: int = 98) -> pd.DataFrame:
    """Replace semantic values for years >= `year` by unrelated random values."""
    rng = np.random.default_rng(seed)
    s = sem.copy()
    m = s["year"] >= year
    for col in ("novelty", "cohesion", "oa_diversity"):
        s.loc[m, col] = rng.uniform(-5, 5, int(m.sum()))
    return s
