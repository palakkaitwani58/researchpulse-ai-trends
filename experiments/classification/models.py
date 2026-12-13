"""Methods (§6): non-learned baselines, classifiers and regression rankers.

Every learned model is a scikit-learn Pipeline whose imputer/scaler are fitted only on the
training rows passed to `fit`. Hyper-parameters are fixed in config.py (no tuning).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C


class FitError(RuntimeError):
    """A model cannot be fitted on the given training rows (e.g. only one class)."""


@dataclass(frozen=True)
class Method:
    name: str                 # e.g. "LR", "RFReg", "Trend3", "Majority"
    family: str               # "baseline" | "classifier" | "regressor" | "majority"
    feature_set: str = "-"    # "T", "TS", "TS+oa" for learned methods
    seed: int = C.SEED

    @property
    def learned(self) -> bool:
        return self.family in ("classifier", "regressor")

    @property
    def key(self) -> str:
        base = f"{self.name}[{self.feature_set}]" if self.learned else self.name
        return base if self.seed == C.SEED else f"{base}@seed{self.seed}"

    @property
    def columns(self) -> list[str]:
        if self.learned:
            return list(C.FEATURE_SETS[self.feature_set])
        if self.family == "baseline":
            return [C.BASELINE_SCORE_COLUMNS[self.name]]
        return []


def build_estimator(m: Method):
    s = m.seed
    if m.family == "classifier":
        if m.name == "LR":
            return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                 LogisticRegression(random_state=s, **C.LR_PARAMS))
        if m.name == "RF":
            return make_pipeline(SimpleImputer(strategy="median"),
                                 RandomForestClassifier(random_state=s, **C.RF_PARAMS))
        if m.name == "HGB":
            return make_pipeline(SimpleImputer(strategy="median"),
                                 HistGradientBoostingClassifier(random_state=s, **C.HGB_PARAMS))
    if m.family == "regressor":
        if m.name == "Ridge":
            return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                 RidgeCV(alphas=C.RIDGE_ALPHAS))
        if m.name == "RFReg":
            return make_pipeline(SimpleImputer(strategy="median"),
                                 RandomForestRegressor(random_state=s, **C.RF_PARAMS))
        if m.name == "HGBReg":
            return make_pipeline(SimpleImputer(strategy="median"),
                                 HistGradientBoostingRegressor(random_state=s, **C.HGB_PARAMS))
    raise ValueError(f"no estimator for {m}")


def fit(m: Method, train: pd.DataFrame, label_col: str):
    """Fit a fresh estimator on `train` only. Returns None for non-learned methods."""
    if not m.learned:
        return None
    X = train[m.columns]
    if m.family == "classifier":
        y = train[label_col].astype(int)
        if y.nunique() < 2:
            raise FitError(f"{m.key}: training rows contain a single class")
    else:
        y = train["g"].astype(float)            # regression rankers always model growth g
    est = build_estimator(m)
    est.fit(X, y)
    return est


def score(m: Method, est, rows: pd.DataFrame) -> np.ndarray:
    """Ranking score for `rows`. Uses only the method's input columns."""
    X = rows[m.columns] if m.columns else rows[[]]
    if m.family == "majority":
        return np.zeros(len(rows))
    if m.family == "baseline":
        s = X.iloc[:, 0].to_numpy(float)
    elif m.family == "classifier":
        s = est.predict_proba(X)[:, list(est.classes_).index(1)]
    else:
        s = est.predict(X)
    s = np.asarray(s, float)
    if np.isnan(s).any():
        raise ValueError(f"{m.key}: NaN score (protocol §7.2: abort)")
    return s


def primary_methods(feature_sets=C.PRIMARY_FEATURE_SETS, seed: int = C.SEED) -> list[Method]:
    out = [Method("Majority", "majority")]
    out += [Method(n, "baseline") for n in C.BASELINE_SCORE_COLUMNS]
    for fs in feature_sets:
        out += [Method(n, "classifier", fs, seed) for n in ("LR", "RF", "HGB")]
        out += [Method(n, "regressor", fs, seed) for n in ("Ridge", "RFReg", "HGBReg")]
    return out
