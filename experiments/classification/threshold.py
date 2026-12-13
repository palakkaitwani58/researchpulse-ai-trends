"""Threshold selection for the secondary (threshold) decision rule — protocol §7.2.

Isolation guarantee: `threshold_for_origin` immediately restricts the table to origins
<= t-1 and never receives anything else, so no row, feature or label of the held-out
origin t (or of any later year) can influence the chosen threshold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import data, models

_EPS = 1e-12


def _f1(tp: int, fp: int, fn: int) -> float:
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def break_ties(candidates: list[tuple], prevalence: float) -> tuple:
    """candidates: (tau, f1, pred_rate, ...). Max F1 -> rate closest to prevalence -> largest tau."""
    fmax = max(c[1] for c in candidates)
    tied = [c for c in candidates if c[1] >= fmax - _EPS]
    dist = min(abs(c[2] - prevalence) for c in tied)
    tied = [c for c in tied if abs(c[2] - prevalence) <= dist + _EPS]
    return max(tied, key=lambda c: c[0])


def select_threshold(scores, labels, train_prevalence: float | None = None) -> dict:
    """Steps 4–5 of §7.2 on pooled validation (score, label) pairs.

    Candidates: distinct scores plus +inf; rule positive <=> score >= tau.
    Maximise F1; ties -> predicted-positive rate closest to the pooled prevalence;
    remaining ties -> the largest tau.
    """
    s = np.asarray(scores, float)
    y = np.asarray(labels, int)
    if s.size == 0:
        raise ValueError("no validation scores")
    flags = []
    prevalence = float(y.mean())
    if y.sum() == 0:                                   # edge case: no positives at all
        prev = train_prevalence if train_prevalence is not None else 0.0
        tau = float(np.quantile(s, 1 - prev)) if prev > 0 else float("inf")
        pred = s >= tau
        return {"tau": tau, "val_f1": 0.0, "val_precision": np.nan, "val_recall": np.nan,
                "val_pred_rate": float(pred.mean()), "val_prevalence": prevalence,
                "flags": ["no_val_positives"]}
    uniq = np.unique(s)
    if uniq.size == 1:
        flags.append("degenerate_validation")
    cands = np.append(uniq, np.inf)
    best = []
    for tau in cands:
        pred = s >= tau
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        best.append((tau, _f1(tp, fp, fn), float(pred.mean()), tp, fp, fn))
    tau, f1, rate, tp, fp, fn = break_ties(best, prevalence)
    return {"tau": float(tau), "val_f1": f1,
            "val_precision": tp / (tp + fp) if tp + fp else np.nan,
            "val_recall": tp / (tp + fn) if tp + fn else np.nan,
            "val_pred_rate": rate, "val_prevalence": prevalence, "flags": flags}


def validation_predictions(hist: pd.DataFrame, m: models.Method, t: int,
                           label_col: str) -> tuple[pd.DataFrame, list[str]]:
    """Steps 1–2 of §7.2: one rolling step per validation origin v in V(t).

    `hist` must contain only origins <= t-1 (enforced).
    """
    if hist["year"].max() > t - 1:
        raise AssertionError("validation received rows from the held-out origin or later")
    flags, out = [], []
    for v in data.validation_origins(t):
        train = data.train_rows(hist, v, label_col)           # origins 2015 .. v-1
        rows = hist[hist["year"] == v]
        rows = rows[rows[label_col].notna()]
        try:
            est = models.fit(m, train, label_col)
        except models.FitError:
            flags.append(f"val_fold_skipped:{v}")
            continue
        out.append(pd.DataFrame({"topic": rows["topic"].to_numpy(), "val_origin": v,
                                 "score": models.score(m, est, rows),
                                 "label": rows[label_col].to_numpy(int),
                                 "n_train": len(train),
                                 "train_max_origin": int(train["year"].max())}))
    if not out:
        raise models.FitError(f"{m.key}: no usable validation origin for t={t}")
    return pd.concat(out, ignore_index=True), flags


def threshold_for_origin(table: pd.DataFrame, m: models.Method, t: int,
                         label_col: str) -> tuple[dict, pd.DataFrame]:
    """Full §7.2 steps 1–5 for held-out origin t. Returns (threshold info, validation rows)."""
    hist = table[table["year"] <= t - 1]                       # isolation: nothing from >= t
    val, flags = validation_predictions(hist, m, t, label_col)
    train_prev = float(data.train_rows(hist, t, label_col)[label_col].mean())
    # §7.2 edge case: a validation origin without positives is left out ("pool the remaining
    # origins"); if no origin has positives, all are pooled and the quantile fallback applies.
    pos = val.groupby("val_origin")["label"].sum()
    empty = [int(v) for v in pos.index[pos == 0]]
    use = ~val["val_origin"].isin(empty) if len(empty) < len(pos) else np.ones(len(val), bool)
    flags += [f"val_origin_no_positives:{v}" for v in empty]
    val = val.assign(used_for_threshold=np.asarray(use, bool))
    pooled = val[val["used_for_threshold"]]
    info = select_threshold(pooled["score"], pooled["label"], train_prevalence=train_prev)
    info["flags"] = flags + info["flags"]
    info.update({"method": m.key, "test_origin": t, "label": label_col,
                 "val_origins": ",".join(map(str, sorted(pooled["val_origin"].unique())))})
    return info, val
