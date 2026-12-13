"""Read-only input loading, label construction and the classification table (§2–§4)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


class IntegrityError(RuntimeError):
    """An input or protected file does not match its expected state."""


# ---------------------------------------------------------------- inputs
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_inputs(root: Path = C.ROOT) -> dict:
    """Check every input against its protocol hash; raise on mismatch."""
    out = {}
    for name, (rel, expected) in C.INPUTS.items():
        got = sha256(root / rel)
        if got != expected:
            raise IntegrityError(f"{rel}: sha256 {got} != expected {expected}")
        out[rel] = got
    return out


@dataclass
class Inputs:
    counts: pd.DataFrame      # topic x year (int)
    totals: pd.Series         # year -> papers
    features: pd.DataFrame    # long topic-year table
    topics: list


def load_inputs(root: Path = C.ROOT) -> Inputs:
    p = {k: root / v[0] for k, v in C.INPUTS.items()}
    counts = pd.read_csv(p["topic_counts"], index_col=0)
    counts.columns = counts.columns.astype(int)
    counts.index = counts.index.astype(int)
    totals = pd.read_csv(p["year_totals"], index_col=0)["papers"]
    totals.index = totals.index.astype(int)
    features = pd.read_csv(p["features"])
    topics = json.loads(p["topics"].read_text(encoding="utf-8"))
    return Inputs(counts, totals, features, topics)


# ---------------------------------------------------------------- growth and labels (§4)
def log_share(counts: pd.DataFrame, totals: pd.Series) -> pd.DataFrame:
    tot = totals.reindex(counts.columns).astype(float)
    return np.log(counts.astype(float).div(tot, axis=1) + C.SMOOTH / tot.to_numpy())


def growth(counts: pd.DataFrame, totals: pd.Series, horizon: int = 1) -> pd.DataFrame:
    """g[i, t] = ln(s_t+h + 0.5/N_t+h) - ln(s_t + 0.5/N_t); NaN where t+h is beyond the data."""
    ls = log_share(counts, totals)
    return ls.shift(-horizon, axis=1) - ls


def top_k_mask(values: np.ndarray, topics: np.ndarray, k: int) -> np.ndarray:
    """True for the k largest values; ties broken by topic id ascending (§4, §7.1)."""
    values = np.asarray(values, float)
    if np.isnan(values).any():
        raise ValueError("NaN in values passed to top_k_mask")
    order = np.lexsort((np.asarray(topics), -values))
    mask = np.zeros(len(values), bool)
    mask[order[:k]] = True
    return mask


def _per_year(g: pd.DataFrame, fn) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=g.index, columns=g.columns)
    for y in g.columns:
        col = g[y]
        if col.isna().all():
            continue
        if col.isna().any():
            raise ValueError(f"partial NaN growth in year {y}")
        out[y] = fn(col).astype(float)
    return out


def main_labels(g: pd.DataFrame, k: int = C.K_TOP) -> pd.DataFrame:
    """y_main = 1 iff g > 0 AND rank of g within its own year <= k."""
    return _per_year(g, lambda col: top_k_mask(col.to_numpy(), col.index.to_numpy(), k)
                     & (col.to_numpy() > 0))


def topk_only_labels(g: pd.DataFrame, k: int = C.K_TOP) -> pd.DataFrame:
    """Top-k without the positive-growth condition (used to report that it is non-binding)."""
    return _per_year(g, lambda col: top_k_mask(col.to_numpy(), col.index.to_numpy(), k))


def share20_labels(counts: pd.DataFrame, totals: pd.Series,
                   threshold: float = C.SHARE20_THRESHOLD) -> pd.DataFrame:
    """y_share20 = 1 iff s_t+1 / s_t - 1 >= threshold (unsmoothed share ratio)."""
    tot = totals.reindex(counts.columns).astype(float)
    s = counts.astype(float).div(tot, axis=1)
    ratio = s.shift(-1, axis=1) / s - 1
    out = (ratio >= threshold).astype(float)
    out[ratio.isna()] = np.nan           # last year, or zero denominator
    return out


def positive_growth_report(g: pd.DataFrame, origins) -> pd.DataFrame:
    """Per origin: 75th percentile of g and whether the g>0 condition changes any label."""
    ym, yk = main_labels(g), topk_only_labels(g)
    rows = []
    for t in origins:
        rows.append({"origin": t, "q75_g": float(g[t].quantile(0.75)),
                     "min_g_in_top15": float(g[t][yk[t] == 1].min()),
                     "positives": int(ym[t].sum()),
                     "positive_growth_changes_labels": bool((ym[t] != yk[t]).any())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- emergence score (existing code)
def emergence_columns(counts: pd.DataFrame, totals: pd.Series, origins) -> pd.DataFrame:
    """Emergence Score and its share_change component at each origin, from counts <= origin.

    Uses the existing src.emergence_scoring.emergence_score unchanged. The counts are
    truncated to years <= t before the call, so later years cannot be used.
    """
    from src.emergence_scoring import emergence_score  # existing project code, read-only
    rows = []
    for t in origins:
        hist_years = [y for y in counts.columns if y <= t]
        if len(hist_years) < 4:              # window 3 needs 4 years; not computable
            rows.append(pd.DataFrame({"topic": counts.index, "year": t,
                                      "es_score": np.nan, "es_share_change": np.nan}))
            continue
        em = emergence_score(counts[hist_years], totals.loc[hist_years], t)
        rows.append(pd.DataFrame({"topic": em.index.to_numpy(), "year": t,
                                  "es_score": em["emergence_score"].to_numpy(float),
                                  "es_share_change": em["share_change"].to_numpy(float)}))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- classification table
def build_table(counts: pd.DataFrame, totals: pd.Series, features: pd.DataFrame,
                origins=range(C.FIRST_ORIGIN, C.LAST_ORIGIN + 1)) -> pd.DataFrame:
    """One row per (topic, origin): features at the origin, labels from origin -> origin+1."""
    origins = list(origins)
    g = growth(counts, totals)
    ym, ys = main_labels(g), share20_labels(counts, totals)
    lab = []
    for t in origins:
        lab.append(pd.DataFrame({"topic": counts.index.to_numpy(), "year": t, "label_year": t + 1,
                                 "g": g[t].to_numpy(), "y_main": ym[t].to_numpy(),
                                 "y_share20": ys[t].to_numpy()}))
    lab = pd.concat(lab, ignore_index=True)
    feat = features[features["year"].isin(origins)]
    table = lab.merge(feat, on=["topic", "year"], how="left", validate="one_to_one")
    table = table.merge(emergence_columns(counts, totals, origins), on=["topic", "year"],
                        how="left", validate="one_to_one")
    table = table.sort_values(["year", "topic"]).reset_index(drop=True)
    if table.duplicated(["topic", "year"]).any():
        raise ValueError("duplicate (topic, year) rows")
    per_year = table.groupby("year").size()
    if not (per_year == len(counts.index)).all():
        raise ValueError(f"unexpected rows per year: {per_year.to_dict()}")
    return table


# ---------------------------------------------------------------- folds (§3, §7.2)
def train_rows(table: pd.DataFrame, t: int, label_col: str) -> pd.DataFrame:
    """Rows admissible for training at origin t: FIRST_ORIGIN <= s and s + 1 <= t."""
    rows = table[(table["year"] >= C.FIRST_ORIGIN) & (table["year"] + 1 <= t)]
    return rows[rows[label_col].notna()]


def holdout_rows(table: pd.DataFrame, t: int) -> pd.DataFrame:
    """The held-out rows of origin t (all 60 topics)."""
    return table[table["year"] == t]


def validation_origins(t: int) -> list[int]:
    return [t - k for k in range(C.N_VAL_ORIGINS, 0, -1)]
