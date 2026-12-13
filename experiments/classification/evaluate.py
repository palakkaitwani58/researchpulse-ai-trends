"""Metrics (§8), random-ranking null (§9.2), paired comparisons with Holm (§9.3),
exploratory bootstraps (§9.4) and label stability (§10)."""
from __future__ import annotations

from fractions import Fraction
from math import comb

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from . import config as C
from . import data

TOL = 1e-12


# ====================================================================== basic metrics (§8)
def topk_mask(scores, topics, k: int) -> np.ndarray:
    return data.top_k_mask(scores, topics, k)


def precision_at_k(labels, scores, topics, k: int) -> float:
    return float(np.asarray(labels)[topk_mask(scores, topics, k)].sum() / k)


def recall_at_k(labels, scores, topics, k: int) -> float:
    labels = np.asarray(labels)
    n_rel = labels.sum()
    return float(labels[topk_mask(scores, topics, k)].sum() / n_rel) if n_rel else np.nan


def ndcg_at_k(gains, scores, topics, k: int) -> float:
    """NDCG@k: DCG of the method's top-k order / DCG of the ideal order (gains descending)."""
    gains = np.asarray(gains, float)
    order = np.lexsort((np.asarray(topics), -np.asarray(scores, float)))[:k]
    disc = 1 / np.log2(np.arange(2, k + 2))
    dcg = float((gains[order] * disc[:len(order)]).sum())
    ideal = np.sort(gains)[::-1][:k]
    idcg = float((ideal * disc[:len(ideal)]).sum())
    return dcg / idcg if idcg > 0 else np.nan


def roc_auc(labels, scores) -> float:
    """Mann–Whitney AUC with average ranks for ties; NaN for a constant score or one class."""
    y = np.asarray(labels, int)
    s = np.asarray(scores, float)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0 or np.unique(s).size == 1:
        return np.nan
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.unique(a).size < 2 or np.unique(b).size < 2:
        return np.nan
    return float(spearmanr(a, b).statistic)


def confusion(y, pred) -> dict:
    y, pred = np.asarray(y, int), np.asarray(pred, bool)
    return {"tp": int((pred & (y == 1)).sum()), "fp": int((pred & (y == 0)).sum()),
            "fn": int((~pred & (y == 1)).sum()), "tn": int((~pred & (y == 0)).sum())}


def classification_metrics(y, pred) -> dict:
    c = confusion(y, pred)
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    n = tp + fp + fn + tn
    return {**c, "accuracy": (tp + tn) / n,
            "precision": tp / (tp + fp) if tp + fp else np.nan,
            "recall": tp / (tp + fn) if tp + fn else np.nan,
            "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan}


def regression_metrics(y, yhat) -> dict:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    err = y - yhat
    mse = float(np.mean(err ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {"mae": float(np.mean(np.abs(err))), "mse": mse, "rmse": float(np.sqrt(mse)),
            "r2": float(1 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else np.nan}


def year_metrics(rows: pd.DataFrame, family: str, k_prev: int | None = None) -> dict:
    """All metrics for one method in one held-out year. `rows` holds topic, score, label, g,
    top15_pred, thr_pred (and topkprev_pred if k_prev)."""
    y, s, tp_ = rows["label"].to_numpy(int), rows["score"].to_numpy(float), rows["topic"].to_numpy()
    g = rows["g"].to_numpy(float)
    out: dict = {"n": len(rows), "positives": int(y.sum())}
    ranks = family != "majority"
    for k in C.K_LIST:
        out[f"P@{k}"] = precision_at_k(y, s, tp_, k) if ranks else np.nan
        out[f"R@{k}"] = recall_at_k(y, s, tp_, k) if ranks else np.nan
        out[f"NDCG@{k}"] = ndcg_at_k(y, s, tp_, k) if ranks else np.nan
        out[f"NDCGg@{k}"] = ndcg_at_k(np.maximum(g, 0), s, tp_, k) if ranks else np.nan
    out["roc_auc"] = roc_auc(y, s) if ranks else np.nan
    out["spearman_g"] = spearman(s, g) if ranks else np.nan
    if ranks:
        c = confusion(y, rows["top15_pred"].to_numpy(bool))
        out.update({"top15_tp": c["tp"], "top15_fp": c["fp"], "top15_fn": c["fn"],
                    "top15_tn": c["tn"], "top15_accuracy": (c["tp"] + c["tn"]) / len(rows)})
        if k_prev is not None:
            cp = classification_metrics(y, rows["topkprev_pred"].to_numpy(bool))
            out.update({"k_prev": k_prev, **{f"topkprev_{k}": v for k, v in cp.items()}})
    thr = classification_metrics(y, rows["thr_pred"].to_numpy(bool))
    out.update({f"thr_{k}": v for k, v in thr.items()})
    out["tau"] = float(rows["tau"].iloc[0]) if "tau" in rows else np.nan
    if family in ("regressor",):
        out.update(regression_metrics(g, s))
    return out


def regression_baselines(rows: pd.DataFrame) -> dict:
    """No-change (yhat = 0) and Trend3 (yhat = share_growth_mean3) regression metrics."""
    g = rows["g"].to_numpy(float)
    return {"no_change": regression_metrics(g, np.zeros_like(g)),
            "trend3": regression_metrics(g, rows["share_growth_mean3"].to_numpy(float))}


def aggregate(per_year: pd.DataFrame, keys=("analysis", "label", "method", "family", "feature_set")):
    """Mean, SD (ddof=1), min and max over held-out years for every numeric metric."""
    keys = [k for k in keys if k in per_year]
    num = [c for c in per_year.columns if c not in keys + ["year", "protocol_version"]
           and pd.api.types.is_numeric_dtype(per_year[c])]
    agg = per_year.groupby(keys, sort=False)[num].agg(["mean", "std", "min", "max"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_years"] = per_year.groupby(keys, sort=False)["year"].nunique()
    return agg.reset_index()


# ====================================================================== random null (§9.2)
def hypergeom_pmf_exact(population: int, successes: int, draws: int) -> list[Fraction]:
    denom = comb(population, draws)
    return [Fraction(comb(successes, k) * comb(population - successes, draws - k), denom)
            for k in range(draws + 1)]


def convolve_exact(pmfs: list[list[Fraction]]) -> list[Fraction]:
    out = [Fraction(1)]
    for p in pmfs:
        new = [Fraction(0)] * (len(out) + len(p) - 1)
        for i, a in enumerate(out):
            if a:
                for j, b in enumerate(p):
                    new[i + j] += a * b
        out = new
    return out


def null_distribution(year_params: list[tuple[int, int, int]]) -> list[Fraction]:
    """Exact pmf of total hits: convolution of per-year Hypergeometric(N, positives, K)."""
    return convolve_exact([hypergeom_pmf_exact(*p) for p in year_params])


def upper_tail(pmf: list[Fraction], h: int) -> float:
    return float(sum(pmf[h:])) if h < len(pmf) else 0.0


def monte_carlo_null(year_params, draws: int = C.MC_DRAWS, seed: int = C.SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tot = np.zeros(draws, dtype=np.int64)
    for n, pos, k in year_params:
        tot += rng.hypergeometric(pos, n - pos, k, size=draws)
    return tot


def verify_null(pmf, sims: np.ndarray, hs, tol_se: float = C.MC_SE_TOL) -> list[dict]:
    """Exact vs Monte Carlo tails; raise if any differ by more than tol_se standard errors."""
    out = []
    for h in sorted(set(int(x) for x in hs)):
        exact = upper_tail(pmf, h)
        mc = float((sims >= h).mean())
        se = float(np.sqrt(max(exact * (1 - exact), 1e-300) / len(sims)))
        ok = abs(mc - exact) <= tol_se * se or (exact == 0 and mc == 0)
        out.append({"h": h, "exact": exact, "monte_carlo": mc, "mc_se": se, "ok": bool(ok)})
        if not ok:
            raise AssertionError(f"null verification failed at h={h}: exact {exact} vs MC {mc}")
    return out


# ====================================================================== paired bootstrap (§9.3)
def bootstrap_indices(n_topics: int = C.N_TOPICS, B: int = C.BOOT_B, seed: int = C.SEED):
    """Shared resampling indices (B x n_topics), drawn once and used for every comparison."""
    return np.random.default_rng(seed).integers(0, n_topics, size=(B, n_topics))


def bootstrap_p(delta: float, replicates: np.ndarray) -> float:
    """Two-sided null-centred bootstrap p: (1 + #{|D* - D| >= |D|}) / (B + 1)."""
    if abs(delta) <= TOL:
        return 1.0
    hits = np.abs(replicates - delta) >= abs(delta) - 1e-9 * abs(delta) - TOL
    return float((1 + hits.sum()) / (len(replicates) + 1))


def paired_topic_bootstrap(d: np.ndarray, idx: np.ndarray, scale: float = 1.0) -> dict:
    """d[i]: per-topic paired difference (in hit units); Δ = scale * Σ d. Returns Δ, the
    unadjusted 95 % percentile interval and the two-sided p-value."""
    d = np.asarray(d, float)
    delta_u = float(d.sum())
    reps_u = d[idx].sum(axis=1)
    flags = []
    if np.all(d == 0):
        flags.append("identical_selections")
        p = 1.0
    else:
        p = bootstrap_p(delta_u, reps_u)
    lo, hi = np.percentile(reps_u * scale, [2.5, 97.5])
    return {"delta": delta_u * scale, "ci_low_unadjusted": float(lo),
            "ci_high_unadjusted": float(hi), "p_raw": p, "flags": flags}


def holm(pvals) -> np.ndarray:
    """Holm step-down adjusted p-values, returned in the input order (ties by position)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = sorted(range(m), key=lambda i: (p[i], i))
    adj = np.empty(m)
    running = 0.0
    for j, i in enumerate(order):
        running = max(running, min(1.0, (m - j) * p[i]))
        adj[i] = running
    return adj


def wins_losses(per_year_a, per_year_b) -> tuple[int, int]:
    a, b = np.asarray(per_year_a, float), np.asarray(per_year_b, float)
    return int((a > b + TOL).sum()), int((b > a + TOL).sum())


def fmt_p(p: float) -> str:
    return f"{p:.2e}" if p < 1e-3 else f"{p:.4f}"


def decision(delta: float, p_adj: float, W: int, L: int, n_years: int = 4,
             alpha: float = C.ALPHA) -> tuple[str, str]:
    """Return (outcome code, verbatim wording) per the §9.3.5 table."""
    ps = fmt_p(p_adj)
    if delta > TOL and p_adj <= alpha and W >= 3:
        return "supported_improvement_A", (
            f"Supported improvement of A over B in the observed test years "
            f"(Holm-adjusted p = {ps}; A better in {W} of {n_years} years).")
    if delta > TOL and p_adj <= alpha:
        return "significant_not_robust_A", (
            f"A scored higher than B across topics (Holm-adjusted p = {ps}), but the difference "
            f"was not consistent across years (A better in {W} of {n_years} years); "
            f"not a supported improvement.")
    if delta > TOL and W >= 3:
        return "robust_not_significant_A", (
            f"A was higher than B in {W} of {n_years} years, but the difference was not "
            f"statistically significant after Holm correction (adjusted p = {ps}); "
            f"not a supported improvement.")
    if delta < -TOL and p_adj <= alpha and L >= 3:
        return "supported_advantage_B", (
            f"Supported advantage of B over A in the observed test years "
            f"(Holm-adjusted p = {ps}; B better in {L} of {n_years} years).")
    if delta < -TOL and p_adj <= alpha:
        return "significant_not_robust_B", (
            f"B had a statistically significant average advantage over A across topics "
            f"(Holm-adjusted p = {ps}), but the advantage was not consistent across years and "
            f"did not meet the pre-specified robustness criterion.")
    return "no_supported_difference", (
        f"No supported difference between A and B (Holm-adjusted p = {ps}; "
        f"A better in {W}, B better in {L} of {n_years} years).")


# ====================================================================== exploratory (§9.4)
def _resampled_year_metric(metric: str, s: np.ndarray, y: np.ndarray, g: np.ndarray,
                           topics: np.ndarray, idx: np.ndarray, tau: float | None):
    """Vectorised metric over bootstrap replicates for one year; NaN where undefined."""
    S, Y, G, T = s[idx], y[idx], g[idx], topics[idx]
    if metric == "roc_auc":
        n1 = Y.sum(axis=1)
        n0 = Y.shape[1] - n1
        R = rankdata(S, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            auc = ((R * Y).sum(axis=1) - n1 * (n1 + 1) / 2) / (n1 * n0)
        const = (S.max(axis=1) - S.min(axis=1)) <= 0
        auc[(n1 == 0) | (n0 == 0) | const] = np.nan
        return auc
    if metric.startswith("NDCG@"):
        k = int(metric.split("@")[1])
        pos = np.tile(np.arange(S.shape[1]), (S.shape[0], 1))
        order = np.lexsort((pos, T, -S), axis=-1)[:, :k]
        disc = 1 / np.log2(np.arange(2, k + 2))
        dcg = (np.take_along_axis(Y, order, axis=1) * disc).sum(axis=1)
        ideal = -np.sort(-Y, axis=1)[:, :k]
        idcg = (ideal * disc).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = dcg / idcg
        out[idcg == 0] = np.nan
        return out
    if metric == "thr_f1":
        P = S >= tau
        tp = (P & (Y == 1)).sum(axis=1)
        fp = (P & (Y == 0)).sum(axis=1)
        fn = (~P & (Y == 1)).sum(axis=1)
        den = 2 * tp + fp + fn
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.where(den > 0, 2 * tp / den, np.nan)
        return out.astype(float)
    raise ValueError(metric)


def exploratory_bootstrap(pa: pd.DataFrame, pb: pd.DataFrame, metric: str,
                          idx: np.ndarray) -> dict:
    """Paired topic bootstrap of a mean-over-years metric difference (A − B). Raw p only."""
    years = sorted(pa["year"].unique())
    ra = np.full((len(idx), len(years)), np.nan)
    rb = np.full_like(ra, np.nan)
    obs_a, obs_b = [], []
    for j, yv in enumerate(years):
        a = pa[pa["year"] == yv].sort_values("topic")
        b = pb[pb["year"] == yv].sort_values("topic")
        if not np.array_equal(a["topic"].to_numpy(), b["topic"].to_numpy()):
            raise ValueError("methods are not evaluated on identical rows")
        topics = a["topic"].to_numpy()
        y, g = a["label"].to_numpy(int), a["g"].to_numpy(float)
        full = np.arange(len(topics))[None, :]
        for arr, rep, obs, df in ((ra, None, obs_a, a), (rb, None, obs_b, b)):
            tau = float(df["tau"].iloc[0]) if metric == "thr_f1" else None
            s = df["score"].to_numpy(float)
            obs.append(_resampled_year_metric(metric, s, y, g, topics, full, tau)[0])
            arr[:, j] = _resampled_year_metric(metric, s, y, g, topics, idx, tau)
    dropped = int(np.isnan(ra).sum() + np.isnan(rb).sum())
    with np.errstate(invalid="ignore"):
        reps = np.nanmean(ra, axis=1) - np.nanmean(rb, axis=1)
    delta = float(np.nanmean(obs_a) - np.nanmean(obs_b))
    reps = reps[~np.isnan(reps)]
    lo, hi = np.percentile(reps, [2.5, 97.5]) if reps.size else (np.nan, np.nan)
    return {"metric": metric, "delta": delta, "ci_low_unadjusted": float(lo),
            "ci_high_unadjusted": float(hi), "p_raw": bootstrap_p(delta, reps),
            "dropped_replicate_years": dropped}


# ====================================================================== label stability (§10)
def label_stability(counts: pd.DataFrame, totals: pd.Series, origins, test_origins,
                    B: int = C.LABEL_STAB_B, seed: int = C.SEED, mode: str = "poisson") -> dict:
    """Re-draw counts B times and recompute y_main; describe how often labels reproduce."""
    rng = np.random.default_rng(seed)
    years = [y for y in counts.columns if min(origins) <= y <= max(origins) + 1]
    base_c = counts[years]
    base = data.main_labels(data.growth(base_c, base_c.sum(axis=0)))[list(origins)]
    if not np.allclose(base_c.sum(axis=0).to_numpy(), totals.reindex(years).to_numpy()):
        raise ValueError("year totals differ from summed topic counts")
    agree = np.zeros((B, len(origins)))
    retain = np.zeros((B, len(origins)))
    stay = np.zeros(base.shape)
    vals = base_c.to_numpy()
    for b in range(B):
        if mode == "poisson":
            draw = rng.poisson(vals)
        elif mode == "multinomial":
            draw = np.column_stack([rng.multinomial(int(vals[:, j].sum()), vals[:, j] / vals[:, j].sum())
                                    for j in range(vals.shape[1])])
        else:
            raise ValueError(mode)
        cd = pd.DataFrame(draw, index=base_c.index, columns=years)
        lab = data.main_labels(data.growth(cd, cd.sum(axis=0)))[list(origins)]
        eq = (lab.to_numpy() == base.to_numpy())
        agree[b] = eq.mean(axis=0)
        pos = base.to_numpy() == 1
        retain[b] = (lab.to_numpy() * pos).sum(axis=0) / pos.sum(axis=0)
        stay += lab.to_numpy() * pos
    per_year = pd.DataFrame({"origin": list(origins), "agreement": agree.mean(axis=0),
                             "positive_retention": retain.mean(axis=0)})
    stay_frac = pd.DataFrame(stay / B, index=base.index, columns=base.columns)
    test_pos = [{"origin": t, "topic": int(i), "fraction_draws_positive": float(stay_frac.loc[i, t])}
                for t in test_origins for i in base.index[base[t] == 1]]
    tp = pd.DataFrame(test_pos)
    ti = [list(origins).index(t) for t in test_origins]
    return {"mode": mode, "B": B, "seed": seed,
            "per_year": per_year.to_dict(orient="records"),
            "test_pooled_agreement": float(agree[:, ti].mean()),
            "test_pooled_positive_retention": float(retain[:, ti].mean()),
            "test_positive_topics": test_pos,
            "test_positive_retention_quantiles": tp["fraction_draws_positive"]
            .quantile([0, .1, .25, .5, .75, .9, 1]).round(4).to_dict()}
