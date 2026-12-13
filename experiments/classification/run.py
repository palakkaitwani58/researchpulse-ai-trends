"""Single entry point for the Phase-1 classification experiment (PROTOCOL.md v3).

    python -B -m experiments.classification.run                 # everything
    python -B -m experiments.classification.run --analyses primary

Order of operations (a failure at any step aborts the run):
1. verify input hashes (§2); create a new run directory (never overwrite);
2. snapshot every repository file outside the run directory;
3. run the full test suite; abort unless all tests pass (§12);
4. primary analysis and sensitivity analyses S1–S5;
5. re-snapshot the repository and abort if anything outside the run directory changed;
6. write the reproducibility manifest (§13).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import data, evaluate, manifest, models, threshold

ANALYSES = ("primary", "S1", "S2", "S3", "S4", "S5")


# ====================================================================== predictions
def method_predictions(table: pd.DataFrame, m: models.Method, label_col: str,
                       test_origins=C.TEST_ORIGINS, k_prev: bool = False):
    """Rolling-origin predictions for one method. Returns (preds, validation rows, thresholds).

    For each held-out origin t: (1) choose tau using origins <= t-1 only (§7.2);
    (2) fit on admissible training rows; (3) score the held-out inputs (labels are not
    passed to the model); (4) attach labels only afterwards.
    """
    preds, vals, thrs = [], [], []
    for t in test_origins:
        if m.family == "majority":
            tau = np.nan
        else:
            info, val = threshold.threshold_for_origin(table, m, t, label_col)
            vals.append(val.assign(method=m.key, test_origin=t))
            tau = info["tau"]
        train = data.train_rows(table, t, label_col)
        if train["year"].max() > t - 1:
            raise AssertionError("training row from a future origin")
        hold = data.holdout_rows(table, t)
        inputs = hold[["topic"] + m.columns]                   # no label columns
        est = models.fit(m, train, label_col)
        s = models.score(m, est, inputs)
        topics = inputs["topic"].to_numpy()
        ranked = m.family != "majority"
        top15 = data.top_k_mask(s, topics, C.K_TOP) if ranked else np.zeros(len(s), bool)
        thr = (s >= tau) if ranked else np.zeros(len(s), bool)
        if m.family != "majority":
            info["test_pred_rate"] = float(thr.mean())
            thrs.append(info)
        rows = pd.DataFrame({
            "method": m.key, "family": m.family, "feature_set": m.feature_set, "seed": m.seed,
            "year": t, "topic": topics, "score": s,
            "prob": s if m.family == "classifier" else np.nan,
            "top15_pred": top15, "thr_pred": thr, "tau": tau,
            "n_train": len(train),
            # labels and outcomes attached only after scoring
            "label": hold[label_col].to_numpy(int), "g": hold["g"].to_numpy(float),
            "share_growth_mean3": hold["share_growth_mean3"].to_numpy(float)})
        if k_prev:
            k_y = int(rows["label"].sum())
            rows["k_prev"] = k_y
            rows["topkprev_pred"] = data.top_k_mask(s, topics, k_y) if ranked else False
        preds.append(rows)
    return (pd.concat(preds, ignore_index=True),
            pd.concat(vals, ignore_index=True) if vals else pd.DataFrame(),
            pd.DataFrame(thrs))


def run_methods(table, methods, label_col, k_prev=False, test_origins=C.TEST_ORIGINS):
    P, V, T = [], [], []
    for m in methods:
        p, v, t = method_predictions(table, m, label_col, test_origins, k_prev)
        P.append(p), V.append(v), T.append(t)
        print(f"  {m.key:22s} done", flush=True)
    return (pd.concat(P, ignore_index=True), pd.concat([v for v in V if len(v)], ignore_index=True),
            pd.concat([t for t in T if len(t)], ignore_index=True))


# ====================================================================== metrics
def metrics_tables(preds: pd.DataFrame, k_prev: bool = False):
    rows = []
    for (key, fam, fs), g in preds.groupby(["method", "family", "feature_set"], sort=False):
        for y, gy in g.groupby("year"):
            kp = int(gy["k_prev"].iloc[0]) if k_prev else None
            rows.append({"method": key, "family": fam, "feature_set": fs, "year": y,
                         **evaluate.year_metrics(gy, fam, kp)})
    # regression baselines (no-change, Trend3) from any one method's rows
    any_m = preds[preds["method"] == preds["method"].iloc[0]]
    for y, gy in any_m.groupby("year"):
        for name, met in evaluate.regression_baselines(gy).items():
            rows.append({"method": f"{name}(regression)", "family": "regression_baseline",
                         "feature_set": "-", "year": y, **met})
    per_year = pd.DataFrame(rows)
    agg = evaluate.aggregate(per_year, keys=("method", "family", "feature_set"))
    pooled = []
    for key, g in preds[preds["family"] == "regressor"].groupby("method", sort=False):
        pooled.append({"method": key, **{f"pooled_{k}": v for k, v in
                                         evaluate.regression_metrics(g["g"], g["score"]).items()}})
    for name, fn in (("no_change(regression)", lambda d: np.zeros(len(d))),
                     ("trend3(regression)", lambda d: d["share_growth_mean3"].to_numpy())):
        pooled.append({"method": name, **{f"pooled_{k}": v for k, v in
                                          evaluate.regression_metrics(any_m["g"], fn(any_m)).items()}})
    agg = agg.merge(pd.DataFrame(pooled), on="method", how="left")
    return per_year, agg


def confusion_matrices(preds: pd.DataFrame, k_prev: bool = False) -> dict:
    out = {}
    rules = ["top15_pred", "thr_pred"] + (["topkprev_pred"] if k_prev else [])
    for key, g in preds.groupby("method", sort=False):
        out[key] = {}
        for rule in rules:
            per = {int(y): evaluate.confusion(gy["label"], gy[rule]) for y, gy in g.groupby("year")}
            per["summed"] = {k: int(sum(v[k] for v in per.values())) for k in ("tp", "fp", "fn", "tn")}
            out[key][rule] = per
    return out


def random_null(preds: pd.DataFrame, rule: str = "top15_pred", k_prev: bool = False) -> dict:
    """Exact null (§9.2) for every ranking method, plus Monte Carlo verification."""
    ranked = preds[preds["family"] != "majority"]
    years = sorted(ranked["year"].unique())
    first = ranked[ranked["method"] == ranked["method"].iloc[0]]
    params = []
    for y in years:
        gy = first[first["year"] == y]
        pos = int(gy["label"].sum())
        params.append((len(gy), pos, pos if k_prev else C.K_TOP))
    pmf = evaluate.null_distribution(params)
    res = {}
    for key, g in ranked.groupby("method", sort=False):
        H = int((g[rule] & (g["label"] == 1)).sum())
        res[key] = {"H": H, "mean_precision": H / sum(p[2] for p in params),
                    "p_one_sided": evaluate.upper_tail(pmf, H)}
    sims = evaluate.monte_carlo_null(params)
    check = evaluate.verify_null(pmf, sims, [v["H"] for v in res.values()])
    mean = float(sum(k * p for k, p in enumerate(pmf)))
    return {"year_params_(N,positives,K)": params, "null_mean_H": mean,
            "null_pmf": [float(p) for p in pmf], "methods": res, "monte_carlo_check": check,
            "rule": rule}


# ====================================================================== comparisons
def per_topic_hits(p: pd.DataFrame, rule: str) -> pd.DataFrame:
    h = (p[rule].astype(bool) & (p["label"] == 1)).astype(int)
    return p.assign(hit=h).pivot(index="topic", columns="year", values="hit")


def comparisons(preds: pd.DataFrame, pairs, idx: np.ndarray, primary: bool,
                rule: str = "top15_pred") -> pd.DataFrame:
    rows = []
    for cid, a, b in pairs:
        pa, pb = preds[preds["method"] == a], preds[preds["method"] == b]
        ha, hb = per_topic_hits(pa, rule), per_topic_hits(pb, rule)
        if not (ha.index.equals(hb.index) and ha.columns.equals(hb.columns)):
            raise ValueError(f"{cid}: methods not evaluated on identical rows")
        years = list(ha.columns)
        k_per_year = (pa.groupby("year")["k_prev"].first() if rule == "topkprev_pred"
                      else pd.Series(C.K_TOP, index=years))
        w = 1.0 / (len(years) * k_per_year.reindex(years).to_numpy(float))
        if rule == "top15_pred":       # integer hit units, scale 1/(K * years): exact
            d = (ha - hb).sum(axis=1).to_numpy(float)
            boot = evaluate.paired_topic_bootstrap(d, idx, scale=w[0])
        else:
            d = ((ha - hb) * w).sum(axis=1).to_numpy(float)
            boot = evaluate.paired_topic_bootstrap(d, idx, scale=1.0)
        pa_y = (ha.sum(axis=0) / k_per_year.reindex(years)).to_numpy()
        pb_y = (hb.sum(axis=0) / k_per_year.reindex(years)).to_numpy()
        W, L = evaluate.wins_losses(pa_y, pb_y)
        metric = ("mean P@15 (top-15 rule)" if rule == "top15_pred" else
                  "mean precision with K = observed number of positives in each test year "
                  "(S1 prevalence-matched top-K, protocol §11; K uses the observed test-label "
                  "count; exploratory)")
        rows.append({"comparison": cid, "A": a, "B": b, "metric": metric,
                     "delta": boot["delta"], "ci_low_unadjusted": boot["ci_low_unadjusted"],
                     "ci_high_unadjusted": boot["ci_high_unadjusted"], "p_raw": boot["p_raw"],
                     "flags": ";".join(boot["flags"]), "W": W, "L": L, "n_years": len(years),
                     **{f"diff_{y}": float(x - z) for y, x, z in zip(years, pa_y, pb_y)}})
    out = pd.DataFrame(rows)
    if primary:
        out["p_holm"] = evaluate.holm(out["p_raw"].to_numpy())
        dec = [evaluate.decision(r.delta, r.p_holm, r.W, r.L, r.n_years) for r in out.itertuples()]
        out["outcome"] = [d[0] for d in dec]
        out["wording"] = [d[1] for d in dec]
        out["scope"] = "primary (Holm family of 9)"
    else:
        out["p_holm"] = np.nan
        out["outcome"] = "exploratory"
        out["wording"] = "exploratory; raw p only, not Holm-adjusted"
        out["scope"] = "exploratory"
    out["conditional_statement"] = C.CONDITIONAL_SENTENCE
    return out


def exploratory_comparisons(preds: pd.DataFrame, pairs, idx) -> pd.DataFrame:
    rows = []
    for cid, a, b in pairs:
        pa, pb = preds[preds["method"] == a], preds[preds["method"] == b]
        for metric in ("roc_auc", "NDCG@5", "NDCG@10", "NDCG@15", "thr_f1"):
            r = evaluate.exploratory_bootstrap(pa, pb, metric, idx)
            rows.append({"comparison": cid, "A": a, "B": b, **r, "scope": "exploratory",
                         "conditional_statement": C.CONDITIONAL_SENTENCE})
    return pd.DataFrame(rows)


def swap_feature_set(pairs, new_fs: str):
    return [(f"{cid}[{new_fs}]", a.replace("[TS]", f"[{new_fs}]"), b) for cid, a, b in pairs]


# ====================================================================== writing
def _tag(df: pd.DataFrame, analysis: str, label: str) -> pd.DataFrame:
    """Every CSV/Parquet output carries the protocol version (§13) and the scope caveat (§3)."""
    df = df.copy()
    df.insert(0, "protocol_version", C.PROTOCOL_VERSION)
    df.insert(1, "analysis", analysis)
    df.insert(2, "label_definition", label)
    df["inference_scope"] = C.CONDITIONAL_SENTENCE
    return df


def write_analysis(out: Path, name: str, label: str, preds, vals, thrs, idx, pairs,
                   primary_family: bool, k_prev: bool = False, topic_names: dict | None = None):
    out.mkdir(parents=True, exist_ok=False)
    per_year, agg = metrics_tables(preds, k_prev)
    if topic_names is not None:                              # §2: topics.json for reporting only
        preds = preds.assign(topic_label=preds["topic"].map(topic_names))
    _tag(preds, name, label).to_parquet(out / "predictions.parquet", index=False)
    if len(vals):
        _tag(vals, name, label).to_parquet(out / "validation_predictions.parquet", index=False)
    if len(thrs):
        t = thrs.copy()
        t["flags"] = t["flags"].map(lambda f: ";".join(f))
        _tag(t, name, label).to_csv(out / "thresholds.csv", index=False)
    _tag(per_year, name, label).to_csv(out / "metrics_per_year.csv", index=False)
    _tag(agg, name, label).to_csv(out / "metrics_aggregate.csv", index=False)
    (out / "confusion_matrices.json").write_text(json.dumps(
        {"protocol_version": C.PROTOCOL_VERSION, "analysis": name,
         "matrices": confusion_matrices(preds, k_prev)}, indent=1))
    nulls = {"top15_pred": random_null(preds, "top15_pred")}
    if k_prev:
        nulls["topkprev_pred"] = random_null(preds, "topkprev_pred", k_prev=True)
    (out / "random_null.json").write_text(json.dumps(
        {"protocol_version": C.PROTOCOL_VERSION, "analysis": name, **nulls}, indent=1))
    comp = [comparisons(preds, pairs, idx, primary=primary_family)]
    if k_prev:
        comp.append(comparisons(preds, pairs, idx, primary=False, rule="topkprev_pred"))
    _tag(pd.concat(comp, ignore_index=True), name, label).to_csv(out / "comparisons.csv", index=False)
    _tag(exploratory_comparisons(preds, pairs, idx), name, label).to_csv(
        out / "comparisons_exploratory.csv", index=False)


README = """# Phase-1 run outputs (protocol {v})

* Top-15 rule: because exactly 15 topics are labelled positive per year and exactly 15 are
  predicted positive, top-15 precision = recall = F1 = P@15. These are one quantity, not
  independent results.
* Recall@K uses 15 relevant topics per year, so Recall@5 <= 1/3 and Recall@10 <= 2/3 by
  construction.
* The pre-specified ranking metrics are P@K, R@K and NDCG@K for K = 5, 10, 15 (all analyses).
  In S1 only, `topkprev_*` columns are the additional prevalence-matched top-K rule of
  protocol §11 (K = observed number of positives in each test year); they use the observed
  test-label count to set K and are exploratory.
* `comparisons.csv` in `primary/`: the nine pre-specified comparisons (§9.3). Intervals are
  unadjusted 95 % topic-bootstrap intervals; only p-values are Holm-adjusted (`p_holm`).
* Everything under `sensitivity/` and every `comparisons_exploratory.csv` is exploratory
  (raw p only, not Holm-adjusted).
* {cond}
"""


# ====================================================================== main
def run_tests(run_dir: Path) -> None:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    res = subprocess.run([sys.executable, "-B", "-m", "pytest", str(C.TEST_DIR), "-p",
                          "no:cacheprovider", "-q", "-rA"], cwd=C.ROOT, capture_output=True,
                         text=True, env=env)
    (run_dir / "test_log.txt").write_text(res.stdout + "\n" + res.stderr, encoding="utf-8")
    if res.returncode != 0:
        raise SystemExit(f"tests failed (exit {res.returncode}); see {run_dir / 'test_log.txt'}")


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analyses", nargs="+", choices=ANALYSES, default=list(ANALYSES))
    ap.add_argument("--approval-note", default=None,
                    help="free-text record of the approval for this run (stored in the manifest)")
    args = ap.parse_args(argv)
    if not sys.flags.dont_write_bytecode:          # checked, never changed, by this program
        raise SystemExit("Run with bytecode writing disabled: "
                         "PYTHONDONTWRITEBYTECODE=1 python -B -m experiments.classification.run")
    started = manifest.utc_now()
    input_hashes = data.verify_inputs()
    run_dir = manifest.new_run_dir()
    before = manifest.snapshot(exclude=run_dir)
    man = {**manifest.protocol_info(), "approval": args.approval_note,
           "started_utc": started, "command": sys.argv,
           "python_flags": {"dont_write_bytecode": bool(sys.flags.dont_write_bytecode)},
           "repository_sha256_before": before,
           "analyses": args.analyses, "inputs_sha256": input_hashes, "inputs_verified": True,
           "environment": manifest.environment(), "git": manifest.git_info(),
           "seeds": manifest.seeds(), "status": "running"}

    def save_manifest():
        man["output_sha256"] = manifest.output_hashes(run_dir)
        (run_dir / "run_manifest.json").write_text(json.dumps(man, indent=1, default=str))

    try:
        run_tests(run_dir)
        man["tests"] = "passed"
        inp = data.load_inputs()
        table = data.build_table(inp.counts, inp.totals, inp.features)
        idx = evaluate.bootstrap_indices()
        (run_dir / "README.md").write_text(README.format(v=C.PROTOCOL_VERSION,
                                                         cond=C.CONDITIONAL_SENTENCE))
        g = data.growth(inp.counts, inp.totals)
        _tag(data.positive_growth_report(g, range(C.FIRST_ORIGIN, C.LAST_ORIGIN + 1)),
             "label_check", "y_main").to_csv(run_dir / "positive_growth_report.csv", index=False)
        names = {int(t["topic"]): t["label"] for t in inp.topics}
        pairs = C.PRIMARY_COMPARISONS
        prim = None
        if {"primary", "S3"} & set(args.analyses):
            print("primary analysis", flush=True)
            prim = run_methods(table, models.primary_methods(), "y_main")
            if "primary" in args.analyses:
                write_analysis(run_dir / "primary", "primary", "y_main", *prim, idx, pairs, True,
                               topic_names=names)
        if "S1" in args.analyses:
            print("S1: y_share20", flush=True)
            s1 = run_methods(table, models.primary_methods(), "y_share20", k_prev=True)
            write_analysis(run_dir / "sensitivity" / "S1", "S1", "y_share20", *s1, idx, pairs,
                           False, k_prev=True, topic_names=names)
        if "S2" in args.analyses:
            print("S2: TS+oa", flush=True)
            base = [m for m in models.primary_methods() if m.family in ("majority", "baseline")
                    or m.feature_set == "T"]
            oa = [models.Method(n, f, "TS+oa") for n, f in
                  (("LR", "classifier"), ("RF", "classifier"), ("HGB", "classifier"),
                   ("Ridge", "regressor"), ("RFReg", "regressor"), ("HGBReg", "regressor"))]
            s2 = run_methods(table, base + oa, "y_main")
            write_analysis(run_dir / "sensitivity" / "S2", "S2", "y_main", *s2, idx,
                           swap_feature_set(pairs, "TS+oa"), False, topic_names=names)
        if "S3" in args.analyses:
            print("S3: exclude 2024", flush=True)
            p, v, t = prim
            keep = [y for y in C.TEST_ORIGINS if y != 2024]
            write_analysis(run_dir / "sensitivity" / "S3", "S3", "y_main",
                           p[p["year"].isin(keep)], v[v["test_origin"].isin(keep)],
                           t[t["test_origin"].isin(keep)], idx, pairs, False, topic_names=names)
        if "S4" in args.analyses:
            print("S4: RF seeds", flush=True)
            per_seed = []
            for s in C.RF_SEEDS:
                ms = [models.Method(n, f, fs, s) for n, f in (("RF", "classifier"), ("RFReg", "regressor"))
                      for fs in C.PRIMARY_FEATURE_SETS]
                p, _, _ = run_methods(table, ms, "y_main")
                _, agg = metrics_tables(p)
                agg = agg[~agg["family"].eq("regression_baseline")].assign(seed=s)
                per_seed.append(agg)
            ps = pd.concat(per_seed, ignore_index=True)
            out = run_dir / "sensitivity" / "S4"
            out.mkdir(parents=True)
            _tag(ps, "S4", "y_main").to_csv(out / "per_seed_aggregate.csv", index=False)
            ps["base"] = ps["method"].str.replace(r"@seed\d+", "", regex=True)
            cols = [c for c in ("P@15_mean", "roc_auc_mean", "thr_f1_mean", "NDCG@15_mean",
                                "spearman_g_mean", "pooled_mae", "pooled_r2") if c in ps]
            summ = ps.groupby("base")[cols].agg(["mean", "std", "min", "max"])
            summ.columns = [f"{a}__over_seeds_{b}" for a, b in summ.columns]
            _tag(summ.reset_index(), "S4", "y_main").to_csv(out / "seed_summary.csv", index=False)
        if "S5" in args.analyses:
            print("S5: label stability", flush=True)
            out = run_dir / "sensitivity" / "S5"
            out.mkdir(parents=True)
            origins = range(C.FIRST_ORIGIN, C.LAST_ORIGIN + 1)
            res = {mode: evaluate.label_stability(inp.counts, inp.totals, origins, C.TEST_ORIGINS,
                                                  mode=mode) for mode in ("poisson", "multinomial")}
            (out / "label_stability.json").write_text(json.dumps(
                {"protocol_version": C.PROTOCOL_VERSION, "note": "descriptive noise sensitivity "
                 "analysis; not a bound on model performance (§10)", **res}, indent=1))
        man["status"] = "completed"
    except BaseException as exc:
        man["status"] = f"failed: {exc!r}"
        raise
    finally:
        after = manifest.snapshot(exclude=run_dir)
        changes = manifest.diff_snapshots(before, after)
        man["repository_changes_outside_run_dir"] = changes
        if any(changes.values()):
            man["status"] = f"integrity_failed: {changes}"
        man["finished_utc"] = manifest.utc_now()
        save_manifest()
    if any(changes.values()):
        raise SystemExit(f"files outside the run directory changed: {changes}")
    print(f"done -> {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()
