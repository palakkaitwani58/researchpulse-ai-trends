"""Extract every number used in the paper directly from the project's saved output files.

Each fact records its value, the source file (relative to the repository root) and a locator
(row/column/key). The paper and the fact-check file are generated from this single registry,
so a number cannot appear in the paper without a recorded source. Read-only: nothing in the
repository is modified.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUN = "experiments/classification/outputs/run_20261212T112422Z"


class Facts(dict):
    def add(self, key, value, source, locator, derived=None):
        self[key] = {"value": value, "source": source, "locator": locator, "derived": derived}
        return value

    def v(self, key):
        return self[key]["value"]


def _csv(rel):
    return pd.read_csv(ROOT / rel)


def _json(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def collect() -> Facts:
    F = Facts()

    # ------------------------------------------------------------------ data collection
    src = "data/raw/collection_log.json"
    log = _json(src)
    F.add("access_date", log["access_date_utc"][:10], src, "access_date_utc")
    pops = {int(y): v["population"] for y, v in log["per_year"].items()}
    F.add("pop_total", sum(pops.values()), src, "sum of per_year.*.population",
          "sum over 2013-2025")
    F.add("pop_2013", pops[2013], src, "per_year.2013.population")
    F.add("pop_2025", pops[2025], src, "per_year.2025.population")
    F.add("retrieved", log["total_retrieved"], src, "total_retrieved")
    F.add("sample_fraction", log["sample_fraction"], src, "sample_fraction")

    src = "results/tables/cleaning_log.json"
    cl = _json(src)
    for k in ("raw_records", "missing_title", "boilerplate_abstract", "abstract_too_short",
              "abstract_too_long", "duplicate_title", "clean_records"):
        F.add(f"clean_{k}", cl[k], src, k)
    src = "results/tables/eda_missingness.json"
    mi = _json(src)
    F.add("missing_doi_pct", mi["missing_doi_pct"], src, "missing_doi_pct")
    F.add("jan1_pct", mi["jan1_date_pct"], src, "jan1_date_pct")

    # ------------------------------------------------------------------ topic modelling
    src = "results/tables/k_sweep.csv"
    ks = _csv(src).set_index("k")
    for k in ks.index:
        F.add(f"ksweep_npmi_{k}", float(ks.loc[k, "npmi"]), src, f"k={k}, column npmi")
        F.add(f"ksweep_sil_{k}", float(ks.loc[k, "silhouette"]), src, f"k={k}, column silhouette")
    src = "results/tables/cluster_method_comparison.csv"
    cm = _csv(src).set_index("method")
    for m in cm.index:
        for col in ("npmi", "nmi_vs_openalex", "ari_vs_openalex", "stability_ari"):
            F.add(f"h1_{m}_{col}", float(cm.loc[m, col]), src, f"method={m}, column {col}")
    src = "results/dashboard/topics.json"
    tp = _json(src)
    F.add("topic_size_min", min(t["n_papers"] for t in tp), src, "min of n_papers over 60 topics")
    F.add("topic_size_max", max(t["n_papers"] for t in tp), src, "max of n_papers over 60 topics")
    F.add("fit_papers", sum(t["n_papers_fit_period"] for t in tp), src,
          "sum of n_papers_fit_period", "papers published <= 2021")
    F.add("jaccard_min", min(t["stability_jaccard"] for t in tp), src, "min stability_jaccard")
    F.add("jaccard_max", max(t["stability_jaccard"] for t in tp), src, "max stability_jaccard")
    src = "results/tables/final_topic_model.json"
    F.add("jaccard_mean", _json(src)["mean_stability_jaccard"], src, "mean_stability_jaccard")
    src = "results/dashboard/topic_counts.csv"
    c = pd.read_csv(ROOT / src, index_col=0)
    F.add("ty_median", float(c.stack().median()), src, "median over all 780 topic-year cells")
    F.add("ty_lt10_pct", float((c < 10).to_numpy().mean() * 100), src,
          "share of topic-year cells with count < 10", "x100")
    src = "results/tables/terminology_by_year.csv"
    tb = _csv(src).set_index("year")
    F.add("llm_2021", float(tb.loc[2021, "large language model"]), src, "year=2021, 'large language model'")
    F.add("llm_2025", float(tb.loc[2025, "large language model"]), src, "year=2025, 'large language model'")
    src = "results/tables/sampling_noise.json"
    F.add("noise_share", _json(src)["noise_share_of_target_var"], src, "noise_share_of_target_var")

    # ------------------------------------------------------------------ Phase 1 run
    src = f"{RUN}/run_manifest.json"
    man = _json(src)
    F.add("run_start", man["started_utc"], src, "started_utc")
    F.add("run_end", man["finished_utc"], src, "finished_utc")
    F.add("protocol_version", man["protocol_version"], src, "protocol_version")
    F.add("protocol_sha", man["protocol_sha256"], src, "protocol_sha256")
    F.add("run_status", man["status"], src, "status")
    F.add("sklearn_version", man["environment"]["packages"]["scikit-learn"], src,
          "environment.packages.scikit-learn")
    F.add("python_version", man["environment"]["python"].split()[0], src, "environment.python")
    F.add("repo_changes", sum(len(v) for v in man["repository_changes_outside_run_dir"].values()),
          src, "repository_changes_outside_run_dir (added+removed+changed)")
    tl = (ROOT / RUN / "test_log.txt").read_text(encoding="utf-8")
    import re
    F.add("tests_passed", int(re.search(r"(\d+) passed", tl).group(1)), f"{RUN}/test_log.txt",
          "pytest summary line")

    src = f"{RUN}/positive_growth_report.csv"
    pg = _csv(src)
    F.add("q75_min", float(pg["q75_g"].min()), src, "min of q75_g over origins 2015-2024")
    F.add("q75_min_year", int(pg.loc[pg["q75_g"].idxmin(), "origin"]), src, "origin of min q75_g")
    F.add("pos_growth_binding", bool(pg["positive_growth_changes_labels"].any()), src,
          "any(positive_growth_changes_labels)")

    # primary comparisons
    src = f"{RUN}/primary/comparisons.csv"
    cp = _csv(src).set_index("comparison")
    for cid in cp.index:
        for col in ("delta", "ci_low_unadjusted", "ci_high_unadjusted", "p_raw", "p_holm", "W", "L"):
            F.add(f"{cid}_{col}", float(cp.loc[cid, col]), src, f"comparison={cid}, column {col}")
        F.add(f"{cid}_outcome", cp.loc[cid, "outcome"], src, f"comparison={cid}, column outcome")
        for y in (2021, 2022, 2023, 2024):
            F.add(f"{cid}_diff_{y}", float(cp.loc[cid, f"diff_{y}"]), src,
                  f"comparison={cid}, column diff_{y}")

    # primary aggregate metrics
    src = f"{RUN}/primary/metrics_aggregate.csv"
    ag = _csv(src).set_index("method")
    cols = ["P@5_mean", "P@10_mean", "P@15_mean", "P@15_std", "P@15_min", "P@15_max",
            "NDCG@15_mean", "roc_auc_mean", "spearman_g_mean", "top15_accuracy_mean",
            "thr_precision_mean", "thr_recall_mean", "thr_f1_mean", "thr_accuracy_mean"]
    for m in ag.index:
        for col in cols:
            if col in ag.columns and pd.notna(ag.loc[m, col]):
                F.add(f"agg_{m}_{col}", float(ag.loc[m, col]), src, f"method={m}, column {col}")
        for col in ("pooled_mae", "pooled_rmse", "pooled_r2"):
            if col in ag.columns and pd.notna(ag.loc[m, col]):
                F.add(f"agg_{m}_{col}", float(ag.loc[m, col]), src, f"method={m}, column {col}")

    # per-year P@15
    src = f"{RUN}/primary/metrics_per_year.csv"
    py = _csv(src)
    for _, r in py.dropna(subset=["P@15"]).iterrows():
        F.add(f"py_{r['method']}_{int(r['year'])}", float(r["P@15"]), src,
              f"method={r['method']}, year={int(r['year'])}, column P@15")

    # random null
    src = f"{RUN}/primary/random_null.json"
    rn = _json(src)["top15_pred"]
    F.add("null_mean", rn["null_mean_H"], src, "top15_pred.null_mean_H")
    F.add("mc_ok", all(x["ok"] for x in rn["monte_carlo_check"]), src, "all monte_carlo_check[].ok")
    for m, d in rn["methods"].items():
        F.add(f"null_H_{m}", d["H"], src, f"top15_pred.methods['{m}'].H")
        F.add(f"null_p_{m}", d["p_one_sided"], src, f"top15_pred.methods['{m}'].p_one_sided")
    params = rn["year_params_(N,positives,K)"]
    F.add("null_years", len(params), src, "len(top15_pred.year_params_(N,positives,K))")
    F.add("null_per_year_expect", params[0][2] * params[0][1] / params[0][0], src,
          "year_params[0]: K * positives / N", "expected hits per year under random top-15 selection")
    F.add("null_selections_total", sum(p[2] for p in params), src, "sum of K over year_params",
          "number of topics each method selects over the four test years")
    # independent recount of hits from the saved predictions (must equal H in random_null.json)
    psrc = f"{RUN}/primary/predictions.parquet"
    pr = pd.read_parquet(ROOT / psrc)
    pr = pr[pr["family"] != "majority"]
    g = pr.assign(hit=pr["top15_pred"] & (pr["label"] == 1)).groupby("method")
    for m, grp in g:
        hits = int(grp["hit"].sum())
        if hits != rn["methods"][m]["H"] or int(grp["top15_pred"].sum()) != sum(p[2] for p in params):
            raise AssertionError(f"recount mismatch for {m}")
        F.add(f"recount_hits_{m}", hits, psrc, f"method={m}: count of rows with top15_pred and label=1",
              "recounted from predictions; equals H in random_null.json")
    pmf = rn["null_pmf"]
    hp = rn["methods"]["Persistence"]["H"]
    F.add("null_lower_persistence", float(sum(pmf[: hp + 1])), src,
          f"sum(null_pmf[0..{hp}])", "lower tail P(H <= H_persistence), derived from the saved pmf")

    # S1
    src = f"{RUN}/sensitivity/S1/comparisons.csv"
    s1 = _csv(src)
    s1 = s1[s1["metric"].str.startswith("mean P@15")].set_index("comparison")
    for cid in s1.index:
        for col in ("delta", "p_raw", "W"):
            F.add(f"S1_{cid}_{col}", float(s1.loc[cid, col]), src,
                  f"comparison={cid}, rule=top-15, column {col}")
    src = f"{RUN}/sensitivity/S1/metrics_per_year.csv"
    s1y = _csv(src)
    pos = s1y[s1y["method"] == "Trend3"].set_index("year")["positives"]
    F.add("S1_pos", {int(k): int(v) for k, v in pos.items()}, src,
          "method=Trend3, column positives, per year")
    # S2 / S3
    for s in ("S2", "S3"):
        src = f"{RUN}/sensitivity/{s}/comparisons.csv"
        t = _csv(src).set_index("comparison")
        for cid in t.index:
            for col in ("delta", "p_raw", "W", "L"):
                F.add(f"{s}_{cid}_{col}", float(t.loc[cid, col]), src, f"comparison={cid}, column {col}")
    # S4
    src = f"{RUN}/sensitivity/S4/seed_summary.csv"
    s4 = _csv(src).set_index("base")
    for b in s4.index:
        for col in ("P@15_mean__over_seeds_mean", "P@15_mean__over_seeds_std",
                    "P@15_mean__over_seeds_min", "P@15_mean__over_seeds_max"):
            F.add(f"S4_{b}_{col.split('__')[1]}", float(s4.loc[b, col]), src, f"base={b}, column {col}")
    # S5
    src = f"{RUN}/sensitivity/S5/label_stability.json"
    s5 = _json(src)
    for mode in ("poisson", "multinomial"):
        F.add(f"S5_{mode}_agree", s5[mode]["test_pooled_agreement"], src, f"{mode}.test_pooled_agreement")
        F.add(f"S5_{mode}_retain", s5[mode]["test_pooled_positive_retention"], src,
              f"{mode}.test_pooled_positive_retention")
        q = s5[mode]["test_positive_retention_quantiles"]
        F.add(f"S5_{mode}_qmin", q["0.0"], src, f"{mode}.test_positive_retention_quantiles['0.0']")
        F.add(f"S5_{mode}_qmed", q["0.5"], src, f"{mode}.test_positive_retention_quantiles['0.5']")
    return F


if __name__ == "__main__":
    import sys
    F = collect()
    print(len(F), "facts")
    if len(sys.argv) > 1:                      # optional: dump to JSON for the document builder
        Path(sys.argv[1]).write_text(json.dumps(F, indent=1, default=str), encoding="utf-8")
        print("written", sys.argv[1])
