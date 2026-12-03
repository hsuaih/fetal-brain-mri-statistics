"""Within-window Type II ANCOVA, adjusted group contrasts, and BH-FDR."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import f, t

from plot_table9_trajectories import plt
from run_table9_main_effect import GROUPS, apply_bh, read_table9

WINDOWS = (
    ("24-25", 24, 26), ("26-27", 26, 28), ("28-29", 28, 30),
    ("30-31", 30, 32), ("32-33", 32, 34), ("34-35", 34, 36), ("36-38", 36, 39),
)
PAIRS = (("SGA", "AGA"), ("LGA", "AGA"), ("SGA", "LGA"))
MIN_GROUP = 8
ETA_THRESHOLD = .01
ALPHA = .05
TEST_FIELDS = (
    "domain", "metric", "window", "GA_start", "GA_end_exclusive", "n_total",
    "n_AGA", "n_SGA", "n_LGA", "F_group", "df_group", "df_error", "p_group",
    "p_GA", "p_sex", "partial_eta2_group", "adjusted_mean_AGA", "adjusted_mean_SGA",
    "adjusted_mean_LGA", "adjusted_direction", "p_group_fdr_domain",
    "p_group_fdr_global", "significant_domain", "significant_global",
    "divergence_domain", "divergence_global", "status",
)
PAIR_FIELDS = (
    "domain", "metric", "window", "comparison", "adjusted_diff", "ci95_low",
    "ci95_high", "p_pairwise", "p_pairwise_holm", "significant_holm",
)


def group_counts(groups):
    return {"n_total": len(groups), **{f"n_{g}": int(np.sum(groups == g)) for g in GROUPS}}


def analyze_window(y, groups, ga, male):
    valid = np.isfinite(y)
    y, groups, ga, male = y[valid], groups[valid], ga[valid], male[valid]
    result = group_counts(groups)
    if min(result[f"n_{g}"] for g in GROUPS) < MIN_GROUP:
        return {**result, "status": "Insufficient per-group N"}, []
    if np.unique(y).size < 4:
        return {**result, "status": "Insufficient metric variation"}, []

    control = np.column_stack((np.ones(len(y)), ga - ga.mean(), male))
    design = np.column_stack((control, groups == "SGA", groups == "LGA"))
    beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank != design.shape[1]:
        return {**result, "status": "Rank deficient"}, []
    null_beta = np.linalg.lstsq(control, y, rcond=None)[0]
    residual, null_residual = y - design @ beta, y - control @ null_beta
    rss = float(residual @ residual)
    if rss <= 0:
        return {**result, "status": "No residual variance"}, []

    df = len(y) - rank
    ss = max(0., float(null_residual @ null_residual) - rss)
    stat = (ss / 2) / (rss / df)
    cov = np.linalg.inv(design.T @ design) * (rss / df)
    prediction = {
        g: np.array([1, 0, male.mean(), g == "SGA", g == "LGA"], dtype=float)
        for g in GROUPS
    }
    means = {g: float(x @ beta) for g, x in prediction.items()}
    critical = t.ppf(.975, df)
    contrasts = []
    for a, b in PAIRS:
        x = prediction[a] - prediction[b]
        diff = float(x @ beta)
        se = np.sqrt(x @ cov @ x)
        contrasts.append({
            "comparison": f"{a} vs {b}", "adjusted_diff": diff,
            "ci95_low": diff - critical * se, "ci95_high": diff + critical * se,
            "p_pairwise": float(2 * t.sf(abs(diff / se), df)),
        })
    running = 0.
    for i, row in enumerate(sorted(contrasts, key=lambda r: r["p_pairwise"])):
        running = min(1., max(running, (len(contrasts) - i) * row["p_pairwise"]))
        row["p_pairwise_holm"] = running
        row["significant_holm"] = running < ALPHA
    return {
        **result, "F_group": stat, "df_group": 2, "df_error": int(df),
        "p_group": float(f.sf(stat, 2, df)),
        "p_GA": float(2 * t.sf(abs(beta[1]) / np.sqrt(cov[1, 1]), df)),
        "p_sex": float(2 * t.sf(abs(beta[2]) / np.sqrt(cov[2, 2]), df)),
        "partial_eta2_group": ss / (ss + rss),
        **{f"adjusted_mean_{g}": means[g] for g in GROUPS},
        "adjusted_direction": " > ".join(sorted(GROUPS, key=means.get, reverse=True)),
        "status": "OK",
    }, contrasts


def earliest_windows(tests):
    by_metric = {}
    for row in tests:
        by_metric.setdefault((row["domain"], row["metric"]), []).append(row)
    summaries = []
    for (domain, metric), series in by_metric.items():
        summary = {"domain": domain, "metric": metric,
                   "n_windows_tested": sum(r["status"] == "OK" for r in series)}
        for scope in ("domain", "global"):
            for criterion in ("significant", "divergence"):
                hits = [row for row in series if row[f"{criterion}_{scope}"]]
                summary[f"n_{criterion}_{scope}"] = len(hits)
                summary[f"earliest_{criterion}_{scope}"] = hits[0]["window"] if hits else ""
                if criterion == "divergence" and hits:
                    summary[f"earliest_divergence_q_{scope}"] = hits[0][f"p_group_fdr_{scope}"]
                    summary[f"earliest_divergence_eta2_{scope}"] = hits[0]["partial_eta2_group"]
                    summary[f"earliest_divergence_direction_{scope}"] = hits[0]["adjusted_direction"]
        summaries.append(summary)
    return summaries


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def heatmap(out, domain, metrics, tests):
    lookup = {(r["metric"], r["window"]): r for r in tests if r["domain"] == domain}
    q = np.array([[lookup[m, w].get("p_group_fdr_domain", np.nan) for w, _, _ in WINDOWS]
                  for m in metrics])
    score = -np.log10(np.maximum(q, np.finfo(float).tiny))
    fig, ax = plt.subplots(figsize=(9, max(6, .2 * len(metrics) + 2)), layout="constrained")
    color = plt.get_cmap("viridis").copy()
    color.set_bad("#eeeeee")
    image = ax.imshow(score, aspect="auto", cmap=color, vmin=0, vmax=8)
    row_ids, col_ids = np.where(q < ALPHA)
    ax.scatter(col_ids, row_ids, color="white", s=8, linewidths=0)
    ax.set(xticks=range(len(WINDOWS)), xticklabels=[w for w, _, _ in WINDOWS],
           yticks=range(len(metrics)), yticklabels=metrics,
           xlabel="Gestational age window (weeks)",
           title=f"{domain.title()} | Group main effect within GA windows")
    ax.tick_params(axis="y", labelsize=7)
    ax.text(0, -.05 if len(metrics) > 30 else -.12,
            "White dot: q < 0.05    Gray: not tested", transform=ax.transAxes, fontsize=8)
    fig.colorbar(image, ax=ax, label="-log10(domain BH-FDR q)", extend="max")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{domain}_window_fdr_heatmap.{ext}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    rows, groups, sex, ga, _, domains = read_table9(args.input)
    values = {metric: np.array([float(r[metric]) if r[metric].strip() else np.nan for r in rows])
              for _, metrics in domains for metric in metrics}
    tests, pairs, sizes = [], [], []
    for window, start, end in WINDOWS:
        mask = (ga >= start) & (ga < end)
        sizes.append({"window": window, "GA_start": start, "GA_end_exclusive": end,
                      **group_counts(groups[mask])})
        for domain, metrics in domains:
            for metric in metrics:
                stats, contrasts = analyze_window(values[metric][mask], groups[mask],
                                                  ga[mask], sex[mask] == "男")
                base = {"domain": domain, "metric": metric, "window": window}
                tests.append({**base, "GA_start": start, "GA_end_exclusive": end, **stats})
                pairs.extend({**base, **contrast} for contrast in contrasts)

    for domain, _ in domains:
        apply_bh([r for r in tests if r["domain"] == domain], "p_group_fdr_domain")
    apply_bh(tests, "p_group_fdr_global")
    for row in tests:
        for scope in ("domain", "global"):
            significant = row.get(f"p_group_fdr_{scope}", 1.) < ALPHA
            row[f"significant_{scope}"] = significant
            row[f"divergence_{scope}"] = significant and row["partial_eta2_group"] >= ETA_THRESHOLD

    args.outdir.mkdir(parents=True, exist_ok=False)
    write_csv(args.outdir / "all_window_tests.csv", tests, TEST_FIELDS)
    write_csv(args.outdir / "pairwise_contrasts.csv", pairs, PAIR_FIELDS)
    write_csv(args.outdir / "window_sample_sizes.csv", sizes)
    write_csv(args.outdir / "earliest_significant_windows.csv", earliest_windows(tests))
    for domain, metrics in domains:
        heatmap(args.outdir, domain, metrics, tests)
    print(f"{len(tests)} window-metric rows; {len(pairs)} pairwise contrasts")


if __name__ == "__main__":
    main()
