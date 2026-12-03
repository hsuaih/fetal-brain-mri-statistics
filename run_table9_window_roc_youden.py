"""Exploratory within-window single-marker ROC and Youden cutoffs for Table 9."""
import argparse
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.stats import beta

from plot_table9_trajectories import plt
from run_table9_main_effect import read_table9
from run_table9_two_week_windows import PAIRS, WINDOWS, write_csv

MIN_PER_GROUP = 10
N_BOOT = 500
SEED = 42


def metric_unit(metric):
    for suffix, unit in (("_volume_ml", "mL"), ("_volume_mm3", "mm^3"),
                         ("_voxels", "voxels"), ("_ratio", "dimensionless")):
        if metric.endswith(suffix):
            return unit
    if "gyrification_index" in metric:
        return "dimensionless"
    if metric.endswith("_area_bilat_sum"):
        return "mm^2"
    if metric.endswith("_thickness_bilat_mean"):
        return "mm"
    return "source scale"


def roc_counts(positive, negative):
    scores, inverse = np.unique(np.concatenate((positive, negative)), return_inverse=True)
    pos = np.bincount(inverse[:len(positive)], minlength=len(scores))
    neg = np.bincount(inverse[len(positive):], minlength=len(scores))
    return scores, pos, neg


def auc_from_counts(pos, neg):
    ranks = np.cumsum(neg, axis=-1) - 0.5 * neg
    return np.sum(pos * ranks, axis=-1) / (pos.sum(axis=-1) * neg.sum(axis=-1))


def binomial_ci(k, n):
    return (float(beta.ppf(.025, k, n - k + 1)) if k else 0.,
            float(beta.ppf(.975, k + 1, n - k)) if k < n else 1.)


def analyze(positive, negative, rng):
    n_pos, n_neg = len(positive), len(negative)
    scores, pos, neg = roc_counts(positive, negative)
    if len(scores) < 2:
        return {"status": "Constant"}, None
    raw_auc = float(auc_from_counts(pos, neg))
    higher = raw_auc >= .5
    # Order thresholds from most to least restrictive for the selected direction.
    order = slice(None, None, -1 if higher else 1)
    cumulative_pos, cumulative_neg = np.cumsum(pos[order]), np.cumsum(neg[order])
    index = int(np.argmax(cumulative_pos * n_neg - cumulative_neg * n_pos))
    cut = float(scores[order][index])
    tp, fp = int(cumulative_pos[index]), int(cumulative_neg[index])
    fn, tn = n_pos - tp, n_neg - fp
    sens, spec = tp / n_pos, tn / n_neg

    # Class-stratified resampling; keep the data-selected orientation fixed.
    pos_boot = rng.multinomial(n_pos, pos / n_pos, size=N_BOOT)
    neg_boot = rng.multinomial(n_neg, neg / n_neg, size=N_BOOT)
    bootstrap = auc_from_counts(pos_boot, neg_boot)
    if not higher:
        bootstrap = 1 - bootstrap
    auc_low, auc_high = np.quantile(bootstrap, [.025, .975])
    sens_low, sens_high = binomial_ci(tp, n_pos)
    spec_low, spec_high = binomial_ci(tn, n_neg)
    return {
        "status": "OK", "raw_auc": raw_auc, "auc": raw_auc if higher else 1 - raw_auc,
        "auc_ci_low": auc_low, "auc_ci_high": auc_high,
        "cutoff_operator": ">=" if higher else "<=", "cutoff": cut,
        "youden_index": sens + spec - 1,
        "sensitivity": sens, "specificity": spec,
        "sens_ci_low": sens_low, "sens_ci_high": sens_high,
        "spec_ci_low": spec_low, "spec_ci_high": spec_high,
        "ppv_sample": tp / (tp + fp), "npv_sample": tn / (tn + fn) if tn + fn else "",
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }, (np.r_[0., cumulative_neg / n_neg], np.r_[0., cumulative_pos / n_pos])


def peak_key(row):
    return row["auc"], row["youden_index"], -row["window_order"]


def summarize(tests, earliest):
    summaries = []
    for _, rows in groupby(tests, key=lambda r: (r["metric"], r["comparison"])):
        eligible = [row for row in rows if row["status"] == "OK"]
        if not eligible:
            continue
        peak = max(eligible, key=peak_key)
        runs = []
        current = []
        for row in eligible:
            qualified = (row["auc"] >= .80 and min(row["sensitivity"], row["specificity"]) >= .60)
            if current and (not qualified or row["window_order"] != current[-1]["window_order"] + 1):
                runs.append(current)
                current = []
            if qualified:
                current.append(row)
        if current:
            runs.append(current)
        best = max(runs, key=lambda run: (len(run), np.mean([r["auc"] for r in run])), default=[])
        summaries.append({
            **peak, "n_windows_tested": len(eligible),
            "earliest_ancova_divergence_global": earliest.get(peak["metric"], ""),
            "high_auc_windows": "; ".join(r["window"] for r in best),
            "n_adjacent_high_auc_windows": len(best),
        })
    return sorted(summaries, key=lambda row: (row["comparison"], -row["auc"], -row["youden_index"]))


def plot_reports(outdir, domain, metrics, comparison, tests, peaks, curves):
    lookup = {(r["metric"], r["window"]): r for r in tests
              if r["comparison"] == comparison and r["domain"] == domain}
    auc = np.array([[lookup[m, w].get("auc", np.nan) for w, _, _ in WINDOWS] for m in metrics])
    fig, ax = plt.subplots(figsize=(9, max(6, .2 * len(metrics) + 2)), layout="constrained")
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#eeeeee")
    image = ax.imshow(auc, aspect="auto", vmin=.5, vmax=1, cmap=cmap)
    ax.set(title=f"{domain.title()} | {comparison} | ROC AUC",
           xlabel="Gestational age window (weeks; gray = not tested)",
           xticks=range(len(WINDOWS)), xticklabels=[w for w, _, _ in WINDOWS],
           yticks=range(len(metrics)), yticklabels=metrics)
    ax.tick_params(axis="y", labelsize=7)
    fig.colorbar(image, ax=ax, label="Apparent AUC")
    label = comparison.replace(" vs ", "_vs_")
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{domain}_{label}_auc_heatmap.{ext}", dpi=180)
    plt.close(fig)

    representatives = [r for r in peaks if r["domain"] == domain and r["comparison"] == comparison]
    # Avoid showing the same volume twice under two different unit scales.
    unique = {}
    for row in representatives:
        name = row["metric"]
        key = name.replace("_volume_mm3", "_volume_ml")
        if key not in unique or name.endswith("_volume_ml"):
            unique[key] = row
    top = sorted(unique.values(), key=peak_key, reverse=True)[:4]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    for ax, row in zip(axes.flat, top):
        fpr, tpr = curves[row["metric"], comparison, row["window"]]
        ax.plot(fpr, tpr, lw=2, color="#4683B4", label=f'AUC {row["auc"]:.3f}')
        ax.plot((0, 1), (0, 1), ls="--", lw=1, color="#999999")
        ax.scatter(1 - row["specificity"], row["sensitivity"], color="#D47D19", zorder=3)
        ax.set(title=f'{row["metric"]} | {row["window"]} weeks',
               xlabel="1 - specificity", ylabel="Sensitivity", xlim=(0, 1), ylim=(0, 1.02))
        rule = row["cutoff_operator"]
        ax.legend(title=f'Cutoff {rule} {row["cutoff"]:.5g} ({row["unit"]})',
                  loc="lower right", fontsize=8, title_fontsize=8)
    for ax in list(axes.flat)[len(top):]:
        ax.set_axis_off()
    fig.suptitle(f"{domain.title()} | {comparison} | Peak windows and Youden cutoffs")
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{domain}_{label}_representative_roc.{ext}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--earliest", type=Path, required=True,
                        help="Earliest window summary from the two-week analysis")
    args = parser.parse_args()
    if args.outdir.exists():
        raise FileExistsError(args.outdir)
    from csv import DictReader
    with args.earliest.open(encoding="utf-8-sig", newline="") as stream:
        earliest = {r["metric"]: r["earliest_divergence_global"] for r in DictReader(stream)}
    rows, groups, _, ga, _, domains = read_table9(args.input)
    rng = np.random.default_rng(SEED)
    tests, curves = [], {}
    for domain, metrics in domains:
        for metric in metrics:
            values = np.array([float(r[metric]) if r[metric].strip() else np.nan for r in rows])
            finite = np.isfinite(values)
            for positive, negative in PAIRS:
                comparison = f"{positive} vs {negative}"
                for i, (window, start, end) in enumerate(WINDOWS):
                    selected = finite & (ga >= start) & (ga < end)
                    pos = values[selected & (groups == positive)]
                    neg = values[selected & (groups == negative)]
                    record = {
                        "domain": domain, "metric": metric, "unit": metric_unit(metric),
                        "comparison": comparison, "positive_group": positive, "negative_group": negative,
                        "window": window, "window_order": i, "n_positive": len(pos), "n_negative": len(neg),
                    }
                    if min(len(pos), len(neg)) < MIN_PER_GROUP:
                        stats = {"status": "Insufficient per-group N"}
                    else:
                        stats, curve = analyze(pos, neg, rng)
                        if curve is not None:
                            curves[metric, comparison, window] = curve
                    tests.append({**record, **stats})

    peaks = summarize(tests, earliest)
    args.outdir.mkdir(parents=True, exist_ok=False)
    write_csv(args.outdir / "all_window_roc_youden.csv", tests)
    write_csv(args.outdir / "peak_window_cutoffs.csv", peaks)
    figures = args.outdir / "figures"
    figures.mkdir()
    for domain, metrics in domains:
        for positive, negative in PAIRS:
            plot_reports(figures, domain, metrics, f"{positive} vs {negative}", tests, peaks, curves)
    print(f"{len(tests)} rows; {len(curves)} ROC fits; {len(peaks)} peak windows")


if __name__ == "__main__":
    main()
