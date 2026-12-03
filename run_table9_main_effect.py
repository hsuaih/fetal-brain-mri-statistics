"""Table 9 group main effects using nested OLS models and BH FDR."""
import argparse
import csv
from pathlib import Path

import numpy as np

GROUPS = ("AGA", "SGA", "LGA")
FIELDS = [
    "domain", "metric", "n", "n_AGA", "n_SGA", "n_LGA", "adjusted_mean_AGA",
    "adjusted_mean_SGA", "adjusted_mean_LGA", "df_group", "df_residual", "F_group",
    "partial_eta2_group", "p_group", "p_group_fdr_global", "p_group_fdr_domain", "status",
]


def fit_metric(y, groups, control, full):
    valid = np.isfinite(y)
    y = y[valid]
    counts = {f"n_{g}": int(np.sum(groups[valid] == g)) for g in GROUPS}
    result = {"n": len(y), **counts}
    unique = np.unique(y).size
    if unique == 1:
        return {**result, "status": "Constant"}
    if len(y) < 30 or min(counts.values()) < 5 or unique < 5:
        return {**result, "status": "Insufficient N or variation"}

    x0, x1 = control[valid], full[valid]
    b0, _, rank0, _ = np.linalg.lstsq(x0, y, rcond=None)
    b1, _, rank1, _ = np.linalg.lstsq(x1, y, rcond=None)
    df_group = rank1 - rank0
    df_residual = len(y) - rank1
    if rank1 != x1.shape[1] or df_group != 2 or df_residual <= 0:
        return {**result, "status": "Rank-deficient design"}

    r0, r1 = y - x0 @ b0, y - x1 @ b1
    ss_residual = float(r1 @ r1)
    ss_group = max(0.0, float(r0 @ r0) - ss_residual)
    if ss_residual <= 0:
        return {**result, "status": "No residual variance"}

    f_stat = (ss_group / df_group) / (ss_residual / df_residual)
    # Exact F survival function when the numerator has two degrees of freedom.
    p_value = float(np.exp(-df_residual / 2 * np.log1p(2 * f_stat / df_residual)))
    # Adjusted means at the cohort mean GA and cohort sex proportions.
    aga = b1[0] + b1[3] * full[:, 3].mean()
    return {
        **result,
        "adjusted_mean_AGA": aga,
        "adjusted_mean_SGA": aga + b1[4],
        "adjusted_mean_LGA": aga + b1[5],
        "df_group": int(df_group),
        "df_residual": int(df_residual),
        "F_group": f_stat,
        "partial_eta2_group": ss_group / (ss_group + ss_residual),
        "p_group": p_value,
        "status": "OK",
    }


def apply_bh(results, column, p_column="p_group"):
    ordered = sorted((row for row in results if row["status"] == "OK"),
                     key=lambda row: row[p_column])
    running_min = 1.0
    for rank in range(len(ordered), 0, -1):
        row = ordered[rank - 1]
        running_min = min(running_min, row[p_column] * len(ordered) / rank)
        row[column] = running_min


def read_table9(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames
        rows = list(reader)

    subjects = [row["subject"] for row in rows]
    groups = np.array([row["label"] for row in rows])
    sexes = np.array([row["sex"] for row in rows])
    ga = np.array([float(row["GA_weeks"]) for row in rows])
    if "" in subjects or len(set(subjects)) != len(rows):
        raise ValueError("Expected unique nonblank subject IDs")
    if set(groups) != set(GROUPS) or set(sexes) != {"男", "女"}:
        raise ValueError("Unexpected group or sex data")
    if not np.all((ga >= 24) & (ga <= 38)):
        raise ValueError("GA must be in the 24–38 week range")

    ga_centered = ga - ga.mean()
    control = np.column_stack((np.ones(len(rows)), ga_centered, ga_centered**2, sexes == "男"))
    full = np.column_stack((control, groups == "SGA", groups == "LGA"))
    start = headers.index("brain_volume_mm3")
    end = headers.index("surf_global_area_bilat_sum")
    segmentation = headers[start:end]
    cortical = [name for name in headers if name.startswith(("surf_global_", "surf_lobe_"))]
    cortical.append("fi_derived")
    if len(segmentation) != 112 or len(cortical) != 25:
        raise ValueError("Unexpected Table 9 feature schema")
    return rows, groups, sexes, ga, full, (("segmentation", segmentation), ("surface", cortical))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figures-dir", type=Path,
                        help="Figure directory (default: figures next to the result CSV)")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    figures_dir = args.figures_dir or args.output.parent / "figures"
    from plot_table9_trajectories import plot_metric

    rows, groups, sexes, ga, full, domains = read_table9(args.input)
    control = full[:, :4]

    results = []
    for domain, metrics in domains:
        domain_results = []
        for metric in metrics:
            values = np.array([float(row[metric]) if row[metric].strip() else np.nan for row in rows])
            plot_metric(metric, values, ga, groups, sexes, figures_dir / domain)
            domain_results.append({"domain": domain, "metric": metric,
                                   **fit_metric(values, groups, control, full)})
        apply_bh(domain_results, "p_group_fdr_domain")
        results.extend(domain_results)
    apply_bh(results, "p_group_fdr_global")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(results)

    for domain in ("segmentation", "surface"):
        tested = [r for r in results if r["domain"] == domain and r["status"] == "OK"]
        global_hits = sum(r["p_group_fdr_global"] < .05 for r in tested)
        domain_hits = sum(r["p_group_fdr_domain"] < .05 for r in tested)
        print(f"{domain}: {len(tested)} tested; {global_hits} global and {domain_hits} domain q < .05")
    print(f"GA center: {ga.mean():.6f}; N = {len(rows)}")


if __name__ == "__main__":
    main()
