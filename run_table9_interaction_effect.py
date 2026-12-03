"""Test the joint group-by-linear and group-by-quadratic GA interaction."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import f, t

from run_table9_main_effect import GROUPS, apply_bh, read_table9
from plot_table9_trajectories import COLORS, PLOT_GROUPS, WEEKS, plt

FIELDS = (
    "domain", "metric", "n", "n_AGA", "n_SGA", "n_LGA", "df_interaction_joint",
    "df_residual", "F_interaction_joint", "partial_eta2_interaction",
    "p_interaction_joint", "p_interaction_fdr_global", "p_interaction_fdr_domain", "status",
)


def interaction_design(additive):
    ga_terms = additive[:, 1:3]
    return np.column_stack((additive, ga_terms * additive[:, 4:5], ga_terms * additive[:, 5:6]))


def fit_interaction(values, groups, additive, full):
    valid = np.isfinite(values)
    y = values[valid]
    counts = {f"n_{g}": int(np.sum(groups[valid] == g)) for g in GROUPS}
    result = {"n": len(y), **counts}
    unique = np.unique(y).size
    if unique == 1:
        return {**result, "status": "Constant"}, None
    if len(y) < 30 or min(counts.values()) < 5 or unique < 5:
        return {**result, "status": "Insufficient N or variation"}, None

    x0, x1 = additive[valid], full[valid]
    b0, _, rank0, _ = np.linalg.lstsq(x0, y, rcond=None)
    b1, _, rank1, _ = np.linalg.lstsq(x1, y, rcond=None)
    df_interaction = int(rank1 - rank0)
    df_residual = int(len(y) - rank1)
    if rank1 != x1.shape[1] or df_interaction != 4 or df_residual <= 0:
        return {**result, "status": "Rank-deficient design"}, None

    r0, r1 = y - x0 @ b0, y - x1 @ b1
    ss_residual = float(r1 @ r1)
    ss_interaction = max(0.0, float(r0 @ r0) - ss_residual)
    if ss_residual <= 0:
        return {**result, "status": "No residual variance"}, None

    mse = ss_residual / df_residual
    f_stat = (ss_interaction / df_interaction) / mse
    covariance = mse * np.linalg.inv(x1.T @ x1)
    return {
        **result,
        "df_interaction_joint": df_interaction,
        "df_residual": df_residual,
        "F_interaction_joint": f_stat,
        "partial_eta2_interaction": ss_interaction / (ss_interaction + ss_residual),
        "p_interaction_joint": float(f.sf(f_stat, df_interaction, df_residual)),
        "status": "OK",
    }, (b1, covariance, df_residual)


def plot_interaction(metric, values, fit, ga_mean, male_weight, output):
    fig, ax = plt.subplots(figsize=(8, 5.2))
    if fit is not None:
        coefficients, covariance, df_residual = fit
        grid = np.linspace(WEEKS[0], WEEKS[-1], 141)
        centered = grid - ga_mean
        critical = t.ppf(.975, df_residual)
        for group in PLOT_GROUPS:
            additive = np.column_stack((np.ones(len(grid)), centered, centered**2,
                                        np.full(len(grid), male_weight),
                                        np.full(len(grid), group == "SGA"),
                                        np.full(len(grid), group == "LGA")))
            design = interaction_design(additive)
            mean = design @ coefficients
            variance = np.einsum("ij,jk,ik->i", design, covariance, design)
            margin = critical * np.sqrt(np.maximum(0, variance))
            ax.plot(grid, mean, label=group, color=COLORS[group], lw=2)
            ax.fill_between(grid, mean - margin, mean + margin, color=COLORS[group], alpha=.17)
        ax.legend(frameon=False)
    else:
        valid = values[np.isfinite(values)]
        if len(valid) and np.unique(valid).size == 1:
            ax.axhline(valid[0], color="#555555")
        ax.text(.5, .94, "Interaction fit unavailable", ha="center", va="top", transform=ax.transAxes)

    ax.set(title="Group by gestational age: sex-standardized trajectories",
           xlabel="Gestational age (weeks)", ylabel=metric, xticks=WEEKS,
           xlim=(WEEKS[0], WEEKS[-1]))
    ax.grid(alpha=.18)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f"{metric}_interaction_95CI.png", dpi=220)
    fig.savefig(output / f"{metric}_interaction_95CI.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figures-dir", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    figures = args.figures_dir or args.output.parent / "interaction_figures"

    rows, groups, sexes, ga, additive, domains = read_table9(args.input)
    full = interaction_design(additive)
    ga_mean = ga.mean()
    male_weight = np.mean(sexes == "男")
    results = []
    for domain, metrics in domains:
        current = []
        for metric in metrics:
            values = np.array([float(row[metric]) if row[metric].strip() else np.nan for row in rows])
            stats, fit = fit_interaction(values, groups, additive, full)
            current.append({"domain": domain, "metric": metric, **stats})
            plot_interaction(metric, values, fit, ga_mean, male_weight, figures / domain)
        apply_bh(current, "p_interaction_fdr_domain", "p_interaction_joint")
        results.extend(current)
    apply_bh(results, "p_interaction_fdr_global", "p_interaction_joint")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(results)

    for domain, _ in domains:
        tested = [row for row in results if row["domain"] == domain and row["status"] == "OK"]
        hits_global = sum(row["p_interaction_fdr_global"] < .05 for row in tested)
        hits_domain = sum(row["p_interaction_fdr_domain"] < .05 for row in tested)
        print(f"{domain}: {len(tested)} tested; {hits_global} global and {hits_domain} domain q < .05")


if __name__ == "__main__":
    main()
