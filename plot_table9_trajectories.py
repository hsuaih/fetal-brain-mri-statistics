"""Plot raw weekly distributions and the legacy sex-adjusted LOWESS trajectories."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from statsmodels.nonparametric.smoothers_lowess import lowess

PLOT_GROUPS = ("SGA", "AGA", "LGA")
COLORS = {"SGA": "#4683B4", "AGA": "#67B3AD", "LGA": "#F3AF44"}
WEEKS = np.arange(24, 39)


def plot_metric(metric, y, ga, groups, sexes, output_dir):
    valid = np.isfinite(y)
    y, ga, groups, sexes = y[valid], ga[valid], groups[valid], sexes[valid]
    male = sexes == "男"
    sex_design = np.column_stack((np.ones(len(y)), male))
    coefficients = np.linalg.lstsq(sex_design, y, rcond=None)[0]
    adjusted = y - sex_design @ coefficients + y.mean()
    is_constant = np.unique(y).size == 1

    fig, ax = plt.subplots(figsize=(14, 5))
    for group, offset in zip(PLOT_GROUPS, (-0.26, 0.0, 0.26)):
        color = COLORS[group]
        bins, positions, trace = [], [], []
        for week in WEEKS:
            mask = (ga == week) & (groups == group)
            values = y[mask]
            if not len(values):
                continue
            position = week + offset
            if np.unique(values).size > 1:
                bins.append(values)
                positions.append(position)
            else:
                # A point or constant bin has no estimable violin density.
                ax.hlines(values[0], position - 0.09, position + 0.09,
                          color=color, lw=1.6, alpha=0.8)
            if len(values) >= 3:
                samples = adjusted[mask]
                mean = samples.mean()
                ci = 1.96 * samples.std(ddof=1) / np.sqrt(len(samples))
                trace.append((week, mean, mean - ci, mean + ci))

        if bins:
            parts = ax.violinplot(bins, positions=positions, widths=0.24,
                                  showextrema=False, quantiles=[[.25, .5, .75] for _ in bins])
            for body in parts["bodies"]:
                body.set_facecolor(color)
                body.set_edgecolor("#666666")
                body.set_alpha(0.36)
                body.set_linewidth(0.5)
            parts["cquantiles"].set_color(color)
            parts["cquantiles"].set_linewidth(0.7)

        if not is_constant and len(trace) >= 5:
            week, mean, lower, upper = np.asarray(trace).T
            smooth = [lowess(values, week, frac=0.45, return_sorted=False)
                      for values in (mean, lower, upper)]
            mean, lower, upper = smooth
            ax.fill_between(week, np.minimum(lower, mean), np.maximum(upper, mean),
                            color=color, alpha=0.19, linewidth=0, zorder=4)
            ax.plot(week, mean, color=color, lw=2.7, zorder=5)

    if is_constant:
        ax.axhline(y[0], color="#555555", lw=1.2, alpha=0.6, zorder=1)
        ax.text(0.5, 0.94, "Constant metric; confidence band unavailable",
                ha="center", va="top", transform=ax.transAxes)

    title = "Derived right-hemisphere folding index" if metric == "fi_derived" else metric
    ax.set(title=title, xlabel="Gestational age (weeks)", ylabel=metric,
           xticks=WEEKS, xlim=(23.5, 38.5))
    handles = [Line2D([0], [0], color=COLORS[g], lw=2.7, label=g) for g in PLOT_GROUPS]
    ax.legend(handles=handles, title="Group", frameon=False,
              loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.grid(axis="y", alpha=0.15)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{metric}_violin_trajectory_95CI"
    fig.savefig(output_dir / f"{stem}.png", dpi=220)
    fig.savefig(output_dir / f"{stem}.pdf")
    plt.close(fig)
