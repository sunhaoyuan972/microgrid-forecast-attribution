"""Draw the revised attribution figure with paired-block intervals."""

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reviewer_intervals import REVISION_DIR, ROOT

GROUPS = (
    (
        ("site1_base", "site2_base", "site3_base"),
        ("Site 1", "Site 2", "Site 3"),
        "(a) Shared-PV-history site comparison",
    ),
    (
        ("site1_flat", "site1_low", "site1_base", "site1_high"),
        ("Flat", "Low", "Base", "High"),
        "(b) Mean-matched tariff spread",
    ),
    (
        ("site1_beta075", "site1_base", "site1_beta300"),
        ("0.75", "1.5", "3"),
        "(c) Upward multiplier beta (alpha = 0.5)",
    ),
)


def main():
    intervals = json.loads((REVISION_DIR / "intervals.json").read_text(encoding="utf-8"))
    plt.rcParams.update({
        "font.family": "Times New Roman", "font.size": 8, "axes.labelsize": 8,
        "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "pdf.fonttype": 42, "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(3, 1, figsize=(3.45, 3.9))
    factors = (
        ("Forecast X", "#0072B2", ""),
        ("Boundary Y", "#D55E00", "//"),
        ("Update Z", "#009E73", ".."),
    )
    for ax, (folders, labels, title) in zip(axes, GROUPS):
        allocations = [
            json.loads((ROOT / folder / "summary.json").read_text(encoding="utf-8"))["allocation"]
            for folder in folders
        ]
        savings = np.array([-100 * np.array(a["phi"]) / a["baseline"] for a in allocations])
        positions = np.arange(len(folders))
        positive, negative = np.zeros(len(folders)), np.zeros(len(folders))
        for column, (label, color, hatch) in zip(savings.T, factors):
            ax.bar(
                positions, column, bottom=np.where(column >= 0, positive, negative),
                color=color, width=0.55, label=label, hatch=hatch, edgecolor="white", linewidth=0.35,
            )
            positive += np.maximum(column, 0)
            negative += np.minimum(column, 0)
        lower, upper = np.array([intervals[folder]["reduction_pct_ci"] for folder in folders]).T
        # Draw the percentile endpoints directly, even if they exclude the point estimate.
        ax.vlines(positions, lower, upper, colors="black", linewidth=0.65)
        ax.plot(positions, lower, "k_", ms=4, mew=0.65)
        ax.plot(positions, upper, "k_", ms=4, mew=0.65)
        ax.plot(positions, savings.sum(axis=1), "k_", ms=8, mew=1)
        ax.set_xticks(positions, labels)
        ax.set_title(title, loc="left", pad=5)
        ax.axhline(0, color="#777777", lw=0.5)
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, ncol=3, bbox_to_anchor=(0.55, 0.98), loc="upper center", frameon=False,
        columnspacing=0.8, handletextpad=0.5,
    )
    axes[1].set_ylabel("Attributed savings / reference cost (%)")
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.07, top=0.85, hspace=0.86)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(REVISION_DIR / f"figure4_revision.{extension}", dpi=500)
    plt.close(fig)


if __name__ == "__main__":
    main()
