"""Draw the representative evaluation week from the current Python results."""

from pathlib import Path
from shutil import copyfile

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def load_figure3_data(root):
    base = root / "site1_base"
    mixed = root / "mechanism" / "mixed_PE"
    prefixes = (base / "000", base / "111", mixed)
    daily = [
        pd.read_csv(prefix.with_name(prefix.name + "_days.csv"), usecols=["pid", "date", "total"])
        for prefix in prefixes
    ]
    reference = daily[0][["pid", "date"]]
    if reference.duplicated().any() or any(
        not frame[["pid", "date"]].equals(reference) for frame in daily[1:]
    ):
        raise ValueError("Figure 3 requires matching daily keys in the same order as the traces.")
    weekly = [frame.groupby("pid")["total"].sum() for frame in daily[:2]]
    savings = weekly[0] - weekly[1]
    pid = int((savings - savings.median()).abs().idxmin())
    indices = np.flatnonzero(reference["pid"].to_numpy() == pid)
    if len(indices) != 5:
        raise ValueError(f"Figure 3 requires five days for block {pid}.")
    traces = []
    for prefix in prefixes:
        path = prefix.with_name(prefix.name + "_trace.npz")
        with np.load(path) as archive:
            values = archive["values"]
            if values.shape != (len(reference), 11, 96):
                raise ValueError(f"{path}: trajectory dimensions do not match the daily records")
            traces.append(values[indices])
    daily_trace, rolling_trace, mixed_trace = traces
    series = (
        tuple(rolling_trace[:, column, :].ravel() for column in (1, 2, 3)),
        tuple(trace[:, 8, :].ravel() for trace in (daily_trace, rolling_trace, mixed_trace)),
        tuple(trace[:, 9, :].ravel() for trace in (daily_trace, rolling_trace, mixed_trace)),
    )
    return series, {
        "pid": pid,
        "first": reference.iloc[indices[0]]["date"],
        "last": reference.iloc[indices[-1]]["date"],
        "selection": "weekly saving nearest the median, ties by stable ordering",
    }


def redraw_figure3(root=ROOT):
    series, week = load_figure3_data(root)
    hours = np.arange(5 * 96) * 0.25
    output = root / "figures"
    output.mkdir(exist_ok=True)
    figure_style = {
        "font.family": "Times New Roman",
        "font.size": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "lines.linewidth": 0.9,
        "savefig.bbox": None,
    }
    with plt.rc_context(figure_style):
        fig = plt.figure(figsize=(3.45, 4.65), facecolor="white")
        policy = (("Daily B", "Rolling C", "Mixed"), ("#777777", "#0072B2", "#009E73"), ("--", "-", ":"))
        labels = ("PV (kWh/15 min)", "Stored energy (kWh)", "Emergency (kWh)")
        panel_styles = [
            (("Actual", "Persistence", "Issued"), ("#333333", "#D55E00", "#0072B2"), ("-", "--", ":")),
            policy,
            policy,
        ]
        legends = []
        for i, (bottom, data, style, ylabel) in enumerate(
            zip((0.725, 0.425, 0.125), series, panel_styles, labels)
        ):
            ax = fig.add_axes([0.18, bottom, 0.795, 0.205])
            for values, label, color, line_style in zip(data, *style):
                ax.plot(hours, values, label=label, color=color, linestyle=line_style)
            ax.set_ylabel(ylabel, labelpad=4)
            ax.set_xlim(0, 120)
            ax.set_xticks(np.arange(0, 121, 20))
            ax.grid(axis="y", alpha=0.16)
            ax.set_axisbelow(True)
            for hour in (24, 48, 72, 96):
                ax.axvline(hour, color="#cccccc", lw=0.4, zorder=0)
            ax.text(0, 1.105, f"({chr(97 + i)})", transform=ax.transAxes, va="center")
            legend = ax.legend(
                ncol=3, loc="lower right", bbox_to_anchor=(1.0, 1.04), frameon=False,
                borderaxespad=0, handlelength=1.8, handletextpad=0.5, columnspacing=0.9,
            )
            legends.append((ax, legend))
            ax.tick_params(labelbottom=i == 2)
            if i == 1:
                ax.set_ylim(0, 315)
                ax.set_yticks((0, 100, 200, 300))
                for bound in (30, 270):
                    ax.axhline(bound, color="#aaaaaa", lw=0.5, zorder=0)
            else:
                headroom = 1.08 if i == 0 else 1.10
                ax.set_ylim(0, headroom * max(max(values.max() for values in data), 1))
            if i == 2:
                ax.set_xlabel("Elapsed hours within selected evaluation week", labelpad=5)

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax, legend in legends:
            bounds = legend.get_window_extent(renderer)
            if (
                bounds.y0 <= ax.get_window_extent(renderer).y1
                or bounds.x0 < 0 or bounds.x1 > fig.bbox.width or bounds.y1 > fig.bbox.height
            ):
                raise RuntimeError("A Figure 3 legend overlaps the data or extends outside the figure.")
        for extension in ("png", "pdf", "svg"):
            path = output / f"figure3_operation.{extension}"
            fig.savefig(path, dpi=600)
            copyfile(path, output / f"Figure3_legend_above.{extension}")
        plt.close(fig)
    return week


if __name__ == "__main__":
    print(f"Figure 3 redrawn from current trajectories for block {redraw_figure3()['pid']}.")
