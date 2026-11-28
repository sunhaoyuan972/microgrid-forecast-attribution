"""Paired five-day block bootstrap for the revised paper."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REVISION_DIR = ROOT / "revision_20261128"
CELLS = tuple(f"{i:03b}" for i in range(8))
SCENARIOS = {
    "site1_base": (1, 1, 0.5, 1.5),
    "site2_base": (2, 1, 0.5, 1.5),
    "site3_base": (3, 1, 0.5, 1.5),
    "site1_flat": (1, 0, 0.5, 1.5),
    "site1_low": (1, 0.5, 0.5, 1.5),
    "site1_high": (1, 1.5, 0.5, 1.5),
    "site1_lowrate": (1, 1, 0.25, 0.75),
    "site1_highrate": (1, 1, 1, 3),
    "site1_beta075": (1, 1, 0.5, 0.75),
    "site1_beta300": (1, 1, 0.5, 3),
}
EXPECTED_WEEKS = {1: 58, 2: 79, 3: 79}


def load_daily_suite(folder, reference_days=None):
    """Validate a saved suite and return its summary and paired daily tables."""
    site, scale, alpha, beta = SCENARIOS[folder.name]
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    config = {"scale": scale, "alpha": alpha, "beta": beta, "gate": True}
    if summary["config"] != config or summary["meta"]["site"] != site:
        raise ValueError(f"{folder.name}: expected site {site} and {config}")
    weeks = EXPECTED_WEEKS[site]
    if summary["meta"]["periods"] != weeks or summary["meta"]["days"] != 5 * weeks:
        raise ValueError(f"{folder.name}: expected {weeks} complete five-day blocks")
    if set(summary["cells"]) != set(CELLS):
        raise ValueError(f"{folder.name}: expected all eight factorial cells")

    daily = {}
    for cell in CELLS:
        path = folder / f"{cell}_days.csv"
        frame = pd.read_csv(path, dtype={"pid": "int64"})
        frame["date"] = pd.to_datetime(frame["date"], utc=True, errors="raise")
        days = frame.set_index(["pid", "date"]).sort_index()
        dates = days.index.get_level_values("date")
        sizes = days.groupby(level="pid").size()
        gaps = days.index.to_frame(index=False).groupby("pid")["date"].diff()
        if (
            not days.index.is_unique
            or len(sizes) != weeks
            or not (sizes.index > 0).all()
            or not sizes.eq(5).all()
            or not (dates == dates.normalize()).all()
            or not gaps.dropna().eq(pd.Timedelta(days=1)).all()
        ):
            raise ValueError(f"{path}: expected unique, consecutive dates in five-day blocks")
        if reference_days is None:
            reference_days = days.index
        if not days.index.equals(reference_days):
            raise ValueError(f"{path}: evaluation (pid, date) keys do not match the reference")
        totals = days["total"].to_numpy()
        if not np.isfinite(totals).all() or not np.isclose(
            totals.sum(), summary["cells"][cell]["total"], rtol=0, atol=1e-6
        ):
            raise ValueError(f"{path}: daily costs disagree with the summary")
        daily[cell] = days
    return summary, daily


def shapley(costs):
    contributions = np.zeros((3, costs.shape[1]))
    for factor, bit in enumerate((2, 1, 0)):
        for cell in range(8):
            if cell & (1 << bit):
                continue
            size = cell.bit_count()
            weight = math.factorial(size) * math.factorial(2 - size) / 6
            contributions[factor] += weight * (costs[cell | (1 << bit)] - costs[cell])
    return contributions


def compute_intervals(root=ROOT):
    rng = np.random.default_rng(20261128)
    draws = {}
    reference_days = {}
    output = {}
    for name, (site, _, _, _) in SCENARIOS.items():
        summary, daily = load_daily_suite(root / name, reference_days.get(site))
        reference_days[site] = daily["000"].index
        weekly_costs = np.array(
            [frame.groupby(level="pid")["total"].sum().to_numpy() for frame in daily.values()]
        )
        weeks = weekly_costs.shape[1]
        if site not in draws:
            draws[site] = rng.integers(0, weeks, (2000, weeks))
        sample = weekly_costs[:, draws[site]].sum(axis=2)
        if np.any(sample[[0, 6]] <= 0):
            raise ValueError(f"{name}: normalized savings require positive reference costs")
        phi = shapley(sample)
        weekly_savings = -shapley(weekly_costs) / 1000
        conditional = 100 * (sample[6] - sample[7]) / sample[6]
        reduction = 100 * (sample[0] - sample[7]) / sample[0]
        cost_110 = summary["cells"]["110"]["total"]
        cost_111 = summary["cells"]["111"]["total"]
        output[name] = {
            "phi_savings_pct_ci": np.quantile(-100 * phi / sample[0], [0.025, 0.975], axis=1).T.tolist(),
            "reduction_pct_ci": np.quantile(reduction, [0.025, 0.975]).tolist(),
            "conditional_update_savings_pct": 100 * (cost_110 - cost_111) / cost_110,
            "conditional_update_savings_pct_ci": np.quantile(conditional, [0.025, 0.975]).tolist(),
            "weekly_phi_savings_kEUR_quartiles": np.quantile(
                weekly_savings, [0.25, 0.5, 0.75], axis=1
            ).T.tolist(),
            "bootstrap_update_increase_fraction": float(np.mean(conditional < 0)),
            "weeks": weeks,
        }
    return output


def main():
    output = compute_intervals()
    REVISION_DIR.mkdir(exist_ok=True)
    (REVISION_DIR / "intervals.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Paired-block intervals computed for {len(output)} scenarios.")


if __name__ == "__main__":
    main()
