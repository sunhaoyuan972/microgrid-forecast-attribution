"""Verify all saved factorial experiments and optionally re-solve a matched block."""

import argparse
import hashlib
import json
import platform

import numpy as np
import pandas as pd
import scipy

from reviewer_intervals import ROOT, SCENARIOS, load_daily_suite
from study import allocation, dataset, run

INPUT_CHECKSUMS = {
    "1.csv.gz": "40ccda47e62d3699bc45271d09c676b4",
    "2.csv.gz": "3d3b222761576f0bc634ecd2a80fd5f8",
    "3.csv.gz": "090116e58aab765126b67112d157d8f6",
}
COST_FIELDS = ("plan", "adjust", "E", "total", "U")
RESIDUALS = ("soc", "bus", "bounds", "overlap", "state_innovation")
BETA_FOLDERS = ("site1_beta075", "site1_beta300")


def verify_saved(root=ROOT):
    report = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "files": {},
        "suites": {},
    }
    for name, expected in INPUT_CHECKSUMS.items():
        path = root / name
        with path.open("rb") as source:
            checksum = hashlib.file_digest(source, "md5").hexdigest()
        assert checksum == expected, name
        report["files"][name] = {"MD5": checksum, "bytes": path.stat().st_size}

    reference_days = {}
    for name, (site, _, _, _) in SCENARIOS.items():
        summary, daily = load_daily_suite(root / name, reference_days.get(site))
        reference_days[site] = daily["000"].index
        cells = summary["cells"]
        attribution = allocation(cells)
        saved = summary["allocation"]
        for field in ("phi", "baseline", "full", "difference", "reduction_pct"):
            assert np.allclose(attribution[field], saved[field], rtol=0, atol=1e-7), (name, field)
        for field, value in attribution["dividends"].items():
            assert abs(value - saved["dividends"][field]) < 1e-7, (name, field)
        residuals = {field: 0.0 for field in RESIDUALS}
        for key, cell in cells.items():
            frame = daily[key]
            assert np.allclose(
                frame["plan"] + frame["adjust"] + 5 * frame["E"], frame["total"],
                rtol=0, atol=1e-7,
            ), (name, key, "daily settlement")
            for field in (*COST_FIELDS, "scheduled_energy", "executed_energy", "up", "down"):
                values = frame[field].to_numpy()
                assert np.isfinite(values).all(), (name, key, field)
                assert abs(values.sum() - cell[field]) < 1e-6, (name, key, field)
            for field in RESIDUALS:
                value = cell["checks"][field]
                assert 0 <= value < 1e-7, (name, key, field)
                residuals[field] = max(residuals[field], value)
        for boundary in (0, 1):
            static, rolling = cells[f"0{boundary}0"], cells[f"0{boundary}1"]
            for field in (*COST_FIELDS, "executed_energy", "cycle", "soc_mean"):
                assert abs(static[field] - rolling[field]) < 1e-7, (name, boundary, field)
        report["suites"][name] = {
            "cells": len(cells),
            "allocation": attribution,
            "max_residuals": residuals,
            "null_update_equal": True,
        }
    report["primary_cells"] = sum(
        suite["cells"] for name, suite in report["suites"].items() if name not in BETA_FOLDERS
    )
    report["fixed_alpha_additional_cells"] = sum(report["suites"][name]["cells"] for name in BETA_FOLDERS)
    report["total_cells"] = report["primary_cells"] + report["fixed_alpha_additional_cells"]

    mechanism = json.loads((root / "mechanism/summary.json").read_text(encoding="utf-8"))
    legacy = mechanism["raw_P_roll"]["total"] - mechanism["raw_P_day"]["total"]
    fixed = mechanism["gated_P_roll"]["total"] - mechanism["eps_both_P_day"]["total"]
    spread = abs(mechanism["lex_loose_C"]["total"] - mechanism["lex_tight_C"]["total"])
    assert fixed == 0 and legacy < 0 and spread < 0.0001
    for name, case in mechanism.items():
        assert all(0 <= case["checks"][field] < 1e-7 for field in RESIDUALS), name
    report["mechanism"] = {
        "legacy_no_news_difference_EUR": legacy,
        "fixed_no_news_difference_EUR": fixed,
        "lex_budget_sensitivity_EUR": spread,
    }
    report["single_update_costs"] = json.loads(
        (root / "update_ablation/summary.json").read_text(encoding="utf-8")
    )
    with np.load(root / "site1_base/111_trace.npz") as archive:
        pv = archive["values"][:, 1, :]
    report["actual_pv_fraction_after_1800"] = float(pv[:, 72:].sum() / pv.sum())
    return report


def verify_five_day_block():
    blocks, meta = dataset(1)
    trajectories = []
    for rolling in (0, 1):
        _, fresh, trace = run(blocks[:5], meta, 0, 1, rolling, trace=True)
        trajectories.append(trace)
        saved = pd.read_csv(ROOT / f"site1_base/01{rolling}_days.csv").iloc[:5]
        assert fresh[["pid", "date"]].equals(saved[["pid", "date"]]), rolling
        for field in COST_FIELDS:
            assert np.allclose(fresh[field], saved[field], rtol=0, atol=1e-7), (rolling, field)
    assert np.array_equal(*trajectories)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolve", action="store_true", help="re-solve a matched five-day block")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so the verification assertions are enabled.")
    report = verify_saved()
    if args.resolve:
        verify_five_day_block()
        report["fresh_five_day_resolve"] = "matched saved costs; no-new-information trajectories exactly equal"
        print("PASS: fresh five-day no-new-information trajectories match exactly.")
    (ROOT / "verification.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"PASS: {report['total_cells']} cells, including {report['fixed_alpha_additional_cells']} fixed-alpha cells.")


if __name__ == "__main__":
    main()
