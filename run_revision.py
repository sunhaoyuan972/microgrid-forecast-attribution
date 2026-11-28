"""Reproduce the fixed-alpha sensitivity analysis and paired-block statistics."""

import argparse

import reviewer_intervals
import revision_figure4
from study import suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recompute-beta", action="store_true",
        help="Re-solve all 16 fixed-alpha cells and overwrite their saved results.",
    )
    args = parser.parse_args()
    if args.recompute_beta:
        suite(site=1, alpha=0.5, beta=0.75, label="beta075")
        suite(site=1, alpha=0.5, beta=3.0, label="beta300")
    reviewer_intervals.main()
    revision_figure4.main()
    print(f"Revised intervals and Figure 4: {reviewer_intervals.REVISION_DIR}")


if __name__ == "__main__":
    main()
