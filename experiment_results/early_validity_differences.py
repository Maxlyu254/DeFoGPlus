#!/usr/bin/env python3
"""Export checkpoint validity differences from B0, averaged over three seeds."""

import argparse
import csv
from pathlib import Path
from statistics import mean

from analyze_qm9 import CONFIGURATIONS, SEEDS, index_inputs, load_curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves", nargs="+", type=Path, required=True,
                        help="Batch roots, run roots, or individual metrics/curve.jsonl paths")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("early_validity_differences.csv"))
    args = parser.parse_args()

    try:
        paths = index_inputs(args.curves, "curve.jsonl", CONFIGURATIONS)
        epochs, curves = load_curves(paths)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["epoch", *(f"{model}_minus_B0_pp" for model in CONFIGURATIONS)])
        for epoch in (epoch for epoch in epochs if 1 <= epoch <= 100):
            baseline = {seed: curves["B0", seed][epoch]["validity"] for seed in SEEDS}
            differences = [
                round(100 * mean(curves[model, seed][epoch]["validity"] - baseline[seed]
                                 for seed in SEEDS), 3)
                for model in CONFIGURATIONS
            ]
            writer.writerow([epoch, *(f"{difference + 0.0:.3f}" for difference in differences)])


if __name__ == "__main__":
    main()
