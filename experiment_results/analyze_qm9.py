#!/usr/bin/env python3
"""Plot the completed QM9 matrix and compare final novelty on shared compositions."""

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean


CONFIGURATIONS = ("B0", "B1", "A0", "A1", "M0", "M1")
TABLE_MODELS = ("B0", "B1", "M0", "M1")
FINAL_METRICS = ("validity", "uniqueness", "novelty", "vun")
SEEDS = (0, 1, 2)
REPEATS = (0, 1, 2)
FINAL_EPOCH = 1000
COLORS = {
    "B0": "#245494", "B1": "#4F8BC1",
    "A0": "#995112", "A1": "#CA8122",
    "M0": "#00685E", "M1": "#309788",
}


def index_inputs(paths, filename, configurations, seeds=SEEDS):
    expected = {(model, seed) for model in configurations for seed in seeds}
    indexed = {}
    for path in paths:
        if path.is_file() and path.name == filename:
            files = [path]
        elif path.is_dir():
            files = sorted(path.glob(f"runs/*/metrics/{filename}"))
            if (path / "metrics" / filename).is_file():
                files.append(path / "metrics" / filename)
        else:
            files = []
        if not files:
            raise ValueError(f"{path}: no {filename} found")
        for file in files:
            model, _, seed_text = file.parents[1].name.partition("-seed")
            if seed_text not in ("0", "1", "2"):
                continue
            key = (model, int(seed_text))
            if key not in expected:
                continue
            if key in indexed:
                raise ValueError(f"Duplicate {filename} for {file.parents[1].name}")
            indexed[key] = file
    missing = sorted(expected - indexed.keys())
    if missing:
        raise ValueError(f"Missing {filename} for {missing}")
    return indexed


def load_curves(curve_paths):
    curves = {}
    for key, path in curve_paths.items():
        points = {}
        for line in path.read_text().splitlines():
            row = json.loads(line)
            epoch = row["completed_epoch"]
            if epoch in points:
                raise ValueError(f"{path}: duplicate epoch {epoch}")
            # Batch 1 used 2,000 attempts throughout. Later batches retained
            # the first 2,000 attempts as a separate comparison pool.
            prefix = "comparison_" if row["attempts"] > 2000 else ""
            if row.get(prefix + "attempts") != 2000:
                raise ValueError(f"{path}: epoch {epoch} lacks a 2,000-attempt pool")
            points[epoch] = {metric: row[prefix + metric] for metric in ("validity", "novelty")}
        curves[key] = points
    epochs = sorted(curves[CONFIGURATIONS[0], SEEDS[0]])
    if not {1, 50, FINAL_EPOCH}.issubset(epochs) or any(
        set(points) != set(epochs) for points in curves.values()
    ):
        raise ValueError("All 18 curves must have the same complete epoch grid")
    return epochs, curves


def load_final_repeats(summary_paths):
    final_repeats = {}
    for (model, seed), path in summary_paths.items():
        summary = json.loads(path.read_text())
        if (
            summary["status"] != "completed" or summary["completed_epochs"] != FINAL_EPOCH
            or (summary["configuration"], summary["training_seed"]) != (model, seed)
        ):
            raise ValueError(f"{path}: expected a completed {model} seed {seed} summary")
        final = summary["final_results"][summary["checkpoint_roles"]["final"]]
        repeats = final["repeats"]
        if final["completed_epoch"] != FINAL_EPOCH or sorted(row["repeat"] for row in repeats) != list(REPEATS):
            raise ValueError(f"{path}: expected three final evaluation pools")
        for row in repeats:
            if (row["attempts"] != 10000 or row["completed_epoch"] != FINAL_EPOCH
                    or row["sampling_seed"] != 21000 + row["repeat"]):
                raise ValueError(f"{path}: unexpected final sampling protocol")
        final_repeats[model, seed] = repeats
    return final_repeats


def load_final_pools(summary_paths, final_repeats, curve_paths, seeds, composition_backup):
    pools = {}
    missing = []
    for (model, seed), repeats in final_repeats.items():
        if model not in TABLE_MODELS or seed not in seeds:
            continue
        path = summary_paths[model, seed]
        for row in repeats:
            repeat = row["repeat"]
            tag = f"final-epoch{FINAL_EPOCH:04d}-rep{repeat}-{row['attempt']}"
            composition_path = Path("samples") / tag / "composition-metrics.json"
            # Summaries can also be supplied from a backup of the active run.
            file = path.parents[1] / composition_path
            if not file.is_file():
                file = curve_paths[model, seed].parents[1] / composition_path
            if composition_backup is not None and not file.is_file():
                file = composition_backup / f"{model}-seed{seed}" / composition_path
            if not file.is_file():
                missing.append(file)
                pools[model, seed, repeat] = row, None
                continue
            rows = json.loads(file.read_text())
            if any(sum(item[count] for item in rows) != row[count]
                   for count in ("attempts", "valid_count", "unique_count", "novel_count")):
                raise ValueError(f"{file}: composition counts disagree with final pool")
            compositions = {item["composition"]: item for item in rows}
            if len(compositions) != len(rows):
                raise ValueError(f"{file}: duplicate composition")
            pools[model, seed, repeat] = row, compositions
    return pools, missing


def final_table(pools, min_unique, seeds):
    eligible_seeds = [
        seed for seed in seeds
        if all(pools[model, seed, repeat][1] is not None for model in TABLE_MODELS for repeat in REPEATS)
    ]
    adjusted = {model: [] for model in TABLE_MODELS}
    for seed in eligible_seeds:
        for repeat in REPEATS:
            block = {model: pools[model, seed, repeat] for model in TABLE_MODELS}
            supported = [
                {name for name, item in compositions.items() if item["unique_count"] >= min_unique}
                for _, compositions in block.values()
            ]
            shared = sorted(set.intersection(*supported))
            if not shared:
                raise ValueError(f"No shared compositions for seed {seed}, repeat {repeat}")
            totals = {
                model: sum(compositions[name]["unique_count"] for name in shared)
                for model, (_, compositions) in block.items()
            }
            weights = {
                name: mean(block[model][1][name]["unique_count"] / totals[model] for model in TABLE_MODELS)
                for name in shared
            }
            for model, (row, compositions) in block.items():
                reweighted_novelty = sum(
                    weights[name] * compositions[name]["novel_count"] / compositions[name]["unique_count"]
                    for name in shared
                )
                adjusted[model].append((reweighted_novelty, totals[model] / row["unique_count"]))

    results = []
    for model in TABLE_MODELS:
        raw = [pools[model, seed, repeat][0] for seed in seeds for repeat in REPEATS]
        atom_change = mean(row["atom_change_fraction"] for row in raw)
        novelty = mean(row["novel_count"] / row["unique_count"] for row in raw)
        # Every included seed contributes exactly three matched repeats.
        reweighted, coverage = (tuple(mean(values) for values in zip(*adjusted[model]))
                                if eligible_seeds else (None, None))
        results.append((model, atom_change, novelty, reweighted, coverage))
    return results, eligible_seeds


def write_table(path, rows, seeds, reweighted_seeds):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow([
            "configuration", "final_atom_change_percent", "final_novelty_percent",
            "reweighted_final_novelty_percent", "shared_composition_coverage_percent",
            "training_seeds", "reweighted_seeds",
        ])
        for model, atom_change, novelty, reweighted, coverage in rows:
            percentages = (atom_change, novelty, reweighted, coverage)
            writer.writerow([
                model, *("" if v is None else f"{100 * v:.3f}" for v in percentages),
                " ".join(map(str, seeds)), " ".join(map(str, reweighted_seeds)),
            ])


def write_final_metrics(path, final_repeats):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["configuration", *(f"final_{metric}_percent" for metric in FINAL_METRICS)])
        for model in CONFIGURATIONS:
            values = [
                mean(mean(row[metric] for row in final_repeats[model, seed]) for seed in SEEDS)
                for metric in FINAL_METRICS
            ]
            writer.writerow([model, *(f"{100 * value:.3f}" for value in values)])


def plot_curves(output_dir, epochs, curves):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    early_epochs = [epoch for epoch in epochs if 1 <= epoch <= 50]
    specs = [
        ("validity", "Validity across training", "Valid / attempts", "validity.png"),
        ("validity", "Early validity", "Valid / attempts", "early_validity.png"),
        ("novelty", "Novelty across training", "Novel / distinct valid", "novelty.png"),
    ]
    for metric, title, ylabel, filename in specs:
        early = filename == "early_validity.png"
        selected = early_epochs if early else epochs
        fig, ax = plt.subplots(figsize=(9, 5.25), layout="constrained")
        for model in CONFIGURATIONS:
            values = []
            for epoch in selected:
                seed_values = [curves[model, seed][epoch][metric] for seed in SEEDS]
                # Novelty is undefined for a pool with no valid molecules.
                values.append(float("nan") if None in seed_values else 100 * mean(seed_values))
            control = model.endswith("0")
            ax.plot(selected, values, label=model, color=COLORS[model], linewidth=2,
                    linestyle="-" if control else "--", marker="o" if control else "s",
                    markersize=4, markeredgecolor="white", markeredgewidth=0.45)
        fig.suptitle(title, fontsize=13, fontweight="semibold")
        ax.set_ylabel(ylabel)
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        if metric == "validity":
            ax.set_ylim(0, 100)
        if early:
            ax.set_xlabel("Training epoch")
            ax.set_xticks(selected)
        else:
            ax.set_xscale("symlog", linthresh=25)
            ax.set_xlim(0, selected[-1] * 1.1)
            ax.set_xticks([0, 10, 25, 50, 100, 200, 400, 1000],
                          ["0", "10", "25", "50", "100", "200", "400", "1000"])
            ax.set_xlabel("Training epoch (log scale after epoch 25)")
        ax.grid(axis="y", color="#DEE4EB", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)
        fig.savefig(output_dir / filename, dpi=210)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves", nargs="+", type=Path, required=True,
                        help="Batch roots, run roots, or individual metrics/curve.jsonl paths")
    parser.add_argument("--statistics", nargs="+", type=Path, required=True,
                        help="Batch roots, run roots, or individual metrics/summary.json paths")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--min-unique-per-composition", type=int, default=10)
    parser.add_argument("--table-seeds", type=int, nargs="+", choices=SEEDS, default=[0],
                        help="Training seeds for the atom change and reweighting table (default: 0)")
    parser.add_argument("--composition-backup", type=Path,
                        help="Optional backup root with RUN/samples/FINAL_POOL/composition-metrics.json")
    parser.add_argument("--allow-incomplete-reweighting", action="store_true",
                        help="Report the available complete matched seeds for reweighting; leave blank if none")
    args = parser.parse_args()
    if args.min_unique_per_composition < 1:
        parser.error("--min-unique-per-composition must be at least 1")
    seeds = sorted(set(args.table_seeds))
    try:
        curve_paths = index_inputs(args.curves, "curve.jsonl", CONFIGURATIONS)
        epochs, curves = load_curves(curve_paths)
        summary_paths = index_inputs(args.statistics, "summary.json", CONFIGURATIONS)
        final_repeats = load_final_repeats(summary_paths)
        pools, missing = load_final_pools(
            summary_paths, final_repeats, curve_paths, seeds, args.composition_backup,
        )
        if missing:
            details = ", ".join(sorted({path.parents[2].name for path in missing}))
            message = f"{len(missing)} final composition files missing for {details}"
            if not args.allow_incomplete_reweighting:
                raise ValueError(message)
            print(message, file=sys.stderr)
        rows, eligible_seeds = final_table(pools, args.min_unique_per_composition, seeds)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_curves(args.output_dir, epochs, curves)
    write_table(args.output_dir / "final_atom_change_and_novelty.csv", rows, seeds, eligible_seeds)
    write_final_metrics(args.output_dir / "final_metrics.csv", final_repeats)


if __name__ == "__main__":
    main()
