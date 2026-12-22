"""Summarize completed PGD training logs and plot compute and accuracy."""

import argparse
import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path
import re
from statistics import mean
import sys


RUN_NAME = re.compile(
    r"(?P<cnn>small_cnn_)?(?P<dataset>cifar100|svhn)_"
    r"(?P<method>full|early|spiking)_pgd(?P<steps>\d+)_seed(?P<seed>\d+)"
    r"(?:_rho(?P<rho>[0-9.eE+-]+))?"
    r"(?:_budget(?P<budget>[0-9.eE+-]+)m)?"
    r"(?P<legacy>_legacy)?_results\.csv"
)
MODELS = ("ResNet-18", "Small CNN")
DATASETS = ("cifar100", "svhn")
METHODS = ("full", "early", "spiking")
METRICS = (
    ("batches_per_second", "Training batches / s", "Blues", None),
    ("clean_accuracy_pct", "Clean accuracy (%)", "Greens", 100),
    ("pgd20_accuracy_pct", "PGD-20 accuracy (%)", "Purples", 100),
    ("forward_gflops_per_image", "Forward GFLOPs / image", "Oranges", None),
)


def read_run(path, match):
    """Return one row using the final evaluation and all completed batches."""
    with path.open(newline="", encoding="utf-8-sig") as file:
        epochs = list(csv.DictReader(file))

    if not epochs or not epochs[-1].get("pgd20_robust_test_accuracy_pct", "").strip():
        raise ValueError("no final PGD-20 result")
    last = epochs[-1]
    minutes = float(last["training_minutes"])
    batches = sum(int(epoch["batches_trained"]) for epoch in epochs)
    clean = float(last["clean_test_accuracy_pct"])
    robust = float(last["pgd20_robust_test_accuracy_pct"])
    if not isfinite(minutes) or minutes <= 0 or batches <= 0:
        raise ValueError("training time and batch count must be positive")
    if not 0 <= robust <= clean <= 100:
        raise ValueError("expected 0 <= PGD-20 accuracy <= clean accuracy <= 100")

    dataset = match["dataset"]
    model = "Small CNN" if match["cnn"] else "ResNet-18"
    classes = 100 if dataset == "cifar100" else 10
    # Count convolution and linear MACs for the project architectures at 32 x 32.
    if model == "Small CNN":
        macs = 12_017_664 + 128 * classes
    else:
        macs = 555_417_600 + 512 * classes

    return {
        "dataset": dataset,
        "model": model,
        "method": match["method"],
        "seed": int(match["seed"]),
        "pgd_steps": int(match["steps"]),
        "rho": float(match["rho"]) if match["rho"] else None,
        "budget_min": float(match["budget"]) if match["budget"] else None,
        "legacy": bool(match["legacy"]),
        "training_minutes": minutes,
        "training_batches": batches,
        "batches_per_second": batches / (60 * minutes),
        "clean_accuracy_pct": clean,
        "pgd20_accuracy_pct": robust,
        "forward_gflops_per_image": 2 * macs / 1e9,
        "source_csv": str(path),
    }


def configuration(run):
    return tuple(run[key] for key in (
        "dataset", "model", "method", "pgd_steps", "rho", "budget_min", "legacy",
    ))


def collect_runs(roots):
    # Resolve paths once so overlapping roots don't count the same file twice.
    paths = {path.resolve() for root in roots for path in root.rglob("*_results.csv")}
    # Use the designated baseline archive for ResNet-18 seed 42.
    # Retain the independently trained Small CNN results.
    paths = {
        path for path in paths
        if (
            "_seed42_" not in path.name
            or "seed42-baselines" in path.parts
            or (
                path.name.startswith("small_cnn_")
                and "v3-rho" not in path.parts
            )
        )
    }
    by_seed = defaultdict(list)
    for path in sorted(paths):
        match = RUN_NAME.fullmatch(path.name)
        if not match:
            print(f"Skipping unrecognized filename: {path}", file=sys.stderr)
            continue
        try:
            run = read_run(path, match)
        except (OSError, TypeError, ValueError, KeyError) as error:
            print(f"Skipping {path}: {error}", file=sys.stderr)
            continue
        by_seed[configuration(run) + (run["seed"],)].append(run)

    runs = []
    for copies in by_seed.values():
        first = copies[0]
        if len(copies) > 1:
            source = Path(first["source_csv"]).read_bytes()
            if any(Path(copy["source_csv"]).read_bytes() != source for copy in copies[1:]):
                print("Skipping conflicting logs for the same configuration and seed:",
                      file=sys.stderr)
                for copy in copies:
                    print(f"  {copy['source_csv']}", file=sys.stderr)
                continue
        runs.append(first)
    return runs


def plot_heatmap(groups, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def sort_key(item):
        dataset, model, method, steps, rho, budget, legacy = item[0]
        return (
            DATASETS.index(dataset), MODELS.index(model), METHODS.index(method),
            steps, -1 if rho is None else rho, -1 if budget is None else budget, legacy,
        )

    ordered = sorted(groups.items(), key=sort_key)
    labels = []
    for (dataset, model, method, steps, rho, budget, legacy), runs in ordered:
        dataset_name = "CIFAR-100" if dataset == "cifar100" else "SVHN"
        budget_label = f"{budget:g} min" if budget is not None else "budget unlabelled"
        rho_label = f", ρ={rho:g}" if rho is not None else ""
        legacy_label = " (legacy)" if legacy else ""
        labels.append(
            f"{dataset_name} · {model}{legacy_label} · {method} PGD-{steps}"
            f"{rho_label} · {budget_label} · n={len(runs)}"
        )

    fig, axes = plt.subplots(
        1, len(METRICS), figsize=(14, max(3.2, 0.36 * len(labels) + 2.0)),
        layout="constrained", sharey=True,
    )
    for ax, (field, title, cmap, fixed_max) in zip(axes, METRICS):
        values = [mean(run[field] for run in runs) for _, runs in ordered]
        vmax = fixed_max if fixed_max is not None else max(values)
        image = ax.imshow([[value] for value in values], cmap=cmap, vmin=0, vmax=vmax,
                          aspect="auto", interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        for row, value in enumerate(values):
            precision = 3 if field == "forward_gflops_per_image" else 2
            color = "white" if image.norm(value) > 0.62 else "black"
            ax.text(0, row, f"{value:.{precision}f}", ha="center", va="center", color=color)
    axes[0].set_yticks(range(len(labels)), labels=labels)
    fig.suptitle("PGD training efficiency across models · mean across available seeds")
    fig.savefig(destination, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="*", type=Path,
                        help="Folders containing training CSVs (default: results).")
    parser.add_argument("--output-dir", type=Path, default=Path("results/efficiency"))
    args = parser.parse_args()
    roots = args.roots or [Path("results")]
    for root in roots:
        if not root.is_dir():
            parser.error(f"folder not found: {root}")

    runs = collect_runs(roots)
    if not runs:
        parser.error("no completed, unambiguous training logs found")
    groups = defaultdict(list)
    for run in runs:
        groups[configuration(run)].append(run)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "training_efficiency_runs.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(runs[0]))
        writer.writeheader()
        writer.writerows(runs)

    image_path = args.output_dir / "training_efficiency_heatmap.png"
    plot_heatmap(groups, image_path)
    print(f"Summarized {len(runs)} runs across {len(groups)} configurations.")
    print(f"Saved {csv_path} and {image_path}")


if __name__ == "__main__":
    main()
