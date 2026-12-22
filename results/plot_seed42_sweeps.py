"""Plot local seed-42 PGD sweep results. Inputs are read from disk."""

import argparse
from collections import defaultdict
import csv
from io import StringIO
from math import isfinite, nan
from pathlib import Path
import re
import sys


DATASETS = {"cifar100": "CIFAR-100", "svhn": "SVHN"}
MODELS = ("ResNet-18", "Small CNN")
METHODS = {"full": ("Full PGD", "#1762a5"), "early": ("Early PGD", "#c75c12"),
           "spiking": ("Spiking-PGD", "#138469")}
SWEEPS = {
    "v1": ("V1 · Perturbation limit", "ε (units of 1/255)", (4, 8, 12)),
    "v2": ("V2 · PGD step size", "α (units of 1/255)", (1, 2, 4)),
    "v3": ("V3 · Recompute threshold", "Spiking-PGD threshold ρ", (0.01, 0.02, 0.04)),
    "v4": ("V4 · Random starts", "Number of PGD-20 starts", (1, 5, 10)),
}
RUN = re.compile(
    r"^(?P<cnn>small_cnn_)?(?P<dataset>cifar100|svhn)_(?P<method>full|early|spiking)"
    r"_pgd\d+_seed42(?=_|$)(?:_rho(?P<rho>[0-9.]+))?"
)
ATTACK_SETTINGS = re.compile(r"eps=(\d+)/255\s*\|\s*alpha=(\d+)/255")
ACCURACY = re.compile(r"PGD-20(?: robust test)? accuracy:\s*([\d.]+)%")


def read_text(path):
    data = path.read_bytes()
    return data.decode("utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")


def csv_rows(path):
    return list(csv.DictReader(StringIO(read_text(path))))


def model_name(text):
    return "Small CNN" if re.search(r"small_cnn_|v5-small-cnn", text, re.I) else "ResNet-18"


def identify_run(path):
    for part in (path.name, *reversed(path.parts[:-1])):
        if match := RUN.match(part.lower()):
            return match["dataset"], match["method"]
    parts = tuple(part.lower() for part in path.parts)
    dataset = next((name for name in DATASETS if name in parts), None)
    method = next((name for name in METHODS if name in parts), None)
    if not method:
        match = re.match(r"(full|early|spiking)[_-]", path.name.lower())
        method = match[1] if match else None
    return dataset, method


def evaluation_points(epsilon, alpha):
    if alpha == 2:
        yield "v1", epsilon
    if epsilon == 8:
        yield "v2", alpha


def collect(root, add):
    """Read the training, evaluation and restart formats used by the helpers."""
    for path in sorted(root.rglob("*.csv")):
        name = path.name.lower()
        location = str(path)
        try:
            if name.endswith("_results.csv") and (run := RUN.match(name)):
                rows = csv_rows(path)
                if not rows or not rows[-1].get("pgd20_robust_test_accuracy_pct"):
                    continue
                if name.endswith("_legacy_results.csv"):
                    continue
                final = rows[-1]["pgd20_robust_test_accuracy_pct"]
                model = model_name(location)
                if run["rho"]:
                    rho = float(run["rho"])
                    add("v3", run["dataset"], model, run["method"], rho, final, path)
                    if rho != 0.02:
                        continue
                # The compare script's final baseline evaluation uses eps=8 and alpha=2.
                add("v1", run["dataset"], model, run["method"], 8, final, path, priority=0)
                add("v2", run["dataset"], model, run["method"], 2, final, path, priority=0)
            elif name.startswith("v4-seed42-"):
                for row in csv_rows(path):
                    model = model_name(location + "/" + row.get("checkpoint", ""))
                    for starts in SWEEPS["v4"][2]:
                        key = f"pgd20_{starts}_starts_pct"
                        if row.get(key):
                            add("v4", row["dataset"], model, row["method"],
                                starts, row[key], path)
            elif any(part.lower() in ("v1-robustness", "v2-step-size") for part in path.parts):
                for row in csv_rows(path):
                    if "eval_eps_255" not in row or str(row.get("seed")) != "42":
                        continue
                    for sweep, x in evaluation_points(
                        int(row["eval_eps_255"]), int(row["alpha_255"])
                    ):
                        add(sweep, row["dataset"], model_name(location), row["method"],
                            x, row["pgd20_accuracy_pct"], path, priority=2)
        except (OSError, UnicodeError, KeyError, TypeError, ValueError, csv.Error) as error:
            print(f"Skipping {path}: {error}", file=sys.stderr)

    for path in sorted(root.rglob("*.log")):
        location = str(path)
        if "seed42" not in location.lower():
            continue
        dataset, method = identify_run(path)
        if not dataset or not method:
            continue
        try:
            contents = read_text(path)
        except (OSError, UnicodeError) as error:
            print(f"Skipping {path}: {error}", file=sys.stderr)
            continue
        settings = ATTACK_SETTINGS.search(contents)
        accuracy = ACCURACY.findall(contents)
        if settings and accuracy:
            for sweep, x in evaluation_points(*(int(value) for value in settings.groups())):
                add(sweep, dataset, model_name(location), method, x, accuracy[-1], path)


def write_charts(points, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.lines import Line2D

    present_models = [model for model in MODELS if any(key[2] == model for key in points)]
    legend = [Line2D([0], [0], color=color, label=label)
              for label, color in METHODS.values()]
    legend += [Line2D([0], [0], color="#333333", linestyle=("-" if model == MODELS[0] else "--"),
                      marker=("o" if model == MODELS[0] else "s"), label=model)
               for model in present_models]

    def draw_row(axes, sweep):
        title, xlabel, xs = SWEEPS[sweep]
        for ax, (dataset, display) in zip(axes, DATASETS.items()):
            has_data = False
            for method, (_, color) in METHODS.items():
                for model in present_models:
                    ys = [points.get((sweep, dataset, model, method, x), nan) for x in xs]
                    if not any(isfinite(y) for y in ys):
                        continue
                    has_data = True
                    ax.plot(xs, ys, color=color,
                            linestyle="-" if model == MODELS[0] else "--",
                            marker="o" if model == MODELS[0] else "s", linewidth=1.8)
            ax.set_title(f"{title} · {display}", loc="left", fontsize=11)
            ax.set_xticks(xs)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("PGD-20 accuracy (%)")
            ax.set_ylim(0, 100)
            ax.grid(axis="y", alpha=0.25)
            if not has_data:
                ax.text(0.5, 0.5, "No results found", transform=ax.transAxes,
                        ha="center", va="center", color="#555555")

    def decorate(fig):
        fig.suptitle("Seed 42 · Adversarial robustness", fontsize=17)
        fig.legend(handles=legend, loc="lower center", ncol=len(legend), frameon=False)

    with PdfPages(output / "seed42_v1_v4_slides.pdf") as pdf:
        for sweep in SWEEPS:
            fig, axes = plt.subplots(1, 2, figsize=(12, 6))
            fig.subplots_adjust(left=0.085, right=0.98, top=0.82, bottom=0.20, wspace=0.27)
            draw_row(axes, sweep)
            decorate(fig)
            pdf.savefig(fig)
            plt.close(fig)

    fig, axes = plt.subplots(4, 2, figsize=(12, 13))
    fig.subplots_adjust(left=0.085, right=0.98, top=0.93, bottom=0.08,
                        hspace=0.66, wspace=0.28)
    for row, sweep in zip(axes, SWEEPS):
        draw_row(row, sweep)
    decorate(fig)
    fig.savefig(output / "seed42_v1_v4_overview.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/seed42-presentation"))
    parser.add_argument(
        "--points", type=Path,
        help="Optional CSV to add or correct points; columns: variant,dataset,model,method,x,pgd20_accuracy_pct",
    )
    args = parser.parse_args()
    if not args.results.is_dir() and args.points is None:
        parser.error(f"Results folder not found: {args.results}")

    candidates = defaultdict(list)

    def add(sweep, dataset, model, method, x, value, source, priority=1):
        score = float(value)
        if (sweep not in SWEEPS or dataset not in DATASETS or model not in MODELS
                or method not in METHODS or x not in SWEEPS[sweep][2]
                or not 0 <= score <= 100):
            raise ValueError(f"invalid chart point: {sweep}, {dataset}, {model}, {method}, {x}, {value}")
        candidates[sweep, dataset, model, method, x].append((priority, score, source))

    if args.results.is_dir():
        collect(args.results, add)
    if args.points is not None:
        for row in csv_rows(args.points):
            add(row["variant"], row["dataset"], row["model"], row["method"],
                float(row["x"]), row["pgd20_accuracy_pct"], args.points, priority=3)

    points = {}
    for key, measurements in candidates.items():
        highest_priority = max(item[0] for item in measurements)
        preferred = [item for item in measurements if item[0] == highest_priority]
        values = [item[1] for item in preferred]
        if max(values) - min(values) > 0.011:
            print(f"Omitting conflicting values for {key}: "
                  + ", ".join(f"{value:g} ({source})" for _, value, source in preferred),
                  file=sys.stderr)
            continue
        points[key] = values[0]

    if not points:
        parser.error("No chart points found. Check the results paths or supply --points.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_charts(points, args.output_dir)
    with (args.output_dir / "seed42_v1_v4_chart_data.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["variant", "dataset", "model", "method", "x", "pgd20_accuracy_pct"])
        writer.writerows([*key, value] for key, value in sorted(points.items()))
    for sweep in SWEEPS:
        print(f"{sweep.upper()}: {sum(key[0] == sweep for key in points)} points")
    print(f"Saved charts in {args.output_dir}")


if __name__ == "__main__":
    main()
