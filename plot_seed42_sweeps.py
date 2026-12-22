"""Plot local seed-42 PGD sweep results. Inputs are read from disk."""

import argparse
from collections import defaultdict
import csv
from io import TextIOWrapper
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
BASELINES = {"v1": 8, "v2": 2, "v3": 0.02, "v4": 1}
RUN = re.compile(
    r"^(?P<cnn>small_cnn_)?(?P<dataset>cifar100|svhn)_(?P<method>full|early|spiking)"
    r"_pgd\d+_seed42(?=_|$)(?:_rho(?P<rho>[0-9.]+))?"
)
ATTACK_SETTINGS = re.compile(
    r"(?:eps(?:ilon)?|ε)\s*[=:]\s*(\d+)\s*/\s*255\s*\|\s*"
    r"(?:alpha|α|step[ -]size)\s*[=:]\s*(\d+)\s*/\s*255", re.I
)
ACCURACY = re.compile(r"PGD[- ]?20(?: robust(?: test)?| test)? accuracy:\s*([\d.]+)\s*%", re.I)
SEED_42 = re.compile(r"seed[-_ ]?42(?!\d)", re.I)
EVAL_FIELDS = {"dataset", "method", "seed", "eval_eps_255", "alpha_255", "pgd20_accuracy_pct"}


def read_text(path):
    data = path.read_bytes()
    return data.decode("utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")


def csv_rows(path, required_fields=()):
    with path.open("rb") as raw:
        encoding = "utf-16" if raw.read(2) in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
        raw.seek(0)
        with TextIOWrapper(raw, encoding=encoding, newline="") as stream:
            reader = csv.DictReader(stream)
            return list(reader) if set(required_fields).issubset(reader.fieldnames or ()) else []


def model_name(text):
    return "Small CNN" if re.search(r"small_cnn_|v5-small-cnn", text, re.I) else "ResNet-18"


def identify_run(path):
    for part in (path.name, *reversed(path.parts[:-1])):
        if match := RUN.match(part.lower()):
            return match["dataset"], match["method"]
    location = path.as_posix().lower()
    dataset_match = re.search(r"(?<![a-z0-9])(cifar[-_ ]?100|svhn)(?![a-z0-9])", location)
    method_match = re.search(r"(?<![a-z0-9])(full|early|spiking)(?![a-z0-9])", location)
    dataset = re.sub(r"[-_ ]", "", dataset_match[1]) if dataset_match else None
    method = method_match[1] if method_match else None
    return dataset, method


def evaluation_points(epsilon, alpha):
    if alpha == 2:
        yield "v1", epsilon
    if epsilon == 8:
        yield "v2", alpha


def add_training_points(add, run, score, path):
    if "_legacy_" in path.name.lower():
        return
    model = model_name(str(path))
    dataset, method = run["dataset"], run["method"]
    if run["rho"]:
        rho = float(run["rho"])
        if rho in SWEEPS["v3"][2]:
            canonical_folder = ("seed42-baselines", dataset, method)
            folder = tuple(part.lower() for part in path.parent.parts[-3:])
            canonical_baseline = (
                model == "ResNet-18" and rho == BASELINES["v3"] and folder == canonical_folder
            )
            add("v3", dataset, model, method, rho, score, path,
                priority=2 if canonical_baseline else 0)
        if rho != BASELINES["v3"]:
            return
    # Final evaluation on the baseline trainer uses eps=8 and alpha=2.
    add("v1", dataset, model, method, 8, score, path, priority=0)
    add("v2", dataset, model, method, 2, score, path, priority=0)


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
                final = rows[-1]["pgd20_robust_test_accuracy_pct"]
                add_training_points(add, run, final, path)
            elif name.startswith("v4-seed42-"):
                for row in csv_rows(path):
                    model = model_name(location + "/" + row.get("checkpoint", ""))
                    for starts in SWEEPS["v4"][2]:
                        key = f"pgd20_{starts}_starts_pct"
                        if row.get(key):
                            add("v4", row["dataset"], model, row["method"],
                                starts, row[key], path)
            else:
                for row in csv_rows(path, EVAL_FIELDS):
                    if str(row.get("seed")) != "42" or not row["pgd20_accuracy_pct"]:
                        continue
                    checkpoint = (row.get("checkpoint") or "").replace("\\", "/")
                    model = row.get("model") or model_name(location + "/" + checkpoint)
                    epsilon, alpha = int(row["eval_eps_255"]), int(row["alpha_255"])
                    score = row["pgd20_accuracy_pct"]
                    for sweep, x in evaluation_points(epsilon, alpha):
                        if x in SWEEPS[sweep][2]:
                            add(sweep, row["dataset"], model, row["method"], x, score, path, priority=2)
                    # A baseline re-evaluation can fill V3 when the training log is missing.
                    filename = checkpoint.rsplit("/", 1)[-1].lower()
                    if (epsilon, alpha) == (8, 2) and row["method"] == "spiking":
                        run = RUN.match(filename)
                        rho = BASELINES["v3"]
                        if (run and run["dataset"] == row["dataset"] and run["method"] == "spiking"
                                and run["rho"] and float(run["rho"]) == rho and "_legacy_" not in filename):
                            add("v3", row["dataset"], model_name(filename), "spiking",
                                rho, score, path, priority=-1)
        except (OSError, UnicodeError, KeyError, TypeError, ValueError, csv.Error) as error:
            print(f"Skipping {path}: {error}", file=sys.stderr)

    for path in sorted(root.rglob("*_summary.md")):
        run = RUN.match(path.name.lower())
        if not run:
            continue
        try:
            if scores := ACCURACY.findall(read_text(path)):
                add_training_points(add, run, scores[-1], path)
        except (OSError, UnicodeError, ValueError) as error:
            print(f"Skipping {path}: {error}", file=sys.stderr)

    for path in sorted(root.rglob("*.log")):
        location = str(path)
        if not SEED_42.search(location):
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
        if not accuracy:
            continue
        if settings:
            settings = tuple(int(value) for value in settings.groups())
        elif match := re.search(r"eval[-_]eps[-_]?(\d+)", path.stem, re.I):
            settings = (int(match[1]), 2)  # Original V1 runner used the default alpha.
        elif re.search(r"v2|step[-_ ]size", location, re.I):
            match = re.search(r"(?:alpha|step[-_ ]size)[-_]?(\d+)", path.stem, re.I)
            if match:
                settings = (8, int(match[1]))  # V2 fixes eps at 8/255.
        if settings:
            for sweep, x in evaluation_points(*settings):
                if x in SWEEPS[sweep][2]:
                    add(sweep, dataset, model_name(location), method, x, accuracy[-1], path)


def setting_headers(sweep):
    """Return display labels in the same order as the evaluated settings."""
    if sweep == "v4":
        return ["Base\n1 start", "Mid\n5 starts", "High\n10 starts"]
    values = SWEEPS[sweep][2]
    variable = {"v1": "ε", "v2": "α", "v3": "ρ"}[sweep]
    suffix = "/255" if sweep in ("v1", "v2") else ""
    return [f"{level}\n{variable} = {value:g}{suffix}"
            for level, value in zip(("Low", "Base", "High"), values)]


def comparison_columns(sweep):
    """Put the baseline between the two adjusted settings."""
    order = (2, 0, 1) if sweep == "v4" else (2, 1, 0)
    values = SWEEPS[sweep][2]
    headers = setting_headers(sweep)
    return [values[index] for index in order], [headers[index] for index in order]


def format_score(score, baseline):
    if score is None or not isfinite(score):
        return "—"
    displayed = f"{score:.2f}"
    if baseline is not None and isfinite(baseline) and float(displayed) > round(baseline, 2):
        return rf"$\mathbf{{{displayed}\%}}$"
    return f"{displayed}%"


def write_tables(points, output, plt, pdf_pages):
    with pdf_pages(output / "seed42_v1_v4_tables.pdf") as pdf:
        for sweep, (title, _, _) in SWEEPS.items():
            settings, headers = comparison_columns(sweep)
            fig, ax = plt.subplots(figsize=(13, 7.2))
            fig.subplots_adjust(left=0.05, right=0.95, bottom=0.13, top=0.81)
            fig.suptitle(f"{title} · Seed 42", fontsize=21, y=0.94, fontweight="bold")
            fig.text(0.5, 0.86, "PGD-20 test accuracy (%)", ha="center", color="#42556a")
            ax.axis("off")
            base_column = settings.index(BASELINES[sweep]) + 2

            def score_at(dataset, model, method, x):
                score = points.get((sweep, dataset, model, method, x))
                baseline = points.get((sweep, dataset, model, method, BASELINES[sweep]))
                return format_score(score, baseline)

            cells = []
            groups = (*DATASETS.items(), ("cnn", "CNN"))
            for group, label in groups:
                for method, (method_label, _) in METHODS.items():
                    if sweep == "v3" and method != "spiking":
                        values = ["N/A"] * len(settings)
                    elif group == "cnn":
                        values = [
                            "\n".join(
                                f"{dataset_label}  {score_at(dataset, 'Small CNN', method, x)}"
                                for dataset, dataset_label in DATASETS.items()
                            )
                            for x in settings
                        ]
                    else:
                        values = [score_at(group, "ResNet-18", method, x) for x in settings]
                    cells.append([label, method_label, *values])

            table = ax.table(
                cellText=cells, colLabels=["Group", "Method", *headers],
                colWidths=[0.13, 0.16, 0.237, 0.236, 0.237], cellLoc="center",
                bbox=[0, 0, 1, 1],
            )
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            for (row, col), cell in table.get_celld().items():
                cell.set_edgecolor("#dbe4ed")
                if row == 0:
                    cell.set_facecolor("#e0e5ea" if col == base_column else "#edf0f3")
                    cell.set_text_props(color="#17212a", weight="bold")
                elif col == base_column:
                    cell.set_facecolor("#f2f4f6")
                if row and col == 0:
                    cell.set_text_props(weight="bold")

            fig.text(
                0.05, 0.087, "Bold scores are higher than the matching score in the Base column.",
                fontsize=10, color="#42556a",
            )
            note = "CIFAR-100 and SVHN rows use ResNet-18. CNN cells show both datasets. — Result unavailable."
            if sweep == "v3":
                note += " N/A: ρ applies to Spiking-PGD."
            elif sweep == "v4":
                note += " Counts include the first random start."
            fig.text(0.05, 0.052, note, fontsize=9, color="#42556a")
            pdf.savefig(fig)
            plt.close(fig)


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
    write_heatmap(points, output, plt)
    write_tables(points, output, plt, PdfPages)


def write_heatmap(points, output, plt):
    """Show PGD-20 accuracy and color the change from the matched baseline."""
    from matplotlib.colors import TwoSlopeNorm

    cmap = plt.get_cmap("RdBu").with_extremes(bad="#e4e8ec")
    fig, axes = plt.subplots(
        4, 2, figsize=(12, 14), height_ratios=(6, 6, 2, 6), layout="constrained"
    )

    for row_axes, (sweep, (title, _, _)) in zip(axes, SWEEPS.items()):
        xs, ticks = comparison_columns(sweep)
        methods = ("spiking",) if sweep == "v3" else METHODS
        rows = [(model, method) for model in MODELS for method in methods]
        baseline = BASELINES[sweep]
        changes = [
            abs(score - points[baseline_key])
            for (variant, dataset, model, method, _), score in points.items()
            if variant == sweep
            and (baseline_key := (sweep, dataset, model, method, baseline)) in points
        ]
        limit = max(0.25, max(changes, default=0.0))
        norm = TwoSlopeNorm(vcenter=0, vmin=-limit, vmax=limit)
        for ax, (dataset, display) in zip(row_axes, DATASETS.items()):
            accuracy = [[points.get((sweep, dataset, model, method, x), nan) for x in xs]
                        for model, method in rows]
            baseline_index = xs.index(baseline)
            deltas = [[value - scores[baseline_index] for value in scores]
                      for scores in accuracy]
            image = ax.imshow(deltas, cmap=cmap, norm=norm, aspect="auto",
                              interpolation="nearest")
            ax.set_title(f"{title} · {display}", loc="left", fontsize=10, fontweight="bold")
            ax.set_xticks(range(len(xs)), labels=ticks)
            ax.set_yticks(range(len(rows)), labels=[
                f"{model} · {METHODS[method][0]}" for model, method in rows
            ], fontsize=8)
            ax.set_xticks([index - 0.5 for index in range(1, len(xs))], minor=True)
            ax.set_yticks([index - 0.5 for index in range(1, len(rows))], minor=True)
            ax.grid(which="minor", color="white", linewidth=1)
            ax.tick_params(which="both", length=0)
            for row, (scores, differences) in enumerate(zip(accuracy, deltas)):
                for col, (score, change) in enumerate(zip(scores, differences)):
                    label = format_score(score, scores[baseline_index])
                    if isfinite(score) and not isfinite(change):
                        label += " †"
                    elif isfinite(change) and col != baseline_index:
                        label += f"\n{change:+.2f} pp"
                    color = "white" if isfinite(change) and abs(change) > 0.68 * limit else "#17212a"
                    ax.text(col, row, label, ha="center", va="center", color=color, fontsize=8)
        bar = fig.colorbar(image, ax=row_axes.tolist(), shrink=0.82,
                           ticks=[-limit, 0, limit], format="%+.2f")
        bar.set_label("Change (pp)", fontsize=8)
        bar.ax.tick_params(labelsize=8)

    fig.suptitle(
        "Seed 42 · PGD-20 accuracy across V1–V4\n"
        "Bold beats Base · color shows the change · — result missing · † baseline missing",
        fontsize=15,
    )
    fig.savefig(output / "seed42_v1_v4_heatmap.png", dpi=180)
    plt.close(fig)


def write_coverage(destination, points, candidates, selected_sources):
    """List every cell and explain gaps using only local files."""
    with destination.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "variant", "dataset", "model", "method", "x", "baseline_x",
            "pgd20_accuracy_pct", "status", "candidate_sources", "baseline_sources",
            "selected_source",
        ])
        for sweep, (_, _, xs) in SWEEPS.items():
            methods = ("spiking",) if sweep == "v3" else METHODS
            for dataset in DATASETS:
                for model in MODELS:
                    for method in methods:
                        group = (sweep, dataset, model, method)
                        baseline = group + (BASELINES[sweep],)
                        baseline_sources = " | ".join(str(item[2]) for item in candidates.get(baseline, ()))
                        for x in xs:
                            key = group + (x,)
                            entries = candidates.get(key, ())
                            if not entries:
                                status = "result not found"
                            elif key not in points:
                                status = "conflicting results"
                            elif baseline not in points:
                                status = "baseline conflict" if baseline_sources else "baseline not found"
                            else:
                                status = "plotted"
                            sources = " | ".join(str(item[2]) for item in entries)
                            writer.writerow([*key, baseline[-1], points.get(key, ""),
                                             status, sources, baseline_sources,
                                             selected_sources.get(key, "")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/seed42-presentation"))
    parser.add_argument(
        "--points", type=Path,
        help="CSV to add or correct points (default if present: results/seed42_extra_points.csv); "
             "columns: variant,dataset,model,method,x,pgd20_accuracy_pct",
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
    extra_points = args.results / "seed42_extra_points.csv"
    points_file = args.points if args.points is not None else extra_points
    if args.points is not None or extra_points.is_file():
        for row in csv_rows(points_file):
            if row["pgd20_accuracy_pct"].strip():
                add(row["variant"], row["dataset"], row["model"], row["method"],
                    float(row["x"]), row["pgd20_accuracy_pct"], points_file, priority=3)

    points = {}
    selected_sources = {}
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
        selected_sources[key] = preferred[0][2]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    coverage = args.output_dir / "seed42_v1_v4_coverage.csv"
    write_coverage(coverage, points, candidates, selected_sources)
    if not points:
        parser.error(f"No chart points found. See {coverage} or supply --points.")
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
