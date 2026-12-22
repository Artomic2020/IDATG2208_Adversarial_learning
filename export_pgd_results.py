"""Collect PGD comparison CSVs into an Excel workbook and a wiki-ready report."""

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


RUN_FILE = re.compile(
    r"(?P<dataset>cifar100|svhn)_(?P<method>full|early|spiking)"
    r"_pgd(?P<pgd_steps>\d+)_seed(?P<seed>\d+)"
    r"(?:_rho(?P<rho>[0-9.eE+-]+))?"
    r"(?:_budget(?P<budget_minutes>[0-9.eE+-]+)m)?_results\.csv"
)
METHODS = {"full": "Full PGD", "early": "Early-stopped PGD", "spiking": "Spiking-PGD"}
DATASETS = {"cifar100": "CIFAR-100", "svhn": "SVHN"}
METADATA = ("dataset", "method", "pgd_steps", "seed", "rho", "budget_minutes")
COMPARISON_BUDGET = "comparison_budget_minutes"
COUNTS = ("epoch", "batches_trained", "batches_per_epoch")
MEASURES = (
    "adversarial_train_loss", "adversarial_train_accuracy_pct",
    "clean_test_accuracy_pct", "pgd20_robust_test_accuracy_pct",
    "training_minutes", "spiking_layer_recompute_fraction",
)
ACCURACIES = ("clean_test_accuracy_pct", "pgd20_robust_test_accuracy_pct")
EPOCH_COLUMNS = (
    *METADATA, COMPARISON_BUDGET, *COUNTS, "cumulative_batches", "epoch_progress",
    *MEASURES, "source_csv",
)
RUN_COLUMNS = (
    *METADATA, COMPARISON_BUDGET, "status", "epoch", "epoch_progress", "cumulative_batches",
    *ACCURACIES, "training_minutes", "source_csv",
)
SUMMARY_COLUMNS = (
    "dataset", "method", "pgd_steps", "rho", COMPARISON_BUDGET, "completed_seeds",
    "clean_mean_pct", "clean_sd_pp", "robust_mean_pct", "robust_sd_pp",
    "mean_training_minutes",
)
FORMATS = {
    "adversarial_train_loss": "0.0000",
    "epoch_progress": "0.00",
    "adversarial_train_accuracy_pct": "0.00",
    "clean_test_accuracy_pct": "0.00",
    "pgd20_robust_test_accuracy_pct": "0.00",
    "clean_mean_pct": "0.00",
    "robust_mean_pct": "0.00",
    "clean_sd_pp": "0.00",
    "robust_sd_pp": "0.00",
    "training_minutes": "0.00",
    "mean_training_minutes": "0.00",
    "spiking_layer_recompute_fraction": "0.00%",
}


def read_epochs(path, metadata, source):
    epochs = []
    cumulative_batches = 0
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = set(COUNTS + MEASURES) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
        for raw in reader:
            try:
                counts = {key: int(raw[key]) for key in COUNTS}
                measures = {
                    key: float(raw[key]) if raw[key] else None for key in MEASURES
                }
            except (ValueError, TypeError) as error:
                raise ValueError(f"CSV row {reader.line_num}: {error}") from error
            epoch, batches, per_epoch = (counts[key] for key in COUNTS)
            if epoch != len(epochs) + 1 or not 0 < batches <= per_epoch:
                raise ValueError(f"Invalid epoch or batch count at row {reader.line_num}")
            if any(value is not None and not math.isfinite(value) for value in measures.values()):
                raise ValueError(f"Non-finite measurement at row {reader.line_num}")
            if any(measures[key] is None for key in (
                "adversarial_train_loss", "adversarial_train_accuracy_pct",
                "clean_test_accuracy_pct", "training_minutes",
            )):
                raise ValueError(f"Missing training or clean test result at row {reader.line_num}")
            cumulative_batches += batches
            epochs.append({
                **metadata, **counts, **measures, "source_csv": source,
                "cumulative_batches": cumulative_batches,
                "epoch_progress": epoch - 1 + batches / per_epoch,
            })
    return epochs


def collect_runs(root):
    histories = []
    seen = {}
    for path in sorted(root.rglob("*_results.csv")):
        relative = path.relative_to(root)
        if any(re.search(r"pilot|diagnostic", folder, re.I) for folder in relative.parts[:-1]):
            continue
        match = RUN_FILE.fullmatch(path.name)
        if match is None:
            continue
        metadata = match.groupdict()
        for key in ("seed", "pgd_steps"):
            metadata[key] = int(metadata[key])
        for key in ("rho", "budget_minutes"):
            if metadata[key] is not None:
                metadata[key] = float(metadata[key])
        source = relative.as_posix()
        try:
            history = read_epochs(path, metadata, source)
        except (OSError, ValueError) as error:
            raise ValueError(f"{source}: {error}") from error
        if not history:
            continue
        key = tuple(metadata[field] for field in METADATA)
        if key in seen:
            raise ValueError(f"Duplicate run: {seen[key]} and {source}. Keep one in the input tree.")
        seen[key] = source
        histories.append(history)

    if not histories:
        raise ValueError(f"No PGD comparison results found under {root}")
    histories.sort(key=lambda history: (
        history[0]["dataset"], list(METHODS).index(history[0]["method"]),
        history[0]["pgd_steps"], history[0]["rho"] or 0,
        history[0]["budget_minutes"] or 0, history[0]["seed"],
    ))
    budgets = defaultdict(set)
    for history in histories:
        first = history[0]
        if first["budget_minutes"] is not None:
            budgets[first["dataset"]].add(first["budget_minutes"])

    runs = []
    matched_runs = {}
    for history in histories:
        final = history[-1]
        status = "Complete" if final[ACCURACIES[1]] is not None else "Incomplete"
        budget = final["budget_minutes"]
        if budget is None and status == "Complete" and final["method"] == "full":
            # The epoch-limited reference used its observed time to set the comparison budget.
            matches = [
                item for item in budgets[final["dataset"]]
                if round(item, 2) == round(final["training_minutes"], 2)
            ]
            if len(matches) == 1:
                budget = matches[0]
        for epoch in history:
            epoch[COMPARISON_BUDGET] = budget
        key = (final["dataset"], final["method"], final["seed"], final["pgd_steps"],
               final["rho"], budget)
        if status == "Complete":
            if key in matched_runs:
                raise ValueError(
                    f"Two completed runs for one seed and comparison: "
                    f"{matched_runs[key]} and {final['source_csv']}. Keep one in the input tree."
                )
            matched_runs[key] = final["source_csv"]
        runs.append({**final, "status": status})
    return runs, [epoch for history in histories for epoch in history]


def summarize(runs):
    fields = ("dataset", "method", "pgd_steps", "rho", COMPARISON_BUDGET)
    groups = defaultdict(list)
    for run in runs:
        key = tuple(run[field] for field in fields)
        groups[key].append(run)

    summaries = []
    for key, candidates in groups.items():
        group = [run for run in candidates if run["status"] == "Complete"]
        summary = dict(zip(fields, key))
        summary["completed_seeds"] = len(group)
        for name, field in zip(("clean", "robust"), ACCURACIES):
            values = [run[field] for run in group]
            summary[f"{name}_mean_pct"] = mean(values) if values else None
            summary[f"{name}_sd_pp"] = stdev(values) if len(values) > 1 else None
        summary["mean_training_minutes"] = (
            mean(run["training_minutes"] for run in group) if group else None
        )
        summaries.append(summary)
    return summaries


def write_workbook(path, summaries, runs, epochs):
    from openpyxl import Workbook
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.table import Table, TableStyleInfo

    book = Workbook()
    book.remove(book.active)
    for name, headers, rows in (
        ("Summary", SUMMARY_COLUMNS, summaries),
        ("Runs", RUN_COLUMNS, runs),
        ("Epochs", EPOCH_COLUMNS, epochs),
    ):
        sheet = book.create_sheet(name)
        sheet.append(headers)
        for row in rows:
            sheet.append([row[field] for field in headers])
        sheet.freeze_panes = "C2"
        table = Table(displayName=f"Pgd{name}", ref=sheet.dimensions)
        table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
        sheet.add_table(table)
        for column, header in enumerate(headers, start=1):
            width = 55 if header == "source_csv" else max(11, len(header) + 3)
            sheet.column_dimensions[get_column_letter(column)].width = width
            if header in FORMATS:
                for cells in sheet.iter_cols(min_col=column, max_col=column, min_row=2):
                    for cell in cells:
                        cell.number_format = FORMATS[header]
    book.save(path)


def formatted(value, decimals=2):
    return "—" if value is None else f"{value:.{decimals}f}"


def write_markdown(path, summaries, runs):
    lines = [
        "# PGD training results", "",
        "Mean accuracies use completed seeds. SD is sample standard deviation in",
        "percentage points and is shown when at least two seeds have finished.",
        "Robust accuracy uses PGD-20 at ε = 8/255.", "",
        "| Dataset | Method | PGD steps | ρ | Budget (min) | Seeds | Clean mean (%) | Clean SD (pp) | Robust mean (%) | Robust SD (pp) | Mean train time (min) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        values = [DATASETS[row["dataset"]], METHODS[row["method"]], str(row["pgd_steps"]),
                  formatted(row["rho"], 3), formatted(row[COMPARISON_BUDGET]),
                  str(row["completed_seeds"])]
        values.extend(formatted(row[field]) for field in SUMMARY_COLUMNS[6:])
        lines.append("| " + " | ".join(values) + " |")

    lines.extend([
        "", "## Completed runs by seed", "",
        "| Dataset | Method | PGD steps | ρ | Budget (min) | Seed | Clean (%) | PGD-20 robust (%) | Train time (min) | Batches |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for run in runs:
        if run["status"] != "Complete":
            continue
        values = [
            DATASETS[run["dataset"]], METHODS[run["method"]], str(run["pgd_steps"]),
            formatted(run["rho"], 3), formatted(run[COMPARISON_BUDGET]), str(run["seed"]),
            *(formatted(run[field]) for field in (*ACCURACIES, "training_minutes")),
            f"{run['cumulative_batches']:,}",
        ]
        lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path, nargs="?", default=Path("results"))
    parser.add_argument("--output-dir", type=Path, help="Default: the input results directory.")
    args = parser.parse_args()
    output = args.output_dir or args.results_dir
    try:
        runs, epochs = collect_runs(args.results_dir)
        summaries = summarize(runs)
        output.mkdir(parents=True, exist_ok=True)
        workbook = output / "pgd_results.xlsx"
        markdown = output / "pgd_results.md"
        write_workbook(workbook, summaries, runs, epochs)
        write_markdown(markdown, summaries, runs)
    except ModuleNotFoundError as error:
        if error.name == "openpyxl":
            parser.exit(1, "Excel export needs openpyxl. Run: python -m pip install openpyxl\n")
        raise
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Exported {len(runs)} runs and {len(epochs)} epoch rows.")
    print(workbook)
    print(markdown)


if __name__ == "__main__":
    main()
