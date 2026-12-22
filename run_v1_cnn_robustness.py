"""Evaluate seed-42 Small CNN checkpoints at PGD budgets of 4, 8 and 12 / 255."""

import argparse
import csv
import os
from pathlib import Path
import re
import subprocess
import sys

from run_v4_cnn_restarts import DATASETS, METHODS, select_checkpoints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, default=Path("results/v5-small-cnn"))
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    datasets = (args.dataset,) if args.dataset else DATASETS
    methods = (args.method,) if args.method else METHODS
    checkpoints = select_checkpoints(args.benchmarks, datasets, methods)
    trainer = Path(__file__).with_name("ResNet18CIFAR_PGD_compare.py")
    accuracy = re.compile(r"Clean test accuracy: ([\d.]+)% \| PGD-20 accuracy: ([\d.]+)%")

    for (dataset, method), checkpoint in checkpoints.items():
        print(f"{dataset} / {method}: {checkpoint}", flush=True)
        if args.dry_run:
            continue
        output = args.benchmarks / "v1-robustness" / dataset / "seed42"
        output.mkdir(parents=True, exist_ok=True)
        for epsilon in (4, 8, 12):
            command = [
                sys.executable, str(trainer), "--model", "small-cnn",
                "--dataset", dataset, "--seed", "42", "--eval-checkpoint", str(checkpoint),
                "--eval-eps", str(epsilon), "--eval-step-size", "2",
            ]
            print(f"  Evaluating at eps={epsilon}/255", flush=True)
            completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding="utf-8", errors="replace",
                                       env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            log_path = output / f"{method}-eps{epsilon}.log"
            log_path.write_text(completed.stdout, encoding="utf-8")
            if completed.returncode:
                print(completed.stdout, file=sys.stderr, end="")
                raise SystemExit(
                    f"Evaluation failed for {dataset} / {method} at eps={epsilon}/255 "
                    f"(exit {completed.returncode}). Log: {log_path}"
                )
            scores = accuracy.search(completed.stdout)
            if not scores:
                raise SystemExit(f"Could not read accuracy. See {log_path}.")
            with (output / f"{method}-eps{epsilon}.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["dataset", "method", "seed", "eval_eps_255", "alpha_255",
                                 "clean_accuracy_pct", "pgd20_accuracy_pct", "checkpoint"])
                writer.writerow([dataset, method, 42, epsilon, 2, *scores.groups(), checkpoint])
            print(f"  Clean {scores[1]}% | PGD-20 {scores[2]}%", flush=True)


if __name__ == "__main__":
    main()
