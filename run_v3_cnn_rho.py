"""Train seed-42 Small CNNs with Spiking-PGD at lower and higher rho."""

import argparse
from pathlib import Path
import subprocess
import sys


BUDGETS = {"cifar100": "32.94", "svhn": "49.14"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(BUDGETS))
    parser.add_argument("--output-root", type=Path, default=Path("results/v5-small-cnn/v3-rho"))
    parser.add_argument("--spiking-source", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    trainer = Path(__file__).with_name("ResNet18CIFAR_PGD_compare.py")
    datasets = (args.dataset,) if args.dataset else BUDGETS

    for dataset in datasets:
        for rho in ("0.01", "0.04"):
            output = args.output_root / dataset / "seed42" / f"rho-{rho}"
            command = [
                sys.executable, str(trainer), "--model", "small-cnn",
                "--dataset", dataset, "--method", "spiking", "--seed", "42",
                "--rho", rho, "--training-minutes", BUDGETS[dataset],
                "--epochs", "500", "--output-dir", str(output),
            ]
            if args.spiking_source is not None:
                command.extend(["--spiking-source", str(args.spiking_source)])
            print(subprocess.list2cmdline(command), flush=True)
            if args.dry_run:
                continue
            if any(output.glob("*_weights.pth")):
                raise SystemExit(f"Checkpoint already exists in {output}. Choose a new --output-root.")
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
