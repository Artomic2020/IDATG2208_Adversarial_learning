"""Evaluate seed-42 Small CNN checkpoints with 1, 5, and 10 PGD-20 starts."""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

DATASETS = ("cifar100", "svhn")
METHODS = ("full", "early", "spiking")
START_COUNTS = (1, 5, 10)
STEPS = 20
EPSILON = 8 / 255
STEP_SIZE = 2 / 255
EVAL_SEED = 42


def select_checkpoints(root, datasets, methods):
    checkpoints = {}
    for dataset in datasets:
        for method in methods:
            folder = root / dataset / "seed42"
            steps = 3 if method == "early" else 10
            rho = "_rho0.02" if method == "spiking" else ""
            budget = {"cifar100": "32.94", "svhn": "49.14"}[dataset]
            run = f"small_cnn_{dataset}_{method}_pgd{steps}_seed42{rho}_budget{budget}m"
            matches = sorted(folder.glob(f"{run}_weights.pth"))
            if len(matches) != 1:
                names = ", ".join(path.name for path in matches) or "none"
                raise SystemExit(f"Expected one *_weights.pth in {folder}. Found: {names}.")
            checkpoints[dataset, method] = matches[0]
    return checkpoints


def pgd_attack(torch, predict, images, labels, generator):
    lower = (images - EPSILON).clamp(min=0)
    upper = (images + EPSILON).clamp(max=1)
    delta = torch.empty_like(images).uniform_(-EPSILON, EPSILON, generator=generator)
    adversarial = (images + delta).clamp(min=lower, max=upper)
    for _ in range(STEPS):
        adversarial.requires_grad_(True)
        loss = torch.nn.functional.cross_entropy(predict(adversarial), labels)
        gradient, = torch.autograd.grad(loss, adversarial)
        with torch.no_grad():
            adversarial = (adversarial + STEP_SIZE * gradient.sign()).clamp(min=lower, max=upper)
    return adversarial


def evaluate(torch, model, loader, mean, std, device):
    model.eval()

    def predict(images):
        return model((images - mean) / std)

    generators = [
        torch.Generator(device=device).manual_seed(EVAL_SEED + start)
        for start in range(START_COUNTS[-1])
    ]
    clean_correct = 0
    robust_correct = {starts: 0 for starts in START_COUNTS}
    total = 0
    for batch, (images, labels) in enumerate(loader, start=1):
        images, labels = images.to(device), labels.to(device)
        total += labels.numel()
        with torch.no_grad():
            correct_on_all_starts = predict(images).argmax(dim=1).eq(labels)
        clean_correct += correct_on_all_starts.sum().item()

        for starts, generator in enumerate(generators, start=1):
            adversarial = pgd_attack(torch, predict, images, labels, generator)
            with torch.no_grad():
                correct_on_all_starts &= predict(adversarial).argmax(dim=1).eq(labels)
            if starts in robust_correct:
                robust_correct[starts] += correct_on_all_starts.sum().item()

        if batch % 20 == 0 or batch == len(loader):
            print(f"  {batch}/{len(loader)} test batches", flush=True)

    return [100 * count / total for count in (clean_correct, *robust_correct.values())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, default=Path("results/v5-small-cnn"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("results/v5-small-cnn/v4-restarts"))
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--download", action="store_true", help="Download missing test datasets.")
    parser.add_argument("--dry-run", action="store_true", help="List checkpoints without evaluating.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    datasets = (args.dataset,) if args.dataset else DATASETS
    methods = (args.method,) if args.method else METHODS
    checkpoints = select_checkpoints(args.benchmarks, datasets, methods)
    for (dataset, method), checkpoint in checkpoints.items():
        print(f"{dataset} | {method} | {checkpoint}", flush=True)
    if args.dry_run:
        return

    import torch
    from torchvision import datasets as vision_datasets, transforms

    from ResNet18CIFAR_PGD_compare import MEAN, STD
    from small_cnn import SmallCNN

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean = torch.as_tensor(MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.as_tensor(STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    print(f"Running on {device} | PGD-{STEPS} | eps=8/255 | alpha=2/255", flush=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    args.output_root.mkdir(parents=True, exist_ok=True)
    output = args.output_root / f"v4-seed42-{stamp}.csv"
    print(f"Results: {output}", flush=True)
    with output.open("x", newline="", encoding="utf-8") as stream:
        results = csv.writer(stream)
        results.writerow([
            "dataset", "method", "checkpoint", "clean_accuracy_pct",
            *(f"pgd20_{starts}_starts_pct" for starts in START_COUNTS),
        ])
        stream.flush()
        for dataset in datasets:
            test_options = {
                "root": str(args.data_root),
                "transform": transforms.ToTensor(),
                "download": args.download,
            }
            if dataset == "cifar100":
                test_set = vision_datasets.CIFAR100(train=False, **test_options)
                num_classes = 100
            else:
                test_set = vision_datasets.SVHN(split="test", **test_options)
                num_classes = 10
            loader = torch.utils.data.DataLoader(
                test_set, batch_size=args.batch_size, shuffle=False, num_workers=0
            )

            for method in methods:
                checkpoint = checkpoints[dataset, method]
                print(f"Evaluating {dataset} | {method}", flush=True)
                model = SmallCNN(num_classes=num_classes).to(device)
                state = torch.load(checkpoint, map_location="cpu", weights_only=True)
                model.load_state_dict(state)
                model.requires_grad_(False)
                scores = evaluate(torch, model, loader, mean, std, device)
                clean, *robust = (f"{score:.2f}" for score in scores)
                results.writerow([dataset, method, str(checkpoint), clean, *robust])
                stream.flush()
                print(f"  Clean {clean}% | " + " | ".join(
                    f"{starts} starts {score}%" for starts, score in zip(START_COUNTS, robust)
                ), flush=True)


if __name__ == "__main__":
    main()
