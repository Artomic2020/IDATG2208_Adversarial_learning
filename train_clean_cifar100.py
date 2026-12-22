"""Train and save a clean CIFAR-100 checkpoint for the activation comparison."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--download", action="store_true", help="Download missing CIFAR-100 data.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("results/cifar100_clean_seed42_weights.pth"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}. Choose a different --output.")

    import torch
    from torchvision import datasets, transforms
    from ResNet18CIFAR_PGD_compare import MEAN, STD, ResNet18

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    normalize = transforms.Normalize(MEAN, STD)
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        normalize,
    ])
    test_transform = transforms.Compose([transforms.ToTensor(), normalize])
    data_options = {"root": str(args.data_root), "download": args.download}
    train_set = datasets.CIFAR100(train=True, transform=train_transform, **data_options)
    test_set = datasets.CIFAR100(train=False, transform=test_transform, **data_options)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=128, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=128, shuffle=False)

    model = ResNet18(num_classes=100, legacy_no_shortcuts=False).to(device)
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    print(f"Clean CIFAR-100 | seed 42 | {device} | {args.epochs} epochs", flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss_fn(model(inputs), labels).backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        correct = 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                predictions = model(inputs.to(device)).argmax(dim=1)
                correct += predictions.eq(labels.to(device)).sum().item()
        print(f"Epoch {epoch}/{args.epochs} | clean test accuracy: {100 * correct / len(test_set):.2f}%", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        torch.save(model.cpu().state_dict(), stream)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
