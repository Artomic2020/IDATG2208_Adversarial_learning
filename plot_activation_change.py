"""Plot changes in ResNet-18 layer inputs during a checkpoint-only PGD evaluation."""

import argparse  # Standard library module(S) for command-line options.
from contextlib import ExitStack # Remove the layer hooks when the with block ends.
from pathlib import Path # Works with file and folder paths.

# The 18 layers whose inputs are measured, in heatmap column order.
RESNET18_INPUTS = (
    "conv1",  # L1: stem convolution
    # L2–L5: first residual stage. L6–L17: stages 2–4.
    # Each stage has two blocks, with two main-path convolutions per block.
    *(
        f"layer{stage}.{block}.conv{conv}"
        for stage in range(1, 5)
        for block in range(2)
        for conv in range(1, 3)
    ),
    "fc",  # L18: final classifier

def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value
# Require a whole number of at least 1 for batch size and batch limit.

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-checkpoint", type=Path, required=True)
    parser.add_argument("--adversarial-checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", choices=("cifar100", "svhn"), default="cifar100")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--download", action="store_true", help="Download missing test data.")
    parser.add_argument("--batch-size", type=positive_int, default=64)
    parser.add_argument("--max-batches", type=positive_int, help="Limit test batches for a quick preview.")
    # Measure the four stage inputs by default, or select individual layers.
    layer_options = parser.add_mutually_exclusive_group()
    layer_options.add_argument("--layers", nargs="+", default=["layer1", "layer2", "layer3", "layer4"])
    layer_options.add_argument("--all-layers", action="store_true", help="Capture the 18 main-path weight layers.")
    parser.add_argument("--attack-seed", type=int, default=42)
    parser.add_argument("--clean-legacy-no-shortcuts", action="store_true")
    parser.add_argument("--adversarial-legacy-no-shortcuts", action="store_true")
    parser.add_argument("--heatmap", action="store_true", help="Color each layer and iteration by its relative change.")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


class LayerInputChanges:
    """Accumulate per-image L2 ratios before and after each PGD update."""

    def __init__(self, steps): #creates one empty list per PGD update
        self.sums = [[] for _ in range(steps)] # (20 lists, one for each row)
        self.reset_batch()

    def reset_batch(self):
        self.previous = None
        self.calls = 0

    """Track the mean relative change in one layer's input after each PGD update."""
    def capture(self, _module, args):  #creates a snapshot at each call, pares with subsequent and saves to T1 list comp
        if self.calls > len(self.sums):
            self.calls += 1
            return
            
        current = args[0].detach().float().flatten(1) #tensor entering the layer
        if self.previous is not None:  # counts extra calls and skips recording them
            #Track the mean relative change in one layer's input after each PGD update.
            numerator = (current - self.previous).norm(p=2, dim=1)
            denominator = current.norm(p=2, dim=1).clamp_min(1e-12) # min vlue so not dividing by 0
            self.sums[self.calls - 1].append((numerator / denominator).sum())
        # Some layers use in-place operations on the input.
        self.previous = current.clone()
        self.calls += 1

    def means(self, image_count, torch):  #adds up the batch totals for each update and divides by total images
        return [torch.stack(values).sum().item() / image_count for values in self.sums]


def measure(trainer, torch, args, loader, checkpoint, legacy, device, mean, std, steps):  # runs the heatmap for one checkpoint
    num_classes = {"cifar100": 100, "svhn": 10}[args.dataset]  #sets # of outputs for the dtaset
    model = trainer.ResNet18(num_classes=num_classes, legacy_no_shortcuts=legacy) 
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(device).eval().requires_grad_(False)
    modules = dict(model.named_modules())
    missing = [name for name in args.layers if name not in modules]
    if missing:
        available = ", ".join(name for name in modules if name)
        raise SystemExit(f"Unknown layer(s): {', '.join(missing)}. Available: {available}")

    traces = {name: LayerInputChanges(steps) for name in args.layers}
    criterion = torch.nn.CrossEntropyLoss()
    rng = torch.Generator(device=device).manual_seed(args.attack_seed)
    image_count = 0
    with ExitStack() as hooks:
        # Record each selected layer's input on every forward pass.
        for name, trace in traces.items():
            handle = modules[name].register_forward_pre_hook(trace.capture)
            hooks.callback(handle.remove)
        
        # Capture what enters each layer so we can compare its inputs
        # before and after each PGD update.
            

        for batch_number, (inputs, labels) in enumerate(loader, start=1):
            inputs = inputs.to(device)
            labels = labels.to(device)
            adversarial = trainer.generate_adversarial_batch(
                model, inputs, labels, criterion, steps, mean, std, rng
            )
            # The attack forwards capture the inputs before each update.
            # Capture the returned image to measure one last PGD update as well.
            with torch.no_grad():
                model(adversarial)   
            for name, trace in traces.items():
                if trace.calls != steps + 1:  #(#21 snapshots for 20 comparisons)
                    raise SystemExit(f"{name} ran {trace.calls} times; expected {steps + 1} calls per batch.")
                trace.reset_batch()
            image_count += labels.size(0)
            if batch_number % 20 == 0 or batch_number == len(loader):
                print(f"  {batch_number}/{len(loader)} batches", flush=True)

    return {name: trace.means(image_count, torch) for name, trace in traces.items()}, image_count


# draw_comparison() draws two panels side by side, one for each checkpoint

def draw_comparison(plt, panels, steps, heatmap):  #heatmap selects btw heatmap or lineplot
    iterations = range(1, steps + 1)
    figure_height = 7.2 if heatmap else 4.6
    layer_count = max(len(curves) for _, curves in panels)
    figure_width = max(10, layer_count + 1) if heatmap else 10
    fig, axes = plt.subplots(1, 2, figsize=(figure_width, figure_height), sharey=True, layout="constrained")
    if heatmap:
        # Turn one list per layer into one row per PGD update.
        heatmaps = [
            (title, list(curves), [
                [100 * value for value in iteration]
                for iteration in zip(*curves.values(), strict=True)  #
            ])
            for title, curves in panels
        ]
        # Use the same color scale for both checkpoints.
        upper = max(value for _, _, rows in heatmaps for row in rows for value in row)
        for ax, (title, layers, rows) in zip(axes, heatmaps):
            image = ax.imshow(
                rows, cmap="viridis", vmin=0, vmax=max(upper, 1e-12),
                aspect="auto", interpolation="nearest", origin="lower",
                extent=(-0.5, len(layers) - 0.5, 0.5, steps + 0.5),
            )
            for iteration, row in zip(iterations, rows, strict=True):
                for layer_index, value in enumerate(row):
                    color = "white" if image.norm(value) < 0.55 else "black"
                    ax.text(layer_index, iteration, f"{value:.2f}", ha="center", va="center",
                            color=color, fontsize=8)
            ax.set(title=title, xlabel="Layer", ylim=(steps + 0.5, 0.5))
            ax.set_xticks(range(len(layers)), labels=layers)
            ax.set_yticks(iterations, labels=[f"T{iteration}" for iteration in iterations])
        axes[0].set_ylabel("Attack iteration")
        fig.colorbar(image, ax=axes, label=r"Mean relative error ($\times 10^{-2}$)")
    else:
        for ax, (title, curves) in zip(axes, panels):
            for name, values in curves.items():
                ax.plot(iterations, values, label=name, linewidth=1.7)
            ax.set(title=title, xlabel="PGD iteration", xticks=[1, 5, 10, 15, 20])
            ax.grid(alpha=0.25)
        axes[0].set_ylabel("Mean relative change in layer input")
        axes[1].legend(title="Layer", frameon=False, ncols=3 if layer_count > 12 else 1)
    return fig

# main () reads the settings, prepares the test images, calls measure() for each checkpoint, and saves the figure.
# with --all-layers the script uses RESNET18_INPUTS and gives them label L1 to L18
def main():
    args = parse_args()
    if args.all_layers:
        args.layers = RESNET18_INPUTS
        layer_labels = {name: f"L{index}" for index, name in enumerate(args.layers, start=1)}
    else:
        layer_labels = {name: name for name in args.layers}
    for checkpoint in (args.clean_checkpoint, args.adversarial_checkpoint):
        if not checkpoint.is_file():
            raise SystemExit(f"Checkpoint not found: {checkpoint}")

    import matplotlib
    import torch
    from torchvision import datasets, transforms

    try:
        import ResNet18CIFAR_PGD_compare as trainer
    except ModuleNotFoundError as error:
        if error.name != "ResNet18CIFAR_PGD_compare":
            raise
        raise SystemExit("Put this script next to ResNet18CIFAR_PGD_compare.py.") from error

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = 20
    trainer.EPSILON = 8 / 255
    trainer.STEP_SIZE = 2 / 255
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Shape the RGB statistics so they apply across all images and pixels in a batch.
    mean = torch.as_tensor(trainer.MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.as_tensor(trainer.STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(trainer.MEAN, trainer.STD),
    ])
    dataset_options = {
        "root": str(args.data_root),
        "transform": transform,
        "download": args.download,
    }
    if args.dataset == "cifar100":
        test_set = datasets.CIFAR100(train=False, **dataset_options)
    else:
        test_set = datasets.SVHN(split="test", **dataset_options)
    if args.max_batches is not None:
        limit = min(len(test_set), args.max_batches * args.batch_size)
        test_set = torch.utils.data.Subset(test_set, range(limit))
    if not len(test_set):
        raise SystemExit("The test set is empty.")
    loader = torch.utils.data.DataLoader(test_set, batch_size=args.batch_size, shuffle=False)
    # Measure both checkpoints on the same test images in the same order.
    configurations = (
        ("Normally trained", args.clean_checkpoint, args.clean_legacy_no_shortcuts),
        ("Adversarially trained", args.adversarial_checkpoint, args.adversarial_legacy_no_shortcuts),
    )
    panels = []
    if args.all_layers:
        print("Layer inputs | " + ", ".join(f"{label}={name}" for name, label in layer_labels.items()), flush=True)
    for title, checkpoint, legacy in configurations:
        print(f"{title} | {checkpoint} | {device}", flush=True)
        curves, image_count = measure(
            trainer, torch, args, loader, checkpoint, legacy, device, mean, std, steps
        )
        panels.append((title, {layer_labels[name]: values for name, values in curves.items()}))

    fig = draw_comparison(plt, panels, steps, args.heatmap)
    dataset_name = {"cifar100": "CIFAR-100", "svhn": "SVHN"}[args.dataset]
    fig.suptitle(
        f"{dataset_name} · PGD-20 · ε = 8/255 · α = 2/255 · {image_count:,} test images"
    )
    suffix = ("-18layers" if args.all_layers else "") + ("-heatmap" if args.heatmap else "")
    output = args.output or Path("results") / f"activation-change-{args.dataset}{suffix}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    plt.close(fig)
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
