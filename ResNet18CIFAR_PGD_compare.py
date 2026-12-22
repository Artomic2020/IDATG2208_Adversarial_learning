import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter
from small_cnn import SmallCNN
import torch
import torch.nn as nn
import torch.optim as optim


MEAN = (0.5071, 0.4867, 0.4408)  # Normalize the red, green and blue channels using these means and stdd
STD = (0.2675, 0.2565, 0.2761)
# PGD settings in pixel units scaled from 0 to 1
EPSILON = 8 / 255  # maximum change from the original value of any pixel channel
STEP_SIZE = 2 / 255 # size of each update before clipping to the allowed range
EVAL_STEPS = 20  #number of PGD updates during eval


class BasicBlock(nn.Module): #defines one residual block in ResNet‑18
    def __init__(self, in_channels, out_channels, stride=1, legacy_no_shortcuts=False):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.legacy_no_shortcuts = legacy_no_shortcuts
        self.shortcut = nn.Sequential()
        # Match the main path's spatial dimensions and channel count before adding.
        if stride != 1 or in_channels !=out_channels:
            # Pass the input through unchanged when its shape already matches the main path.
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out) #batch normalization
        out = self.relu(out) #Relu
        out = self.conv2(out) 
        out = self.bn2(out) #batch norm
        residual = self.shortcut(x) 
        if not self.legacy_no_shortcuts:
            out = out + residual #combines the 2 paths
        out = self.relu(out)
        return(out)



class ResNet18(nn.Module):
    #__init__()defines the layers
    def __init__(self, num_classes=100, legacy_no_shortcuts=False):
        super(ResNet18, self).__init__()
        self.in_channels = 64
        self.legacy_no_shortcuts = legacy_no_shortcuts
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
  
        self.layer1 = self._make_layer(BasicBlock, 64, 2, stride=1)
        self.layer2 = self._make_layer(BasicBlock, 128, 2, stride=2)
        self.layer3 = self._make_layer(BasicBlock, 256, 2, stride=2)
        self.layer4 = self._make_layer(BasicBlock, 512, 2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(512, num_classes)

    #_make_layer() builds a stage 
    def _make_layer(self, block, out_channels, num_blocks, stride):
        # Only the first block in a stage can reduce the spatial dimensions.
        strides = [stride] + [1]*(num_blocks-1)
        layers=[]
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride, self.legacy_no_shortcuts))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)

        # Average each feature map to one value before classification.
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out

#load_data() prepares the images and returns two data loaders
def load_data(dataset, smoke_test, seed): # build train and test loaders using designated datasets 
    if smoke_test: # 4 random synthetic images
        generator = torch.Generator().manual_seed(seed)
        mean = torch.tensor(MEAN).view(1, 3, 1, 1)
        std = torch.tensor(STD).view(1, 3, 1, 1)
        images = (torch.rand(4, 3, 32, 32, generator=generator) - mean) / std 
        labels = torch.arange(len(images))
        trainset = torch.utils.data.TensorDataset(images[:2], labels[:2])
        testset = torch.utils.data.TensorDataset(images[2:], labels[2:])
    else:
        from torchvision import datasets, transforms

        normalize = transforms.Normalize(MEAN, STD)
        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            normalize,
        ])
        test_transform = transforms.Compose([transforms.ToTensor(), normalize])
        if dataset =='cifar100':
            trainset = datasets.CIFAR100(
                root='./data', train=True, download=True, transform=train_transform
            )
            testset = datasets.CIFAR100(
                root='./data', train=False, download=True, transform=test_transform
            )
        else: 
            trainset = datasets.SVHN(
                root='./data', split='train', download=True, transform=train_transform
            )
            testset = datasets.SVHN(
                root='./data', split='test', download=True, transform=test_transform
            )

    # Keep loader sampling independent from the RNG used for PGD random starts.
    shuffle_rng = torch.Generator().manual_seed(seed)
    trainloader = torch.utils.data.DataLoader(  #shuffles into batches of up to 128
        trainset, batch_size=128, shuffle=True, generator=shuffle_rng, num_workers=0
    )
    testloader = torch.utils.data.DataLoader(testset, batch_size=100, num_workers=0)
    return trainloader, testloader


# Convert the pixel-space limits and step size to normalized units.
def generate_adversarial_batch(model, inputs, labels, criterion, steps, mean, std, rng):
    epsilon = EPSILON / std  # set allowed range
    alpha = STEP_SIZE / std
    lower = torch.maximum(inputs - epsilon, -mean / std)  #start from random noise
    upper = torch.minimum(inputs + epsilon, (1 - mean) / std)
    noise = torch.empty_like(inputs).uniform_(-1, 1, generator=rng) * epsilon
    adversarial = torch.clamp(inputs + noise, min=lower, max=upper)


    # Compute the gradient with respect to the image
    for _ in range(steps):
        with torch.enable_grad():
            adversarial = adversarial.detach().requires_grad_(True)
            loss = criterion(model(adversarial), labels)
            input_grad, = torch.autograd.grad(loss, adversarial)


        # Take a step that increases the loss, then clip pixels to the allowed range.
        with torch.no_grad():
            adversarial = torch.clamp(
                adversarial + alpha * input_grad.sign(), min=lower, max=upper
            )

    return adversarial

#evaluate() measures clean accuracy and  PGD accuracy on the test set (when steps >0)
def evaluate(model, testloader, criterion, device, mean, std, steps=0, *, report_confidence=False,):
    model.eval() #puts layers in eval mode
    rng = torch.Generator(device=device).manual_seed(0)
    clean_correct = robust_correct = total = 0
    confidence_batches =[]
    
    for inputs, labels in testloader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        with torch.no_grad():
            clean_hits = model(inputs).argmax(1).eq(labels)
            clean_correct += clean_hits.sum().item()
        if steps:
            adversarial = generate_adversarial_batch(
                model, inputs, labels, criterion, steps, mean, std, rng
            )
            with torch.no_grad():
                logits = model(adversarial)
                adversarial_hits = model(adversarial).argmax(1).eq(labels)
                # Count an image as robust only if both predictions are correct.
                # picks the highest-scoring class for each image
                robust_correct += (clean_hits & adversarial_hits).sum().item()
                
                if report_confidence:
                    #Keep images that PGD changed from correct to incorrect
                    successful = clean_hits & ~adversarial_hits
                    confidence = logits[successful].float().softmax(dim=1).amax(dim=1)
                    confidence_batches.append(confidence.cpu())
                
                
        total += labels.size(0)
        
    if steps and report_confidence:
        success_count = clean_correct - robust_correct
        if clean_correct:
            success_rate = 100 * success_count / clean_correct
            print(f'Attack success rate: {success_rate:.2f}% ({success_count}/{clean_correct})')
        else:
            print('Attack success rate unavailable (no initially correct examples).')
        
        if success_count:
            scores = torch.cat(confidence_batches)
            q1, median, q3 = (100 * scores.quantile(torch.tensor([0.25, 0.5, 0.75]))).tolist()
            print(f'Median wrong-class confidence: {median:.2f}% (Q1-Q3: {q1:.2f}%-{q3:.2f}%)')
        else:
            print('Wrong-class confidence unavailable (no successful examples)')    

    return 100.0 * clean_correct / total, 100.0 * robust_correct / total if steps else None


def parse_args():
    parser = argparse.ArgumentParser(description='Compare PGD training methods on CIFAR-100 and SVHN.')
    parser.add_argument('--method', choices=('full', 'early', 'spiking'), default='full')
    parser.add_argument("--model", choices=("resnet18", "small-cnn"), default="resnet18", help="Choose the network architecture.",)
    parser.add_argument('--dataset', choices=('cifar100', 'svhn'),default='cifar100',)
    parser.add_argument('--epochs', type=int, default=10, help='Maximum number of training epochs.')
    parser.add_argument('--early-steps', type=int, default=3, help='Fixed step cap for early PGD.')
    parser.add_argument('--rho', type=float, default=0.02, help='Constant Spiking-PGD threshold.')
    parser.add_argument(
        '--spiking-source', type=Path,
        default=Path(__file__).resolve().parent.parent / 'spiking_attack',
        help="Path to the authors' chris-hzc/spiking_attack checkout.",
    )
    parser.add_argument(
        '--training-minutes', type=float,
        help='Stop after this many training minutes, at the next batch boundary.',
    )
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', type=Path, default=Path('results'))
    parser.add_argument('--eval-checkpoint', type=Path, help='Evaluate saved weights without training.')
    parser.add_argument('--eval-eps', type=int, default=8,help='Evaluation perturbation budget in units of 1/255.',)
    parser.add_argument('--eval-step-size', type=int, help='PGD evaluation step size in units of 1/255.',)
    parser.add_argument('--legacy-no-shortcuts', action='store_true', help='Use the previous forward pass when evaluating or reproducing older checkpoints.',) 
    
    # Keep the smoke test to one epoch even if --epochs was supplied.
    parser.add_argument(
        '--smoke-test', action='store_true',
        help='Exercise one epoch on synthetic inputs without saving results.',
    )
    args = parser.parse_args()
    if args.epochs < 1 or not 1 <= args.early_steps < 10:
        parser.error('--epochs must be positive and --early-steps must be between 1 and 9.')
    if not 0 <= args.rho <= 1:
        parser.error('--rho must be between 0 and 1.')
    if args.training_minutes is not None and not 0 < args.training_minutes < float('inf'):
        parser.error('--training-minutes must be finite and positive.')
    if args.smoke_test:
        args.epochs = 1
    return args

# main()has two routes. With --eval-checkpoint, it loads saved weights, runs clean and PGD‑20 evaluation, and returns. 
# Otherwise, it trains a model, evaluates it, and saves the results.

def main():
    global EPSILON, STEP_SIZE
    args = parse_args()
    run_start = perf_counter()
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Running on {device}', flush=True)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    num_classes = 10 if args.dataset == 'svhn' else 100
    if args.model == 'small-cnn':
        model = SmallCNN(num_classes=num_classes)
    else:
        model = ResNet18(
            num_classes=num_classes,
            legacy_no_shortcuts=args.legacy_no_shortcuts,
        )

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    if args.eval_checkpoint:
        EPSILON = args.eval_eps / 255
        if args.eval_step_size is not None:
            STEP_SIZE = args.eval_step_size / 255

        print(
            f'PGD-{EVAL_STEPS} settings | '
            f'eps={EPSILON * 255:g}/255 | alpha={STEP_SIZE * 255:g}/255',
            flush=True,
        )
        model.load_state_dict(torch.load(args.eval_checkpoint, map_location=device, weights_only=True))
        _, testloader = load_data(args.dataset, args.smoke_test, args.seed)
        clean, robust = evaluate(model, testloader, criterion, device, mean, std, EVAL_STEPS, report_confidence=True)
        print(f'Clean test accuracy: {clean:.2f}% | PGD-{EVAL_STEPS} accuracy: {robust:.2f}%')
        return

    spiking_model = None
    if args.method == 'spiking':
        source = args.spiking_source.resolve()
        if not (source / 'spiking' / '__init__.py').is_file():
            raise SystemExit(
                f'Spiking-PGD source was not found at {source}. '
                'Clone https://github.com/chris-hzc/spiking_attack and pass --spiking-source.'
            )
        sys.path.insert(0, str(source))
        from spiking import SpikingModel

        spiking_model = SpikingModel(model, rho=args.rho, fold_bn=False)

    steps = args.early_steps if args.method == 'early' else 10
    run_name = f'{args.dataset}_{args.method}_pgd{steps}_seed{args.seed}'
    if args.model == "small-cnn":
        run_name = f"small_cnn_{run_name}"
    if args.method == 'spiking':
        run_name += f'_rho{args.rho:g}'
    if args.training_minutes is not None:
        run_name += f'_budget{args.training_minutes:g}m'
    if args.legacy_no_shortcuts:
        run_name += '_legacy'

    trainloader, testloader = load_data(args.dataset, args.smoke_test, args.seed)
    if not args.smoke_test:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    learning_rate = 0.01 if args.dataset == 'svhn' else 0.1
    optimizer = optim.SGD(
        model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=5e-4
    )
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    attack_rng = torch.Generator(device=device).manual_seed(args.seed)
    training_seconds = 0.0
    budget_seconds = float('inf') if args.training_minutes is None else 60 * args.training_minutes
    rows = []

    for epoch in range(1, args.epochs + 1):
        loss_sum = correct = total = 0
        recompute_fraction_sum = 0.0
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        epoch_start = perf_counter()

        for batches, (inputs, labels) in enumerate(trainloader, start=1):
            inputs, labels = inputs.to(device), labels.to(device)
            model.eval()
            attack_model = model
            if spiking_model is not None:
                spiking_model.reset_state()
                spiking_model.reset_precision_tracking()
                spiking_model.set_spiking_state(True)
                attack_model = spiking_model

            if args.dataset == 'svhn' and epoch == 1 and batches <= 150 and not args.smoke_test:
                adversarial = inputs
            else:
                adversarial = generate_adversarial_batch(
                    attack_model, inputs, labels, criterion, steps, mean, std, attack_rng
                )

            if spiking_model is not None:
                recompute_fraction_sum += spiking_model.get_precision()['overall']
                spiking_model.set_spiking_state(False)
                spiking_model.reset_state()

            if args.smoke_test:
                max_change = ((adversarial - inputs) * std).abs().max().item()
                assert 0 < max_change <= EPSILON + 1e-6, max_change
                print(f'Smoke test maximum pixel change: {max_change:.6f}', flush=True)

            model.train()
            optimizer.zero_grad()
            outputs = model(adversarial)
            loss = criterion(outputs, labels)
            loss.backward()   # Compute how each model parameter affects the batch loss.
            optimizer.step()  # Use those gradients to update the parameters once.

            total += labels.size(0)
            loss_sum += loss.item() * labels.size(0)
            correct += outputs.argmax(1).eq(labels).sum().item()
            if training_seconds + perf_counter() - epoch_start >= budget_seconds:
                break

        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        training_seconds += perf_counter() - epoch_start

        if not args.smoke_test:
            torch.save(model.state_dict(), args.output_dir / f'{run_name}_weights.pth')
        final_epoch = epoch == args.epochs or training_seconds >= budget_seconds
        clean, robust = evaluate(
            model, testloader, criterion, device, mean, std, EVAL_STEPS if final_epoch else 0
        )
        scheduler.step()
        row = {
            'epoch': epoch,
            'batches_trained': batches,
            'batches_per_epoch': len(trainloader),
            'adversarial_train_loss': loss_sum / total,
            'adversarial_train_accuracy_pct': 100.0 * correct / total,
            'clean_test_accuracy_pct': clean,
            'pgd20_robust_test_accuracy_pct': robust,
            'training_minutes': training_seconds / 60,
            'spiking_layer_recompute_fraction': (
                recompute_fraction_sum / batches if spiking_model is not None else None
            ),
        }
        rows.append(row)
        print(
            f'Epoch {epoch} ({batches}/{len(trainloader)} batches) | '
            f'Clean test: {clean:.2f}% | Training time: {training_seconds / 60:.2f} min',
            flush=True,
        )
        if not args.smoke_test:
            with (args.output_dir / f'{run_name}_results.csv').open(
                'w', newline='', encoding='utf-8'
            ) as file:
                writer = csv.DictWriter(file, fieldnames=row.keys())
                writer.writeheader()
                writer.writerows(rows)
        if final_epoch:
            break

    run_minutes = (perf_counter() - run_start) / 60
    model_name = "Small CNN" if args.model == "small-cnn" else "ResNet-18"
    residual_shortcuts = args.model == "resnet18" and not args.legacy_no_shortcuts
    summary = (
        f'# {model_name} on {args.dataset.upper()} | {args.method} PGD training\n\n'
        f'- Seed: {args.seed}\n'
        f'- Training PGD steps per batch: {steps}\n'
        '- Perturbation limit: 8/255\n'
        f'- Training batches: {sum(row["batches_trained"] for row in rows)}\n'
        
        f'- Clean test accuracy: {clean:.2f}%\n'
        f'- PGD-{EVAL_STEPS} robust test accuracy: {robust:.2f}%\n'
        f'- Training time: {training_seconds / 60:.2f} min\n'
        f'- Whole-run elapsed time: {run_minutes:.2f} min\n'
        f'- Residual shortcuts enabled: {residual_shortcuts}\n'
    )
    if spiking_model is not None:
        summary += f'- Spiking threshold (rho): {args.rho:g}\n'
    if args.smoke_test:
        print(f'PGD-{EVAL_STEPS} evaluation completed on synthetic inputs.')
    else:
        print(summary)
        (args.output_dir / f'{run_name}_summary.md').write_text(summary, encoding='utf-8')


if __name__ == '__main__':
    main()
