
# Adversarial Training under Computational Constraints:
## Spiking PGD, Robustness and Parameter Sensitivity

Adversarial training in deep learning introduces perturbed examples into the train
ing loop to improve the robustness of image classification models. While effec
tive, iterative gradient-based adversarial training incurs substantial computational
costs. Spiking-PGD seeks to reduce these costs through selective gradient recomputation. 
This study reproduces and extends the experimental work of of selected results from Fine-Grained 
Iterative Adversarial Attacks with Limited Computation Budget (Hou et al., 2025) comparing 
Full PGD, Early-stopped PGD, and Spiking-PGD under controlled computational budgets. 
A systematic parameter sensitivity analysi is conductedon CIFAR-100 and SVHN using ResNet-18 
and Spiking-PGD. This project furthers the research to an independently specified five-layer narrow 
convolusional neural network (CNN) to compare network architectures based on computational efficiency, 
classification accuracy, and adversarial method robustness. The results highlight some of
the relevant dataset characteristics, model architecture differences, and adversarial
training parameters.

Hou, Z., Gao, W., & Liu, X. (2026). Fine-grained iterative adversarial attacks with limited
computation budget. In Proceedings of the Fourteenth International Conference on Learning
Representations (ICLR 2026). https://arxiv.org/abs/2510.26981

## Research Objective

The objective of this research is to investigate and develop methodological approaches for machine learning, with a particular focus on adversarial learning, robustness, and computational efficiency. The research aims to examine how different learning strategies, model architectures, training procedures, and adversarial conditions influence model performance, reliability, and resilience. Furthermore, it seeks to establish systematic evaluation frameworks for assessing the robustness and generalisation capabilities of machine learning models under different adversarial scenarios.


## Development Environment
- Python – experimental implementation and data processing
- PyTorch – deep learning framework, with potential future TensorFlow implementation
- CUDA – GPU-accelerated computation
- PowerShell – batch execution
- Visual Studio Code – development environment
- Git / GitHub – source code, version control and experimental results repository

## Dataset Overview

The CIFAR-100 and SVHN datasets are widely used in the field of computer vision, serving as foun-
dational tools for developing and testing machine learning models. The datasets are each collections
of images.

### CIFAR-10

The CIFAR-10 dataset consists of 60000 32x32 colour images in 10 classes, with 6000 images per class. There are 50000 training images and 10000 test images.
- Animals: bird, cat, deer, dog, frog, horse
- Vehicles: airplane, automobile, ship, truck

### CIFAR-100
The CIFAR-100 dataset consists of 100 classes, each containing 600 images. There are 500 training
images and 100 testing images per class. These classes are grouped into 20 superclasses. Each
superclass encompasses five classes that are semantically related as follows:

-  Insects: bee, beetle, butterfly, caterpillar, cockroach
-  Large carnivores: bear, leopard, lion, tiger, wolf

The CIFAR-100 dataset is one of the labeled subsets of the 80 million tiny images dataset. CIFAR-
10 and CIFAR-100 were created by Alex Krizhevsky, Vinod Nair, and Geoffrey Hinton (Krizhevsky,
2009)
### SVHN
SVHN (Street View House Numbers) is a real-world digit recognition dataset containing over
600,000 labeled images of House Number digits from Google Street View, available in both
full-resolution and 32×32 cropped formats, labeled as 10 digit classes (0–9). The dataset contains
real-world images of house numbers exhibiting variations in perspective, skew, illumination, back-
ground complexity, and numeral styles (Netzer et al., 2011)

SVHN is a dataset of photographed digits compiled from a significantly harder, unsolved, real world settings (recognizing digits and numbers in natural scene images). 
SVHN is obtained from house numbers in Google Street View images. Images are cropped to a relevant sample area, but skew, focus, color, type arrangement, 
image quality all vary and there can be distracting digits to the sides of the digit of interest.

## Model Information

### ResNet-18

ResNet-18 is a a CNN architecture that introduces residual connections to solve the degradation problem. Skip connections let gradients flow freely during backpropagation, 
enabling stable training at depths that previously failed. At 18 layers it balances speed, accuracy, and simplicity, making it a reliable starting point for image classification tasks.

### Our custom CNN

A lightweight five-convolutional-layer CNN with one fully connected layer stacking 3x3 convo-
lution blocks with progressive channel widths(8,16,32 and 128), batch normalization and ReLU.
Average max-pooling after conv 2 and conv 4 produces 128-dimension feature vector that connects
to the classification layer (configurable to multiple datasets: CIFAR, SVHN)


## Evaluation and Results

## Limitations

## Project Structure

## Licence and Attribution

## Documentation
## Contact

Art Jorstad Olson,  artjo@stud.ntnu.no

## Checkpoint 1 · Dataset 1 (CIFAR-100) · Standard ResNet-18

**Clean baseline: 40.53% test accuracy** after 10 epochs on an NVIDIA GeForce RTX 4060 Laptop GPU (seed `42`).

Training on: cuda
Epoch [1/10]  Train Loss:  4.1699 | Train Acc: 5.01% | Test Acc:  6.35%
Test images counted: 10000
Training on: cuda
Epoch [2/10]  Train Loss:  3.8348 | Train Acc: 9.36% | Test Acc:  10.39%
Test images counted: 10000
Training on: cuda
Epoch [3/10]  Train Loss:  3.5492 | Train Acc: 14.39% | Test Acc:  14.97%
Test images counted: 10000
Training on: cuda
Epoch [4/10]  Train Loss:  3.2550 | Train Acc: 19.77% | Test Acc:  22.33%
Test images counted: 10000
Training on: cuda
Epoch [5/10]  Train Loss:  2.9587 | Train Acc: 25.19% | Test Acc:  19.38%
Test images counted: 10000
Training on: cuda
Epoch [6/10]  Train Loss:  2.6932 | Train Acc: 30.26% | Test Acc:  23.45%
Test images counted: 10000
Training on: cuda
Epoch [7/10]  Train Loss:  2.4737 | Train Acc: 35.01% | Test Acc:  30.01%
Test images counted: 10000
Training on: cuda
Epoch [8/10]  Train Loss:  2.3086 | Train Acc: 38.33% | Test Acc:  37.39%
Test images counted: 10000
Training on: cuda
Epoch [9/10]  Train Loss:  2.1816 | Train Acc: 41.27% | Test Acc:  37.28%
Test images counted: 10000
Training on: cuda
Epoch [10/10]  Train Loss:  2.0658 | Train Acc: 43.84% | Test Acc:  40.53%
Test images counted: 10000

### Seed 42 run grid (variants high/low)  Checkpoint 3 06.12.26

| Dataset | Method | Baseline | V1 Robustness | V2 Step size | V3 Recomputation threshold | V4 random restarts| V5 small CNN
| --- | --- | --- | --- | --- | --- | --- | --- |
| CIFAR-100 | Full PGD | ✓ | ✓ | ✓ | ✓ | ✓ | ✓  |
| CIFAR-100 | Early-stopped PGD | ✓ |✓ |  ✓ | ✓ | ✓ | ✓ |
| CIFAR-100 | Spiking-PGD | ✓ | ✓ |  ✓ | ✓ | ✓ | ✓ |
| SVHN | Full PGD | ✓ | ✓ |  ✓ | ✓ | ✓ |  ✓ | 
| SVHN | Early-stopped PGD | ✓ | ✓ |  ✓ | ✓ | ✓ |  ✓ |
| SVHN | Spiking-PGD | ✓ | ✓ |  ✓ | ✓ | ✓ |  ✓ |


parser.add_argument('--eval-checkpoint', type=Path, help='Evaluate saved weights without training.')
parser.add_argument('--eval-eps', type=int, default=8,help='Evaluation perturbation budget in units of 1/255.',)
parser.add_argument('--eval-step-size', type=int, help='PGD evaluation step size in units of 1/255.',)

V2 — PGD-20 Evaluation Step-Size Sweep
| Dataset | Method | Clean accuracy | V2 α = 1/255 | V2 α = 2/255 | V2 α = 4/255 |
|---|---|---:|---:|---:|---:|
| CIFAR-100 | Spiking | 31.25% | 15.38% | 15.28% | 15.20% |
| CIFAR-100 | Early | 47.68% | 16.66% | 16.38% | 16.14% |
| CIFAR-100 | Full | 36.50% | 19.07% | 18.85% | 18.92% |
| SVHN | Spiking | 84.86% | 48.46% | 47.25% | 46.95% |
| SVHN | Early | 93.48% | 42.56% | 39.86% | 39.01% |
| SVHN | Full | 86.57% | 45.18% | 43.48% | 42.97% |



**6 completed baselines · 30 planned variant checks.** Each box represents one alternate setting.

| Dataset | Training method | Training time | Clean accuracy | PGD-20 in run summary | Extra eval 1 | Extra eval 2 |
|---|---|---:|---:|---:|---:|---:|
| CIFAR-100 | Full PGD | 32.95 min | 32.70% | 16.90% | 24.19% | 11.28% |
| CIFAR-100 | Early-stopped PGD | 32.94 min | **48.03%** | **16.97%** | **30.88%** | 8.45% |
| CIFAR-100 | Spiking PGD | 32.95 min | 31.25% | 15.28% | 22.81% | 9.76% |
| SVHN | Full PGD | 49.14 min | 86.57% | 43.48% | 67.57% | 23.41% |
| SVHN | Early-stopped PGD | 49.14 min | **93.48%** | 39.86% | **72.91%** | 17.62% |
| SVHN | Spiking PGD | 49.15 min | 84.86% | **47.25%** | 67.75% | **28.27%** |



For Checkpoint 2, I compared three methods for generating adversarial examples during training: full PGD, early-stopped PGD, and Spiking-PGD. 
I trained ResNet‑18 on CIFAR‑100 and SVHN and compared clean and robust test accuracy. For each dataset, all three methods had the same training-time budget on a single GPU.

I adapted the training and evaluation pipeline for CIFAR‑100 and SVHN, established the matched-time protocol, ran the experiments on my RTX 4060 Laptop GPU, and organized the per-seed results. 
This project builds on the Spiking-PGD method introduced by Hou et al. (2026) and its reference implementation.

Hou, Z., Gao, W., & Liu, X. (2026). Fine-grained iterative adversarial attacks with limited computation budget. In Proceedings of the Fourteenth International Conference on Learning Representations. https://proceedings.iclr.cc/paper_files/paper/2026/hash/79f899cafcfe1f606c00b9c88a04275a-Abstract-Conference.html

Code and run-level results. The training code, per-seed results, and reproducibility notes are in a private repository that I can share by request.
For course review or collaboration, please contact me with your GitHub username and the material you’d like to access.


# PGD training results

Mean accuracies use completed seeds. SD is sample standard deviation in
percentage points and is shown when at least two seeds have finished.
Robust accuracy uses PGD-20 at ε = 8/255.

| Dataset | Method | PGD steps | ρ | Budget (min) | Seeds | Clean mean (%) | Clean SD (pp) | Robust mean (%) | Robust SD (pp) | Mean train time (min) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-100 | Full PGD | 10 | — | 32.94 | 5 | 32.35 | 5.08 | 16.65 | 2.12 | 32.95 |
| CIFAR-100 | Early-stopped PGD | 3 | — | 32.94 | 5 | 46.38 | 2.13 | 16.52 | 0.61 | 38.27 |
| CIFAR-100 | Spiking-PGD | 10 | 0.020 | 32.94 | 5 | 29.39 | 4.05 | 15.16 | 1.59 | 34.49 |
| SVHN | Full PGD | 10 | — | 49.14 | 5 | 85.33 | 2.31 | 45.56 | 2.45 | 49.14 |
| SVHN | Early-stopped PGD | 3 | — | 49.14 | 5 | 92.91 | 0.60 | 39.49 | 1.63 | 49.14 |
| SVHN | Spiking-PGD | 10 | 0.020 | 49.14 | 5 | 86.51 | 0.79 | 44.92 | 1.41 | 49.15 |

## Completed runs by seed

| Dataset | Method | PGD steps | ρ | Budget (min) | Seed | Clean (%) | PGD-20 robust (%) | Train time (min) | Batches |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-100 | Full PGD | 10 | — | 32.94 | 42 | 36.50 | 18.85 | 32.94 | 3,910 |
| CIFAR-100 | Full PGD | 10 | — | 32.94 | 43 | 23.55 | 13.18 | 32.95 | 1,990 |
| CIFAR-100 | Full PGD | 10 | — | 32.94 | 44 | 33.60 | 16.52 | 32.95 | 3,651 |
| CIFAR-100 | Full PGD | 10 | — | 32.94 | 45 | 34.84 | 17.56 | 32.95 | 3,696 |
| CIFAR-100 | Full PGD | 10 | — | 32.94 | 46 | 33.26 | 17.12 | 32.95 | 3,656 |
| CIFAR-100 | Early-stopped PGD | 3 | — | 32.94 | 42 | 47.68 | 16.38 | 32.94 | 9,261 |
| CIFAR-100 | Early-stopped PGD | 3 | — | 32.94 | 43 | 46.97 | 17.44 | 32.94 | 6,904 |
| CIFAR-100 | Early-stopped PGD | 3 | — | 32.94 | 44 | 47.87 | 16.63 | 32.94 | 8,600 |
| CIFAR-100 | Early-stopped PGD | 3 | — | 32.94 | 45 | 46.72 | 15.75 | 32.94 | 7,384 |
| CIFAR-100 | Early-stopped PGD | 3 | — | 32.94 | 46 | 42.68 | 16.42 | 59.58 | 4,488 |
| CIFAR-100 | Spiking-PGD | 10 | 0.020 | 32.94 | 42 | 31.17 | 16.51 | 32.94 | 3,005 |
| CIFAR-100 | Spiking-PGD | 10 | 0.020 | 32.94 | 43 | 31.24 | 15.49 | 32.95 | 3,484 |
| CIFAR-100 | Spiking-PGD | 10 | 0.020 | 32.94 | 44 | 30.03 | 15.08 | 32.94 | 3,098 |
| CIFAR-100 | Spiking-PGD | 10 | 0.020 | 32.94 | 45 | 32.21 | 16.21 | 32.94 | 3,211 |
| CIFAR-100 | Spiking-PGD | 10 | 0.020 | 32.94 | 46 | 22.28 | 12.49 | 40.66 | 2,022 |
| SVHN | Full PGD | 10 | — | 49.14 | 42 | 87.99 | 47.91 | 49.14 | 5,730 |
| SVHN | Full PGD | 10 | — | 49.14 | 43 | 81.94 | 44.30 | 49.14 | 3,806 |
| SVHN | Full PGD | 10 | — | 49.14 | 44 | 86.21 | 46.47 | 49.15 | 5,509 |
| SVHN | Full PGD | 10 | — | 49.14 | 45 | 86.24 | 47.20 | 49.14 | 5,474 |
| SVHN | Full PGD | 10 | — | 49.14 | 46 | 84.25 | 41.90 | 49.15 | 5,911 |
| SVHN | Early-stopped PGD | 3 | — | 49.14 | 42 | 93.31 | 39.34 | 49.14 | 10,937 |
| SVHN | Early-stopped PGD | 3 | — | 49.14 | 43 | 92.36 | 38.14 | 49.14 | 12,379 |
| SVHN | Early-stopped PGD | 3 | — | 49.14 | 44 | 92.88 | 39.14 | 49.14 | 11,431 |
| SVHN | Early-stopped PGD | 3 | — | 49.14 | 45 | 93.70 | 38.55 | 49.14 | 11,475 |
| SVHN | Early-stopped PGD | 3 | — | 49.14 | 46 | 92.31 | 42.28 | 49.14 | 13,601 |
| SVHN | Spiking-PGD | 10 | 0.020 | 49.14 | 42 | 87.36 | 44.84 | 49.14 | 4,093 |
| SVHN | Spiking-PGD | 10 | 0.020 | 49.14 | 43 | 86.37 | 45.60 | 49.15 | 4,467 |
| SVHN | Spiking-PGD | 10 | 0.020 | 49.14 | 44 | 85.49 | 46.66 | 49.15 | 4,483 |
| SVHN | Spiking-PGD | 10 | 0.020 | 49.14 | 45 | 86.09 | 44.68 | 49.14 | 4,300 |
| SVHN | Spiking-PGD | 10 | 0.020 | 49.14 | 46 | 87.23 | 42.83 | 49.15 | 5,069 |


| Dataset | Runs | Budget per run | Total training time |
|---|---:|---:|---:|
| CIFAR‑100 | 15 | 32.94 min | 8 h 14 min |
| SVHN | 15 | 49.14 min | 12 h 17 min |




### Checkpoint 1 · CIFAR-100 · Initial standard-training run

The initial standard-training run reached **40.53% clean test accuracy**
after 10 epochs (seed 42, NVIDIA GeForce RTX 4060 Laptop GPU).
Evaluation used all 10,000 CIFAR-100 test images.

| Training method | Batches trained | Clean accuracy | Robust accuracy |
|---|---:|---:|---:|
| Full PGD‑10 | 3,910 | 36.50% | **18.85%** |
| Early-stopped PGD‑3 | 9,261 | **47.68%** | 16.38% |
| Spiking‑PGD (ρ = 0.02) | 3,005 | 31.17% | 16.51% |
## CIFAR-100 — Full PGD-10 baseline

ResNet-18 with residual shortcuts enabled, trained on CUDA for 10 epochs
(3,910 batches) using seed 42. Training used 10 PGD steps per batch at
ε = 8/255. Robustness was evaluated separately using PGD-20 at the same
perturbation limit.

| Metric | Result |
|---|---:|
| Clean test accuracy | **36.50%** |
| PGD-20 robust test accuracy | **18.85%** |
| Training time | **32.94 min** |
| Whole-run elapsed time, including evaluation | **34.51 min** |

This run is the full PGD reference for the matched-training-time comparison
with early-stopped PGD and Spiking-PGD.
### Full PGD-10 training by epoch

| Epoch | Adversarial train loss | Adversarial train accuracy | Clean test accuracy | Cumulative training time |
|---:|---:|---:|---:|---:|
| 1 | 4.3430 | 5.11% | 11.07% | 3.30 min |
| 2 | 4.0569 | 8.45% | 15.42% | 6.67 min |
| 3 | 3.9213 | 10.46% | 19.15% | 9.93 min |
| 4 | 3.8080 | 12.14% | 21.97% | 13.16 min |
| 5 | 3.7130 | 13.84% | 26.65% | 16.56 min |
| 6 | 3.6185 | 15.25% | 28.12% | 19.94 min |
| 7 | 3.5423 | 16.53% | 29.71% | 23.24 min |
| 8 | 3.4804 | 17.62% | 31.86% | 26.49 min |
| 9 | 3.4254 | 18.69% | 34.39% | 29.73 min |
| 10 | 3.3884 | 19.04% | **36.50%** | **32.94 min** |

Each epoch processed 391 training batches. PGD-20 robust test accuracy was
measured after the final epoch and reached **18.85%** at ε = 8/255.

### CIFAR-100 — Early-stopped PGD-3

ResNet-18 was trained with 3 PGD steps per batch at ε = 8/255, using seed 42.
The run processed 9,261 batches in 32.94 minutes of training. It completed
23 full epochs and 268 of 391 batches in epoch 24. Whole-run time,
including evaluation, was 35.12 minutes.

| Epoch | Adversarial train loss | Adversarial train accuracy | Clean test accuracy | Cumulative training time |
|---:|---:|---:|---:|---:|
| 1 | 4.2590 | 5.67% | 11.20% | 1.35 min |
| 5 | 3.3911 | 18.62% | 30.58% | 6.90 min |
| 10 | 2.9506 | 26.24% | 41.31% | 13.88 min |
| 15 | 2.7599 | 29.76% | 45.01% | 20.75 min |
| 20 | 2.6484 | 31.83% | 46.46% | 27.74 min |
| 24 (partial) | 2.5640 | 33.33% | **47.68%** | **32.94 min** |

PGD-20 robust test accuracy was measured at the end of training and reached
**16.38%** at ε = 8/255. At matched training time, PGD-3 gained 11.18
percentage points in clean accuracy and lost 2.47 points in robust accuracy
relative to full PGD-10.

### Spiking-PGD training by epoch

ResNet-18 was trained with 10 PGD steps per batch, ε = 8/255, and a
spiking threshold of ρ = 0.02. The run completed seven full epochs and
268 of 391 batches in epoch 8.

| Epoch | Adversarial train loss | Adversarial train accuracy | Clean test accuracy | Cumulative training time | Layer recompute fraction |
|---:|---:|---:|---:|---:|---:|
| 1 | 4.3382 | 5.07% | 9.23% | 3.74 min | 37.93% |
| 2 | 4.0796 | 8.01% | 14.19% | 8.10 min | 35.90% |
| 3 | 3.9443 | 9.99% | 18.51% | 12.57 min | 37.10% |
| 4 | 3.8324 | 11.54% | 21.46% | 17.03 min | 36.69% |
| 5 | 3.7417 | 13.10% | 24.56% | 21.47 min | 38.11% |
| 6 | 3.6499 | 14.62% | 26.55% | 25.94 min | 39.53% |
| 7 | 3.5643 | 16.09% | 29.27% | 30.33 min | 40.38% |
| 8 (partial) | 3.5033 | 16.95% | **31.17%** | **32.94 min** | 40.63% |

Final PGD-20 robust test accuracy was **16.51%**. The recompute fraction
tracks how often the instrumented layers recomputed their outputs during
PGD. Despite reusing outputs, this Spiking-PGD run processed **3,005
batches**, compared with **3,910** for full PGD-10 under the same
training-time budget. At ρ = 0.02, layer reuse did not translate into
higher training throughput on this setup.

## SVHN — Full PGD-10 reference run

ResNet-18 was trained for 10 epochs (5,730 batches) with seed 42 and a
learning rate of 0.01. The first 150 batches used clean inputs as a warm-up.
Subsequent batches used 10 PGD steps at ε = 8/255.

| Epoch | Train loss | Train accuracy | Clean test accuracy | Cumulative training time |
|---:|---:|---:|---:|---:|
| 1 | 2.1248 | 24.87% | 56.10% | 3.87 min |
| 2 | 1.8990 | 33.84% | 75.82% | 8.95 min |
| 3 | 1.7148 | 41.96% | 80.60% | 14.21 min |
| 4 | 1.6208 | 45.66% | 82.35% | 19.29 min |
| 5 | 1.5647 | 47.87% | 81.82% | 24.17 min |
| 6 | 1.5224 | 49.55% | 84.68% | 29.24 min |
| 7 | 1.4928 | 50.48% | 87.80% | 34.20 min |
| 8 | 1.4677 | 51.48% | 86.16% | 39.25 min |
| 9 | 1.4506 | 52.11% | 85.11% | 44.15 min |
| 10 | 1.4276 | 52.91% | **87.99%** | **49.14 min** |

Epoch 1 training metrics include both clean warm-up and adversarial batches.
Final **PGD-20 robust test accuracy was 47.91%** at ε = 8/255.
The whole run took **53.49 minutes**.

The measured training time of **49.14 minutes**, including warm-up, sets
the budget for the early-stopped PGD-3 and Spiking-PGD runs on SVHN.
