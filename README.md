# Conditional WGAN on CIFAR-10

A PyTorch implementation of a Conditional Wasserstein GAN (cWGAN) trained on CIFAR-10,
with support for both Gradient Penalty (WGAN-GP) and Weight Clipping regularization.
Built for an ML lab experiment on an Apple M5 MacBook Air using the MPS backend.

---

## Project Structure

```
wgan-cifar/
├── src/
│   ├── config.py          # Hyperparameters and path config
│   ├── data.py            # CIFAR-10 dataloader setup
│   ├── models.py          # Generator and Critic architectures
│   ├── utils.py           # Checkpoint save/load, logging helpers
│   ├── train.py           # Main training loop (GP and clip modes)
│   ├── evolve.py          # Latent-space genetic algorithm
│   └── score.py           # Critic-based anomaly scoring
├── app/
│   └── streamlit_app.py   # Frontend UI (4 tabs)
├── checkpoints/           # Saved .pt model files (gitignored)
├── logs/                  # Training loss logs as CSV (gitignored)
├── outputs/               # Generated image grids (gitignored)
├── plot_training.py       # Standalone script to plot loss curves
├── .gitignore
└── README.md
```


---

## Architecture

### Generator
- Input: noise vector `z` (latent dim=128) + class embedding (10 classes)
- Class conditioning via learned embedding concatenated to `z`
- Upsampling through transposed convolutions → 3×32×32 RGB output
- BatchNorm + ReLU activations, Tanh output

### Critic (Discriminator)
- Input: 3×32×32 image + class embedding (projected and added spatially)
- Strided convolutions → scalar score (no sigmoid — WGAN outputs raw logits)
- LayerNorm (or no norm) — BatchNorm is incompatible with WGAN-GP
- Linear output, no activation

### Conditioning
Both the generator and critic receive the class label as a learned embedding.
This makes the model a **conditional WGAN** — it can be directed to generate
or evaluate a specific CIFAR-10 class.

---

## Regularization Modes

Switch between modes using `--mode` flag or the Train tab dropdown.

### Gradient Penalty (`--mode gp`)
Implements WGAN-GP (Gulrajani et al., 2017). Penalizes the norm of the critic's
gradient at interpolated points between real and generated samples:

GP = λ · E[(‖∇D(x̂)‖₂ - 1)²]


Default `λ=10`. Preferred mode — more stable training, no weight constraints.

### Weight Clipping (`--mode clip`)
Implements the original WGAN (Arjovsky et al., 2017). After each critic update,
all critic weights are hard-clamped to `[-c, c]` (default `c=0.01`).
Simpler but prone to vanishing gradients and capacity underuse.

---

## Eccentric Features

### 1. Latent-Space Genetic Algorithm (`src/evolve.py`)
Treats latent vectors as chromosomes and evolves them using:
- **Selection**: top-k by critic score
- **Crossover**: interpolation or uniform crossover between parent pairs
- **Mutation**: additive Gaussian noise scaled by mutation rate σ

Goal: breed latent vectors that the critic scores as maximally real for a given class.
Accessible via the **Evolve tab** in the Streamlit app.

### 2. Class-Conditional Latent Arithmetic
Fixed latent vector `z` + swapped class embedding → same "identity" across classes.
Enables operations like `z_cat + embed(dog) - embed(cat)` for semantic interpolation.
Accessible via the **Generate tab** with class selector.

### 3. Critic as Anomaly Detector (`src/score.py`)
The trained critic assigns a Wasserstein score to any input image.
Images that score low (critic thinks they're fake) are flagged as anomalous.
Supports uploading arbitrary images via the **Score tab**.

---

## Streamlit Frontend

Launch with:

```bash
# Always use this — avoids system Python picking up wrong torch
python -m streamlit run app/streamlit_app.py
```

### Tab Overview

| Tab | Purpose |
|-----|---------|
| **Train** | Configure and launch training; streams live loss metrics |
| **Generate** | Load a checkpoint, select a class, generate image grids |
| **Evolve** | Run the latent GA to breed high-scoring images |
| **Score** | Upload images and get critic anomaly scores |

> The class dropdown exists because this is a conditional model — the generator and critic both require a class label input. Selecting a class tells the generator which of the 10 CIFAR-10 categories to produce.

---

## Setup

### Requirements
- Python 3.10+
- PyTorch with MPS support (Apple Silicon) or CUDA
- See `requirements.txt` for full dependency list

### Installation

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Quick Start

**Train (GP mode — recommended):**
```bash
python -m src.train --mode gp --epochs 50
```

**Train (Weight clipping mode):**
```bash
python -m src.train --mode clip --epochs 50
```

**Generate:**
```bash
python -m src.generate --checkpoint checkpoints/epoch_40.pt --class 3 --n 16
```

**Plot training curves:**
```bash
python plot_training.py --log logs/train_log.csv
```

---

## Training Status

### Run 1: GP Mode, 50 Epochs ✓ **COMPLETED**

**Hardware & Dataset:**
- Device: Apple M5 MPS backend
- Dataset: CIFAR-10 (50,000 training images, 781 batches/epoch)
- Runtime: ~3–3.5 min/epoch (epoch 41 anomaly: 18 min due to MPS thermal throttle)

**Loss Observations:**
- **Epochs 1–20:** W distances in reasonable range, signs of early learning
- **Epochs 20–40:** Oscillation with sign flips — critic-generator chasing
- **Epoch 41:** MPS thermal/memory event caused severe slowdown and loss spike
- **Epochs 43–50:** Critic divergence (W reaching ±500), loss_g in the thousands

**Best Checkpoints (by W stability):**

| Checkpoint | W | Notes |
|------------|---|-------|
| `epoch_32.pt` | -4.61 | Most stable window in second half |
| `epoch_40.pt` | -25.6 | Last save before epoch 41 crash |
| `epoch_24.pt` | -0.109 | Closest to 0 but surrounded by instability |

**Likely Causes of Divergence:**
- Learning rate possibly too high → critic/generator oscillation
- λ value — verify it's set to 10
- MPS epoch 41 event may have corrupted optimizer state for subsequent epochs

---

## What's Left

### Training
- [ ] Clip mode run — 50 epochs with `--mode clip`, compare against GP run
- [ ] Hyperparameter tuning — try TTUR (gen LR 1e-4, critic LR 4e-4), n_critic=5
- [ ] Stabilized GP rerun — with confirmed λ=10 and clipped gradient norms
- [ ] FID evaluation — quantitative image quality metric

### Features
- [ ] Latent arithmetic demo (swap class embeddings on fixed z)
- [ ] Evolve tab end-to-end test with a converged checkpoint
- [ ] Score tab: batch scoring + histogram visualization
- [ ] Checkpoint browser in Generate tab (auto-detect available .pt files)

### Infrastructure
- [ ] Pin versions in `requirements.txt`
- [ ] Argument parser polish (`--resume`, `--save-every` flags)
- [ ] Loss curve auto-save to CSV during training (currently manual?)
- [ ] MPS memory management: periodic `torch.mps.empty_cache()` calls

---

## References

- Arjovsky et al. (2017) — [Wasserstein GAN](https://arxiv.org/abs/1701.07875)
- Gulrajani et al. (2017) — [Improved Training of WGANs](https://arxiv.org/abs/1704.00028)
- Mirza & Osindero (2014) — [Conditional GAN](https://arxiv.org/abs/1411.1784)
- [CIFAR-10 Dataset](https://www.cs.toronto.edu/~kriz/cifar.html) — Krizhevsky, 2009

---

