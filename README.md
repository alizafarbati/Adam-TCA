# Adam-TCA: Curvature-Aware Adam Optimizer

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue?style=flat&logo=python" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-1.10%2B-EE6842?style=flat&logo=pytorch" alt="PyTorch" />
  <img src="https://img.shields.io/badge/License-Apache%202.0-green?style=flat" alt="License" />
  <a href="https://github.com/alizafarbati/Adam-TCA/actions/workflows/python-tests.yml"><img src="https://github.com/alizafarbati/Adam-TCA/actions/workflows/python-tests.yml/badge.svg" alt="Tests" /></a>
</p>

<p align="center">
  <em>A PyTorch optimizer that modulates the Adam step size using gradient&ndash;momentum cosine similarity and gradient-variance curvature signals.</em>
</p>

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [How It Works](#how-it-works)
- [Architecture](#architecture)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage Examples](#usage-examples)
- [API Reference](#api-reference)
- [Curvature Modes](#curvature-modes)
- [Project Structure](#project-structure)
- [Running the Examples](#running-the-examples)
- [Running the Tests](#running-the-tests)
- [Performance Notes](#performance-notes)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)
- [License](#license)
- [Contributing](#contributing)

---

## Overview

**Adam-TCA** (Adam with *Tangential Curvature Adjustment*) is a single-file PyTorch optimizer that extends Adam with a **curvature-aware step-size modulator**.

It computes a geometric signal &mdash; the cosine similarity between the current gradient and the running momentum estimate, and optionally the variance of recent gradients &mdash; and uses that signal as a cheap proxy for local curvature. The signal is mapped to a scalar `alpha` in `[0, 1]` that scales Adam's step size:

- **High alignment** (gradient keeps pointing the same way, `cos ≈ 1`, `alpha ≈ 1`): the step is taken at (near) full Adam strength. This is the low-curvature, well-conditioned regime where large steps are productive.
- **Low or negative alignment** (the landscape is turning, `cos ≈ 0` or `cos < 0`, `alpha → 0`): the step is attenuated. This is the high-curvature / valley / near-optimum regime where large steps cause oscillation or overshoot.

> **Note on the term "modulation".** Because `alpha ∈ [0, 1]`, Adam-TCA *attenuates* the effective learning rate; it never exceeds the configured `lr`. With `curvature_mode="cosine"` and perfectly aligned gradients the update reduces to plain Adam. This is intentional: the optimizer is designed as a drop-in Adam with stability damping, not as a lr-inflation scheme.

---

## Features

| Feature | Description |
|:--------|:------------|
| **3 Curvature Modes** | `cosine` (gradient/momentum alignment), `variance` (gradient variance over a window), `hybrid` (mean of both) |
| **Gradient Clipping** | Clip by global norm (`grad_clip_norm`) and/or by value (`grad_clip_value`), applied to dense gradients before the update |
| **Linear LR Warmup** | Ramps `lr` from `0` to the configured value over `warmup_steps` |
| **NaN/Inf Handling** | Zero-out corrupt gradients by default, or skip the parameter entirely with `skip_nan=True` |
| **Curvature Introspection** | Per-parameter `get_curvature(param)` and model-wide `get_global_curvature()` statistics |
| **Effective LR Query** | `get_learning_rate()` returns the warmup-adjusted LR for a parameter group |
| **Parameter Groups** | Every option is a per-group default, so different layers can use different curvature settings |
| **Drop-in Compatible** | Same constructor shape and `step()`/`zero_grad()` semantics as `torch.optim.Adam` |
| **Stateless Dependencies** | No dependencies beyond PyTorch itself |

---

## How It Works

### The Adam base

Adam-TCA maintains the standard Adam state per parameter:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \qquad
v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$$

### The curvature signal

The cosine similarity between the current gradient and the momentum estimate:

$$\cos\theta_t = \frac{g_t \cdot m_t}{\lVert g_t \rVert \, \lVert m_t \rVert},
\qquad \alpha_t = \frac{1 + \cos\theta_t}{2}$$

`alpha` therefore lives in `[0, 1]`: `1` for perfectly aligned gradients, `0.5` for orthogonal, `0` for perfectly opposed.

### The update

$$\theta_{t+1} = \theta_t - \underbrace{\eta \cdot \frac{1}{1-\beta_1^t} \cdot \alpha_t \cdot w_t}_{\text{modulated step size}} \cdot
\frac{m_t}{\sqrt{v_t}/(\sqrt{1-\beta_2^t}) + \epsilon}$$

where `w_t` is the warmup factor (`t / warmup_steps` while `t < warmup_steps`, else `1`).

---

## Architecture

```
                        ┌──────────────────────────────────────────┐
   loss.backward()  ──► │  p.grad                                  │
                        └───────────────┬──────────────────────────┘
                                        │
                        ┌───────────────▼──────────────────────────┐
                        │ 1. Gradient clipping (norm and/or value) │
                        │ 2. NaN / Inf detection (zero or skip)    │
                        └───────────────┬──────────────────────────┘
                                        │
                        ┌───────────────▼──────────────────────────┐
                        │ 3. Adam moments: exp_avg, exp_avg_sq     │
                        │    + bias correction, warmup factor      │
                        └───────────────┬──────────────────────────┘
                                        │
                        ┌───────────────▼──────────────────────────┐
                        │ 4. Curvature: cos(g, m)  [+ var(history)]│
                        │    cosine | variance | hybrid  -> alpha  │
                        └───────────────┬──────────────────────────┘
                                        │
                        ┌───────────────▼──────────────────────────┐
                        │ 5. p -= step_size * alpha * m/(sqrt(v)+e)│
                        └──────────────────────────────────────────┘
```

Only the scalar modulation of step 4 differs from Adam. All Adam bookkeeping, bias correction, and weight decay remain unchanged.

---

## Requirements

| Component | Requirement |
|:----------|:------------|
| Python | 3.8+ (CI matrix covers 3.8&ndash;3.12) |
| PyTorch | 1.10+ (the optimizer API used has been stable since 1.10; `requirements.txt` and CI track current releases) |
| Testing | `pytest`, `pytest-cov` (dev extra) |

No CUDA is required. CPU-only PyTorch works, and the test suite skips GPU-only checks when fewer than two GPUs are present.

---

## Installation

### From source (recommended)

```bash
git clone https://github.com/alizafarbati/Adam-TCA.git
cd Adam-TCA
pip install -e .
```

### Editable install with dev tooling

```bash
pip install -e ".[dev]"
```

### CPU-only PyTorch (small download, no CUDA)

```bash
pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e .
```

### Import without installing

Because the optimizer is a single module, dropping `adam_tca.py` next to your code is enough:

```python
from adam_tca import AdamTCA
```

---

## Quick Start

```python
import torch
import torch.nn as nn
from adam_tca import AdamTCA

model = nn.Linear(10, 2)

optimizer = AdamTCA(
    model.parameters(),
    lr=1e-3,
    betas=(0.9, 0.999),
    curvature_mode="cosine",   # "cosine" | "variance" | "hybrid"
    curvature_window=100,      # history length for variance modes
    grad_clip_norm=0.0,        # 0 = disabled
    grad_clip_value=0.0,       # 0 = disabled
    warmup_steps=0,            # 0 = disabled
    skip_nan=False,            # False = zero-out corrupt grads, True = skip param
)

for data, target in dataloader:
    optimizer.zero_grad()
    loss = criterion(model(data), target)
    loss.backward()
    optimizer.step()

    # Optional introspection
    alpha = optimizer.get_global_curvature()["curvature_alpha"]
    eff_lr = optimizer.get_learning_rate()
```

---

## Usage Examples

### 1. Minimising a scalar function

```python
import torch
from adam_tca import AdamTCA

x = torch.tensor([0.0], requires_grad=True)
opt = AdamTCA([x], lr=0.5)

for _ in range(30):
    opt.zero_grad()
    loss = (x - 3.0) ** 2 + 5.0
    loss.backward()
    opt.step()

print(x.item())                      # ~2.99
print(opt.get_curvature(x))          # cosine_similarity, curvature_alpha, norms...
```

### 2. Per-layer optimiser settings

```python
optimizer = AdamTCA([
    {"params": model.features.parameters(),    "lr": 0.01,  "curvature_mode": "cosine"},
    {"params": model.classifier.parameters(),  "lr": 0.001, "curvature_mode": "hybrid",
     "curvature_window": 50},
])
```

### 3. Stability preset for noisy gradients

```python
optimizer = AdamTCA(
    model.parameters(),
    lr=1e-3,
    curvature_mode="hybrid",
    curvature_window=50,
    grad_clip_norm=1.0,
    warmup_steps=500,
    skip_nan=True,
)
```

### 4. Migrating from Adam

```python
# Before
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# After
from adam_tca import AdamTCA
optimizer = AdamTCA(model.parameters(), lr=1e-3)
```

Training loops, LR schedulers that read `param_groups`, and `state_dict()` checkpoint round-trips keep working unchanged.

---

## API Reference

### `AdamTCA(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, curvature_window=100, curvature_mode='cosine', grad_clip_norm=0, grad_clip_value=0, warmup_steps=0, skip_nan=False)`

| Argument | Type | Default | Description |
|:---------|:-----|:--------|:------------|
| `params` | `iterable` | required | Parameters or parameter-group dicts. An empty iterable raises `ValueError`. |
| `lr` | `float` | `1e-3` | Base learning rate. |
| `betas` | `Tuple[float, float]` | `(0.9, 0.999)` | Decay rates for the first and second moment estimates. |
| `eps` | `float` | `1e-8` | Numerical-stability term in the denominator. |
| `weight_decay` | `float` | `0` | L2 penalty added to the gradient. |
| `curvature_window` | `int` | `100` | Number of recent gradients retained for `variance` / `hybrid` modes. Must be `>= 1`. |
| `curvature_mode` | `str` | `'cosine'` | `'cosine'`, `'variance'`, or `'hybrid'`. |
| `grad_clip_norm` | `float` | `0` | Max gradient L2 norm; `0` disables. |
| `grad_clip_value` | `float` | `0` | Max absolute gradient value; `0` disables. |
| `warmup_steps` | `int` | `0` | Linear warmup length; `0` disables. |
| `skip_nan` | `bool` | `False` | `True` = skip parameters whose gradient contains NaN/Inf; `False` = replace NaN/Inf with zeros and continue. |

Invalid arguments raise `ValueError` with a specific message (learning rate, epsilon, betas, weight decay, curvature window, curvature mode, clipping bounds, warmup steps).

#### Methods

| Method | Returns | Description |
|:-------|:--------|:------------|
| `step(closure=None)` | `Optional[float]` | Performs one optimisation step; returns the closure loss if a closure is supplied. |
| `zero_grad(set_to_none=False)` | `None` | Clears gradients of all optimised parameters (inherited from `Optimizer`). |
| `get_curvature(param)` | `Dict[str, float]` | Curvature statistics for a single parameter tensor. |
| `get_global_curvature()` | `Dict[str, float]` | Mean of each curvature statistic across all parameters with state. |
| `get_learning_rate(group_index=0)` | `float` | Warmup-adjusted LR for a parameter group. |

#### `get_curvature(param)` keys

| Key | Range | Meaning |
|:----|:------|:--------|
| `cosine_similarity` | `[-1, 1]` | Cosine similarity between current gradient and momentum. |
| `curvature_alpha` | `[0, 1]` | Step-size modulator derived from the curvature signal. |
| `gradient_norm` | `>= 0` | L2 norm of the current gradient. |
| `momentum_norm` | `>= 0` | L2 norm of the momentum estimate. |
| `history_length` | `>= 0` | Gradients currently held in the curvature window. |
| `gradient_variance` | `>= 0` | Mean per-dimension variance of the retained gradients (`0` when fewer than two are stored). |

Before the first step, `get_curvature()` returns neutral values (`cosine_similarity = 0.0`, `curvature_alpha = 0.5`) so metrics code never has to special-case warm-up.

---

## Curvature Modes

### `cosine` (default)

$$\alpha_t = \frac{1 + \cos(g_t, m_t)}{2}$$

Uses no history buffer, so memory overhead is zero beyond Adam's own state. Recommended default.

### `variance`

$$\alpha_t = 1 - \frac{\sigma^2}{\sigma^2 + 1 + \epsilon}$$

where `sigma^2` is the mean per-dimension variance of the last `curvature_window` gradients. High gradient variance (noisy or rapidly changing landscape) shrinks the step; tiny variance keeps it near `1`. Requires `curvature_window >= 2` samples before it becomes informative; until then the signal is neutral (`1.0`).

Trade-off: retains `curvature_window` flattened gradient copies per parameter. On large models use a small window or `cosine` mode.

### `hybrid`

$$\alpha_t^{\text{hybrid}} = \tfrac{1}{2}\alpha_t^{\text{cosine}} + \tfrac{1}{2}\alpha_t^{\text{variance}}$$

Damps on either signal. Good compromise when gradients are both noisy and directionally unstable.

---

## Project Structure

```
Adam-TCA/
├── adam_tca.py                    # Optimizer implementation (single module, ~460 lines)
├── setup.py                       # Packaging metadata
├── requirements.txt               # Runtime dependency (torch)
├── README.md                      # This file
├── LICENSE                        # Apache License 2.0
├── SECURITY.md                    # Vulnerability disclosure policy
├── CONTRIBUTING.md                # Contribution guidelines
├── .github/
│   ├── CODEOWNERS
│   ├── dependabot.yml
│   ├── SECURITY.md                # GitHub security policy
│   └── workflows/
│       ├── python-tests.yml       # pytest on 3 OS × Python 3.8-3.12 + coverage
│       └── cross-platform-ci.yml  # Polyglot sanity CI (Python/Node/Go/Rust)
├── examples/
│   ├── __init__.py
│   └── basic_usage.py             # 6 runnable demos
└── tests/
    ├── __init__.py
    └── test_optimizer.py          # 73 tests across 14 test classes
```

---

## Running the Examples

`examples/basic_usage.py` bootstraps `sys.path`, so both invocations work:

```bash
# As a script (from the repository root)
python examples/basic_usage.py

# As a module
python -m examples.basic_usage
```

The six demos cover: scalar quadratic minimisation, linear regression across all three curvature modes, a small CNN on synthetic image data, warmup + gradient clipping, per-layer parameter groups, and an Adam vs Adam-TCA timing/loss comparison.

Sample output (CPU, one core):

```
DEMO 6: Adam vs Adam-TCA quick comparison
  Adam (PyTorch)        Final loss: 1.391816  Time: 0.136s
  Adam-TCA (cosine)     Final loss: 1.392759  Time: 0.188s
  Adam-TCA (hybrid)     Final loss: 1.515273  Time: 0.210s
```

---

## Running the Tests

```bash
pip install -e ".[dev]"
pytest tests/ -v --cov=adam_tca --cov-report=term-missing
```

Current suite: **73 tests**, of which 72 run everywhere and 1 (`TestMultiGPU::test_data_parallel`) skips unless two or more CUDA devices are visible. On a CPU-only machine:

```
72 passed, 1 skipped
```

Coverage groups:

| Group | What it verifies |
|:------|:-----------------|
| Creation | Defaults, every custom argument, parameter groups, `repr`, `state_dict` round-trip |
| Validation | Negative/invalid `lr`, `eps`, `betas`, `weight_decay`, `curvature_window`, `curvature_mode`, clipping, warmup |
| Step | Parameter updates, no-grad no-op, `zero_grad`, closures, all curvature modes |
| Convergence | Loss decrease on MLP/linear/CNN tasks, parity with Adam within 2× |
| Curvature | Per-parameter and global stats, pre-step neutrality, alpha variation over training |
| Numerical stability | NaN/Inf gradients in zero-out and skip modes, mixed valid/invalid parameters |
| Clipping | Norm, value, both enabled, and disabled |
| Warmup | Disabled, monotonic increase, convergence under warmup |
| Weight decay | Effect relative to `weight_decay=0` |
| Parameter groups | Per-group `lr`, `curvature_window`, `curvature_mode`, clipping and warmup |
| Edge cases | Large models, empty parameter lists, sparse gradients, state round-trip |
| Layers | Conv2d, Embedding, LSTM parameter sets |
| Reproducibility | Identical results under a fixed seed |
| Multi-GPU | `DataParallel` wrapper (skipped without 2+ GPUs) |

CI (`.github/workflows/python-tests.yml`) runs the suite on Ubuntu, Windows, and macOS across Python 3.8&ndash;3.12 and uploads coverage to Codecov.

---

## Performance Notes

- **`cosine` mode adds no memory**: one dot product and two norms per parameter per step.
- **`variance`/`hybrid` keep a history buffer**: `curvature_window` flattened copies per parameter. Halving the window halves that overhead. The buffer lives on the parameter's own device, so there is no host/device transfer.
- **Overhead measured locally** (CPU, `examples/basic_usage.py` demo 6): cosine mode was ~1.4× the wall time of `torch.optim.Adam` on a 20-feature linear-regression fit; hybrid mode ~1.5×. This is the cost of the extra reductions per step, not of any hidden data movement.
- **Sparse gradients** bypass clipping and curvature history (the code path is dense-only); use a dense embedding if you need modulation.

---

## Troubleshooting

| Symptom | Cause | Fix |
|:--------|:------|:----|
| `ModuleNotFoundError: No module named 'adam_tca'` when running the example | The package is not installed and the repo root is not on `sys.path` | Run from the repository root (`python examples/basic_usage.py` bootstraps the path), or `pip install -e .` |
| `ValueError: empty parameter list` | `model.parameters()` was empty (e.g. a model with no trainable tensors) | Check the model actually owns parameters, or pass explicit tensors |
| `ValueError: curvature_mode must be 'cosine', ...` | Typo in `curvature_mode` | Use exactly `cosine`, `variance`, or `hybrid` |
| Warmup never reaches full `lr` | `warmup_steps` is larger than the number of steps you run | Reduce `warmup_steps` or train longer |
| `curvature_alpha` stuck at `0.5` | Read before the first `step()`, or gradients are all zero | Call `get_curvature()` after at least one `optimizer.step()` |
| Parameters become NaN after a bad batch | NaN/Inf reached the moments | Pass `skip_nan=True` (skips the parameter) or leave the default zero-out behaviour; add `grad_clip_norm` |
| `RuntimeError` on a sparse embedding gradient | Curvature/clipping paths are dense-only | Set `sparse=False` on `nn.Embedding`, or keep the default optimizer for that layer |
| Loss plateaus higher than Adam | Strong attenuation in high-curvature regions | Raise `lr`, or switch to `curvature_mode="cosine"` with a larger `curvature_window` |

---

## Citation

```bibtex
@software{adam_tca_2025,
  author = {Ali Zafar},
  title  = {Adam-TCA: Curvature-Aware Adam Optimizer with Learning Rate Modulation},
  year   = {2025},
  url    = {https://github.com/alizafarbati/Adam-TCA}
}
```

---

## License

Apache License 2.0 &mdash; see [LICENSE](LICENSE).

---

## Contributing

1. Fork the repository and create a branch: `git checkout -b feature/my-change`
2. Add or update tests so `pytest tests/ -q` stays green (73 tests today).
3. Use [Conventional Commits](https://www.conventionalcommits.org/): `feat:`, `fix:`, `test:`, `docs:`.
4. Open a pull request describing the behaviour change and the evidence (test output, benchmark numbers).

See [CONTRIBUTING.md](CONTRIBUTING.md) for details. Security issues: see [SECURITY.md](SECURITY.md).

---

<p align="center">
  <em>Damped, geometry-aware optimisation for deep learning</em>
</p>
