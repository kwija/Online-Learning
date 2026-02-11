<p align="center">
  <img src="figures/banner.png" alt="Online Learning Control Pipeline" width="700"/>
</p>

<h1 align="center">🎛️ Online Learning for Linear System Stabilization</h1>

<p align="center">
  <em>Adaptive Control via Online Gradient Descent with Frobenius Projection</em>
</p>

<p align="center">
  <strong>Author:</strong> KHOUAJA Ahmed
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?style=flat&logo=python" alt="Python"/>
  <img src="https://img.shields.io/badge/NumPy-Optimized-orange?style=flat&logo=numpy" alt="NumPy"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=flat" alt="License"/>
</p>

---

## 📋 Overview

This project implements and compares **three control strategies** for stabilizing a discrete-time linear dynamical system subject to stochastic perturbations:

1. **No Control** (baseline) — the system drifts freely
2. **Fixed Linear Controller** — `u_t = −K x_t` with a constant gain matrix
3. **Online Gradient Descent (OGD) + Projection** — `u_t = −K_t x_t` where `K_t` is updated online by gradient descent on the instantaneous cost, then projected onto a Frobenius ball `‖K_t‖_F ≤ κ` for stability

### System Model

The system models a simplified **drone stabilization** problem:

$$x_{t+1} = A x_t + B u_t + w_t$$

where `x_t = (p_t, v_t)` is the position-velocity state, `u_t` is the control input, and `w_t` is a perturbation (Gaussian, periodic, or heavy-tail).

**Quadratic cost:**  `c_t = p_t² + 0.5 v_t² + 0.1 u_t²`

### Key Highlights

- 🔄 **Online adaptivity**: The controller learns to stabilize the system without prior knowledge of the optimal gain
- 🛡️ **Projection guarantee**: Frobenius ball constraint prevents numerical divergence
- 📊 **Robustness analysis**: Tested under Gaussian, periodic, and heavy-tail (Student-t) perturbations
- 📈 **Regret analysis**: Formal comparison against the oracle (best constant policy in hindsight)
- 🔬 **Hyperparameter sensitivity**: Grid search over learning rate `η`, noise `σ`, and projection radius `κ`

---

## 📊 Results

### Strategy Comparison

| Strategy | Total Cost | Behavior |
|:---|:---:|:---|
| No Control | 611.6 | System drifts — position diverges |
| Fixed K | ~160 | Stable — requires manual tuning |
| **Online OGD** | **~155** | **Adaptive — learns stabilizing policy online** |

### Regret vs Noise Level

| σ (noise) | Online Cost (mean) | Oracle Cost (mean) | Regret R_T |
|:---:|:---:|:---:|:---:|
| 0.01 | 183.7 | 16.7 | 167.1 |
| 0.10 | 1,599.7 | 77.6 | 1,522.1 |
| 0.50 | 104,322.2 | 1,569.0 | 102,753.3 |

> **Key Insight**: Regret grows quadratically with noise level σ. Under moderate perturbations, the online controller achieves competitive performance, while under extreme noise (heavy-tail), the gap to the oracle increases — highlighting the fundamental cost of adaptivity.

### Ablation: Time-Augmentation Impact

The Frobenius projection is **essential** for stability — without it, `‖K_t‖_F` can grow unbounded, causing numerical divergence.

<p align="center">
  <img src="results/figures/compare_p_t.png" alt="Position Trajectory Comparison" width="500"/>
</p>

<p align="center">
  <img src="results/figures/regret_vs_sigma.png" alt="Regret vs Sigma" width="500"/>
</p>

---

## 🗂️ Repository Structure

```
Online-Learning/
├── README.md                     # This file
├── LICENSE                       # MIT License
├── requirements.txt              # Python dependencies
├── pyproject.toml                # Package config
├── .gitignore
│
├── src/                          # Modular source code
│   ├── __init__.py
│   ├── system.py                 # Linear system dynamics & noise samplers
│   ├── controllers.py            # No-control & fixed-K controllers
│   ├── online_controller.py      # OGD + Frobenius projection controller
│   ├── losses.py                 # Quadratic cost functions
│   ├── projection.py             # Frobenius ball projection utility
│   ├── experiments.py            # Experiment runner & oracle search
│   └── plotting.py               # Plotting utilities
│
├── scripts/                      # Executable experiment scripts
│   ├── run_grid.py               # Hyperparameter grid search
│   ├── make_plots_best.py        # Generate publication figures
│   └── smoke_test_step1.py       # Quick sanity check
│
├── notebooks/                    # Jupyter notebook
│   └── 01_report.ipynb           # Full experiment report
│
├── results/                      # Pre-computed results
│   ├── figures/                  # Generated plots
│   └── tables/                   # CSV result tables
│
├── docs/                         # Academic report
│   └── Rapport_Online_Learning_KHOUAJA_Ahmed.pdf
│
└── figures/                      # README assets
    └── banner.png
```

---

## 🔧 Installation

```bash
# Clone the repository
git clone https://github.com/kwija/Online-Learning.git
cd Online-Learning

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

# Install the package in development mode
pip install -e .
```

---

## 🚀 Usage

### Run the Full Notebook

```bash
jupyter notebook notebooks/01_report.ipynb
```

### Run Experiments from Scripts

```bash
# Quick smoke test
python scripts/smoke_test_step1.py

# Hyperparameter grid search (η, σ, κ)
python scripts/run_grid.py

# Generate publication figures
python scripts/make_plots_best.py
```

### Using the API Directly

```python
import numpy as np
from src.system import rollout, NoiseConfig
from src.controllers import no_control, FixedKController
from src.online_controller import OnlineKController
from src.losses import drone_cost

# System matrices (drone model)
dt = 0.1
A = np.array([[1.0, dt], [0.0, 1.0]])
B = np.array([[0.0], [dt]])
x0 = np.array([1.0, 0.0])
cost_fn = drone_cost()

# Online controller with OGD + projection
ctrl = OnlineKController(
    K0=np.zeros((1, 2)),
    eta=0.05, kappa=1.0,
    A=A, B=B,
    Q=cost_fn.Q, R=cost_fn.R,
)

# Simulate with Gaussian noise
noise = NoiseConfig(kind="gaussian", sigma=0.1, seed=42)
xs, us = rollout(A, B, x0, ctrl, T=500, noise=noise)
costs = cost_fn.trajectory_cost(xs, us)
print(f"Total cost: {costs.sum():.2f}")
```

---

## 🧪 Methodology

### Control Strategies

| Strategy | Formula | Properties |
|:---|:---:|:---|
| No control | `u_t = 0` | Baseline — system drifts |
| Fixed K | `u_t = −K x_t` | Stabilizing (if K well-chosen) |
| Online OGD | `K_{t+1} = Π_K(K_t − η ∇_K c_t)` | Adaptive, stability via projection |

### Evaluation Protocol

- **Perturbation types**: Gaussian (stationary), Periodic (non-stationary), Heavy-tail / Student-t (extreme events)
- **Oracle**: Best constant K* found via random search in the Frobenius ball, evaluated by Monte Carlo
- **Regret**: `R_T = Σ_t (c_t^online − c_t(K*))` — cumulative excess cost vs. oracle
- **Sensitivity**: Grid search over `η ∈ {0.01, 0.05, 0.1}`, `σ ∈ {0.0, 0.01, 0.05}`, `κ ∈ {0.05, 0.1, 0.5}`

---

## 📄 Report

The full academic report (in French) is available in [`docs/Rapport_Online_Learning_KHOUAJA_Ahmed.pdf`](docs/Rapport_Online_Learning_KHOUAJA_Ahmed.pdf).

---

## 📜 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

<p align="center">
  <em>Built with ❤️ by KHOUAJA Ahmed</em>
</p>
