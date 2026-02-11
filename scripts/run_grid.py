import os
from itertools import product
import numpy as np
import pandas as pd

from src.system import NoiseConfig
from src.losses import drone_cost, QuadraticCost
from src.online_controller import OnlineKController
from src.experiments import rollout_with_online_update


def ensure_dirs():
    os.makedirs("results/tables", exist_ok=True)
    os.makedirs("results/figures", exist_ok=True)


def make_drone_dynamics(dt=0.1):
    A = np.array([[1.0, dt],
                  [0.0, 1.0]])
    B = np.array([[0.0],
                  [dt]])
    return A, B


def run_one(seed: int, eta: float, sigma: float, r: float, kappa: float = 1.0, u_max: float = 5.0, T: int = 200):
    # System
    A, B = make_drone_dynamics(dt=0.1)
    x0 = np.array([1.0, 0.0])

    # Cost with variable R
    Q = np.array([[1.0, 0.0],
                  [0.0, 0.5]], dtype=float)
    R = np.array([[r]], dtype=float)
    cost_fn = QuadraticCost(Q=Q, R=R)

    # Noise
    noise = NoiseConfig(kind="gaussian", sigma=sigma, seed=seed)

    # Init K0
    rng = np.random.default_rng(seed)
    K0 = 0.01 * rng.normal(size=(1, 2))

    ctrl = OnlineKController(
        K0=K0, eta=eta,
        A=A, B=B,
        Q=cost_fn.Q, R=cost_fn.R,
        kappa=kappa,
        u_max=u_max,
    )

    xs, us, kn = rollout_with_online_update(A, B, x0, ctrl, T, noise=noise)
    costs = cost_fn.trajectory_cost(xs, us)

    row = {
        "seed": seed,
        "eta": eta,
        "sigma": sigma,
        "r": r,
        "kappa": kappa,
        "u_max": u_max,
        "T": T,
        "cost_total": float(costs.sum()),
        "pT": float(xs[-1, 0]),
        "max_abs_p": float(np.max(np.abs(xs[:, 0]))),
        "mean_abs_u": float(np.mean(np.abs(us))),
        "max_abs_u": float(np.max(np.abs(us))),
        "Knorm_T": float(kn[-1]),
        "Knorm_max": float(np.max(kn)),
    }
    return row


def main():
    ensure_dirs()

    # Grid (simple + suffisante)
    seeds = [0, 1, 2]
    etas = [0.01, 0.05, 0.1]
    sigmas = [0.0, 0.01, 0.05]
    rs = [0.05, 0.1, 0.5]

    rows = []
    for seed, eta, sigma, r in product(seeds, etas, sigmas, rs):
        rows.append(run_one(seed=seed, eta=eta, sigma=sigma, r=r))

    df = pd.DataFrame(rows)
    out_csv = "results/tables/grid_results.csv"
    df.to_csv(out_csv, index=False)
    print("Saved:", out_csv)

    # Simple summary (mean over seeds)
    summary = (
        df.groupby(["eta", "sigma", "r"], as_index=False)
          .agg(cost_mean=("cost_total", "mean"),
               cost_std=("cost_total", "std"),
               pT_mean=("pT", "mean"),
               max_abs_p_mean=("max_abs_p", "mean"),
               Knorm_max_mean=("Knorm_max", "mean"),
               max_abs_u_mean=("max_abs_u", "mean"))
          .sort_values("cost_mean", ascending=True)
    )
    out_sum = "results/tables/grid_summary.csv"
    summary.to_csv(out_sum, index=False)
    print("Saved:", out_sum)
    print(summary.head(10))


if __name__ == "__main__":
    main()
