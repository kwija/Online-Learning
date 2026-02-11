import os
import numpy as np
import matplotlib.pyplot as plt

from src.system import NoiseConfig
from src.losses import QuadraticCost
from src.system import rollout
from src.online_controller import OnlineKController
from src.experiments import rollout_with_online_update


def ensure_dirs():
    os.makedirs("results/figures", exist_ok=True)


def make_drone_dynamics(dt=0.1):
    A = np.array([[1.0, dt],
                  [0.0, 1.0]])
    B = np.array([[0.0],
                  [dt]])
    return A, B


def main():
    ensure_dirs()

    # Common setup
    A, B = make_drone_dynamics(dt=0.1)
    x0 = np.array([1.0, 0.0])
    T = 200

    Q = np.array([[1.0, 0.0],
                  [0.0, 0.5]], dtype=float)

    # BEST (from grid)
    eta = 0.05
    sigma = 0.01
    r = 0.05

    R = np.array([[r]], dtype=float)
    cost_fn = QuadraticCost(Q=Q, R=R)
    noise = NoiseConfig(kind="gaussian", sigma=sigma, seed=0)

    # 1) No control
    def u_zero(_t, _x):
        return np.array([0.0])

    xs0, us0 = rollout(A, B, x0, u_zero, T, noise=noise)
    c0 = cost_fn.trajectory_cost(xs0, us0)

    # 2) Fixed K (use your previous stabilizing K if you have one)
    # Simple default (works reasonably): K = [[0.2, 0.8]]
    K_fixed = np.array([[0.2, 0.8]])

    def u_fixed(_t, x):
        x = np.asarray(x, dtype=float).reshape(-1)
        return -(K_fixed @ x)

    xsF, usF = rollout(A, B, x0, u_fixed, T, noise=noise)
    cF = cost_fn.trajectory_cost(xsF, usF)

    # 3) Online best
    rng = np.random.default_rng(0)
    K0 = 0.01 * rng.normal(size=(1, 2))

    online_ctrl = OnlineKController(
        K0=K0, eta=eta,
        A=A, B=B,
        Q=cost_fn.Q, R=cost_fn.R,
        kappa=1.0,
        u_max=5.0,
    )
    xsO, usO, kn = rollout_with_online_update(A, B, x0, online_ctrl, T, noise=noise)
    cO = cost_fn.trajectory_cost(xsO, usO)

    # Plot 1: trajectories p_t
    t = np.arange(T + 1)
    plt.figure()
    plt.plot(t, xs0[:, 0], label="no control: p_t")
    plt.plot(t, xsF[:, 0], label="fixed K: p_t")
    plt.plot(t, xsO[:, 0], label="online best: p_t")
    plt.xlabel("t")
    plt.ylabel("p_t")
    plt.title("Comparison of position trajectories")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/figures/compare_p_t.png", dpi=200)

    # Plot 2: cumulative costs
    plt.figure()
    plt.plot(np.cumsum(c0), label="no control")
    plt.plot(np.cumsum(cF), label="fixed K")
    plt.plot(np.cumsum(cO), label="online best")
    plt.xlabel("t")
    plt.ylabel("cumulative cost")
    plt.title("Comparison of cumulative costs")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/figures/compare_cumcost.png", dpi=200)

    print("Saved figures:")
    print(" - results/figures/compare_p_t.png")
    print(" - results/figures/compare_cumcost.png")
    print("\nTotals:")
    print(" no control:", float(c0.sum()))
    print(" fixed K  :", float(cF.sum()))
    print(" online   :", float(cO.sum()))


if __name__ == "__main__":
    main()
