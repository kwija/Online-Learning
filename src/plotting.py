from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


def plot_trajectory(xs: np.ndarray, title: str = "State trajectory") -> None:
    """
    For drone: x=[p,v], plots p_t and v_t.
    """
    t = np.arange(xs.shape[0])
    plt.figure()
    plt.plot(t, xs[:, 0], label="p_t")
    if xs.shape[1] > 1:
        plt.plot(t, xs[:, 1], label="v_t")
    plt.xlabel("t")
    plt.ylabel("state")
    plt.title(title)
    plt.legend()
    plt.tight_layout()


def plot_cost(costs: np.ndarray, title: str = "Instantaneous cost") -> None:
    t = np.arange(costs.shape[0])
    plt.figure()
    plt.plot(t, costs)
    plt.xlabel("t")
    plt.ylabel("c_t")
    plt.title(title)
    plt.tight_layout()
