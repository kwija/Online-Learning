from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class QuadraticCost:
    """
    c_t = x_t^T Q x_t + u_t^T R u_t
    Q: (d,d) PSD
    R: (m,m) PD (or scalar-like for m=1)
    """
    Q: np.ndarray
    R: np.ndarray

    def __post_init__(self) -> None:
        self.Q = np.asarray(self.Q, dtype=float)
        self.R = np.asarray(self.R, dtype=float)

    def stage_cost(self, x: np.ndarray, u: np.ndarray) -> float:
        x = np.asarray(x, dtype=float).reshape(-1)
        u = np.asarray(u, dtype=float).reshape(-1)
        return float(x.T @ self.Q @ x + u.T @ self.R @ u)

    def trajectory_cost(self, xs: np.ndarray, us: np.ndarray) -> np.ndarray:
        """
        xs: (T+1, d), us: (T, m)
        returns costs: (T,)
        """
        T = us.shape[0]
        costs = np.zeros(T, dtype=float)
        for t in range(T):
            costs[t] = self.stage_cost(xs[t], us[t])
        return costs


def drone_cost() -> QuadraticCost:
    """
    Drone example in the statement:
    c_t = p_t^2 + 0.5 v_t^2 + 0.1 u_t^2
    Here x=[p,v] in R^2, u in R^1
    """
    Q = np.array([[1.0, 0.0],
                  [0.0, 0.5]], dtype=float)
    R = np.array([[0.1]], dtype=float)
    return QuadraticCost(Q=Q, R=R)
