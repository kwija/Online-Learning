from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np

from src.projection import project_frobenius_ball, clip_u


@dataclass
class OnlineKController:
    """
    Online control: u_t = -K_t x_t

    Update with one-step lookahead loss:
        l_t = x_{t+1}^T Q x_{t+1} + u_t^T R u_t
    where:
        x_{t+1} = A x_t + B u_t + w_t
    """
    K0: np.ndarray        # (m,d)
    eta: float
    A: np.ndarray         # (d,d)
    B: np.ndarray         # (d,m)
    Q: np.ndarray         # (d,d)
    R: np.ndarray         # (m,m)
    kappa: float
    u_max: Optional[float] = None

    def __post_init__(self) -> None:
        self.K = np.asarray(self.K0, dtype=float).copy()
        self.A = np.asarray(self.A, dtype=float)
        self.B = np.asarray(self.B, dtype=float)
        self.Q = np.asarray(self.Q, dtype=float)
        self.R = np.asarray(self.R, dtype=float)

    def get_K(self) -> np.ndarray:
        return self.K

    def __call__(self, _t: int, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float).reshape(-1)
        u = -(self.K @ x)
        if self.u_max is not None:
            u = clip_u(u, self.u_max)
        return u

    def update(self, x: np.ndarray, u: np.ndarray, x_next: np.ndarray) -> None:
        """
        grad_K l_t = -2 (B^T Q x_next) x^T + 2 R K x x^T
        """
        x = np.asarray(x, dtype=float).reshape(-1)            # (d,)
        x_next = np.asarray(x_next, dtype=float).reshape(-1)  # (d,)

        term1 = -2.0 * (self.B.T @ (self.Q @ x_next)).reshape(-1, 1) @ x.reshape(1, -1)  # (m,d)
        term2 =  2.0 * (self.R @ (self.K @ x)).reshape(-1, 1) @ x.reshape(1, -1)         # (m,d)
        grad_K = term1 + term2

        self.K = self.K - self.eta * grad_K
        self.K = project_frobenius_ball(self.K, self.kappa)
