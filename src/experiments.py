from __future__ import annotations

from typing import Tuple
import numpy as np

from src.system import step_linear_system, make_noise_sampler, NoiseConfig


def rollout_with_online_update(
    A: np.ndarray,
    B: np.ndarray,
    x0: np.ndarray,
    controller,   # must have __call__(t,x), update(x,u,x_next), get_K()
    T: int,
    noise: NoiseConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Rollout for online controller. Update is called after computing x_{t+1}.
    Returns:
      xs: (T+1, d)
      us: (T, m)
      Knorm: (T,) Frobenius norm of K_t
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    x0 = np.asarray(x0, dtype=float)

    d = A.shape[0]
    m = B.shape[1]

    w = make_noise_sampler(d=d, cfg=noise)

    xs = np.zeros((T + 1, d), dtype=float)
    us = np.zeros((T, m), dtype=float)
    Knorm = np.zeros(T, dtype=float)

    xs[0] = x0

    for t in range(T):
        x_t = xs[t]

        K_t = controller.get_K()
        Knorm[t] = np.linalg.norm(K_t, ord="fro")

        u_t = np.asarray(controller(t, x_t), dtype=float).reshape(m)
        w_t = w(t)
        x_next = step_linear_system(A, B, x_t, u_t, w_t)

        us[t] = u_t
        xs[t + 1] = x_next

        controller.update(x_t, u_t, x_next)

    return xs, us, Knorm
