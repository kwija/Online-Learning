from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple, Literal

import numpy as np


NoiseKind = Literal["none", "gaussian", "wind", "periodic", "student"]



@dataclass
class NoiseConfig:
    kind: NoiseKind = "none"
    sigma: float = 0.0                 # gaussian std OR periodic amplitude
    wind: Optional[np.ndarray] = None  # for wind: shape (d,)
    omega: float = 2 * np.pi / 50      # for periodic: angular frequency (default period ~ 50)
    df: float = 3.0  # degrees of freedom for Student-t
    scale: Optional[float] = None  # if None, use sigma as scale
    seed: Optional[int] = None         # for reproducibility (gaussian only)


def step_linear_system(
    A: np.ndarray,
    B: np.ndarray,
    x: np.ndarray,
    u: np.ndarray,
    w: np.ndarray,
) -> np.ndarray:
    """One-step transition: x_{t+1} = A x_t + B u_t + w_t."""
    return A @ x + B @ u + w


def make_noise_sampler(d: int, cfg: NoiseConfig) -> Callable[[int], np.ndarray]:
    """
    Returns a function w(t) that provides the disturbance at time t (0-indexed).
    - none:     w(t)=0
    - gaussian: w(t) ~ N(0, sigma^2 I)
    - wind:     w(t)=wind (constant)
    - periodic: w(t)=sigma * [sin(omega t), cos(omega t), 0, ..., 0]  (deterministic)
    """
    if cfg.kind == "none":
        def w(_t: int) -> np.ndarray:
            return np.zeros(d)
        return w

    if cfg.kind == "gaussian":
        rng = np.random.default_rng(cfg.seed)
        sigma = float(cfg.sigma)

        def w(_t: int) -> np.ndarray:
            return rng.normal(loc=0.0, scale=sigma, size=d)
        return w

    if cfg.kind == "wind":
        if cfg.wind is None:
            raise ValueError("NoiseConfig.kind='wind' requires cfg.wind (shape (d,))")
        wind = np.asarray(cfg.wind, dtype=float).reshape(d)

        def w(_t: int) -> np.ndarray:
            return wind
        return w

    if cfg.kind == "periodic":
        amp = float(cfg.sigma)
        omega = float(cfg.omega)

        # deterministic periodic disturbance
        def w(t: int) -> np.ndarray:
            out = np.zeros(d, dtype=float)
            if d >= 1:
                out[0] = amp * np.sin(omega * t)
            if d >= 2:
                out[1] = amp * np.cos(omega * t)
            # remaining dimensions (if any) stay at 0
            return out
        return w

    if cfg.kind == "student":
        rng = np.random.default_rng(cfg.seed)
        df = float(cfg.df)
        sc = float(cfg.sigma if cfg.scale is None else cfg.scale)

        def w(_t: int) -> np.ndarray:
            # Student-t heavy-tail noise, scaled
            return sc * rng.standard_t(df=df, size=d)
        return w

    raise ValueError(f"Unknown noise kind: {cfg.kind}")


def rollout(
    A: np.ndarray,
    B: np.ndarray,
    x0: np.ndarray,
    controller: Callable[[int, np.ndarray], np.ndarray],
    T: int,
    noise: Optional[NoiseConfig] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate T steps:
    - controller signature: u_t = controller(t, x_t), t in {0,...,T-1}
    Returns:
      xs: (T+1, d)
      us: (T, m)
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    x0 = np.asarray(x0, dtype=float)

    d = A.shape[0]
    m = B.shape[1]

    if A.shape != (d, d):
        raise ValueError("A must be square (d,d)")
    if B.shape[0] != d:
        raise ValueError("B must be (d,m)")
    if x0.shape != (d,):
        raise ValueError("x0 must be shape (d,)")

    if noise is None:
        noise = NoiseConfig(kind="none")

    w = make_noise_sampler(d=d, cfg=noise)

    xs = np.zeros((T + 1, d), dtype=float)
    us = np.zeros((T, m), dtype=float)
    xs[0] = x0

    for t in range(T):
        x_t = xs[t]
        u_t = np.asarray(controller(t, x_t), dtype=float).reshape(m)
        w_t = w(t)

        us[t] = u_t
        xs[t + 1] = step_linear_system(A, B, x_t, u_t, w_t)

    return xs, us
