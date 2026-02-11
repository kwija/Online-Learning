from __future__ import annotations
import numpy as np


def project_frobenius_ball(K: np.ndarray, kappa: float) -> np.ndarray:
    """
    Projection onto Frobenius norm ball: {K: ||K||_F <= kappa}.
    If ||K||_F <= kappa -> unchanged, else scaled to norm kappa.
    """
    K = np.asarray(K, dtype=float)
    norm = np.linalg.norm(K, ord="fro")
    if norm <= kappa or kappa <= 0:
        return K
    return (kappa / norm) * K


def clip_u(u: np.ndarray, u_max: float) -> np.ndarray:
    """Optional: elementwise clipping for control constraint |u_t|<=u_max."""
    if u_max is None:
        return u
    return np.clip(u, -u_max, u_max)
