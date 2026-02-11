from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional
import numpy as np


def no_control(m: int) -> Callable[[int, np.ndarray], np.ndarray]:
    """u_t = 0."""
    def ctrl(_t: int, _x: np.ndarray) -> np.ndarray:
        return np.zeros(m, dtype=float)
    return ctrl


@dataclass
class FixedKController:
    K: np.ndarray  # shape (m, d)

    def __post_init__(self) -> None:
        self.K = np.asarray(self.K, dtype=float)

    def __call__(self, _t: int, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float).reshape(-1)  # (d,)
        return -(self.K @ x)  # (m,)
