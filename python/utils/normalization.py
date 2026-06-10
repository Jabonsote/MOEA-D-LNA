"""
Dynamic normalization for MOEA/D-LNA.
Tracks ideal and nadir points with adaptive scaling.
"""

import numpy as np
from typing import Tuple


def dynamic_normalization(
    pop_objs: np.ndarray, Z: np.ndarray, Znad: np.ndarray, alpha: float = 0.5
) -> Tuple[np.ndarray, np.ndarray]:
    Z = np.minimum(Z, np.min(pop_objs, axis=0))
    Znad = np.maximum(Znad, np.max(pop_objs, axis=0))
    return Z, Znad


def normalize_objectives(
    objs: np.ndarray, Z: np.ndarray, Znad: np.ndarray
) -> np.ndarray:
    norm_range = Znad - Z
    norm_range[norm_range < 1e-10] = 1e-10
    return (objs - Z) / norm_range
