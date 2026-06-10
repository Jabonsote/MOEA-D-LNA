"""
Pareto dominance and non-dominated sorting utilities for MOEA/D-LNA.
"""

import numpy as np


def pareto_dominance(obj1: np.ndarray, obj2: np.ndarray) -> bool:
    return bool(np.all(obj1 <= obj2) and np.any(obj1 < obj2))


def non_dominated_sort(objs: np.ndarray) -> np.ndarray:
    N = objs.shape[0]
    ranks = np.zeros(N, dtype=int)
    is_dominated = np.zeros(N, dtype=bool)

    for i in range(N):
        for j in range(N):
            if i != j:
                if pareto_dominance(objs[j], objs[i]):
                    is_dominated[i] = True
                    break

    return ranks  # 0 for non-dominated, >0 for dominated
