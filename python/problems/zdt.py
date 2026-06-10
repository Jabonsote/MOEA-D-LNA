"""
ZDT test problem suite (1-objective families) for MOEA/D-LNA verification.
"""

import numpy as np


def zdt1(x: np.ndarray) -> np.ndarray:
    n = x.shape[1]
    f1 = x[:, 0]
    g = 1 + 9 / (n - 1) * np.sum(x[:, 1:], axis=1)
    f2 = g * (1 - np.sqrt(f1 / g))
    return np.column_stack([f1, f2])


def zdt2(x: np.ndarray) -> np.ndarray:
    n = x.shape[1]
    f1 = x[:, 0]
    g = 1 + 9 / (n - 1) * np.sum(x[:, 1:], axis=1)
    f2 = g * (1 - (f1 / g) ** 2)
    return np.column_stack([f1, f2])


def zdt3(x: np.ndarray) -> np.ndarray:
    n = x.shape[1]
    f1 = x[:, 0]
    g = 1 + 9 / (n - 1) * np.sum(x[:, 1:], axis=1)
    f2 = g * (1 - np.sqrt(f1 / g) - (f1 / g) * np.sin(10 * np.pi * f1))
    return np.column_stack([f1, f2])


def zdt4(x: np.ndarray) -> np.ndarray:
    f1 = x[:, 0]
    g = 1 + 10 * (x.shape[1] - 1) + np.sum(x[:, 1:] ** 2 - 10 * np.cos(4 * np.pi * x[:, 1:]), axis=1)
    f2 = g * (1 - np.sqrt(f1 / g))
    return np.column_stack([f1, f2])


ZDT_FUNCTIONS = {
    "ZDT1": zdt1,
    "ZDT2": zdt2,
    "ZDT3": zdt3,
    "ZDT4": zdt4,
}
