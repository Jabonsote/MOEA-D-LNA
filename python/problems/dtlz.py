"""
DTLZ test problem suite for MOEA/D-LNA evaluation.
"""

import numpy as np


def dtlz1(x: np.ndarray, n_obj: int = 3) -> np.ndarray:
    n_var = x.shape[1]
    k = n_var - n_obj + 1
    xm = x[:, -k:] if x.ndim > 1 else x[-k:]
    g = 100 * (k + np.sum((xm - 0.5) ** 2 - np.cos(20 * np.pi * (xm - 0.5)), axis=-1))

    f = np.zeros((x.shape[0], n_obj))
    for i in range(n_obj):
        prod = 1.0
        for j in range(n_obj - i - 1):
            prod *= x[:, j] if x.ndim > 1 else x[j]
        if i > 0:
            prod *= (1 + g)
            if i < n_obj - 1:
                prod *= 1 - (x[:, n_obj - i - 1] if x.ndim > 1 else x[n_obj - i - 1])
        f[:, i] = 0.5 * prod
    return f


def dtlz2(x: np.ndarray, n_obj: int = 3) -> np.ndarray:
    n_var = x.shape[1]
    k = n_var - n_obj + 1
    xm = x[:, -k:] if x.ndim > 1 else x[-k:]
    g = np.sum((xm - 0.5) ** 2, axis=-1)

    f = np.zeros((x.shape[0], n_obj))
    for i in range(n_obj):
        prod = 1.0
        for j in range(n_obj - i - 1):
            prod *= np.cos(x[:, j] * np.pi / 2) if x.ndim > 1 else np.cos(x[j] * np.pi / 2)
        if i > 0:
            prod *= (1 + g)
            if i < n_obj - 1:
                prod *= np.sin(x[:, n_obj - i - 1] * np.pi / 2) if x.ndim > 1 else 1
        f[:, i] = prod
    return f


def dtlz3(x: np.ndarray, n_obj: int = 3) -> np.ndarray:
    n_var = x.shape[1]
    k = n_var - n_obj + 1
    xm = x[:, -k:] if x.ndim > 1 else x[-k:]
    g = 100 * (k + np.sum((xm - 0.5) ** 2 - np.cos(20 * np.pi * (xm - 0.5)), axis=-1))

    f = np.zeros((x.shape[0], n_obj))
    for i in range(n_obj):
        prod = 1.0
        for j in range(n_obj - i - 1):
            prod *= np.cos(x[:, j] * np.pi / 2) if x.ndim > 1 else np.cos(x[j] * np.pi / 2)
        if i > 0:
            prod *= (1 + g)
            if i < n_obj - 1:
                prod *= np.sin(x[:, n_obj - i - 1] * np.pi / 2) if x.ndim > 1 else 1
        f[:, i] = prod
    return f


def dtlz4(x: np.ndarray, n_obj: int = 3, alpha: float = 100) -> np.ndarray:
    x_alpha = x ** alpha
    n_var = x.shape[1]
    k = n_var - n_obj + 1
    xm = x[:, -k:] if x.ndim > 1 else x[-k:]
    g = np.sum((xm - 0.5) ** 2, axis=-1)

    f = np.zeros((x.shape[0], n_obj))
    for i in range(n_obj):
        prod = 1.0
        for j in range(n_obj - i - 1):
            prod *= np.cos(x_alpha[:, j] * np.pi / 2) if x.ndim > 1 else np.cos(x_alpha[j] * np.pi / 2)
        if i > 0:
            prod *= (1 + g)
            if i < n_obj - 1:
                prod *= np.sin(x_alpha[:, n_obj - i - 1] * np.pi / 2) if x.ndim > 1 else 1
        f[:, i] = prod
    return f


def dtlz5(x: np.ndarray, n_obj: int = 3) -> np.ndarray:
    n_var = x.shape[1]
    k = n_var - n_obj + 1
    xm = x[:, -k:] if x.ndim > 1 else x[-k:]
    g = np.sum((xm - 0.5) ** 2, axis=-1)

    theta = np.zeros((x.shape[0], n_obj - 1))
    theta[:, 0] = x[:, 0] * np.pi / 2
    if n_obj > 1:
        theta[:, 1:] = np.pi / (4 * (1 + g[:, np.newaxis])) * (1 + 2 * g[:, np.newaxis] * x[:, 1:n_obj-1])

    f = np.zeros((x.shape[0], n_obj))
    for i in range(n_obj):
        prod = 1.0
        for j in range(n_obj - i - 1):
            prod *= np.cos(theta[:, j])
        if i > 0:
            prod *= (1 + g)
            if i < n_obj - 1:
                prod *= np.sin(theta[:, n_obj - i - 1])
        f[:, i] = prod
    return f


def dtlz6(x: np.ndarray, n_obj: int = 3) -> np.ndarray:
    n_var = x.shape[1]
    k = n_var - n_obj + 1
    xm = x[:, -k:] if x.ndim > 1 else x[-k:]
    g = np.sum(xm ** 0.1, axis=-1)

    theta = np.zeros((x.shape[0], n_obj - 1))
    theta[:, 0] = x[:, 0] * np.pi / 2
    if n_obj > 1:
        theta[:, 1:] = np.pi / (4 * (1 + g[:, np.newaxis])) * (1 + 2 * g[:, np.newaxis] * x[:, 1:n_obj-1])

    f = np.zeros((x.shape[0], n_obj))
    for i in range(n_obj):
        prod = 1.0
        for j in range(n_obj - i - 1):
            prod *= np.cos(theta[:, j])
        if i > 0:
            prod *= (1 + g)
            if i < n_obj - 1:
                prod *= np.sin(theta[:, n_obj - i - 1])
        f[:, i] = prod
    return f


def dtlz7(x: np.ndarray, n_obj: int = 3) -> np.ndarray:
    n_var = x.shape[1]
    k = n_var - n_obj + 1
    xm = x[:, -k:] if x.ndim > 1 else x[-k:]
    g = 1 + 9 / k * np.sum(xm, axis=-1)

    f = np.zeros((x.shape[0], n_obj))
    f[:, :n_obj-1] = x[:, :n_obj-1]
    h = n_obj - np.sum(f[:, :n_obj-1] / (1 + g[:, np.newaxis]) * (1 + np.sin(3 * np.pi * f[:, :n_obj-1])), axis=1)
    f[:, n_obj-1] = (1 + g) * h
    return f


def idtlz1(x: np.ndarray, n_obj: int = 3) -> np.ndarray:
    f = dtlz1(x, n_obj)
    return 1 - f + np.max(f, axis=1, keepdims=True) / 2


def idtlz2(x: np.ndarray, n_obj: int = 3) -> np.ndarray:
    f = dtlz2(x, n_obj)
    return 1 - f + np.max(f, axis=1, keepdims=True) / 2


DTLZ_FUNCTIONS = {
    "DTLZ1": dtlz1,
    "DTLZ2": dtlz2,
    "DTLZ3": dtlz3,
    "DTLZ4": dtlz4,
    "DTLZ5": dtlz5,
    "DTLZ6": dtlz6,
    "DTLZ7": dtlz7,
    "IDTLZ1": idtlz1,
    "IDTLZ2": idtlz2,
}
