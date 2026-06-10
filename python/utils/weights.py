"""
Weight vector generation methods for MOEA/D-LNA.
Implements Riesz s-Energy and Das-Dennis methods.
"""

import numpy as np
import math
from itertools import combinations


def das_dennis(n_obj: int, n_pop: int) -> np.ndarray:
    H = 1
    while True:
        n_combinations = math.comb(n_obj + H - 1, H)
        if n_combinations >= n_pop:
            break
        H += 1

    weights = []
    for combo in combinations(range(n_obj + H - 1), n_obj - 1):
        combo = list(combo)
        w = np.zeros(n_obj)
        prev = -1
        for j, c in enumerate(combo):
            w[j] = c - prev - 1
            prev = c
        w[n_obj - 1] = H - 1 - prev
        w = w / (H - 1) if H > 1 else w
        weights.append(w)

    weights = np.array(weights)
    weights = np.maximum(weights, 1e-6)
    weights = weights / np.sum(weights, axis=1, keepdims=True)

    if len(weights) > n_pop:
        indices = np.linspace(0, len(weights) - 1, n_pop, dtype=int)
        weights = weights[indices]
    return weights


def riesz_s_energy(n_obj: int, n_pop: int, s: float = None, seed: int = None) -> np.ndarray:
    if s is None:
        s = n_obj

    rng = np.random.default_rng(seed)
    W = rng.dirichlet(np.ones(n_obj), size=n_pop)

    lr = 0.01
    for iteration in range(500):
        grad = np.zeros_like(W)
        for i in range(n_pop):
            diff = W[i] - W
            dist = np.linalg.norm(diff, axis=1) + 1e-10
            dist[i] = float("inf")
            factor = np.where(dist > 0, (2 - s) * dist ** (s - 4), 0)
            grad[i] = np.sum(diff * factor[:, np.newaxis], axis=0)

        W = W - lr * grad
        W = _project_simplex(W)
        lr *= 0.995

    W = np.maximum(W, 1e-6)
    W = W / np.sum(W, axis=1, keepdims=True)
    return W


def _project_simplex(W: np.ndarray) -> np.ndarray:
    n_pop, n_obj = W.shape
    projected = np.zeros_like(W)
    for i in range(n_pop):
        w = np.sort(W[i])[::-1]
        cssv = np.cumsum(w) - 1
        mask = w * np.arange(1, n_obj + 1) > cssv
        if np.any(mask):
            rho = np.where(mask)[0][-1]
            theta = cssv[rho] / (rho + 1.0)
            projected[i] = np.maximum(W[i] - theta, 0)
    return projected


def compute_weight_neighborhoods(W: np.ndarray, T: int) -> list:
    N = W.shape[0]
    B = []
    for i in range(N):
        dists = np.linalg.norm(W - W[i], axis=1)
        sorted_idx = np.argsort(dists)
        B.append(sorted_idx[:T].tolist())
    return B
