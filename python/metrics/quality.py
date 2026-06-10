"""
Performance metrics for MOEA/D-LNA evaluation.
"""

import numpy as np


def inverted_generational_distance(P: np.ndarray, PF: np.ndarray, p: float = 1.0) -> float:
    P = np.atleast_2d(P)
    PF = np.atleast_2d(PF)
    if P.shape[0] == 0 or PF.shape[0] == 0:
        return float("inf")

    dists = np.zeros(len(PF))
    for i in range(len(PF)):
        dists[i] = np.min(np.linalg.norm(P - PF[i], axis=1))
    return float(np.mean(dists ** p) ** (1.0 / p))


def generational_distance(P: np.ndarray, PF: np.ndarray, p: float = 1.0) -> float:
    P = np.atleast_2d(P)
    PF = np.atleast_2d(PF)
    if P.shape[0] == 0 or PF.shape[0] == 0:
        return float("inf")

    dists = np.zeros(len(P))
    for i in range(len(P)):
        dists[i] = np.min(np.linalg.norm(PF - P[i], axis=1))
    return float(np.mean(dists ** p) ** (1.0 / p))


def hypervolume(P: np.ndarray, ref: np.ndarray = None) -> float:
    P = np.atleast_2d(P)
    if P.shape[0] == 0:
        return 0.0

    if ref is None:
        ref = np.max(P, axis=0) + 1.0

    return _hypervolume_2d(P, ref)


def _hypervolume_2d(P: np.ndarray, ref: np.ndarray) -> float:
    if P.shape[1] != 2:
        return 0.0
    sorted_idx = np.argsort(P[:, 0])
    P = P[sorted_idx]
    hv = 0.0
    prev_f1 = 0.0
    for i in range(len(P)):
        if P[i, 1] < ref[1]:
            hv += (P[i, 0] - prev_f1) * (ref[1] - P[i, 1])
            prev_f1 = P[i, 0]
    hv += (ref[0] - prev_f1) * ref[1]
    return float(hv)
