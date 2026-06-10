"""
Median Dispersion of Population (MDP) for stagnation detection in MOEA/D-LNA.
Detects when the population evolution has stagnated using
the median of dispersion values across weight vector neighborhoods.
"""

import numpy as np


def median_dispersion_population(pop_objs: np.ndarray, W: np.ndarray) -> float:
    N = len(pop_objs)
    T = max(2, N // 10)

    W_norm = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-10)

    disp_values = []
    for i in range(N):
        dists = np.linalg.norm(W_norm - W_norm[i], axis=1)
        neighbors = np.argsort(dists)[1 : T + 1]

        local_disp = 0.0
        for j in neighbors:
            local_disp += float(np.linalg.norm(pop_objs[i] - pop_objs[j]))

        disp_values.append(local_disp / T)

    return float(np.median(disp_values))
