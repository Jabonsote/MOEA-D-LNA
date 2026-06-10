"""
Genetic operators (SBX crossover and polynomial mutation) for MOEA/D-LNA.
"""

import numpy as np


def sbx_crossover(
    parent1: np.ndarray,
    parent2: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    prob: float,
    eta: float,
    rng: np.random.Generator,
) -> np.ndarray:
    D = len(parent1)
    child = parent1.copy()

    for i in range(D):
        if rng.random() < prob:
            if abs(parent1[i] - parent2[i]) > 1e-10:
                y1 = min(parent1[i], parent2[i])
                y2 = max(parent1[i], parent2[i])
                yl = lower[i]
                yu = upper[i]

                rand = rng.random()
                beta = 1.0 + 2.0 * (y1 - yl) / (y2 - y1 + 1e-10)
                alpha = 2.0 - beta ** (-(eta + 1.0))
                if rand <= 1.0 / alpha:
                    betaq = (rand * alpha) ** (1.0 / (eta + 1.0))
                else:
                    betaq = (1.0 / (2.0 - rand * alpha)) ** (1.0 / (eta + 1.0))

                c1 = 0.5 * ((y1 + y2) - betaq * (y2 - y1))
                c1 = np.clip(c1, yl, yu)

                rand = rng.random()
                beta = 1.0 + 2.0 * (yu - y2) / (y2 - y1 + 1e-10)
                alpha = 2.0 - beta ** (-(eta + 1.0))
                if rand <= 1.0 / alpha:
                    betaq = (rand * alpha) ** (1.0 / (eta + 1.0))
                else:
                    betaq = (1.0 / (2.0 - rand * alpha)) ** (1.0 / (eta + 1.0))

                c2 = 0.5 * ((y1 + y2) + betaq * (y2 - y1))
                c2 = np.clip(c2, yl, yu)

                if rng.random() < 0.5:
                    child[i] = c1
                else:
                    child[i] = c2
    return child


def polynomial_mutation(
    child: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    prob: float,
    eta: float,
    rng: np.random.Generator,
) -> np.ndarray:
    D = len(child)
    for i in range(D):
        if rng.random() < prob:
            y = child[i]
            yl = lower[i]
            yu = upper[i]
            delta1 = (y - yl) / (yu - yl + 1e-10)
            delta2 = (yu - y) / (yu - yl + 1e-10)
            rand = rng.random()
            mut_pow = 1.0 / (eta + 1.0)

            if rand < 0.5:
                xy = 1.0 - delta1
                val = 2.0 * rand + (1.0 - 2.0 * rand) * (xy ** (eta + 1.0))
                deltaq = val ** mut_pow - 1.0
            else:
                xy = 1.0 - delta2
                val = 2.0 * (1.0 - rand) + 2.0 * (rand - 0.5) * (xy ** (eta + 1.0))
                deltaq = 1.0 - val ** mut_pow

            y = y + deltaq * (yu - yl)
            child[i] = np.clip(y, yl, yu)
    return child
