"""
Cone-based weight vector generation for MOEA/D-LNA.
Generates new weight vectors within a cone of preference around a direction.
"""

import numpy as np


def cone_weight_generator(
    obj: np.ndarray,
    Z: np.ndarray,
    Znad: np.ndarray,
    n_obj: int,
    rng: np.random.Generator,
    cone_angle: float = None,
) -> np.ndarray:
    norm_range = Znad - Z
    norm_range[norm_range < 1e-10] = 1e-10
    norm_obj = (obj - Z) / norm_range
    norm_obj = np.maximum(norm_obj, 1e-10)

    direction = 1.0 / norm_obj
    direction /= np.sum(direction)

    if cone_angle is None:
        cone_angle = np.pi / 6

    D = len(direction)
    random_dir = rng.normal(0, 1, D)
    random_dir = random_dir / (np.linalg.norm(random_dir) + 1e-10)

    axis = direction / (np.linalg.norm(direction) + 1e-10)
    proj = np.dot(random_dir, axis)
    tangent = random_dir - proj * axis
    tangent_norm = np.linalg.norm(tangent)

    if tangent_norm > 1e-10:
        tangent = tangent / tangent_norm
    else:
        tangent = np.zeros(D)
        tangent[0] = 1.0

    theta = rng.uniform(0, cone_angle)
    phi = rng.uniform(0, 2 * np.pi)

    if tangent_norm > 1e-10:
        perturbation = np.cos(theta) * axis + np.sin(theta) * np.cos(phi) * tangent
    else:
        perturbation = axis

    # Additional random perturbation for diversity
    w_new = direction + rng.uniform(-0.1, 0.1, D) * perturbation
    w_new = np.abs(w_new) + 1e-6
    w_new /= np.sum(w_new)
    w_new = np.maximum(w_new, 1e-6)
    w_new /= np.sum(w_new)

    return w_new
