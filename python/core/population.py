"""
Population management for MOEA/D-LNA.
"""

import numpy as np
from typing import Callable, Optional, Tuple
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor


class Population:
    """
    Manages a population of solutions for MOEA/D-LNA.
    """

    def __init__(self, decs: np.ndarray, objs: Optional[np.ndarray] = None):
        self.decs = np.asarray(decs, dtype=float)
        self.objs = np.asarray(objs, dtype=float) if objs is not None else None

    @classmethod
    def random(
        cls,
        n: int,
        d: int,
        lower: np.ndarray,
        upper: np.ndarray,
        problem: Callable,
        rng: np.random.Generator,
    ) -> "Population":
        decs = rng.uniform(lower, upper, size=(n, d))
        return cls(decs)

    def evaluate(self, problem: Callable, parallel: bool = False, n_jobs: Optional[int] = None):
        if parallel:
            with ThreadPoolExecutor(max_workers=n_jobs) as executor:
                self.objs = np.array(list(executor.map(problem, self.decs)))
        else:
            self.objs = np.array([problem(x.reshape(1, -1)).flatten() for x in self.decs])

    def __len__(self) -> int:
        return self.decs.shape[0]

    def copy(self) -> "Population":
        return Population(self.decs.copy(), self.objs.copy() if self.objs is not None else None)
