"""
Example: Comparison of MOEA/D-LNA vs standard MOEA/D on irregular PFs.
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.moead_lna import MOEADLNA
from problems.dtlz import dtlz7, idtlz2
from metrics.quality import inverted_generational_distance


class MOEADStandard:
    """Standard MOEA/D (without weight adaptation) for comparison."""

    def __init__(self, n_obj, n_pop, n_gen, seed=42):
        self.n_obj = n_obj
        self.n_pop = n_pop
        self.n_gen = n_gen
        self.seed = seed

    def solve(self, problem_fn, n_var, lower, upper):
        algo = MOEADLNA(
            n_obj=self.n_obj,
            n_pop=self.n_pop,
            n_gen=self.n_gen,
            t_on=self.n_gen + 1,  # Never adapt
            t_off=0,
            delta=0.9,
            nr=2,
            seed=self.seed,
            verbose=False,
        )
        return algo.solve(problem_fn, n_var, lower, upper)


def compare():
    test_cases = [
        {"name": "DTLZ7", "fn": dtlz7, "desc": "Disconnected PF"},
        {"name": "IDTLZ2", "fn": idtlz2, "desc": "Inverted PF"},
    ]

    n_obj = 3
    n_var = 10
    n_pop = 120
    n_gen = 300

    for tc in test_cases:
        print(f"\n{'='*60}")
        print(f"Problem: {tc['name']} ({tc['desc']})")
        print(f"{'='*60}")

        def pfn(x):
            return tc["fn"](x, n_obj)

        l = np.zeros(n_var)
        u = np.ones(n_var)

        # MOEA/D-LNA
        algo_lna = MOEADLNA(n_obj=n_obj, n_pop=n_pop, n_gen=n_gen, seed=42)
        res_lna = algo_lna.solve(pfn, n_var, l, u)

        # Standard MOEA/D
        algo_std = MOEADStandard(n_obj=n_obj, n_pop=n_pop, n_gen=n_gen, seed=42)
        res_std = algo_std.solve(pfn, n_var, l, u)

        print(f"  MOEA/D-LNA archive:  {len(res_lna['archive'])}")
        print(f"  Standard MOEA/D archive: {len(res_std['archive'])}")


if __name__ == "__main__":
    compare()
