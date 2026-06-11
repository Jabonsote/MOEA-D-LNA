"""
MOEA/D Original (Zhang & Li 2007) — baseline without weight adaptation.

Reference:
    Zhang, Q. & Li, H. (2007).
    MOEA/D: A Multiobjective Evolutionary Algorithm Based on Decomposition.
    IEEE Transactions on Evolutionary Computation, 11(6), 712-731.
"""

import numpy as np
from typing import Callable, Optional, Dict

from core.population import Population
from utils.weights import das_dennis, compute_weight_neighborhoods
from utils.operators import sbx_crossover, polynomial_mutation


class MOEADOriginal:
    """Standard MOEA/D with fixed Das-Dennis weights, no archive, no adaptation."""

    def __init__(
        self,
        n_obj: int,
        n_pop: int,
        n_gen: int,
        delta: float = 0.9,
        nr: int = 2,
        T: Optional[int] = None,
        crossover_eta: float = 20.0,
        mutation_eta: float = 20.0,
        crossover_prob: float = 1.0,
        mutation_prob: Optional[float] = None,
        seed: Optional[int] = None,
        verbose: bool = False,
    ):
        self.n_obj = n_obj
        self.n_pop = n_pop
        self.n_gen = n_gen
        self.delta = delta
        self.nr = nr
        self.T = T if T is not None else max(2, n_pop // 10)
        self.crossover_eta = crossover_eta
        self.mutation_eta = mutation_eta
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.seed = seed
        self.verbose = verbose
        self.rng = np.random.default_rng(seed)

    def _tchebycheff(self, obj, weight, Z):
        return float(np.max(np.abs(obj - Z) * weight))

    def solve(
        self,
        problem: Callable,
        n_var: int,
        lower: np.ndarray,
        upper: np.ndarray,
        pf_true: Optional[np.ndarray] = None,
    ) -> Dict:
        if self.mutation_prob is None:
            self.mutation_prob = 1.0 / n_var

        M = self.n_obj
        D = n_var

        # Fixed Das-Dennis weights
        W = das_dennis(M, self.n_pop)
        N = W.shape[0]
        self.n_pop = N

        B = compute_weight_neighborhoods(W, self.T)

        pop = Population.random(N, D, lower, upper, problem, self.rng)
        pop.evaluate(problem)

        Z = np.min(pop.objs, axis=0)

        history = {"igd": [], "generation": []}

        gen_range = range(self.n_gen)
        if self.verbose:
            from tqdm import tqdm
            gen_range = tqdm(gen_range, desc="MOEA/D-Original")

        for gen in gen_range:
            for i in range(N):
                if self.rng.random() < self.delta:
                    E = B[i]
                else:
                    E = np.arange(N)

                p1 = E[self.rng.integers(len(E))]
                p2 = E[self.rng.integers(len(E))]
                while p2 == p1:
                    p2 = E[self.rng.integers(len(E))]

                offspring_dec = sbx_crossover(
                    pop.decs[p1], pop.decs[p2], lower, upper,
                    self.crossover_prob, self.crossover_eta, self.rng,
                )
                offspring_dec = polynomial_mutation(
                    offspring_dec, lower, upper, self.mutation_prob,
                    self.mutation_eta, self.rng,
                )
                offspring_dec = np.clip(offspring_dec, lower, upper)

                offspring_obj = problem(offspring_dec.reshape(1, -1)).flatten()
                offspring_obj = np.asarray(offspring_obj, dtype=float)

                Z = np.minimum(Z, offspring_obj)

                g_curr = self._tchebycheff(pop.objs[i], W[i], Z)
                g_off = self._tchebycheff(offspring_obj, W[i], Z)
                if g_off < g_curr:
                    pop.objs[i] = offspring_obj
                    pop.decs[i] = offspring_dec

                shuffled_E = self.rng.permutation(E)
                replacements = 0
                for j in shuffled_E:
                    if replacements >= self.nr:
                        break
                    g_j = self._tchebycheff(pop.objs[j], W[j], Z)
                    g_off_j = self._tchebycheff(offspring_obj, W[j], Z)
                    if g_off_j < g_j:
                        pop.objs[j] = offspring_obj
                        pop.decs[j] = offspring_dec
                        replacements += 1

            if pf_true is not None:
                from metrics.quality import inverted_generational_distance
                igd_val = inverted_generational_distance(pop.objs, pf_true)
                history["igd"].append(igd_val)
                history["generation"].append(gen)

        return {
            "archive": pop.objs.copy(),
            "archive_dec": pop.decs.copy(),
            "population": pop.objs,
            "population_dec": pop.decs,
            "weights": W,
            "neighborhoods": B,
            "ideal_point": Z,
            "nadir_point": np.max(pop.objs, axis=0),
            "history": history,
        }
