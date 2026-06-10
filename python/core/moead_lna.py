"""
MOEA/D-LNA: Multi-Objective Evolutionary Algorithm based on Decomposition
with Local Neighborhood Adaptation of Weight Vectors.

Reference:
    Junqueira, L., Meneghini, I., & Guimaraes, F. G. (2021).
    Local Neighborhood-Based Adaptation of Weights in Multi-Objective
    Evolutionary Algorithms Based on Decomposition.
    IEEE Congress on Evolutionary Computation (CEC), 2021, pp. 1454-1461.

Extended journal version:
    Junqueira, L., Meneghini, I., & Guimaraes, F. G. (2022).
    Multi-Objective Evolutionary Algorithm based on Decomposition with an
    External Archive and Local-Neighborhood Based Adaptation of Weights.
    Swarm and Evolutionary Computation, 69, 100982.
"""

import numpy as np
from typing import Callable, Optional, Tuple, List, Dict

from core.population import Population
from utils.weights import riesz_s_energy, compute_weight_neighborhoods
from utils.normalization import dynamic_normalization
from utils.cone_gen import cone_weight_generator
from utils.mdp import median_dispersion_population
from utils.operators import sbx_crossover, polynomial_mutation
from core.archive import ExternalArchive


class MOEADLNA:
    def __init__(
        self,
        n_obj: int,
        n_pop: int,
        n_gen: int,
        t_on: int = 50,
        t_off: int = 200,
        delta: float = 0.9,
        nr: int = 2,
        T: Optional[int] = None,
        c: int = 2,
        phi: float = 0.07,
        delta_r: float = 0.6,
        delta_c: float = 0.6,
        crossover_eta: float = 20.0,
        mutation_eta: float = 20.0,
        crossover_prob: float = 1.0,
        mutation_prob: Optional[float] = None,
        seed: Optional[int] = None,
        parallel: bool = False,
        n_jobs: int = -1,
        verbose: bool = True,
    ):
        self.n_obj = n_obj
        self.n_pop = n_pop
        self.n_gen = n_gen
        self.t_on = t_on
        self.t_off = min(t_off, n_gen)
        self.delta = delta
        self.nr = nr
        self.T = T if T is not None else max(2, n_pop // 10)
        self.c = c
        self.phi = phi
        self.delta_r = delta_r
        self.delta_c = delta_c
        self.crossover_eta = crossover_eta
        self.mutation_eta = mutation_eta
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.seed = seed
        self.parallel = parallel
        self.n_jobs = n_jobs if n_jobs > 0 else None
        self.verbose = verbose
        self.rng = np.random.default_rng(seed)

    def _initialize_weights(self) -> np.ndarray:
        return riesz_s_energy(self.n_obj, self.n_pop, seed=self.seed)

    def _tchebycheff_normalized(self, obj, weight, Z, Znad):
        norm_range = Znad - Z
        norm_range[norm_range < 1e-10] = 1e-10
        return float(np.max(np.abs(obj - Z) / norm_range * weight))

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

        N = self.n_pop
        M = self.n_obj
        D = n_var

        W = self._initialize_weights()
        N = W.shape[0]
        self.n_pop = N

        B = compute_weight_neighborhoods(W, self.T)

        pop = Population.random(N, D, lower, upper, problem, self.rng)
        pop.evaluate(problem, parallel=self.parallel, n_jobs=self.n_jobs)

        Z = np.min(pop.objs, axis=0)
        Znad = np.max(pop.objs, axis=0)

        archive = ExternalArchive()
        for i in range(N):
            archive.update(pop.objs[i], pop.decs[i])

        history = {"igd": [], "hv": [], "generation": []}

        gen_range = range(self.n_gen)
        if self.verbose:
            from tqdm import tqdm
            gen_range = tqdm(gen_range, desc="MOEA/D-LNA")

        for gen in gen_range:
            Z, Znad = dynamic_normalization(pop.objs, Z, Znad)

            for i in range(N):
                if self.rng.random() < self.delta:
                    E = B[i]
                else:
                    E = np.arange(N)

                p1 = E[self.rng.integers(len(E))]
                p2 = E[self.rng.integers(len(E))]
                while p2 == p1:
                    p2 = E[self.rng.integers(len(E))]

                parent1 = pop.decs[p1]
                parent2 = pop.decs[p2]

                offspring_dec = sbx_crossover(
                    parent1, parent2, lower, upper, self.crossover_prob,
                    self.crossover_eta, self.rng
                )
                offspring_dec = polynomial_mutation(
                    offspring_dec, lower, upper, self.mutation_prob,
                    self.mutation_eta, self.rng
                )
                offspring_dec = np.clip(offspring_dec, lower, upper)

                offspring_obj = problem(offspring_dec.reshape(1, -1)).flatten()
                offspring_obj = np.asarray(offspring_obj, dtype=float)

                Z = np.minimum(Z, offspring_obj)
                Znad = np.maximum(Znad, offspring_obj)

                g_curr = self._tchebycheff_normalized(pop.objs[i], W[i], Z, Znad)
                g_off = self._tchebycheff_normalized(offspring_obj, W[i], Z, Znad)

                if g_off < g_curr:
                    pop.objs[i] = offspring_obj
                    pop.decs[i] = offspring_dec

                shuffled_E = self.rng.permutation(E)
                replacements = 0
                for j in shuffled_E:
                    if replacements >= self.nr:
                        break
                    g_j = self._tchebycheff_normalized(pop.objs[j], W[j], Z, Znad)
                    g_off_j = self._tchebycheff_normalized(offspring_obj, W[j], Z, Znad)
                    if g_off_j < g_j:
                        pop.objs[j] = offspring_obj
                        pop.decs[j] = offspring_dec
                        replacements += 1

                archive.update(offspring_obj, offspring_dec)

            if self.t_on <= gen <= self.t_off:
                mdp_value = median_dispersion_population(pop.objs, W)
                if mdp_value <= 0.01:
                    W_new = self._adapt_weights(W, archive, Z, Znad)
                    if W_new.shape[0] == N:
                        W = W_new
                        B = compute_weight_neighborhoods(W, self.T)

            if pf_true is not None and len(archive.objs) > 0:
                from metrics.quality import inverted_generational_distance
                igd_val = inverted_generational_distance(
                    np.array(archive.objs), pf_true
                )
                history["igd"].append(igd_val)
                history["generation"].append(gen)

        return {
            "archive": np.array(archive.objs),
            "archive_dec": np.array(archive.decs),
            "population": pop.objs,
            "population_dec": pop.decs,
            "weights": W,
            "neighborhoods": B,
            "ideal_point": Z,
            "nadir_point": Znad,
            "history": history,
        }

    def _adapt_weights(self, W, archive, Z, Znad):
        N, M = W.shape
        if len(archive.objs) < 2:
            return W

        archive_objs = np.array(archive.objs)
        n_arch = len(archive_objs)

        norm_range = Znad - Z
        norm_range[norm_range < 1e-10] = 1e-10
        norm_archive = (archive_objs - Z) / norm_range

        W_norm = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-10)
        arch_norm = norm_archive / (np.linalg.norm(norm_archive, axis=1, keepdims=True) + 1e-10)

        cos_matrix = np.dot(W_norm, arch_norm.T)
        cos_matrix = np.clip(cos_matrix, -1, 1)
        angle_matrix = np.arccos(cos_matrix)

        min_angles = np.min(angle_matrix, axis=1)
        theta_c = np.median(min_angles)

        empty_idx = np.where(min_angles > 2 * theta_c)[0]

        if len(empty_idx) < N * 0.05:
            return W

        min_angles_arch = np.min(angle_matrix, axis=0)
        promising_idx = np.where(min_angles_arch > theta_c)[0]

        if len(promising_idx) == 0:
            promising_idx = np.argsort(-min_angles_arch)[:len(empty_idx)]

        n_remove = min(len(empty_idx), N // 4)
        n_remove = max(1, int(n_remove * self.delta_c))
        n_add = min(n_remove * self.c, len(promising_idx))

        remove_idx = empty_idx[:n_remove]
        remaining = np.delete(np.arange(N), remove_idx)

        new_weights = []
        for idx in promising_idx[:n_add]:
            w_new = cone_weight_generator(
                archive_objs[idx], Z, Znad, M, self.rng,
                cone_angle=self.phi
            )
            new_weights.append(w_new)

        if len(new_weights) > 0:
            W_new = np.vstack([W[remaining]] + new_weights)
        else:
            W_new = W[remaining]

        if W_new.shape[0] < N:
            extra = W_new.copy()
            while W_new.shape[0] < N:
                if self.rng.random() < self.delta_r:
                    j = self.rng.integers(len(extra))
                    w_pert = extra[j] * self.rng.uniform(0.9, 1.1, M)
                    w_pert /= np.sum(w_pert)
                    w_pert = np.maximum(w_pert, 1e-6)
                    w_pert /= np.sum(w_pert)
                else:
                    w_pert = self.rng.dirichlet(np.ones(M))
                W_new = np.vstack([W_new, w_pert.reshape(1, -1)])
            W_new = W_new[:N]
        elif W_new.shape[0] > N:
            W_new = W_new[:N]

        return W_new
