import pytest
import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from utils.weights import riesz_s_energy, das_dennis, compute_weight_neighborhoods
from utils.normalization import dynamic_normalization
from utils.mdp import median_dispersion_population
from utils.operators import sbx_crossover, polynomial_mutation
from utils.dominance import pareto_dominance
from utils.cone_gen import cone_weight_generator
from core.archive import ExternalArchive


class TestWeights:
    def test_das_dennis_shape(self):
        W = das_dennis(3, 100)
        assert W.shape[1] == 3
        assert abs(W.shape[0] - 100) <= 10
        assert np.allclose(np.sum(W, axis=1), 1.0, atol=1e-6)

    def test_riesz_shape(self):
        W = riesz_s_energy(3, 100, seed=42)
        assert W.shape == (100, 3)
        assert np.allclose(np.sum(W, axis=1), 1.0, atol=1e-6)

    def test_neighborhoods(self):
        W = np.eye(3)
        B = compute_weight_neighborhoods(W, 2)
        assert len(B) == 3
        assert len(B[0]) == 2


class TestNormalization:
    def test_dynamic_normalization(self):
        pop = np.array([[1, 2], [3, 4], [5, 6]])
        Z = np.array([10, 10])
        Znad = np.array([0, 0])
        Z_new, Znad_new = dynamic_normalization(pop, Z, Znad)
        assert np.allclose(Z_new, [1, 2])
        assert np.allclose(Znad_new, [5, 6])


class TestMDP:
    def test_mdp_value(self):
        pop = np.random.rand(10, 2)
        W = np.random.dirichlet(np.ones(2), 10)
        mdp = median_dispersion_population(pop, W)
        assert isinstance(mdp, float)
        assert mdp >= 0


class TestOperators:
    def test_sbx_crossover(self):
        rng = np.random.default_rng(42)
        p1 = np.array([0.3, 0.7])
        p2 = np.array([0.6, 0.2])
        child = sbx_crossover(p1, p2, np.zeros(2), np.ones(2), 1.0, 20.0, rng)
        assert len(child) == 2
        assert np.all(child >= 0) and np.all(child <= 1)

    def test_polynomial_mutation(self):
        rng = np.random.default_rng(42)
        child = np.array([0.5, 0.5])
        mutated = polynomial_mutation(child, np.zeros(2), np.ones(2), 1.0, 20.0, rng)
        assert len(mutated) == 2
        assert np.all(mutated >= 0) and np.all(mutated <= 1)


class TestArchive:
    def test_archive_update(self):
        arch = ExternalArchive()
        arch.update(np.array([1.0, 2.0]), np.array([0.5, 0.5]))
        assert len(arch) == 1
        arch.update(np.array([0.5, 1.5]), np.array([0.3, 0.3]))
        assert len(arch) == 1

    def test_dominance(self):
        assert pareto_dominance(np.array([1, 2]), np.array([3, 4]))
        assert not pareto_dominance(np.array([3, 4]), np.array([1, 2]))
        assert not pareto_dominance(np.array([1, 2]), np.array([1, 2]))
