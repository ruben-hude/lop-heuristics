import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ga import genetic_algorithm
from ils import ils
from lop import (
    INSTANCES_DIR,
    load_instance,
    local_search_adjacent,
    local_search_insert,
    objective,
    perturb_circulaire,
    perturb_insert,
    perturb_swap,
)

INSTANCE = INSTANCES_DIR / "groupe_A" / "instance_001.txt"


def naive_objective(M, perm):
    n = len(perm)
    return sum(M[perm[i], perm[j]] for i in range(n) for j in range(i + 1, n))


def is_permutation(perm, n):
    return sorted(np.asarray(perm).tolist()) == list(range(n))


class LopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.M = load_instance(INSTANCE)
        cls.n = cls.M.shape[0]

    def test_load_instance_dimensions(self):
        self.assertEqual(self.M.shape, (50, 50))

    def test_objective_matches_definition(self):
        rng = np.random.default_rng(0)
        for _ in range(5):
            perm = rng.permutation(self.n)
            self.assertEqual(objective(self.M, perm), naive_objective(self.M, perm))

    def test_local_searches_return_consistent_values(self):
        rng = np.random.default_rng(1)
        perm = rng.permutation(self.n)
        start = objective(self.M, perm)

        p, val = local_search_adjacent(self.M, perm, start)
        self.assertTrue(is_permutation(p, self.n))
        self.assertEqual(val, objective(self.M, p))
        self.assertGreaterEqual(val, start)

        p = local_search_insert(self.M, perm, rng)
        self.assertTrue(is_permutation(p, self.n))
        self.assertGreaterEqual(objective(self.M, p), start)

    def test_perturbations_keep_permutations(self):
        rng = np.random.default_rng(2)
        perm = rng.permutation(self.n)
        for perturb in (perturb_swap, perturb_insert, perturb_circulaire):
            self.assertTrue(is_permutation(perturb(perm, 4, rng), self.n), perturb.__name__)

    def test_ils_returns_consistent_result(self):
        rng = np.random.default_rng(3)
        perm, val, history = ils(self.M, perturb_swap, 1, rng, max_iter=50)
        self.assertTrue(is_permutation(perm, self.n))
        self.assertEqual(val, objective(self.M, perm))
        self.assertEqual(history[-1], val)
        self.assertEqual(len(history), 51)

    def test_ga_returns_consistent_result(self):
        for neighborhood in ("insert", "adjacent"):
            rng = np.random.default_rng(4)
            perm, val, history = genetic_algorithm(
                self.M, rng, population_size=30, generations=10,
                local_search_rate=0.5, ls_neighborhood=neighborhood,
            )
            self.assertTrue(is_permutation(perm, self.n), neighborhood)
            self.assertEqual(val, objective(self.M, perm))
            self.assertEqual(len(history), 10)
            self.assertEqual(history, sorted(history))

    def test_time_limit_stops_runs(self):
        import time
        rng = np.random.default_rng(5)
        t0 = time.perf_counter()
        ils(self.M, perturb_swap, 1, rng, time_limit=0.2)
        genetic_algorithm(self.M, rng, population_size=30, time_limit=0.2)
        self.assertLess(time.perf_counter() - t0, 3)


if __name__ == "__main__":
    unittest.main()
