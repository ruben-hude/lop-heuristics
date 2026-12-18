import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ga import genetic_algorithm, greedy_order, ppx_child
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

    def test_ppx_child_preserves_parent_relative_order(self):
        rng = np.random.default_rng(6)
        a, b = rng.permutation(self.n), rng.permutation(self.n)
        child = ppx_child(a, b)
        self.assertTrue(is_permutation(child, self.n))
        self.assertEqual(ppx_child(a, a).tolist(), a.tolist())
        self.assertEqual(child[0], a[0])
        self.assertEqual(ppx_child(b, a)[0], b[0])

    def test_greedy_order_is_permutation_and_deterministic_without_noise(self):
        rng = np.random.default_rng(7)
        order = greedy_order(self.M, rng, 0.0)
        self.assertTrue(is_permutation(order, self.n))
        self.assertEqual(order.tolist(), greedy_order(self.M, rng, 0.0).tolist())

    def test_ga_variants_return_consistent_results(self):
        variants = [
            dict(crossover="ppx"),
            dict(mutation="bloc"),
            dict(survivor_rate=0.5, selection_pressure=2.0),
            dict(survivor_rate=0.5, selection_pressure=1.0),
            dict(initialisation="gloutonne", greedy_fraction=0.5, greedy_noise=0.2),
        ]
        for options in variants:
            rng = np.random.default_rng(8)
            perm, val, history = genetic_algorithm(
                self.M, rng, population_size=30, generations=8, local_search_rate=0.5, **options,
            )
            self.assertTrue(is_permutation(perm, self.n), str(options))
            self.assertEqual(val, objective(self.M, perm), str(options))
            self.assertEqual(history, sorted(history), str(options))

    def test_invalid_ga_options_raise(self):
        rng = np.random.default_rng(9)
        for options in (dict(crossover="xyz"), dict(mutation="xyz"), dict(initialisation="xyz"),
                        dict(survivor_rate=1.0), dict(selection_pressure=3)):
            with self.assertRaises(ValueError, msg=str(options)):
                genetic_algorithm(self.M, rng, population_size=10, generations=2, **options)

    def test_time_limit_stops_runs(self):
        import time
        rng = np.random.default_rng(5)
        t0 = time.perf_counter()
        ils(self.M, perturb_swap, 1, rng, time_limit=0.2)
        genetic_algorithm(self.M, rng, population_size=30, time_limit=0.2)
        self.assertLess(time.perf_counter() - t0, 3)


if __name__ == "__main__":
    unittest.main()
