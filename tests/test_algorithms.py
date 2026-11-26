"""Synthetic cases only; real-data benchmarking is reserved for later stages."""
from dataclasses import FrozenInstanceError
import unittest
from src.preprocess import EvidenceUnit, SelectionInput
from src.algorithms import SelectionResult, static_ranking, greedy, dynamic_programming

ALGORITHMS = (static_ranking, greedy, dynamic_programming)


def example(specs, m=4):
    """Each spec is (original index, length, mask)."""
    keywords = tuple('keyword' + str(i) for i in range(m))
    units = tuple(EvidenceUnit(i, '', i, '', length,
                              tuple(k for j, k in enumerate(keywords) if mask & (1 << j)), mask)
                  for i, length, mask in specs)
    return SelectionInput('synthetic', '', keywords, units)


class AlgorithmTests(unittest.TestCase):
    def check_result(self, function, item, budget):
        result = function(item, budget)
        self.assertIsInstance(result, SelectionResult)
        ids = result.selected_indices
        self.assertEqual(ids, tuple(sorted(set(ids))))
        units = {u.index: u for u in item.evidence_units}
        self.assertTrue(set(ids) <= units.keys())
        self.assertEqual(result.total_length, sum(units[i].length for i in ids))
        mask = 0
        for i in ids:
            mask |= units[i].mask
        self.assertEqual(result.covered_mask, mask)
        self.assertEqual(result.coverage_count, bin(mask).count('1'))
        self.assertLessEqual(result.total_length, budget)
        return result

    def test_budget_and_result_consistency(self):
        item = example([(2, 3, 3), (0, 2, 6), (1, 5, 12)])
        for function in ALGORITHMS:
            for budget in range(11):
                with self.subTest(algorithm=function.__name__, budget=budget):
                    self.check_result(function, item, budget)

    def test_empty_candidates(self):
        for f in ALGORITHMS:
            self.assertEqual(self.check_result(f, example([]), 10), SelectionResult((), 0, 0, 0))

    def test_zero_budget(self):
        for f in ALGORITHMS:
            self.assertEqual(self.check_result(f, example([(0, 1, 1)]), 0).selected_indices, ())

    def test_no_coverage(self):
        for f in ALGORITHMS:
            self.assertEqual(self.check_result(f, example([(0, 0, 0), (1, 2, 0)], 0), 5).selected_indices, ())

    def test_exact_remaining_budget(self):
        for f in ALGORITHMS:
            self.assertEqual(self.check_result(f, example([(0, 2, 1), (1, 3, 2)]), 5).selected_indices, (0, 1))

    def test_skip_oversized_and_continue(self):
        for f in ALGORITHMS:
            self.assertEqual(self.check_result(f, example([(0, 10, 15), (1, 2, 1)]), 2).selected_indices, (1,))

    def test_static_fixed_ranking(self):
        item = example([(3, 2, 1), (2, 3, 3), (1, 3, 3), (0, 4, 7)])
        self.assertEqual(static_ranking(item, 4).selected_indices, (0,))
        self.assertEqual(static_ranking(example([(2, 3, 3), (1, 2, 3)]), 3).selected_indices, (1,))
        self.assertEqual(static_ranking(example([(2, 2, 3), (1, 2, 3)]), 2).selected_indices, (1,))

    def test_static_repeated_coverage(self):
        result = static_ranking(example([(0, 2, 1), (1, 2, 1)]), 4)
        self.assertEqual(result, SelectionResult((0, 1), 4, 1, 1))

    def test_greedy_updates_gain(self):
        item = example([(0, 2, 3), (1, 3, 3), (2, 2, 4)])
        self.assertEqual(greedy(item, 5).selected_indices, (0, 2))

    def test_greedy_ratio_ties(self):
        self.assertEqual(greedy(example([(0, 4, 3), (1, 2, 4)]), 4).selected_indices, (1,))
        self.assertEqual(greedy(example([(2, 2, 2), (1, 2, 1)]), 2).selected_indices, (1,))

    def test_greedy_stops_at_zero_gain(self):
        self.assertEqual(greedy(example([(0, 1, 1), (1, 2, 1)]), 10).selected_indices, (0,))

    def test_zero_length(self):
        for f in ALGORITHMS:
            self.assertEqual(self.check_result(f, example([(0, 0, 1), (1, 0, 2), (2, 0, 0)]), 0),
                             SelectionResult((0, 1), 0, 3, 2))
        self.assertEqual(greedy(example([(0, 1, 1), (1, 0, 1)]), 1).selected_indices, (1,))

    def test_dp_known_optimum_and_greedy_counterexample(self):
        item = example([(0, 4, 7), (1, 3, 3), (2, 3, 12)], 4)
        self.assertEqual(self.check_result(greedy, item, 6), SelectionResult((0,), 4, 7, 3))
        self.assertEqual(self.check_result(dynamic_programming, item, 6), SelectionResult((1, 2), 6, 15, 4))

    def test_dp_no_repeated_unit(self):
        self.assertEqual(self.check_result(dynamic_programming, example([(0, 2, 1)]), 8),
                         SelectionResult((0,), 2, 1, 1))

    def test_dp_prefers_lower_cost(self):
        self.assertEqual(dynamic_programming(example([(0, 4, 3), (1, 2, 5)]), 4).selected_indices, (1,))

    def test_dp_final_mask_tie(self):
        self.assertEqual(dynamic_programming(example([(0, 2, 2), (1, 2, 1)]), 2).selected_indices, (1,))

    def test_dp_skip_tie_and_recovery(self):
        item = example([(0, 1, 1), (1, 1, 2), (2, 2, 3)])
        self.assertEqual(dynamic_programming(item, 2).selected_indices, (0, 1))

    def test_dp_ascending_predecessor_tie(self):
        # Mask 7 can be reached from masks 5 and 6 with equal cost 3.
        # No skip path to mask 7 fits budget 3; predecessor 5 must win.
        item = example([(0, 2, 5), (1, 2, 6), (2, 1, 3)], 3)
        self.assertEqual(dynamic_programming(item, 3), SelectionResult((0, 2), 3, 7, 3))

    def test_result_immutable_and_budget_validation(self):
        result = SelectionResult((), 0, 0, 0)
        with self.assertRaises(FrozenInstanceError):
            result.total_length = 1
        for f in ALGORITHMS:
            with self.assertRaises(ValueError):
                f(example([]), -1)
            with self.assertRaises(TypeError):
                f(example([]), 1.5)


if __name__ == '__main__':
    unittest.main()
