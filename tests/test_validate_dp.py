import unittest
from src.algorithms import SelectionResult
from src.preprocess import EvidenceUnit, SelectionInput
from src.validate_dp import enumerate_subsets, exhaustive_search, validate_budget


def instance(specs):
    return SelectionInput('synthetic', '', ('alpha', 'beta', 'gamma'), tuple(
        EvidenceUnit(i, '', i, '', length, (), mask)
        for i, (length, mask) in enumerate(specs)))


class ExhaustiveValidationTests(unittest.TestCase):
    def test_subset_count(self):
        report = exhaustive_search(instance([(1, 1)] * 12), 12)
        self.assertEqual(report['subset_count'], 4096)
        self.assertEqual(report['feasible_subset_count'], 4096)

    def test_empty_subset(self):
        results = list(enumerate_subsets(instance([(1, 1)])))
        self.assertEqual(results[0], SelectionResult((), 0, 0, 0))
        self.assertEqual(exhaustive_search(instance([]), 0)['optimal_selected_indices'], [[]])

    def test_budget_filter(self):
        report = exhaustive_search(instance([(2, 1), (3, 2)]), 3)
        self.assertEqual(report['feasible_subset_count'], 3)
        self.assertEqual(report['optimal_selected_indices'], [[0]])

    def test_deduplicated_coverage(self):
        results = list(enumerate_subsets(instance([(1, 3), (1, 3)])))
        self.assertEqual(results[-1], SelectionResult((0, 1), 2, 3, 2))

    def test_coverage_priority(self):
        report = exhaustive_search(instance([(1, 1), (5, 6)]), 5)
        self.assertEqual(report['optimal_selected_indices'], [[1]])

    def test_minimum_length_priority(self):
        report = exhaustive_search(instance([(3, 1), (2, 2)]), 3)
        self.assertEqual(report['optimal_selected_indices'], [[1]])

    def test_final_mask_priority(self):
        report = exhaustive_search(instance([(2, 2), (2, 1)]), 2)
        self.assertEqual(report['optimal_selected_indices'], [[1]])

    def test_all_tied_optima(self):
        report = exhaustive_search(instance([(2, 1), (2, 1)]), 2)
        self.assertEqual(report['optimal_solution_count'], 2)
        self.assertEqual(report['optimal_selected_indices'], [[0], [1]])
        # Both optimal selections are accepted, regardless of DP's own tie choice.
        for index in (0, 1):
            checked = validate_budget(instance([(2, 1), (2, 1)]), 2,
                                      SelectionResult((index,), 2, 1, 1))
            self.assertEqual(checked['status'], 'PASS')

    def test_validation_pass(self):
        checked = validate_budget(instance([(2, 1), (2, 6)]), 4)
        self.assertEqual(checked['status'], 'PASS')
        self.assertEqual(checked['failure_reasons'], [])

    def test_path_corruption_is_reported(self):
        checked = validate_budget(instance([(2, 1)]), 2,
                                  SelectionResult((0, 0), 2, 1, 1))
        self.assertEqual(checked['status'], 'FAIL')
        for name in ('no_duplicate_indices', 'path_length_consistent',
                     'within_budget', 'selection_is_enumerated_optimum'):
            self.assertIn(name, checked['failure_reasons'])

    def test_mask_and_count_corruption_is_reported(self):
        checked = validate_budget(instance([(2, 1)]), 2,
                                  SelectionResult((0,), 2, 2, 2))
        self.assertEqual(checked['status'], 'FAIL')
        self.assertIn('path_mask_consistent', checked['failure_reasons'])
        self.assertIn('path_coverage_count_consistent', checked['failure_reasons'])


if __name__ == '__main__':
    unittest.main()
