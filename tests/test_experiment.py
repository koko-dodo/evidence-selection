import unittest
from unittest.mock import patch
from src.algorithms import SelectionResult
from src.preprocess import build_selection_input, build_evaluation_reference
from src.experiment import (timed_selection, check_selection, select_all, check_dp_properties,
                            evaluate_fixed, METHODS, BUDGETS)


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.item=build_selection_input('q','alpha beta', [['T',['alpha','beta']]])

    def test_budget_and_record_integrity(self):
        for result in (SelectionResult((0,),999,1,1),SelectionResult((0,0),2,1,1),
                       SelectionResult((0,),2,2,1)):
            with self.assertRaises(ValueError): check_selection(self.item,1,result)

    def test_dp_optimality_and_monotonicity_checks(self):
        fixed=select_all([self.item])
        fixed[('q','dynamic_programming',60)]=(SelectionResult((),0,0,0),0)
        with self.assertRaises(ValueError): check_dp_properties([self.item],fixed)
        fixed=select_all([self.item])
        fixed[('q','dynamic_programming',120)]=(SelectionResult((0,1),999,3,2),0)
        with self.assertRaises(ValueError): check_dp_properties([self.item],fixed)

    def test_record_count_check(self):
        with self.assertRaises(ValueError): check_dp_properties([self.item],{})

    def test_reproducible_selection(self):
        a=select_all([self.item]); b=select_all([self.item])
        self.assertEqual(len(a),9)
        self.assertEqual({k:v[0] for k,v in a.items()},{k:v[0] for k,v in b.items()})
        refs={'q':build_evaluation_reference('q','unused',[['T',0]])}
        self.assertEqual(len(evaluate_fixed([self.item],a,refs)),9)

    def test_timer_wraps_only_algorithm_call(self):
        events=[]
        def clock():
            events.append('clock')
            return len(events)*1000
        def algorithm(item,budget):
            events.append('algorithm')
            return SelectionResult((),0,0,0)
        with patch('src.experiment.time.perf_counter_ns',side_effect=clock), patch('src.experiment.evaluate',side_effect=AssertionError('evaluation during timing')):
            result,runtime=timed_selection(algorithm,self.item,60)
        self.assertEqual(events,['clock','algorithm','clock']*5)
        self.assertEqual(runtime,0.002)

    def test_nondeterminism_rejected(self):
        calls=iter([SelectionResult((),0,0,0),SelectionResult((0,),2,1,1)]*3)
        with self.assertRaises(ValueError):
            timed_selection(lambda x,b: next(calls),self.item,60)

    def test_warmup_and_selection_before_evaluation(self):
        with patch('src.experiment.evaluate',side_effect=AssertionError('premature evaluation')):
            with patch.dict(METHODS,{k:unittest.mock.Mock(wraps=v) for k,v in METHODS.items()},clear=True):
                select_all([self.item])
                for fn in METHODS.values(): self.assertEqual(fn.call_count,1+len(BUDGETS)*5)

    def test_actual_over_budget_selection_rejected(self):
        with self.assertRaises(ValueError):
            check_selection(self.item, 1, SelectionResult((0,), 2, 1, 1))

    def test_dp_budget_monotonicity_violation(self):
        fixed=select_all([self.item])
        for name in METHODS:
            fixed[('q',name,120)]=(SelectionResult((),0,0,0),0)
        with self.assertRaisesRegex(ValueError, 'DP coverage decreased'):
            check_dp_properties([self.item],fixed)

    def test_five_call_median(self):
        ticks=[0,1_000_000,0,9_000_000,0,3_000_000,0,5_000_000,0,7_000_000]
        with patch('src.experiment.time.perf_counter_ns',side_effect=ticks):
            _,runtime=timed_selection(lambda x,b: SelectionResult((),0,0,0),self.item,60)
        self.assertEqual(runtime,5)
