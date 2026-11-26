import unittest
from unittest.mock import patch
from src.preprocess import build_selection_input, SelectionInput, EvidenceUnit
from src.algorithms import SelectionResult, dynamic_programming
from src.experiment import check_selection
from src.improved_selection import (contains_tokens, dp_entity_expansion, dp_static_fill,
                                    entity_expansion_trace, static_fill_trace)


class ImprovedSelectionTests(unittest.TestCase):
    def test_full_contiguous_match(self):
        self.assertTrue(contains_tokens(['met','new','york','today'],['new','york']))
        self.assertFalse(contains_tokens(['new','old','york'],['new','york']))
        self.assertFalse(contains_tokens(['york','new'],['new','york']))

    def test_no_substring_match(self):
        self.assertFalse(contains_tokens(['woodson'],['wood']))
        self.assertFalse(contains_tokens(['wood'],[]))

    def test_discovery_dedup_case_and_zero_coverage(self):
        item=build_selection_input('q','alpha',[['Source',['ALPHA meets NEW York.']],
                                                ['New York',['other','more']]])
        first=dynamic_programming(item,30)
        result,trace=entity_expansion_trace(item,30)
        self.assertEqual(trace['discovered_entity_titles'],['New York'])
        self.assertEqual(trace['added_indices'],[1,2])
        self.assertEqual(result.selected_indices,(0,1,2))
        self.assertTrue(all(item.evidence_units[i].mask==0 for i in trace['added_indices']))
        self.assertTrue(set(first.selected_indices)<=set(result.selected_indices))
        check_selection(item,30,result)

    def test_exclude_selected_titles_empty_and_stopwords(self):
        item=build_selection_input('q','alpha',[['Source',['alpha Source and the']],
                                               ['the',['and']],['',['none']]])
        _,trace=entity_expansion_trace(item,30)
        self.assertEqual(trace['discovered_entity_titles'],[])

    def test_no_entity_or_budget(self):
        item=build_selection_input('q','alpha',[['Source',['alpha Target']],['Target',['other']]])
        for budget in (0,3):
            result,trace=entity_expansion_trace(item,budget)
            self.assertEqual(trace['added_indices'],[])
            self.assertEqual(result,dynamic_programming(item,budget))
        empty=build_selection_input('q','alpha',[['Source',['alpha']]])
        self.assertEqual(dp_entity_expansion(empty,30),dynamic_programming(empty,30))

    def test_no_cross_sentence_match(self):
        item=build_selection_input('q','alpha beta',[['Source',['alpha New','York beta']],
                                                   ['New York',['other']]])
        _,trace=entity_expansion_trace(item,30)
        self.assertEqual(trace['discovered_entity_titles'],[])

    def test_order_and_skip_oversized(self):
        units=(EvidenceUnit(0,'Source',0,'Target',2,('alpha',),1),
               EvidenceUnit(1,'Target',2,'',1,(),0),
               EvidenceUnit(2,'Target',0,'',20,(),0),
               EvidenceUnit(3,'Target',1,'',3,(),0),
               EvidenceUnit(4,'Target',1,'',2,(),0),
               EvidenceUnit(5,'Target',1,'',2,(),0))
        item=SelectionInput('q','alpha',('alpha',),units)
        result,trace=entity_expansion_trace(item,7)
        self.assertEqual(trace['stage_two_candidate_indices'],[2,4,5,3,1])
        self.assertEqual(trace['added_indices'],[4,5,1])
        self.assertEqual(result.selected_indices,(0,1,4,5))
        check_selection(item,7,result)
        self.assertEqual(entity_expansion_trace(item,7),(result,trace))

    def test_coverage_priority_in_sort(self):
        item=SelectionInput('q','',('a','b'),(
            EvidenceUnit(0,'Source',0,'Target',1,(),3),
            EvidenceUnit(1,'Target',0,'',5,(),0),
            EvidenceUnit(2,'Target',3,'',3,(),1)))
        with patch('src.improved_selection.dynamic_programming',return_value=SelectionResult((0,),1,3,2)):
            _,trace=entity_expansion_trace(item,10)
        self.assertEqual(trace['stage_two_candidate_indices'],[2,1])

    def test_static_fill_fixed_sort_and_repeated_coverage(self):
        item=build_selection_input('q','alpha',[['Source',['alpha','alpha alpha','alpha','none']]])
        first=dynamic_programming(item,7)
        result,trace=static_fill_trace(item,7)
        self.assertEqual(trace['discovered_entity_titles'],[])
        self.assertEqual(trace['stage_two_candidate_indices'],[2,1])
        self.assertEqual(trace['added_indices'],[2,1])
        self.assertEqual(result.selected_indices,(0,1,2))
        self.assertTrue(set(first.selected_indices)<=set(result.selected_indices))
        check_selection(item,7,result)
        self.assertEqual(dp_static_fill(item,7),result)

    def test_both_methods_consistent_and_preserve_dp(self):
        item=build_selection_input('q','alpha beta',[['Source',['alpha Target','beta']],
                                                   ['Target',['alpha','none']]])
        for budget in range(20):
            first=dynamic_programming(item,budget)
            for method in (dp_entity_expansion,dp_static_fill):
                result=method(item,budget)
                check_selection(item,budget,result)
                self.assertTrue(set(first.selected_indices)<=set(result.selected_indices))
                self.assertGreaterEqual(result.coverage_count,first.coverage_count)

    def test_no_recursive_third_round(self):
        item=build_selection_input('q','alpha',[['Source',['alpha Target']],
                                                ['Target',['Bridge']],['Bridge',['other']]])
        result,trace=entity_expansion_trace(item,30)
        self.assertEqual(trace['discovered_entity_titles'],['Target'])
        self.assertEqual(result.selected_indices,(0,1))

    def test_empty_candidates(self):
        item=build_selection_input('q','alpha',[])
        for method in (dp_entity_expansion,dp_static_fill):
            self.assertEqual(method(item,120),SelectionResult((),0,0,0))

    def test_static_fill_skips_oversized_and_zero_coverage(self):
        item=SelectionInput('q','',('a','b'),(
            EvidenceUnit(0,'S',0,'',1,(),3),
            EvidenceUnit(1,'T',0,'',10,(),3),
            EvidenceUnit(2,'U',0,'',2,(),1),
            EvidenceUnit(3,'V',0,'',1,(),0)))
        with patch('src.improved_selection.dynamic_programming',return_value=SelectionResult((0,),1,3,2)):
            result,trace=static_fill_trace(item,3)
        self.assertEqual(trace['stage_two_candidate_indices'],[1,2])
        self.assertEqual(trace['added_indices'],[2])
        check_selection(item,3,result)
