import unittest
from src.preprocess import build_selection_input, build_evaluation_reference
from src.algorithms import SelectionResult
from src.evaluate import evaluate, aggregate


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.item = build_selection_input('q','alpha', [['A',['alpha','beta']],['B',['gamma']]])

    def score(self, ids, gold):
        ref = build_evaluation_reference('q','unused', gold)
        return evaluate(self.item, SelectionResult(tuple(ids),0,0,0),ref)

    def test_joint_id_matching_zero(self):
        self.assertEqual(self.score([1,2],[['A',0]])['evidence_recall'],0)

    def test_dedup_partial_recall(self):
        r = self.score([0],[['A',0],['A',0],['B',0]])
        self.assertEqual(r['evidence_recall'],0.5)
        self.assertFalse(r['full_evidence'])

    def test_complete_recall(self):
        r = self.score([0,2],[['A',0],['B',0]])
        self.assertEqual(r['evidence_recall'],1)
        self.assertTrue(r['full_evidence'])

    def test_empty_or_missing_references_reported(self):
        for facts in ([],[['Missing',0]],[['A',9]]):
            with self.assertRaises(ValueError): self.score([],facts)

    def test_macro_average_and_full_rate(self):
        rows = [dict(coverage_count=1,total_length=2,runtime_ms=3,**self.score([0],[['A',0]])),
                dict(coverage_count=0,total_length=0,runtime_ms=1,**self.score([],[['A',0],['B',0]]))]
        result=aggregate(rows)
        self.assertEqual(result['avg_evidence_recall'],0.5)
        self.assertEqual(result['full_evidence_rate'],0.5)
