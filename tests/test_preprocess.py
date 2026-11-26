import unittest
from dataclasses import fields
from src.preprocess import (
    STOPWORDS, SelectionInput, EvaluationReference, tokenize, extract_keywords,
    build_selection_input, preprocess_records,
)


class PreprocessTests(unittest.TestCase):
    def test_regex_tokenization(self):
        self.assertEqual(tokenize("Foo-bar_42, café! A1"), ['foo', 'bar', '42', 'caf', 'a1'])

    def test_case_normalization(self):
        self.assertEqual(tokenize('AbC XYZ'), ['abc', 'xyz'])
        self.assertEqual(extract_keywords('APPLE apple Apple'), ('apple',))

    def test_exact_stopwords(self):
        expected = '''a an the of to in on at by for with from and or
        is are was were be been being do does did what which who whom whose
        where when why how this that these those it its he she his her
        their they them as than have has had'''.split()
        self.assertEqual(STOPWORDS, frozenset(expected))
        self.assertEqual(extract_keywords(' '.join(expected)), ())
        self.assertEqual(extract_keywords('not but about'), ('not', 'but', 'about'))

    def test_short_tokens_and_numbers(self):
        self.assertEqual(extract_keywords('x ab a1 0 12 123 abc'), ('0', '12', '123', 'abc'))

    def test_ordered_deduplication(self):
        self.assertEqual(extract_keywords('beta alpha beta gamma alpha'), ('beta', 'alpha', 'gamma'))

    def test_limit(self):
        words = ['word' + str(i) for i in range(15)]
        self.assertEqual(extract_keywords(' '.join(words)), tuple(words[:12]))

    def test_title_length_match_and_mask(self):
        item = build_selection_input('id', 'Alpha beta gamma', [['ALPHA title', ['Beta beta!']]])
        unit = item.evidence_units[0]
        self.assertEqual(unit.length, 4)
        self.assertEqual(unit.keywords, ('alpha', 'beta'))
        self.assertEqual(unit.mask, 0b011)
        self.assertEqual(unit.title, 'ALPHA title')

    def test_sentence_ids_and_original_order(self):
        item = build_selection_input('id', 'alpha beta gamma',
                                     [['Z', ['gamma', 'alpha']], ['A', ['beta', 'none']]])
        self.assertEqual([(u.index, u.title, u.sentence_id, u.sentence, u.mask)
                          for u in item.evidence_units],
                         [(0, 'Z', 0, 'gamma', 4), (1, 'Z', 1, 'alpha', 1),
                          (2, 'A', 0, 'beta', 2), (3, 'A', 1, 'none', 0)])

    def test_annotation_isolation(self):
        record = dict(_id='id', question='alpha beta', context=[['Alpha', ['Beta']]],
                      answer='secret', supporting_facts=[['Alpha', 0]])
        before, refs = preprocess_records([record])
        record.update(answer='changed', supporting_facts=[['Other', 99]])
        after, changed_refs = preprocess_records([record])
        self.assertEqual(before, after)
        self.assertNotEqual(refs, changed_refs)
        self.assertEqual({f.name for f in fields(SelectionInput)},
                         {'_id', 'question', 'keywords', 'evidence_units'})
        self.assertEqual({f.name for f in fields(EvaluationReference)},
                         {'_id', 'answer', 'supporting_facts'})
        self.assertFalse(hasattr(before[0], 'answer'))
        self.assertFalse(hasattr(before[0], 'supporting_facts'))

    def test_first_100_without_reordering(self):
        records = [dict(_id=str(200-i), question='', context=[], answer='', supporting_facts=[])
                   for i in range(105)]
        inputs, refs = preprocess_records(records)
        self.assertEqual([x._id for x in inputs], [r['_id'] for r in records[:100]])
        self.assertEqual([x._id for x in refs], [x._id for x in inputs])


if __name__ == '__main__':
    unittest.main()
