"""Analyze fixed selections, never tune or re-run selection algorithms."""
from dataclasses import asdict
import csv
import json
from statistics import mean

from .experiment import RESULTS, METHODS, BUDGETS, load_inputs, write_json
from .preprocess import DATA_PATH


def change_counts(pairs):
    pairs = list(pairs)
    return {'increase': sum(b > a for a, b in pairs),
            'unchanged': sum(b == a for a, b in pairs),
            'decrease': sum(b < a for a, b in pairs)}


def analyze(inputs, rows):
    lookup = {(r['question_id'], r['method'], r['budget']): r for r in rows}
    def row(qid, method, budget):
        return lookup[(qid, method, budget)]
    transitions, phenomena = [], []
    categories = {key: [] for key in 'ABCDEF'}
    for method in METHODS:
        for low, high in zip(BUDGETS, BUDGETS[1:]):
            pairs = [(row(x._id, method, low), row(x._id, method, high)) for x in inputs]
            event = {'method': method, 'from_budget': low, 'to_budget': high,
                     'coverage': change_counts((a['coverage_count'], b['coverage_count']) for a,b in pairs),
                     'evidence_recall': change_counts((a['evidence_recall'], b['evidence_recall']) for a,b in pairs),
                     'full_evidence_transitions': {f'{a}->{b}': sum(
                         x['full_evidence'] == a and y['full_evidence'] == b for x,y in pairs)
                         for a,b in ((False,False),(False,True),(True,False),(True,True))},
                     'avg_length_delta': mean(b['total_length']-a['total_length'] for a,b in pairs),
                     'avg_runtime_ms_delta': mean(b['runtime_ms']-a['runtime_ms'] for a,b in pairs)}
            transitions.append(event)
            for a,b in pairs:
                labels = []
                if method == 'dynamic_programming' and b['coverage_count'] >= a['coverage_count'] and b['evidence_recall'] < a['evidence_recall']:
                    labels.append('dp_recall_decrease_with_nondecreasing_coverage')
                if method == 'greedy' and b['coverage_count'] < a['coverage_count']:
                    labels.append('greedy_coverage_decrease')
                if method == 'greedy' and b['evidence_recall'] < a['evidence_recall']:
                    labels.append('greedy_recall_decrease')
                for label in labels:
                    phenomena.append({'phenomenon': label, 'question_id': a['question_id'],
                                      'from_budget': low, 'to_budget': high,
                                      'before': a, 'after': b})
    for item in inputs:
        group = [row(item._id, method, 120) for method in METHODS]
        static, greedy, dp = group
        flags = {
            'A': dp['coverage_count'] > greedy['coverage_count'] and dp['evidence_recall'] < greedy['evidence_recall'],
            'B': any(dp['coverage_count'] == other['coverage_count'] and dp['total_length'] < other['total_length'] for other in group[:2]) and not dp['full_evidence'],
            'C': any(a['coverage_count'] == b['coverage_count'] and a['evidence_recall'] != b['evidence_recall'] for a in group for b in group),
            'D': any(a['full_evidence'] != b['full_evidence'] for a in group for b in group),
            'E': any(p['question_id'] == item._id and p['phenomenon'] == 'dp_recall_decrease_with_nondecreasing_coverage' for p in phenomena),
            'F': greedy['coverage_count'] < dp['coverage_count'],
        }
        for label, found in flags.items():
            if found:
                categories[label].append(item._id)
    return {'transitions': transitions,
            'phenomenon_counts': {label: sum(p['phenomenon'] == label for p in phenomena) for label in (
                'dp_recall_decrease_with_nondecreasing_coverage', 'greedy_coverage_decrease', 'greedy_recall_decrease')},
            'phenomena': phenomena}, categories


def extract_cases(inputs, rows, categories):
    # Annotations are used only to explain already persisted selections.
    raw = json.loads(DATA_PATH.read_text())[:100]
    gold_by_id = {r['_id']: sorted(set(tuple(p) for p in r['supporting_facts'])) for r in raw}
    lookup = {(r['question_id'], r['method'], r['budget']): r for r in rows}
    representatives = {label: ids[:3] for label, ids in categories.items()}
    chosen = {qid for ids in representatives.values() for qid in ids}
    if len(chosen) < 2:
        raise ValueError('Fewer than two distinct explanatory cases found')
    def detail(item, budgets):
        units = {u.index: u for u in item.evidence_units}
        by_id = {(u.title, u.sentence_id): u for u in item.evidence_units}
        gold = gold_by_id[item._id]
        selections = []
        for budget in budgets:
            for method in METHODS:
                result = lookup[(item._id, method, budget)]
                selected = {tuple(p) for p in result['selected_evidence_ids']}
                selections.append({**result,
                    'selected_units': [asdict(units[i]) for i in result['selected_indices']],
                    'missing_supporting_units': [asdict(by_id[p]) for p in gold if p not in selected]})
        return {'question_id': item._id, 'question': item.question, 'keywords': item.keywords,
                'categories': [label for label, ids in categories.items() if item._id in ids],
                'representative_for': [label for label, ids in representatives.items() if item._id in ids],
                'reference_supporting_units': [asdict(by_id[p]) for p in gold], 'selections': selections}
    return {'category_match_counts': {label: len(ids) for label, ids in categories.items()},
            'representative_ids_by_category': representatives,
            'cases': [detail(x, BUDGETS if x._id in categories['E'] else (120,)) for x in inputs if x._id in chosen],
            'first_question_full_candidates': detail(inputs[0], BUDGETS)}


def main():
    inputs = load_inputs()
    payload = json.loads((RESULTS / 'per_question.json').read_text())
    rows = payload['records']
    expected = {(x._id, m, b) for x in inputs for m in METHODS for b in BUDGETS}
    if len(rows) != 900 or {(r['question_id'],r['method'],r['budget']) for r in rows} != expected:
        raise ValueError('Expected 900 unique complete benchmark records')
    analysis, categories = analyze(inputs, rows)
    cases = extract_cases(inputs, rows, categories)
    write_json(RESULTS / 'budget_analysis.json', analysis)
    write_json(RESULTS / 'cases.json', cases)
    with (RESULTS / 'metrics.csv').open() as stream:
        metrics = list(csv.DictReader(stream))
    lines = ['Benchmark: 100 questions, 3 methods, budgets 60/120/240; 900 records',
             'Environment: ' + json.dumps(payload['environment'], ensure_ascii=False),
             'method,budget,num_questions,avg_coverage,avg_length,avg_evidence_recall,full_evidence_rate,avg_runtime_ms']
    for r in metrics:
        lines.append(','.join(r.values()))
    lines += ['DP correctness: ' + json.dumps(payload['correctness']),
              'Budget changes (increase/unchanged/decrease):']
    lines += [json.dumps(t, ensure_ascii=False) for t in analysis['transitions']]
    lines += ['Phenomena: ' + json.dumps(analysis['phenomenon_counts']),
              'Case category matches: ' + json.dumps(cases['category_match_counts']),
              'Saved representative counts: ' + json.dumps({k:len(v) for k,v in cases['representative_ids_by_category'].items()}),
              'Distinct representative questions: ' + str(len(cases['cases']))]
    lines += [str(RESULTS / name) for name in ('metrics.csv','per_question.json','cases.json','budget_analysis.json','benchmark_output.txt')]
    output = '\n'.join(lines) + '\n'
    (RESULTS / 'benchmark_output.txt').write_text(output)
    print(output, end='')


if __name__ == '__main__':
    main()
