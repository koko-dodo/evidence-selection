"""Exploratory same-sample experiment with fixed, annotation-free policies."""
from dataclasses import asdict
import csv
import hashlib
import json
import platform
from statistics import mean

from .improved_selection import (dp_entity_expansion, dp_static_fill,
                                 entity_expansion_trace, static_fill_trace)
from .algorithms import SelectionResult
from .evaluate import evaluate, aggregate
from .experiment import RESULTS, load_inputs, timed_selection, check_selection, write_json
from .preprocess import DATA_PATH, build_evaluation_reference

METHODS = {'dp_entity_expansion': (dp_entity_expansion, entity_expansion_trace),
           'dp_static_fill': (dp_static_fill, static_fill_trace)}
PROTECTED = ('metrics.csv', 'per_question.json', 'cases.json',
             'budget_analysis.json', 'benchmark_output.txt')


def main():
    protected_hashes = {name: hashlib.sha256((RESULTS / name).read_bytes()).hexdigest()
                        for name in PROTECTED}
    inputs = load_inputs()
    for function, _ in METHODS.values():
        function(inputs[0], 120)
    fixed = {}
    # Finish and freeze all selection decisions before accessing references or recall.
    for item in inputs:
        for name, (function, trace_function) in METHODS.items():
            result, runtime = timed_selection(function, item, 120)
            traced_result, trace = trace_function(item, 120)
            if result != traced_result:
                raise ValueError(f'{item._id}: trace replay differs')
            check_selection(item, 120, result)
            fixed[(item._id, name)] = (result, runtime, trace)
    baseline_payload = json.loads((RESULTS / 'per_question.json').read_text())
    baseline_rows = [r for r in baseline_payload['records'] if r['budget'] == 120]
    dp_rows = {r['question_id']: r for r in baseline_rows if r['method'] == 'dynamic_programming'}
    raw = json.loads(DATA_PATH.read_text())[:100]
    references = {r['_id']: build_evaluation_reference(r['_id'], r['answer'], r['supporting_facts'])
                  for r in raw}
    rows = []
    for item in inputs:
        base = dp_rows[item._id]
        base_result = SelectionResult(tuple(base['selected_indices']), base['total_length'],
                                      base['covered_mask'], base['coverage_count'])
        base_score = evaluate(item, base_result, references[item._id])
        if base_score['evidence_recall'] != base['evidence_recall']:
            raise ValueError('Stored DP baseline recall mismatch')
        for name in METHODS:
            result, runtime, trace = fixed[(item._id, name)]
            if trace['stage_one_indices'] != base['selected_indices']:
                raise ValueError(f'{item._id}: stage-one differs from original DP')
            if not set(base['selected_indices']) <= set(result.selected_indices):
                raise ValueError('Stage-one evidence was removed')
            score = evaluate(item, result, references[item._id])
            if result.coverage_count < base['coverage_count'] or score['evidence_recall'] < base['evidence_recall']:
                raise ValueError('Coverage or recall decreased')
            rows.append({'question_id': item._id, 'method': name, 'budget': 120,
                         **asdict(result), **score, 'runtime_ms': runtime, 'trace': trace})
    if len(rows) != 200:
        raise ValueError('Expected 200 improved results')
    metrics = [{'method': name, 'budget': 120, **aggregate([
        r for r in baseline_rows if r['method'] == name])}
        for name in ('static_ranking', 'greedy', 'dynamic_programming')]
    metrics += [{'method': name, 'budget': 120,
                 **aggregate([r for r in rows if r['method'] == name])} for name in METHODS]
    statistics = {}
    for name in METHODS:
        group = [r for r in rows if r['method'] == name]
        statistics[name] = {
            'questions_with_new_entities': sum(bool(r['trace']['discovered_entity_titles']) for r in group),
            'questions_with_added_evidence': sum(bool(r['trace']['added_indices']) for r in group),
            'questions_with_zero_keyword_additions': sum(any(
                next(x for x in inputs if x._id == r['question_id']).evidence_units[i].mask == 0
                for i in r['trace']['added_indices']) for r in group),
            'recall_increase': sum(r['evidence_recall'] > dp_rows[r['question_id']]['evidence_recall'] for r in group),
            'recall_unchanged': sum(r['evidence_recall'] == dp_rows[r['question_id']]['evidence_recall'] for r in group),
            'recall_decrease': sum(r['evidence_recall'] < dp_rows[r['question_id']]['evidence_recall'] for r in group),
            'avg_added_length': mean(r['total_length'] - dp_rows[r['question_id']]['total_length'] for r in group),
            'avg_runtime_ms_delta_vs_stage4_dp': mean(r['runtime_ms'] - dp_rows[r['question_id']]['runtime_ms'] for r in group)}
    entity_rows = [r for r in rows if r['method'] == 'dp_entity_expansion']
    improved = [r for r in entity_rows if r['evidence_recall'] > dp_rows[r['question_id']]['evidence_recall']]
    expanded = [r for r in entity_rows if r['trace']['added_indices']]
    discovered = [r for r in entity_rows if r['trace']['discovered_entity_titles']]
    representatives = (improved or expanded or discovered or entity_rows)[:3]
    cases = []
    for row in representatives:
        item = next(x for x in inputs if x._id == row['question_id'])
        units = {u.index: u for u in item.evidence_units}
        gold = set(references[item._id].supporting_facts)
        def describe(index):
            unit = units[index]
            return {**asdict(unit), 'is_reference_support': (unit.title, unit.sentence_id) in gold}
        trace = row['trace']
        cases.append({'question_id': item._id, 'question': item.question, 'keywords': item.keywords,
                      'discovered_entity_titles': trace['discovered_entity_titles'],
                      'stage_one_units': [describe(i) for i in trace['stage_one_indices']],
                      'stage_two_ranked_candidates': [describe(i) for i in trace['stage_two_candidate_indices']],
                      'added_units': [describe(i) for i in trace['added_indices']],
                      'reference_support_units': [describe(u.index) for u in item.evidence_units
                                                  if (u.title, u.sentence_id) in gold],
                      'decisions': trace['decisions'],
                      'remaining_after_stage_one': trace['remaining_after_stage_one'],
                      'remaining_after_stage_two': trace['remaining_after_stage_two'],
                      'before': dp_rows[item._id], 'after': row,
                      'static_fill': next(r for r in rows if r['question_id'] == item._id and r['method'] == 'dp_static_fill')})
    environment = {'python': platform.python_version(), 'os': platform.platform(),
                   'architecture': platform.machine(), 'processor': platform.processor(),
                   'timing': 'perf_counter_ns; one warmup per method; median of 5 full two-stage calls; mean of 100 medians',
                   'includes': 'DP, entity discovery or fill, sorting, result and trace construction',
                   'excludes': 'trace replay, input loading, preprocessing, evaluation, case analysis, logging, saving',
                   'baseline_timing': 'Stage 4 stored measurements; cross-run deltas, not paired overhead estimates',
                   'stage4_environment': baseline_payload['environment']}
    for name, checksum in protected_hashes.items():
        if hashlib.sha256((RESULTS / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f'Protected Stage 4 output changed: {name}')
    with (RESULTS / 'improved_metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(metrics)
    write_json(RESULTS / 'improved_cases.json', {
        'experiment_type': 'exploratory improvement on the same 100 questions; not independent generalization evidence',
        'environment': environment, 'statistics': statistics,
        'checks': {'status': 'PASS', 'records': 200, 'preserve_dp': True,
                   'budget_length_mask_valid': True, 'coverage_and_recall_nondecreasing': True,
                   'five_repeats_and_trace_replay_identical': True, 'stage4_files_unchanged': protected_hashes},
        'records': rows, 'representative_cases': cases})
    lines = ['Exploratory same-sample improvement: 100 questions, B=120; policies fixed before evaluation',
             'Environment: ' + json.dumps(environment),
             ','.join(metrics[0])]
    lines += [','.join(str(value) for value in row.values()) for row in metrics]
    lines += [name + ': ' + json.dumps(stats) for name, stats in statistics.items()]
    lines += ['Correctness PASS: 200 selections preserve DP, satisfy budget and direct length/mask checks; coverage/recall never decrease',
              'Stage 4 outputs unchanged; no policy tuning after evaluation.',
              'Representative cases: ' + ', '.join(r['question_id'] for r in representatives)]
    for case in cases:
        lines += [case['question_id'] + ': ' + case['question'],
                  'Stage one: ' + str(case['before']['selected_indices']),
                  'Entities: ' + str(case['discovered_entity_titles']),
                  'Ranked candidates: ' + str([u['index'] for u in case['stage_two_ranked_candidates']]),
                  'Added units (index, support): ' + str([(u['index'], u['is_reference_support']) for u in case['added_units']]),
                  'Remaining budget: ' + str(case['remaining_after_stage_one']) + ' -> ' + str(case['remaining_after_stage_two']),
                  'Coverage/recall/full before -> after: ' + str(tuple(case['before'][k] for k in ('coverage_count','evidence_recall','full_evidence'))) + ' -> ' + str(tuple(case['after'][k] for k in ('coverage_count','evidence_recall','full_evidence')))]
    lines += [str(RESULTS / name) for name in ('improved_metrics.csv','improved_cases.json','improved_output.txt')]
    output = '\n'.join(lines) + '\n'
    (RESULTS / 'improved_output.txt').write_text(output)
    print(output, end='')


if __name__ == '__main__':
    main()
