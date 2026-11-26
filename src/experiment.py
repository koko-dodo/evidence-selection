"""Fixed benchmark; selection and reference evaluation are separate phases."""
from dataclasses import asdict
import csv
import hashlib
import json
import platform
from statistics import median
import time

from .algorithms import static_ranking, greedy, dynamic_programming
from .preprocess import (DATA_PATH, ROOT, SAMPLE_IDS_PATH, build_selection_input,
                         build_evaluation_reference)
from .evaluate import evaluate, aggregate

METHODS = {'static_ranking': static_ranking, 'greedy': greedy,
           'dynamic_programming': dynamic_programming}
BUDGETS = (60, 120, 240)
RESULTS = ROOT / 'results'


def load_inputs():
    raw = DATA_PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest() != '4e9ecb5c8d3b719f624d66b60f8d56bf227f03914f5f0753d6fa1b359d7104ea':
        raise ValueError('Dataset checksum mismatch')
    records = json.loads(raw)
    if len(records) != 7405:
        raise ValueError('Dataset record count mismatch')
    inputs = [build_selection_input(r['_id'], r['question'], r['context']) for r in records[:100]]
    if [x._id for x in inputs] != json.loads(SAMPLE_IDS_PATH.read_text()):
        raise ValueError('Sample IDs or order mismatch')
    return inputs


def timed_selection(function, item, budget, repeats=5):
    durations, results = [], []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        result = function(item, budget)
        end = time.perf_counter_ns()
        durations.append(end - start)
        results.append(result)
    if any(r != results[0] for r in results):
        raise ValueError(f'{item._id}: non-reproducible selection')
    return results[0], median(durations) / 1_000_000


def check_selection(item, budget, result):
    units = {u.index: u for u in item.evidence_units}
    ids = result.selected_indices
    if len(ids) != len(set(ids)) or tuple(sorted(ids)) != ids or not set(ids) <= units.keys():
        raise ValueError(f'{item._id}: invalid or repeated indices')
    length, mask = 0, 0
    for index in ids:
        length += units[index].length
        mask |= units[index].mask
    if (length != result.total_length or mask != result.covered_mask or
            bin(mask).count('1') != result.coverage_count or length > budget):
        raise ValueError(f'{item._id}: length/mask/count/budget check failed')


def select_all(inputs):
    # One untimed call per method before any formal measurements.
    for function in METHODS.values():
        function(inputs[0], 120)
    fixed = {}
    for item in inputs:
        for budget in BUDGETS:
            for name, function in METHODS.items():
                result, runtime = timed_selection(function, item, budget)
                check_selection(item, budget, result)
                fixed[(item._id, name, budget)] = (result, runtime)
    check_dp_properties(inputs, fixed)
    return fixed


def check_dp_properties(inputs, fixed):
    expected = {(x._id, name, b) for x in inputs for name in METHODS for b in BUDGETS}
    if set(fixed) != expected:
        raise ValueError('Selection record count or keys mismatch')
    for item in inputs:
        previous = -1
        for budget in BUDGETS:
            dp = fixed[(item._id, 'dynamic_programming', budget)][0]
            if dp.coverage_count < previous:
                raise ValueError(f'{item._id}: DP coverage decreased')
            previous = dp.coverage_count
            for name in ('static_ranking', 'greedy'):
                other = fixed[(item._id, name, budget)][0]
                if (dp.coverage_count < other.coverage_count or
                    (dp.coverage_count == other.coverage_count and dp.total_length > other.total_length)):
                    raise ValueError(f'{item._id}: DP optimality violation against {name}, B={budget}')


def evaluate_fixed(inputs, fixed, references):
    rows = []
    for item in inputs:
        for budget in BUDGETS:
            for name in METHODS:
                result, runtime = fixed[(item._id, name, budget)]
                rows.append({'question_id': item._id, 'method': name, 'budget': budget,
                             **asdict(result), **evaluate(item, result, references[item._id]),
                             'runtime_ms': runtime})
    return rows


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    inputs = load_inputs()
    fixed = select_all(inputs)
    # Only now read and construct evaluation references; algorithms never receive them.
    records = json.loads(DATA_PATH.read_text())[:100]
    references = {r['_id']: build_evaluation_reference(r['_id'], r['answer'], r['supporting_facts'])
                  for r in records}
    rows = evaluate_fixed(inputs, fixed, references)
    if len(rows) != 900:
        raise ValueError('Expected exactly 900 evaluated records')
    metrics = [{'method': name, 'budget': budget, **aggregate([
        r for r in rows if r['method'] == name and r['budget'] == budget])}
        for name in METHODS for budget in BUDGETS]
    environment = {'python': platform.python_version(), 'os': platform.platform(),
                   'architecture': platform.machine(), 'processor': platform.processor(),
                   'timer': 'time.perf_counter_ns', 'warmup_calls_per_method': 1,
                   'repeats': 5, 'per_question_runtime': 'median of 5 calls, ns / 1e6',
                   'aggregate_runtime': 'arithmetic mean over 100 question medians',
                   'timing_scope': 'algorithm call only, including result construction and DP recovery'}
    write_json(RESULTS / 'per_question.json', {'environment': environment,
        'correctness': {'status': 'PASS', 'selection_records_checked': 900,
                        'dp_comparisons_checked': 600, 'dp_budget_transitions_checked': 200,
                        'reference_validation': 'PASS: all nonempty and all facts match candidates',
                        'five_repeat_results_identical': True}, 'records': rows})
    with (RESULTS / 'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(metrics)
    from .analyze_results import main as analyze
    analyze()


if __name__ == '__main__':
    main()
