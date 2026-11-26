"""Independent exhaustive verification on one fixed, small HotpotQA instance."""
from dataclasses import asdict, replace
import json

from .algorithms import SelectionResult, dynamic_programming
from .preprocess import DATA_PATH, ROOT, SelectionInput, build_selection_input

QUESTION_ID = '5a8b57f25542995d1e6f1371'
QUESTION = 'Were Scott Derrickson and Ed Wood of the same nationality?'
BUDGETS = (60, 120, 240)
OUTPUT_PATH = ROOT / 'results' / 'dp_validation.json'


def enumerate_subsets(selection_input: SelectionInput):
    """Compute each subset from scratch, including subset zero (the empty set)."""
    units = selection_input.evidence_units
    for subset in range(1 << len(units)):
        indices, length, mask = [], 0, 0
        for position, unit in enumerate(units):
            if subset & (1 << position):
                indices.append(unit.index)
                length += unit.length
                mask |= unit.mask
        # Existing inputs have ascending original indices; preserve that order.
        yield SelectionResult(tuple(indices), length, mask, bin(mask).count('1'))


def exhaustive_search(selection_input: SelectionInput, budget: int) -> dict:
    """No DP calls or DP helpers; keep every subset tied on all three objectives."""
    if type(budget) is not int or budget < 0:
        raise ValueError('budget must be a nonnegative integer')
    total, feasible, best_key, optimal = 0, 0, None, []
    for result in enumerate_subsets(selection_input):
        total += 1
        if result.total_length > budget:
            continue
        feasible += 1
        key = (-result.coverage_count, result.total_length, result.covered_mask)
        if best_key is None or key < best_key:
            best_key, optimal = key, [result]
        elif key == best_key:
            optimal.append(result)
    return {
        'subset_count': total,
        'feasible_subset_count': feasible,
        'optimal_result': asdict(optimal[0]),
        'optimal_selected_indices': [list(r.selected_indices) for r in optimal],
        'optimal_solution_count': len(optimal),
    }


def validate_budget(selection_input: SelectionInput, budget: int,
                    dp_result: SelectionResult = None) -> dict:
    exhaustive = exhaustive_search(selection_input, budget)
    result = (dynamic_programming(selection_input, budget)
              if dp_result is None else dp_result)
    best = exhaustive['optimal_result']
    units = {u.index: u for u in selection_input.evidence_units}
    indices = result.selected_indices
    valid_indices = all(i in units for i in indices)
    length, mask = 0, 0
    if valid_indices:
        for i in indices:
            length += units[i].length
            mask |= units[i].mask
    checks = {
        'optimal_coverage_count_equal': result.coverage_count == best['coverage_count'],
        'optimal_total_length_equal': result.total_length == best['total_length'],
        'optimal_covered_mask_equal': result.covered_mask == best['covered_mask'],
        'selected_indices_valid': valid_indices,
        'selected_indices_in_original_order': tuple(sorted(indices)) == indices,
        'no_duplicate_indices': len(indices) == len(set(indices)),
        'selection_is_enumerated_optimum': list(indices) in exhaustive['optimal_selected_indices'],
        'path_length_consistent': valid_indices and length == result.total_length,
        'path_mask_consistent': valid_indices and mask == result.covered_mask,
        'path_coverage_count_consistent': valid_indices and bin(mask).count('1') == result.coverage_count,
        'within_budget': valid_indices and length <= budget and result.total_length <= budget,
    }
    return {
        'budget': budget,
        'exhaustive': exhaustive,
        'dp_result': asdict(result),
        'direct_path_result': {'total_length': length, 'covered_mask': mask,
                               'coverage_count': bin(mask).count('1')} if valid_indices else None,
        'checks': checks,
        'failure_reasons': [name for name, passed in checks.items() if not passed],
        'status': 'PASS' if all(checks.values()) else 'FAIL',
    }


def run_validation() -> dict:
    with DATA_PATH.open(encoding='utf-8') as stream:
        first = json.load(stream)[0]
    if first['_id'] != QUESTION_ID or first['question'] != QUESTION:
        raise ValueError('First record does not match the fixed ID and question')
    full = build_selection_input(first['_id'], first['question'], first['context'])
    small = replace(full, evidence_units=full.evidence_units[:12])
    if len(small.evidence_units) != 12:
        raise ValueError('Expected exactly 12 evidence units')
    budgets = [validate_budget(small, budget) for budget in BUDGETS]
    return {
        '_id': small._id,
        'question': small.question,
        'keywords': list(small.keywords),
        'candidate_count': len(small.evidence_units),
        'evidence_units': [{key: value for key, value in asdict(u).items() if key != 'sentence'}
                           for u in small.evidence_units],
        'subset_count': 1 << len(small.evidence_units),
        'budget_results': budgets,
        'status': 'PASS' if all(r['status'] == 'PASS' for r in budgets) else 'FAIL',
    }


def main() -> None:
    try:
        report = run_validation()
    except (OSError, ValueError, KeyError, IndexError) as error:
        report = {'status': 'FAIL', 'failure_reasons': [str(error)]}
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output = json.dumps(report, ensure_ascii=False, indent=2) + '\n'
    OUTPUT_PATH.write_text(output, encoding='utf-8')
    print(output, end='')
    print(f'Saved: {OUTPUT_PATH}')
    print(report['status'])
    if report['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
