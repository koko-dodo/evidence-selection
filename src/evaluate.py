"""Reference-based evaluation, called only after selections are fixed."""
from statistics import mean


def validate_reference(selection_input, reference):
    if selection_input._id != reference._id:
        raise ValueError('Reference ID mismatch')
    gold = set(reference.supporting_facts)
    candidates = {(u.title, u.sentence_id) for u in selection_input.evidence_units}
    if not gold:
        raise ValueError(f'{reference._id}: empty supporting facts')
    missing = gold - candidates
    if missing:
        raise ValueError(f'{reference._id}: unmatched supporting facts: {sorted(missing)}')
    return gold


def evaluate(selection_input, result, reference):
    gold = validate_reference(selection_input, reference)
    units = {u.index: u for u in selection_input.evidence_units}
    selected = {(units[i].title, units[i].sentence_id) for i in result.selected_indices}
    return {'selected_evidence_ids': [list(pair) for pair in sorted(selected)],
            'evidence_recall': len(selected & gold) / len(gold),
            'full_evidence': gold <= selected}


def aggregate(rows):
    if not rows:
        raise ValueError('Cannot aggregate empty results')
    return {'num_questions': len(rows),
            'avg_coverage': mean(r['coverage_count'] for r in rows),
            'avg_length': mean(r['total_length'] for r in rows),
            'avg_evidence_recall': mean(r['evidence_recall'] for r in rows),
            'full_evidence_rate': mean(int(r['full_evidence']) for r in rows),
            'avg_runtime_ms': mean(r['runtime_ms'] for r in rows)}
