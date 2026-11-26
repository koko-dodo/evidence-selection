"""Fixed, annotation-free two-stage selection policies."""
from .algorithms import SelectionResult, dynamic_programming
from .preprocess import SelectionInput, STOPWORDS, tokenize


def contains_tokens(body, title):
    """Match a complete, contiguous title within one sentence's body tokens."""
    return bool(title) and any(body[i:i + len(title)] == title
                               for i in range(len(body) - len(title) + 1))


def _two_stage(selection_input, budget, entity_expansion):
    first = dynamic_programming(selection_input, budget)
    units = selection_input.evidence_units
    by_index = {u.index: u for u in units}
    chosen = set(first.selected_indices)
    selected_titles = {by_index[i].title for i in chosen}
    discovered = []
    if entity_expansion:
        bodies = [tokenize(by_index[i].sentence) for i in first.selected_indices]
        # A title's first occurrence in the original context determines order.
        for title in dict.fromkeys(u.title for u in units):
            tokens = tokenize(title)
            if title in selected_titles or not tokens or all(t in STOPWORDS for t in tokens):
                continue
            if any(contains_tokens(body, tokens) for body in bodies):
                discovered.append(title)
        new_titles = set(discovered)
        candidates = [u for u in units if u.index not in chosen and u.title in new_titles]
        candidates.sort(key=lambda u: (-bin(u.mask).count('1'), u.sentence_id, u.length, u.index))
    else:
        candidates = [u for u in units if u.index not in chosen and u.mask]
        candidates.sort(key=lambda u: (-bin(u.mask).count('1'), u.length, u.index))
    remaining = budget - first.total_length
    initial_remaining = remaining
    added, decisions = [], []
    for unit in candidates:
        before = remaining
        fits = unit.length <= remaining
        if fits:
            chosen.add(unit.index)
            added.append(unit.index)
            remaining -= unit.length
        decisions.append({'index': unit.index, 'selected': fits,
                          'remaining_before': before, 'remaining_after': remaining})
    mask = 0
    for index in chosen:
        mask |= by_index[index].mask
    result = SelectionResult(tuple(sorted(chosen)), budget - remaining, mask, bin(mask).count('1'))
    return result, {'stage_one_indices': list(first.selected_indices),
                    'discovered_entity_titles': discovered,
                    'stage_two_candidate_indices': [u.index for u in candidates],
                    'added_indices': added, 'remaining_after_stage_one': initial_remaining,
                    'remaining_after_stage_two': remaining, 'decisions': decisions}


def dp_entity_expansion(selection_input: SelectionInput, budget: int) -> SelectionResult:
    return entity_expansion_trace(selection_input, budget)[0]


def dp_static_fill(selection_input: SelectionInput, budget: int) -> SelectionResult:
    return static_fill_trace(selection_input, budget)[0]


def entity_expansion_trace(selection_input: SelectionInput, budget: int):
    return _two_stage(selection_input, budget, True)


def static_fill_trace(selection_input: SelectionInput, budget: int):
    return _two_stage(selection_input, budget, False)
