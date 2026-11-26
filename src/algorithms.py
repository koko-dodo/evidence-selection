"""Budgeted keyword coverage using only SelectionInput, with deterministic ties."""
from dataclasses import dataclass
from .preprocess import EvidenceUnit, SelectionInput


@dataclass(frozen=True)
class SelectionResult:
    selected_indices: tuple[int, ...]
    total_length: int
    covered_mask: int
    coverage_count: int


def _count(mask: int) -> int:
    # Python 3.9 compatibility; int.bit_count was introduced in Python 3.10.
    return mask.bit_count() if hasattr(int, 'bit_count') else bin(mask).count('1')


def _validate_budget(budget: int) -> None:
    if type(budget) is not int:
        raise TypeError('budget must be an integer')
    if budget < 0:
        raise ValueError('budget must be nonnegative')


def _result(units: list[EvidenceUnit]) -> SelectionResult:
    mask = 0
    for unit in units:
        mask |= unit.mask
    return SelectionResult(tuple(sorted(unit.index for unit in units)),
                           sum(unit.length for unit in units), mask, _count(mask))


def static_ranking(selection_input: SelectionInput, budget: int) -> SelectionResult:
    """Rank once by own coverage descending, length ascending, then index."""
    _validate_budget(budget)
    selected = []
    remaining = budget
    for unit in sorted(selection_input.evidence_units,
                       key=lambda u: (-_count(u.mask), u.length, u.index)):
        if unit.mask and unit.length <= remaining:
            selected.append(unit)
            remaining -= unit.length
    return _result(selected)


def greedy(selection_input: SelectionInput, budget: int) -> SelectionResult:
    """Recompute marginal gain; positive-gain zero-cost units rank first."""
    _validate_budget(budget)
    selected = []
    chosen = set()
    remaining, covered = budget, 0
    while True:
        best, best_gain = None, 0
        for unit in selection_input.evidence_units:
            if unit.index in chosen or unit.length > remaining:
                continue
            gain = _count(unit.mask & ~covered)
            if not gain:
                continue
            if best is None:
                best, best_gain = unit, gain
                continue
            # Cross products also handle zero costs: zero beats positive cost;
            # two zero costs tie and are resolved by length and original index.
            lhs, rhs = gain * best.length, best_gain * unit.length
            if lhs > rhs or (lhs == rhs and (unit.length, unit.index) <
                             (best.length, best.index)):
                best, best_gain = unit, gain
        if best is None:
            break
        selected.append(best)
        chosen.add(best.index)
        remaining -= best.length
        covered |= best.mask
    return _result(selected)


def dynamic_programming(selection_input: SelectionInput, budget: int) -> SelectionResult:
    """Layered exact-mask minimum costs and full parent-pointer recovery.

    Equal costs retain skip first, then the first ascending predecessor mask.
    """
    _validate_budget(budget)
    units = selection_input.evidence_units
    states = 1 << len(selection_input.keywords)
    infinity = float('inf')
    dp = [[infinity] * states]
    dp[0][0] = 0
    parents = []
    for unit in units:
        previous = dp[-1]
        current = previous.copy()  # Install all skip decisions before take decisions.
        parent = [(mask, False) if cost != infinity else None
                  for mask, cost in enumerate(previous)]
        for mask, cost in enumerate(previous):
            new_cost = cost + unit.length
            new_mask = mask | unit.mask
            if new_cost <= budget and new_cost < current[new_mask]:
                current[new_mask] = new_cost
                parent[new_mask] = (mask, True)
        dp.append(current)
        parents.append(parent)
    final_mask = min((mask for mask, cost in enumerate(dp[-1]) if cost <= budget),
                     key=lambda mask: (-_count(mask), dp[-1][mask], mask))
    selected = []
    mask = final_mask
    for i in range(len(units) - 1, -1, -1):
        predecessor, taken = parents[i][mask]
        if taken:
            selected.append(units[i])
        mask = predecessor
    return _result(selected)
