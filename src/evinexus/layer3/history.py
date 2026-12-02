import numpy as np
from .records import compact

SCOPE_BUDGET = 2200
HISTORY_BUDGET = 1800


def header(cid, category):
    return [cid, category["title"], category["scope"]]


def header_cost(value, encoder):
    return len(encoder.encode(compact(value), disallowed_special=())) + 1


def select_history(categories, eligible, vectors, encoder):
    ids = list(categories)
    costs = [header_cost(header(cid, categories[cid]), encoder) for cid in ids]
    if sum(costs) <= SCOPE_BUDGET:
        return ids

    # Score only records that already belong to an older cluster.
    members = [np.array(sorted(categories[cid]["members"]), dtype=np.intp) for cid in ids]
    history = np.unique(np.concatenate(members))
    pairwise = vectors[sorted(eligible)] @ vectors[history].T
    similarity = np.empty((len(eligible), len(ids)), dtype=pairwise.dtype)
    for column, items in enumerate(members):
        scores = pairwise[:, np.searchsorted(history, items)]
        similarity[:, column] = 0.75 * scores.max(axis=1) + 0.25 * scores.mean(axis=1)

    # Give each record its own ranking before pooling candidates for the batch.
    ordered = np.argsort(-similarity, axis=1, kind="stable")
    ranks = np.argsort(ordered, axis=1)
    priority = np.lexsort((-similarity.max(axis=0), ranks.min(axis=0)))
    selected = []
    remaining = SCOPE_BUDGET
    for column in priority:
        if costs[column] <= remaining:
            selected.append(ids[column])
            remaining -= costs[column]
    return sorted(selected)


def select_deferred(new, deferred, rows, fragments, vectors, encoder):
    """Pool the nearest older unassigned records around the current evidence."""
    if not deferred:
        return {}
    import numpy as np

    entry_ids = sorted(new)
    old_ids = np.array(sorted(deferred))
    scores = vectors[entry_ids] @ vectors[old_ids].T
    priority = np.argsort(-scores, axis=1, kind="stable")[:, :2]
    offers = [
        (rank, -float(scores[j, loc]), int(old_ids[loc]), entry_ids[j])
        for j, matches in enumerate(priority)
        for rank, loc in enumerate(matches)
    ]
    remaining = HISTORY_BUDGET
    selected = {}
    for _, _, older, anchor in sorted(offers):
        if older in selected:
            continue
        row = [older, "historical_candidate", *rows[older][1:], fragments.get(rows[older][0])]
        cost = header_cost(row, encoder)
        if cost <= remaining:
            selected[older] = anchor
            remaining -= cost
    return selected
