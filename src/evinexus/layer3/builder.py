"""Assign chronological batches of event frames to stable semantic scopes."""

from pathlib import Path
import json
from tiktoken import get_encoding
from .records import compact, entries, references
from .membership import apply_stable_result
from .history import select_deferred, select_history

PROMPT = Path(__file__).with_name("prompt.txt").read_text()
BATCH = 60


def build_clusters(namespace, graph, digest, vectors, client):
    encoder = get_encoding("o200k_base")
    rows, fragments = entries(graph, references(graph))
    categories, queue, deferred = {}, {}, set()
    metrics = []
    for offset in range(0, len(rows), BATCH):
        batch = offset // BATCH + 1
        new = set(range(offset, min(offset + BATCH, len(rows))))
        queued = {entry for proposal in queue.values() for entry in proposal["members"]}
        matches = select_deferred(new, deferred - queued, rows, fragments, vectors, encoder)
        historical = deferred & (set(matches) | queued)
        eligible = new | queued | set(matches)
        offered = set(select_history(categories, eligible, vectors, encoder))
        offered.update(cid for proposal in queue.values() for cid in proposal["candidates"])

        def evidence(entry):
            return [entry, *rows[entry][1:], fragments.get(rows[entry][0])]

        reviews = []
        for pid, proposal in queue.items():
            candidate_evidence = {}
            for cid in proposal["candidates"]:
                members = sorted(categories[cid]["members"])
                similarity = (vectors[members] @ vectors[proposal["members"]].T).max(axis=1)
                best = sorted(zip(similarity, members), key=lambda pair: (-pair[0], pair[1]))[:2]
                candidate_evidence[cid] = [[entry, *rows[entry][1:]] for _, entry in best]
            reviews.append(
                {
                    "proposal": pid,
                    **proposal,
                    "entry_evidence": [evidence(entry) for entry in proposal["members"]],
                    "candidate_evidence": candidate_evidence,
                }
            )

        payload = {
            "existing_categories": [
                [
                    cid,
                    categories[cid]["title"],
                    categories[cid]["scope"],
                    categories[cid].get("identity"),
                ]
                for cid in sorted(offered)
            ],
            "entries": [
                [
                    entry,
                    "new"
                    if entry in new
                    else "historical_candidate"
                    if entry in historical
                    else "pending",
                    *evidence(entry)[1:],
                ]
                for entry in sorted(eligible)
            ],
            "review_proposals": reviews,
        }
        prompt = PROMPT + "\n" + compact(payload)
        raw, usage = client.call_llm(prompt, return_usage=True, call_type="layer3_assignment")
        response = json.loads(raw)
        if not all(isinstance(response.get(key), list) for key in ("existing", "new")):
            raise ValueError("Layer 3 response must contain existing and new arrays")
        assigned, queue, stats, _ = apply_stable_result(
            response,
            categories,
            eligible,
            rows,
            fragments,
            queue,
            vectors,
            visible_categories=offered,
        )
        previous = len(deferred)
        clustered = {entry for category in categories.values() for entry in category["members"]}
        deferred.update(eligible - clustered)
        deferred.difference_update(clustered)
        raw_deferrals = response.get("deferred_entries", [])
        explicit = (
            {entry for entry in raw_deferrals if type(entry) is int} & eligible & deferred
            if isinstance(raw_deferrals, list)
            else set()
        )
        if deferred & clustered or deferred | clustered != set(range(max(new) + 1)):
            raise RuntimeError(f"Inconsistent Layer 2 membership after batch {batch}")
        record = {
            "batch": batch,
            "incoming": len(new),
            "old_candidates": len(offered),
            "deferred_before": previous,
            "historical_offered": len(historical),
            "restored": [rows[entry][0] for entry in sorted(assigned & historical)],
            "deferred_after": len(deferred),
            "explicit_defers": len(explicit),
            "validation": dict(stats),
            "usage": usage,
        }
        metrics.append(record)
    snapshot = {
        "namespace": namespace,
        "graph_sha256": digest,
        "layer2_records": len(rows),
        "categories": {
            str(cid): {**value, "members": [rows[entry][0] for entry in sorted(value["members"])]}
            for cid, value in categories.items()
        },
        "deferred": [rows[entry][0] for entry in sorted(deferred)],
        "pending_proposals": queue,
        "measurements": metrics,
    }
    return snapshot
