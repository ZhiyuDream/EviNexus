from bisect import bisect_right
from collections import defaultdict
import numpy as np
from .evidence import SemanticEvidence


def normalize(text):
    return " ".join((text or "").casefold().split())


def complete_windows(raw, spans):
    boundaries = sorted({0, len(raw), *(m.start() for m in SemanticEvidence.TURN.finditer(raw))})
    selected = set()
    for start, end in spans:
        if not 0 <= start < end <= len(raw):
            raise ValueError("Source span is outside its original Fragment")
        first, last = (bisect_right(boundaries, coordinate) - 1 for coordinate in (start, end - 1))
        selected.update(range(max(0, first - 1), min(last + 2, len(boundaries) - 1)))
    intervals = []
    for turn in sorted(selected):
        start, end = boundaries[turn : turn + 2]
        if intervals and intervals[-1][1] == start:
            intervals[-1][1] = end
        else:
            intervals.append([start, end])
    assert all(any(a <= start and end <= b for a, b in intervals) for start, end in spans)
    return [{"start": a, "end": b, "text": raw[a:b]} for a, b in intervals]


def candidate_windows(scope, categories, vector, tokens):
    scores = scope.event_vectors @ (vector / max(float(np.linalg.norm(vector)), 1e-8))
    ranked = {}
    for group in categories:
        cid = group["id"]
        for nid in scope.categories[cid]["members"]:
            rank = (float(scores[scope.positions[nid]]), group["score"])
            if nid not in ranked or ranked[nid][0] < rank:
                ranked[nid] = (rank, cid)
    for nid, (_, cid) in sorted(ranked.items(), key=lambda item: item[1][0], reverse=True):
        for fid, refs in scope.sources.get(nid, {}).items():
            source = scope.nodes[fid]
            spans = [span for spans in refs.values() for span in spans]
            for window in complete_windows(source["content"], spans):
                text = window["text"].strip()
                date = source.get("conversation_time") or source.get("time", "")
                rendered = f"Original conversation {fid} ({date})\n{text}"
                relevant_spans = [
                    (a, b) for a, b in spans if window["start"] <= a < b <= window["end"]
                ]
                anchors = {normalize(source["content"][a:b]) for a, b in relevant_spans}
                yield {
                    "id": cid,
                    "event": nid,
                    "fragment": fid,
                    "facts": list(refs),
                    "source_spans": [[window["start"], window["end"]]],
                    "text": text,
                    "rendered": rendered,
                    "tokens": tokens(rendered),
                    "anchors": anchors,
                }


def select_windows(candidates, budget, covered=None):
    selected = []
    seen = set()
    covered = {fid: set(parts) for fid, parts in (covered or {}).items()}
    for window in candidates:
        fid = window["fragment"]
        location = (fid, *window["source_spans"][0])
        if location in seen or window["tokens"] > budget:
            continue
        if all(
            any(anchor in part for part in covered.get(fid, ())) for anchor in window["anchors"]
        ):
            continue
        selected.append(window)
        seen.add(location)
        covered.setdefault(fid, set()).add(normalize(window["text"]))
        budget -= window["tokens"]
    return selected


def reference_windows(scope, trace):
    for group in trace["categories"]:
        for source in group["sources"]:
            fid = source["fragment"]
            node = scope.nodes[fid]
            date = node.get("conversation_time") or node.get("time", "")
            text = "\n[…]\n".join(node["content"][a:b].strip() for a, b in source["source_spans"])
            yield {
                **source,
                "id": group["id"],
                "text": text,
                "rendered": f"Original conversation {fid} ({date})\n{text}",
            }


def render_route(scope, groups, chosen):
    per_category = defaultdict(list)
    for window in chosen:
        per_category[window["id"]].append(window)
    evidence = [
        {
            "id": f"layer3_catalog_{g['id']}",
            "type": "directory",
            "content": g["title"]
            + "\n"
            + "\n\n".join(w["rendered"] for w in per_category[g["id"]]),
        }
        for g in groups
        if per_category[g["id"]]
    ]
    sources = {
        cid: [{k: w[k] for k in ("event", "fragment", "facts", "source_spans")} for w in windows]
        for cid, windows in per_category.items()
    }
    return evidence, sources
