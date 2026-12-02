from collections import defaultdict
import numpy as np
from evinexus.layer3.records import references
from .windows import (
    complete_windows,
    reference_windows,
    candidate_windows,
    normalize,
    select_windows,
    render_route,
)


class CatalogScope:
    def __init__(self, graph, catalog, category_vectors, event_vectors):
        self.nodes = graph["nodes"]
        self.categories = catalog["categories"]
        self.ids = list(self.categories)
        matrix = np.asarray([category_vectors[cid] for cid in self.ids], dtype=np.float32)
        matrix = matrix.reshape(len(self.ids), event_vectors.shape[1])
        self.category_vectors = matrix / np.maximum(
            np.linalg.norm(matrix, axis=1, keepdims=True), 1e-8
        )
        self.events = [nid for nid, node in self.nodes.items() if node["layer"] == 2]
        self.positions = {nid: i for i, nid in enumerate(self.events)}
        self.event_vectors = event_vectors
        self.sources = defaultdict(dict)
        for rid, (nid, frame) in references(graph).items():
            source = frame["source"]
            self.sources[nid].setdefault(source["fragment_id"], {})[rid] = source["spans"]

    def route(self, question, query):
        query = query / max(float(np.linalg.norm(query)), 1e-8)
        category_scores = self.category_vectors @ query
        event_scores = self.event_vectors @ query
        for i, category in enumerate(self.categories.values()):
            members = [self.positions[nid] for nid in category["members"]]
            category_scores[i] = 0.5 * category_scores[i] + 0.5 * np.mean(
                np.sort(event_scores[members])[-2:]
            )
        candidates = np.argsort(-category_scores, kind="stable")[:3]
        evidence, trace, already_offered = [], [], set()
        for i in candidates:
            cid = self.ids[i]
            category = self.categories[cid]
            ranked = sorted(category["members"], key=lambda nid: -event_scores[self.positions[nid]])
            snippets, offered = [], []
            for nid in ranked:
                for fid, facts in self.sources.get(nid, {}).items():
                    if fid in already_offered:
                        continue
                    source = self.nodes[fid]
                    spans = [span for spans in facts.values() for span in spans]
                    windows = complete_windows(source["content"], spans)
                    if not windows:
                        continue
                    date = source.get("conversation_time") or source.get("time", "")
                    snippets.append(
                        f"Original conversation {fid} ({date})\n"
                        + "\n[…]\n".join(r["text"].strip() for r in windows)
                    )
                    already_offered.add(fid)
                    offered.append(
                        {
                            "event": nid,
                            "fragment": fid,
                            "facts": list(facts),
                            "source_spans": [[r["start"], r["end"]] for r in windows],
                        }
                    )
                if len(offered) >= 2:
                    break
            if snippets:
                evidence.append(
                    {
                        "id": f"layer3_catalog_{cid}",
                        "type": "directory",
                        "content": category["title"] + "\n" + "\n\n".join(snippets),
                    }
                )
            trace.append(
                {
                    "id": cid,
                    "title": category["title"],
                    "score": float(category_scores[i]),
                    "members": len(ranked),
                    "sources": offered,
                }
            )
        return evidence, {"categories": trace, "fragment_count": len(already_offered)}

    def evidence(self, question, vector, renderer, fragments, trace):
        tokens = renderer.evidence_selector.tokens
        budget = 2 * sum(tokens(w["rendered"]) for w in reference_windows(self, trace))
        views = renderer.fragment_views(question, fragments)
        visible = {view["id"]: {normalize(view["content"])} for view in views}
        candidates = candidate_windows(self, trace["categories"], vector, tokens)
        selected = select_windows(candidates, budget, visible)
        evidence, sources = render_route(self, trace["categories"], selected)
        for group in trace["categories"]:
            group["sources"] = sources.get(group["id"], [])
        trace["fragment_count"] = len({w["fragment"] for w in selected})
        trace["allocation"] = {
            "windows": len(selected),
            "budget": budget,
            "baseline_tokens": budget // 2,
            "selected_tokens": sum(w["tokens"] for w in selected),
        }
        return evidence
