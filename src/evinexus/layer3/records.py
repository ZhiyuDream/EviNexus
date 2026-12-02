from collections import defaultdict
from hashlib import sha256
import json


def compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return sha256(compact(value).encode()).hexdigest()


def references(graph):
    """Resolve lightweight fact IDs without copying evidence into the high layer."""
    result = {}
    for nid, node in graph["nodes"].items():
        if node.get("layer") != 2:
            continue
        for frame in node.get("frames") or ():
            rid = f"{nid}:{digest(frame)[:16]}"
            result[rid] = (nid, frame)
    return result


def source_content(frame, nodes):
    ref = frame["source"]
    fragment = nodes[ref["fragment_id"]]
    raw = fragment["content"]
    quotes = [raw[start:end] for start, end in ref["spans"]]
    clock = frame.get("event_time", {})
    expression = raw[slice(*clock["span"])] if clock.get("span") else ""
    return quotes, expression, fragment.get("conversation_time") or fragment.get("time", "")


def argument_label(argument, nodes):
    entity = nodes.get(argument.get("entity_id"), {})
    return entity.get("name") or argument.get("mention") or str(argument.get("value", ""))


def entries(graph, facts):
    by_node = defaultdict(list)
    fragment_ids = {}
    for rid, (nid, frame) in facts.items():
        quotes, time_expression, _ = source_content(frame, graph["nodes"])
        by_node[nid].append(
            [
                frame["predicate"],
                frame.get("status"),
                [[arg["role"], argument_label(arg, graph["nodes"])] for arg in frame["arguments"]],
                time_expression,
                quotes,
            ]
        )
        fragment_ids[nid] = frame["source"]["fragment_id"]
    rows = [
        (nid, node.get("content") or node.get("name") or "", by_node[nid])
        for nid, node in graph["nodes"].items()
        if node["layer"] == 2
    ]
    return rows, fragment_ids


def replay_graph(directory):
    graph_blob = (directory / "cache.json").read_bytes()
    graph = json.loads(graph_blob)
    # Entity labels are immutable in this graph. Types and aliases can be filled later.
    for node in graph["nodes"].values():
        if node.get("layer") == 1:
            node.pop("entity_kind", None)
            node.pop("aliases", None)
    fragment_order = {
        nid: i for i, (nid, node) in enumerate(graph["nodes"].items()) if node.get("layer") == 0
    }
    previous_source = -1
    for node in graph["nodes"].values():
        if node.get("layer") != 2:
            continue
        sources = {
            fragment_order[frame["source"]["fragment_id"]] for frame in node.get("frames", [])
        }
        if len(sources) > 1 or any(source < previous_source for source in sources):
            raise ValueError(
                f"{directory.name} has Layer 2 updates requiring a chronological write log"
            )
        previous_source = max(sources, default=previous_source)
    return graph, sha256(graph_blob).hexdigest()


def replay_vectors(directory, graph):
    import numpy as np

    node_ids = [node["embedding_idx"] for node in graph["nodes"].values() if node.get("layer") == 2]
    if not node_ids:
        return np.empty((0, 1536), dtype=np.float32)
    embeddings = np.load(directory / "embeddings.npy", mmap_mode="r")
    if any(idx < 0 or idx >= len(embeddings) for idx in node_ids):
        raise ValueError("Missing Layer 2 embedding")
    matrix = np.asarray(embeddings[node_ids], dtype=np.float32)
    matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-8)
    return matrix
