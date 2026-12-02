import time


def rank_nodes(cache, embedding, top_k):
    searchable = sum(
        0 <= node.get("embedding_idx", -1) < cache.faiss_index.ntotal and node.get("layer") == 2
        for node in cache.cache["nodes"].values()
    )
    expected = min(top_k, searchable)
    probe, search_calls = top_k, 0
    eligible, seen = [], set()
    while True:
        candidates = cache.filter_and_search(embedding, filters=None, top_k=probe)
        search_calls += 1
        for candidate in candidates:
            node = candidate.get("node", {})
            if node.get("layer") == 2 and node.get("id") not in seen:
                eligible.append(candidate)
                seen.add(node.get("id"))
        if len(eligible) >= expected or probe >= max(
            top_k, cache.faiss_index.ntotal, len(cache.cache["nodes"])
        ):
            break
        probe = min(max(top_k, cache.faiss_index.ntotal, len(cache.cache["nodes"])), probe * 2)
    selected = eligible[:top_k]
    if len(selected) != expected:
        raise ValueError(f"Layer-filtered recall incomplete: {len(selected)} != {expected}")
    return [
        {**candidate["node"], "similarity_score": float(candidate["similarity"])}
        for candidate in selected
    ]


def format_layer2_recall(cache, selected, trace):
    selected_ids = {node["id"] for node in selected}
    fragment_ids = sorted(
        {
            edge["source"]
            for edge in cache.cache["edges"].values()
            if edge.get("source") in cache.cache["nodes"]
            and edge.get("target") in selected_ids
            and cache.cache["nodes"][edge["source"]]["layer"] == 0
            and str(edge.get("type", "")).casefold() == "contains"
        }
    )
    result = {}
    for layer, nodes in (
        (0, [cache.cache["nodes"][nid] for nid in fragment_ids]),
        (2, [node for node in selected]),
    ):
        result[f"layer{layer}"] = {
            "initial_nodes": nodes,
            "expanded_nodes": [],
            "all_nodes": nodes,
            "total_nodes": len(nodes),
            "search_method": "layer2_vector",
        }
    ids = {
        f"layer{layer}": [node["id"] for node in result[f"layer{layer}"]["all_nodes"]]
        for layer in (0, 2)
    }
    trace.update(
        {
            "candidate_ids_by_layer": ids,
            "retained_ids_by_layer": ids,
            "candidate_nodes": len(selected),
            "retained_nodes": len(selected),
            "candidate_pool_policy": trace["candidate_pool_policy"],
            "ranked_nodes": [
                {"id": node["id"], "layer": node["layer"], "similarity": node["similarity_score"]}
                for node in selected
            ],
            "layer_quotas": False,
            "initial_graph_queries": 0,
            "source_fragment_ids": fragment_ids,
        }
    )
    if "routing_started" in trace:
        trace["routing_seconds"] = time.perf_counter() - trace.pop("routing_started")
    result["_global_recall_trace"] = trace
    return result


def initial_recall(cache, embedding, top_k=30):
    started = time.perf_counter()
    selected = rank_nodes(cache, embedding, top_k)
    trace = {
        "candidate_pool_policy": "global_layer2",
        "global_top_k": top_k,
        "global_candidate_ids": [node["id"] for node in selected],
        "routing_started": started,
    }
    result = format_layer2_recall(cache, selected, trace)
    return result, result.pop("_global_recall_trace")
