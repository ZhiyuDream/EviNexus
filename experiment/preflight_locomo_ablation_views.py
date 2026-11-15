"""No-LLM cache/index and live-Neo4j BFS checks for the requested QA views."""
import sys
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import os
import argparse
from collections import deque, Counter
from unittest.mock import patch
from experiment import run_locomo_detail_grounding as experiment
from experiment.qa_ablation_views import apply_qa_ablation, ablation_flags
from experiment.run_longmemeval import connect_neo4j, atomic_json
from core.infrastructure.cache import UnifiedCache
from core.infrastructure.neo4j_vector_search import Neo4jVectorSearch
from config import Config


def expected(nodes, edges, seeds, view, block, excluded, limit):
    ceiling = int(ablation_flags(view).get('QA_MAX_LAYER', '0'))
    active = {nid for nid, node in nodes.items() if not ceiling or node['layer'] <= ceiling}
    adjacency = {nid: set() for nid in active}
    for edge in edges:
        a, b = edge['source'], edge['target']
        if a not in active or b not in active:continue
        if view == 'without_abstraction_edges' and (nodes[a]['layer'] >= 3 or nodes[b]['layer'] >= 3):continue
        adjacency[a].add(b);adjacency[b].add(a)
    distances = {}
    for seed in seeds:
        if seed not in active:continue
        queue = deque([(seed, 0)]);seen = {seed}
        while queue:
            current, hops = queue.popleft()
            if hops == 2 or (block and hops > 0 and nodes[current]['layer'] == 0):continue
            for neighbor in adjacency[current]:
                distances[neighbor] = min(distances.get(neighbor, 99), hops + 1)
                if neighbor not in seen:seen.add(neighbor);queue.append((neighbor, hops + 1))
    neighbors = sorted(((hops, nid) for nid, hops in distances.items()
        if nid not in seeds and nid not in excluded))[:limit]
    return {**{seed: 0 for seed in seeds if seed in active}, **{nid: hops for hops, nid in neighbors}}


def main():
    parser = argparse.ArgumentParser(description=__doc__);parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args();r = experiment.runner;r.configure_recursive_layer_qa();original = experiment.frozen_experiment()
    client = connect_neo4j(Config());views = ('none', 'layer3_only', 'without_abstraction', 'without_abstraction_edges', 'no_fragment_hub')
    summary = {view: {'by_conversation': {}, 'live_queries': 0, 'removed_nodes': 0, 'removed_edges': 0} for view in views}
    try:
        for i in range(10):
            namespace = f'locomo_recursive_patterns_t30_20261109_{i}'
            raw = r.read(r.CACHE_ROOT / namespace / 'cache.json');nodes = raw['nodes']
            edges = client.execute_read('MATCH(a {namespace:$namespace})-[r]->(b {namespace:$namespace}) RETURN a.id AS source,b.id AS target,type(r) AS type', {'namespace': namespace})
            high = sorted((nid for nid,n in nodes.items() if n['layer'] >= 4))[0]
            low = next(e['target'] for e in edges if nodes[e['source']]['layer'] >= 3 and nodes[e['target']]['layer'] == 2)
            fragment = next(nid for nid,n in nodes.items() if n['layer'] == 0)
            cases = [([high], True, [], 50), ([low], True, [], 50),
                ([low, high], False, [], 50), ([fragment], True, [low], 3)]
            for view in views:
                options = {'QA_MAX_LAYER': ablation_flags(view).get('QA_MAX_LAYER', '0'),
                    'QA_DISABLE_FRAGMENTS': 'false', 'QA_DISABLE_ABSTRACTION_SUPPORT_EDGES': 'false',
                    'QA_BLOCK_FRAGMENT_INTERMEDIATE': ablation_flags(view).get('QA_BLOCK_FRAGMENT_INTERMEDIATE', 'false')}
                with patch.dict(os.environ, options), apply_qa_ablation(view) as view_audit:
                    cache = UnifiedCache(str(r.CACHE_ROOT), namespace, embedding_manager=None)
                    before_index = cache.faiss_index.ntotal
                    vector = cache.embeddings[0]
                    before_ids = [row['node']['id'] for row in cache.filter_and_search(vector, top_k=40)]
                    mask = cache.configure_qa_ablation(max_layer=int(options['QA_MAX_LAYER']))
                    after_ids = [row['node']['id'] for row in cache.filter_and_search(vector, top_k=40)]
                    assert cache.faiss_index.ntotal == before_index
                    if view in ('none', 'without_abstraction_edges', 'no_fragment_hub'):assert before_ids == after_ids
                    ceiling = int(options['QA_MAX_LAYER'])
                    assert all(not ceiling or cache.cache['nodes'][nid]['layer'] <= ceiling for ids in cache.idx_to_node_id.values() for nid in ids)
                    removed_nodes = sorted(set(nodes) - set(cache.cache['nodes']))
                    removed_edges = sorted(set(raw['edges']) - set(cache.cache['edges']))
                    assert mask == {'removed_nodes': len(removed_nodes), 'removed_edges': len(removed_edges)}
                    if view == 'without_abstraction_edges':
                        assert not removed_nodes and all(nodes.get(e['source'], {}).get('layer', -1) < 3
                            and nodes.get(e['target'], {}).get('layer', -1) < 3 for e in cache.cache['edges'].values())
                    search = Neo4jVectorSearch(client, namespace)
                    for seeds, block, excluded, limit in cases:
                        effective_block = block or view == 'no_fragment_hub'
                        actual = search.expand_from_nodes(seeds, max_hops=2, limit=limit,
                            block_fragment_intermediate=block, exclude_node_ids=excluded)
                        got = {node['id']: node['hops'] for node in actual}
                        assert got == expected(nodes, edges, seeds, view, effective_block, excluded, limit), (namespace, view, seeds, got)
                        summary[view]['live_queries'] += 1
                    if view == 'no_fragment_hub':
                        assert len(view_audit.path_queries) == len(cases)
                        assert all(row['block_fragment_intermediate_forced'] for row in view_audit.path_queries)
                    record = {**mask, 'removed_node_ids': removed_nodes, 'removed_edge_ids': removed_edges,
                        'retained_nodes': len(cache.cache['nodes']), 'retained_layers': dict(Counter(str(n['layer']) for n in cache.cache['nodes'].values())),
                        'faiss_size_unchanged': True, 'native_max_layer': ceiling, 'initial_vector_results_unchanged': before_ids == after_ids}
                    summary[view]['by_conversation'][str(i)] = record
                    summary[view]['removed_nodes'] += mask['removed_nodes'];summary[view]['removed_edges'] += mask['removed_edges']
        assert summary['layer3_only']['removed_nodes'] == 406
        assert summary['without_abstraction']['removed_nodes'] == 1981
        assert summary['without_abstraction_edges']['removed_nodes'] == 0
        assert summary['without_abstraction_edges']['removed_edges'] == summary['without_abstraction']['removed_edges']
        experiment.frozen_experiment()
        atomic_json(args.output, {'status': 'complete', 'all_live_queries_match_masked_bfs': True,
            'views': summary, 'live_queries': sum(v['live_queries'] for v in summary.values()),
            'source_cache_and_graph_unchanged': True, 'original_plan_sha256': r.sha(r.PLAN),
            'view_adapter_sha256': r.sha(PROJECT / 'experiment/qa_ablation_views.py'), 'new_llm_or_embedding_calls': 0})
        print({view: {k:v for k,v in value.items() if k != 'by_conversation'} for view,value in summary.items()}, flush=True)
    finally:client.close()


if __name__ == '__main__':main()
