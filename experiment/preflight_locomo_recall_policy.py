"""No-model checks of global initial top-k against real-cache exhaustive scores."""
import sys
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import argparse
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from experiment import run_locomo_detail_grounding as experiment
from experiment.qa_recall_policy import apply_initial_recall_policy
from core.infrastructure.cache import UnifiedCache
from core.search.neo4j_hybrid_recall import Neo4jHybridRecall
from core.search import qa_system


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--top-k', type=int, default=20)
    args = parser.parse_args()
    assert args.top_k > 0
    r = experiment.runner
    r.configure_recursive_layer_qa()
    experiment.frozen_experiment()
    from experiment.run_longmemeval import connect_neo4j
    from config import Config
    client = connect_neo4j(Config())
    records = []
    try:
        for i in range(10):
            namespace = f'locomo_recursive_patterns_t30_20261109_{i}'
            cache = UnifiedCache(str(r.CACHE_ROOT), namespace, embedding_manager=None)
            cache.configure_qa_ablation()
            nodes = cache.cache['nodes']
            before = r.sha(Path(cache.cache_file))
            fields = ('content', 'name', 'type', 'layer', 'absolute_time', 'conversation_time',
                'relative_time', 'participants', 'location', 'person', 'themes', 'significance')
            hydrated = {row['props']['id']: row['props'] for row in client.execute_read(
                'MATCH(n {namespace:$namespace}) RETURN properties(n) AS props', {'namespace': namespace})}
            assert set(nodes) == set(hydrated)
            for nid, node in nodes.items():
                assert all(node.get(field) == hydrated[nid].get(field) for field in fields), (namespace, nid)
            ids = [nid for nid, node in nodes.items() if node.get('embedding_idx', -1) >= 0]
            matrix = np.asarray([cache.embeddings[nodes[nid]['embedding_idx']] for nid in ids], dtype='float32')
            layers = [0, 2, 3, max(node['layer'] for node in nodes.values())]
            for layer in layers:
                nid = next(nid for nid in ids if nodes[nid]['layer'] == layer)
                embedding = np.asarray(cache.embeddings[nodes[nid]['embedding_idx']], dtype='float32')
                instance = SimpleNamespace(cache=cache, hybrid_search=SimpleNamespace(
                    _get_query_embedding=lambda query: embedding))
                with apply_initial_recall_policy('global', args.top_k) as audit:
                    recalled = Neo4jHybridRecall.multi_layer_recall_with_expansion(instance,
                        'cache_vector_probe:' + nid, layer0_top_k=2, layer2_top_k=20,
                        max_hops=0, expand_limit=0)
                    recalled, trace = qa_system._apply_initial_recall_budget(recalled, 1,
                        {0: 2, 1: 10, 2: 20, 3: 5, 'higher': 3})
                ranked = trace['ranked_nodes']
                assert len(ranked) == args.top_k and len({node['id'] for node in ranked}) == args.top_k
                assert not trace['limits'] and not trace['layer_quotas']
                scores = matrix @ embedding
                cutoff = np.sort(scores)[-args.top_k]
                actual = {node['id']: float(score) for node, score in zip((nodes[nid] for nid in ids), scores)}
                assert all(actual[node['id']] >= cutoff - 1e-6 for node in ranked)
                assert all(abs(actual[node['id']] - node['similarity']) < 1e-5 for node in ranked)
                assert sum(len(group['all_nodes']) for group in recalled.values()) == args.top_k
                assert all(not group['expanded_nodes'] for group in recalled.values())
                records.append({'namespace': namespace, 'query_vector_node': nid,
                    'all_node_dot_product_top_k_verified': True, 'top_k': args.top_k,
                    'layer_counts': dict(Counter(str(node['layer']) for node in ranked)),
                    'trace': trace, 'cache_and_neo4j_render_fields_identical': True})
            assert r.sha(Path(cache.cache_file)) == before
        experiment.frozen_experiment()
        r.write(args.output, {'status': 'complete', 'checks': len(records), 'records': records,
            'all_top_k_matches_exhaustive_node_scores': True, 'top_k': args.top_k,
            'all_top20_matches_exhaustive_node_scores': args.top_k == 20,
            'all_render_fields_match_live_neo4j': True,
            'query_vectors': 'Existing node vectors; no benchmark gold or category used.',
            'new_llm_or_embedding_calls': 0, 'source_cache_and_graph_unchanged': True,
            'recall_adapter_sha256': r.sha(PROJECT / 'experiment/qa_recall_policy.py')})
        print({'status': 'complete', 'checks': len(records), 'top_k': args.top_k,
            'new_model_calls': 0}, flush=True)
    finally:
        client.close()


if __name__ == '__main__':
    main()
