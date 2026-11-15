"""Boundary checks for isolated all-incident-abstraction-edge removal."""
import copy
import unittest
from unittest.mock import patch
from core.infrastructure.cache import UnifiedCache
from core.infrastructure.neo4j_client import Neo4jClient
from core.infrastructure.neo4j_vector_search import Neo4jVectorSearch
from experiment.qa_ablation_views import apply_qa_ablation, ablation_flags


class ViewTests(unittest.TestCase):
    def cache(self):
        cache = UnifiedCache.__new__(UnifiedCache);cache.namespace = 'view_test'
        cache.cache = {'nodes': {name: {'id': name, 'layer': layer, 'embedding_idx': i}
            for i, (name, layer) in enumerate([('fragment', 0), ('person', 1), ('event', 2), ('pattern', 3), ('rule', 4)])},
            'edges': {name: {'id': name, 'source': start, 'target': end, 'type': kind, 'embedding_idx': i + 5}
                for i, (name, start, end, kind) in enumerate([
                    ('original', 'event', 'fragment', 'FROM'), ('low', 'person', 'event', 'PARTICIPATED_IN'),
                    ('support', 'pattern', 'event', 'CONTAINS'), ('incoming', 'person', 'pattern', 'HAS_PATTERN'),
                    ('outgoing', 'rule', 'person', 'ABOUT'), ('recursive', 'rule', 'pattern', 'CONTAINS')])}}
        return cache

    def test_removes_all_incident_edge_types_and_preserves_all_nodes_and_low_edges(self):
        cache = self.cache();nodes = copy.deepcopy(cache.cache['nodes'])
        with apply_qa_ablation('without_abstraction_edges') as audit:
            result = cache.configure_qa_ablation()
        self.assertEqual(cache.cache['nodes'], nodes)
        self.assertEqual(set(cache.cache['edges']), {'original', 'low'})
        self.assertEqual(result, {'removed_nodes': 0, 'removed_edges': 4})
        self.assertEqual(set(cache.idx_to_node_id), set(range(5)))
        self.assertEqual(set(cache.idx_to_edge_id), {5, 6})
        self.assertEqual(audit.snapshot()['cache_masks']['view_test']['retained_abstract_nodes'], 2)

    def test_native_masks_and_default_do_not_patch_production_methods(self):
        original = Neo4jClient.execute_read
        for name in ('none', 'layer3_only', 'without_abstraction'):
            with apply_qa_ablation(name):self.assertIs(Neo4jClient.execute_read, original)
        self.assertEqual(ablation_flags('layer3_only'), {'QA_MAX_LAYER': '3'})
        self.assertEqual(ablation_flags('without_abstraction'), {'QA_MAX_LAYER': '2'})
        self.assertEqual(ablation_flags('without_fragment'), {'QA_DISABLE_FRAGMENTS': 'true'})

    def test_predicate_precedes_distance_ranking_and_limit_for_single_and_multi_seed(self):
        queries = []
        def read(client, query, parameters=None):
            queries.append(query)
            if 'RETURN n.id AS id' in query:
                # 模拟数据库执行：带层掩码的重写查询过滤掉layer>=3节点
                if 'coalesce(n.layer, -1) < 3' in query:
                    return []
                return [{'id': 'abstract_neighbor', 'layer': 3}]
            if 'properties(n) as props' in query:
                return [{'props': {'id': parameters['node_id'], 'layer': 3}}]
            return []
        client = Neo4jClient.__new__(Neo4jClient);search = Neo4jVectorSearch(client, 'view_test')
        with patch.object(Neo4jClient, 'execute_read', read):
            with apply_qa_ablation('without_abstraction_edges') as audit:
                one = search.expand_from_nodes(['pattern'])
                many = search.expand_from_nodes(['pattern', 'rule'])
        paths = [query for query in queries if 'RETURN n.id AS id' in query]
        self.assertEqual(len(paths), 2)
        for query in paths:
            self.assertIn('coalesce(n.layer, -1) < 3', query)
            self.assertLess(query.index('coalesce(n.layer, -1) < 3'), query.index('RETURN n.id AS id'))
        self.assertTrue(all(node['hops'] == 0 for node in one + many))
        self.assertEqual(len(audit.snapshot()['positive_path_queries']), 2)

    def test_rejects_an_abstract_positive_endpoint_if_query_contract_is_violated(self):
        client = Neo4jClient.__new__(Neo4jClient)
        with patch.object(Neo4jClient, 'execute_read', return_value=[{'id': 'bad', 'layer': 3}]):
            with apply_qa_ablation('without_abstraction_edges'):
                with self.assertRaises(AssertionError):
                    client.execute_read(
                        'MATCH (f) WHERE f.namespace = $namespace MATCH (f)-[rel]-(n) '
                        'WHERE n.namespace = $namespace RETURN n.id AS id, coalesce(n.layer, -1) AS layer', {})

    def test_fragment_hub_forces_every_query_and_trace_and_restores(self):
        from core.search.qa_system import QASystem
        queries = []
        def read(client, query, parameters=None):
            queries.append(query)
            return []
        client = Neo4jClient.__new__(Neo4jClient);search = Neo4jVectorSearch(client, 'view_test')
        original_expand = Neo4jVectorSearch.expand_from_nodes;original_record = QASystem._record_graph_query
        with patch.object(Neo4jClient, 'execute_read', read):
            with apply_qa_ablation('no_fragment_hub') as audit:
                search.expand_from_nodes(['event'])
                search.expand_from_nodes(['event'], block_fragment_intermediate=False)
                stats = {'expansion_calls': 1, 'graph_expansion_trace': []}
                QASystem._record_graph_query(stats, ['event'], [], 2, set(), 0.0,
                    fragment_intermediate_blocked=False)
        paths = [query for query in queries if 'RETURN n.id AS id' in query]
        self.assertEqual(len(paths), 2)
        snapshots = audit.snapshot()['positive_path_queries']
        self.assertTrue(all(r['block_fragment_intermediate_forced'] for r in snapshots))
        self.assertTrue(stats['graph_expansion_trace'][0]['block_fragment_intermediate'])
        self.assertEqual(len(audit.snapshot()['positive_path_queries']), 2)
        self.assertIs(Neo4jVectorSearch.expand_from_nodes, original_expand)
        self.assertIs(QASystem._record_graph_query, original_record)

    def test_fragment_hub_allows_fragment_endpoint_at_second_hop(self):
        def read(client, query, parameters=None):
            if 'RETURN n.id AS id' in query:
                # hop1: event→mid_node(layer2); hop2: mid_node→fragment_new(layer0)
                if (parameters or {}).get('frontier') == ['event']:
                    return [{'id': 'mid_node', 'layer': 2}]
                if (parameters or {}).get('frontier') == ['mid_node']:
                    return [{'id': 'fragment_new', 'layer': 0}]
                return []
            if 'properties(n) as props' in query:
                if 'node_id' in (parameters or {}):
                    return [{'props': {'id': parameters['node_id'], 'layer': 2}}]
                ids = (parameters or {}).get('ids') or []
                return [{'props': {'id': i, 'layer': 0 if i == 'fragment_new' else 2}} for i in ids]
            return []
        client = Neo4jClient.__new__(Neo4jClient);search = Neo4jVectorSearch(client, 'view_test')
        with patch.object(Neo4jClient, 'execute_read', read):
            with apply_qa_ablation('no_fragment_hub') as audit:
                nodes = search.expand_from_nodes(['event'])
        self.assertEqual([(node['id'], node['hops']) for node in nodes if node.get('layer') == 0],
                         [('fragment_new', 2)])
        record = audit.snapshot()['positive_path_queries'][0]
        self.assertEqual(record['returned_fragments_beyond_one_hop'], 1)
        self.assertTrue(record['fragment_endpoints_allowed_at_any_hop'])

    def test_fragments_only_masks_all_other_layers_and_disables_expansion(self):
        cache = self.cache()
        with apply_qa_ablation('fragments_only') as audit:
            result = cache.configure_qa_ablation()
        self.assertEqual(set(cache.cache['nodes']), {'fragment'})
        self.assertEqual(cache.cache['edges'], {})
        self.assertEqual(result, {'removed_nodes': 4, 'removed_edges': 6})
        self.assertEqual(set(cache.idx_to_node_id), {0})
        self.assertEqual(cache.idx_to_edge_id, {})
        self.assertEqual(audit.snapshot()['cache_masks']['view_test']['retained_nodes'], 1)
        self.assertEqual(ablation_flags('fragments_only'), {'QA_DISABLE_EXPANSION': 'true'})

    def test_exception_restores_original_full_methods(self):
        original_read = Neo4jClient.execute_read;original_cache = UnifiedCache.configure_qa_ablation
        with self.assertRaises(RuntimeError):
            with apply_qa_ablation('without_abstraction_edges'):raise RuntimeError('controlled failure')
        self.assertIs(Neo4jClient.execute_read, original_read)
        self.assertIs(UnifiedCache.configure_qa_ablation, original_cache)


if __name__ == '__main__':unittest.main()
