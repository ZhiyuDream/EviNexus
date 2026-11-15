"""Check global ranking, edge-heavy indexes and the absence of layer quotas."""
import copy
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import patch
import faiss
import numpy as np
from core.infrastructure.cache import UnifiedCache
from core.search.neo4j_hybrid_recall import Neo4jHybridRecall
from core.search.answer import AnswerGenerator
from core.search import qa_system
from experiment.qa_recall_policy import (global_node_recall, global_rerank_node_recall, apply_initial_recall_policy,
    apply_deferred_navigation, layer2_descendants, routed_node_recall, rank_nodes, RecallAudit,
    PersistentQueryEmbeddingCache)
from experiment.qa_evidence_policy import apply_matched_evidence_policy


class GlobalRecallTests(unittest.TestCase):
    def recall(self, layers, edge_vectors=0):
        cache = UnifiedCache.__new__(UnifiedCache)
        cache.namespace = 'test_global';cache._index_lock = threading.RLock()
        cache.faiss_index = faiss.IndexFlatIP(2)
        vectors = np.array([[1.0 - i / 10000, 0] for i in range(edge_vectors + len(layers))], dtype='float32')
        cache.faiss_index.add(vectors)
        cache.cache = {'nodes': {f'n{i}': {'id': f'n{i}', 'content': f'fact{i}', 'layer': layer,
            'embedding_idx': i + edge_vectors} for i, layer in enumerate(layers)}, 'edges': {}}
        cache.idx_to_node_id = {i + edge_vectors: [f'n{i}'] for i in range(len(layers))}
        return SimpleNamespace(cache=cache, hybrid_search=SimpleNamespace(
            _get_query_embedding=lambda query: np.array([1, 0], dtype='float32')))

    def test_twenty_best_can_all_come_from_one_layer(self):
        recall = self.recall([2] * 22 + [0, 1, 3, 4, 5, 6])
        before = copy.deepcopy(recall.cache.cache)
        result = global_node_recall(recall, 'question', 20)
        self.assertEqual(result['_global_recall_trace']['retained_nodes'], 20)
        self.assertEqual(result['_global_recall_trace']['retained_ids_by_layer'], {'layer2': [f'n{i}' for i in range(20)]})
        self.assertEqual(recall.cache.cache, before)

    def test_all_layers_compete_in_one_ranking_and_keep_scores(self):
        result = global_node_recall(self.recall([4, 0, 2, 6, 1, 3, 5]), 'question', 4)
        self.assertEqual([node['id'] for node in result['_global_recall_trace']['ranked_nodes']], ['n0', 'n1', 'n2', 'n3'])
        self.assertEqual(set(result) - {'_global_recall_trace'}, {'layer4', 'layer0', 'layer2', 'layer6'})
        self.assertEqual(result['layer6']['all_nodes'][0]['similarity_score'], result['_global_recall_trace']['ranked_nodes'][3]['similarity'])

    def test_edge_heavy_index_widens_until_twenty_nodes_are_found(self):
        result = global_node_recall(self.recall([2] * 25, edge_vectors=180), 'question', 20)
        trace = result['_global_recall_trace']
        self.assertGreater(trace['faiss_search_calls'], 1)
        self.assertEqual([n['id'] for n in trace['ranked_nodes']], [f'n{i}' for i in range(20)])

    def test_masked_node_is_not_reintroduced_from_its_vector(self):
        recall = self.recall([4, 0, 2, 3])
        del recall.cache.cache['nodes']['n0']
        result = global_node_recall(recall, 'question', 20)
        self.assertEqual([n['id'] for n in result['_global_recall_trace']['ranked_nodes']], ['n1', 'n2', 'n3'])

    def test_adapter_removes_per_layer_caps_and_restores_on_failure(self):
        original = Neo4jHybridRecall.multi_layer_recall_with_expansion
        instance = self.recall([2] * 25)
        with self.assertRaisesRegex(RuntimeError, 'controlled'):
            with apply_initial_recall_policy('global', 20) as audit:
                recalled = Neo4jHybridRecall.multi_layer_recall_with_expansion(instance, 'question', max_hops=0, expand_limit=0)
                result, trace = qa_system._apply_initial_recall_budget(recalled, 1, {2: 1, 'higher': 0})
                self.assertEqual(len(result['layer2']['all_nodes']), 20)
                self.assertEqual(trace['limits'], {})
                self.assertFalse(trace['layer_quotas'])
                self.assertEqual(len(audit.snapshot()['records']), 1)
                with self.assertRaises(ValueError):
                    qa_system._apply_initial_recall_budget(recalled, 0.5, {})
                raise RuntimeError('controlled')
        self.assertIs(Neo4jHybridRecall.multi_layer_recall_with_expansion, original)

    def test_rank_nodes_deduplicates_repeated_vector_owners(self):
        recall = self.recall([2] * 5)
        recall.cache.idx_to_node_id[0] = ['n0', 'n0']
        ranked = rank_nodes(recall, 'question', 4, lambda node: node.get('layer') == 2)
        self.assertEqual(len(ranked), 4)
        self.assertEqual(len({node['id'] for node in ranked}), 4)

    def test_rank_nodes_deduplicates_across_overfetch_batches(self):
        recall = self.recall([2] * 5)
        nodes = list(recall.cache.cache['nodes'].values())
        def search(embedding, filters=None, top_k=2):
            selected = nodes[:2] if top_k <= 2 else nodes[:4]
            return [{'node': dict(node), 'similarity': 1.0} for node in selected for _ in range(2)]
        recall.cache.filter_and_search = search
        ranked = rank_nodes(recall, 'question', 4, lambda node: node.get('layer') == 2)
        self.assertEqual([node['id'] for node in ranked], ['n0', 'n1', 'n2', 'n3'])

    def test_layer2_descendants_only_follow_downward_contains(self):
        recall = self.recall([4, 3, 2, 1, 0])
        recall.cache.cache['edges'] = {
            'a': {'source': 'n0', 'target': 'n1', 'type': 'contains'},
            'b': {'source': 'n1', 'target': 'n2', 'type': 'contains'},
            'c': {'source': 'n0', 'target': 'n3', 'type': 'contains'},
            'd': {'source': 'n2', 'target': 'n4', 'type': 'contains'},
            'e': {'source': 'n3', 'target': 'n2', 'type': 'related_to'},
        }
        descendants, coverage = layer2_descendants(recall.cache, ['n0'])
        self.assertEqual(set(descendants), {'n2'})
        self.assertEqual(coverage, {'n0': ['n2']})

    def test_hybrid_keeps_layer2_budget_and_only_direct_sources(self):
        recall = self.recall([4, 3] + [2] * 25 + [0])
        recall.cache.cache['edges'] = {
            **{f'h{i}': {'source': 'n0', 'target': f'n{i + 2}', 'type': 'contains'} for i in range(15)},
            'source': {'source': 'n27', 'target': 'n2', 'type': 'contains'},
        }
        result = routed_node_recall(recall, 'question', 'hybrid', 20)
        trace = result['_global_recall_trace']
        self.assertEqual(trace['retained_nodes'], 20)
        self.assertEqual(len({node['id'] for node in result['layer2']['all_nodes']}), 20)
        self.assertEqual(set(result) - {'_global_recall_trace'}, {'layer0', 'layer2'})
        self.assertTrue(all(node['layer'] == 2 for node in result['layer2']['all_nodes']))
        self.assertEqual(trace['source_fragment_ids'], ['n27'])
        self.assertEqual(trace['high_candidate_layer2'], 15)
        self.assertEqual(trace['high_quota'], 10)
        self.assertEqual(trace['global_quota'], 10)

    def test_overfetch_rerank_can_promote_a_relevant_node_beyond_top20(self):
        recall = self.recall([2] * 60)
        for i, node in enumerate(recall.cache.cache['nodes'].values()):
            node['content'] = 'Becoming Nicole was the recommended book' if i == 49 else f'generic fact {i}'
        result = routed_node_recall(recall, 'Which recommended book was Becoming Nicole?',
            'global_layer2', 20, rerank_candidate_k=50)
        trace = result['_global_recall_trace']
        self.assertEqual(trace['rerank_candidate_k'], 50)
        self.assertEqual(trace['retained_nodes'], 20)
        self.assertIn('n49', trace['rerank_added_ids'])
        self.assertIn('n49', trace['retained_ids_by_layer']['layer2'])
        self.assertNotIn('n49', trace['faiss_top_k_ids'])

    def test_fragment_overfetch_uses_the_same_budget_and_reranker(self):
        recall = self.recall([0] * 60)
        for i, node in enumerate(recall.cache.cache['nodes'].values()):
            node['content'] = 'Becoming Nicole was the recommended book' if i == 49 else f'generic fact {i}'
        result = routed_node_recall(recall, 'Which recommended book was Becoming Nicole?',
            'global_fragment', 20, rerank_candidate_k=50)
        trace = result['_global_recall_trace']
        self.assertEqual(set(result) - {'_global_recall_trace'}, {'layer0'})
        self.assertEqual(trace['retained_nodes'], 20)
        self.assertIn('n49', trace['rerank_added_ids'])
        self.assertIn('n49', trace['retained_ids_by_layer']['layer0'])
        self.assertNotIn('n49', trace['faiss_top_k_ids'])
        self.assertEqual(trace['source_fragment_ids'], trace['retained_ids_by_layer']['layer0'])

    def test_global_overfetch_rerank_allows_high_nodes_to_compete(self):
        recall = self.recall([2] * 55 + [3] * 5)
        for i, node in enumerate(recall.cache.cache['nodes'].values()):
            node['content'] = 'Becoming Nicole was the recommended book' if i == 59 else f'generic fact {i}'
        result = global_rerank_node_recall(recall, 'Which recommended book was Becoming Nicole?',
            20, 60)
        trace = result['_global_recall_trace']
        self.assertEqual(trace['global_candidate_k'], 60)
        self.assertEqual(trace['retained_nodes'], 20)
        self.assertIn('layer3', trace['global_candidate_ids_by_layer'])
        self.assertIn('n59', trace['rerank_added_ids'])
        self.assertIn('n59', trace['retained_ids_by_layer']['layer3'])
        self.assertNotIn('n59', trace['faiss_top_k_ids'])

    def test_cross_encoder_rerank_uses_model_scores(self):
        recall = self.recall([2] * 60)
        class FakeCrossEncoder:
            def predict(self, pairs, batch_size, show_progress_bar):
                assert batch_size == 32 and not show_progress_bar
                return [100.0 if 'fact49' in text else 0.0 for _, text in pairs]
        with patch.dict('experiment.qa_recall_policy._CROSS_ENCODERS', {'fake-encoder': FakeCrossEncoder()}):
            result = routed_node_recall(recall, 'question', 'global_layer2', 20,
                rerank_candidate_k=50, reranker_model='fake-encoder')
        trace = result['_global_recall_trace']
        self.assertEqual(trace['rerank_policy'], 'cross_encoder:fake-encoder')
        self.assertEqual(trace['ranked_nodes'][0]['id'], 'n49')
        self.assertIn('n49', trace['rerank_added_ids'])

    def test_persistent_query_cache_round_trip_and_model_isolation(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory(dir='/data/users/zzy/.tmp') as directory:
            path = Path(directory) / 'questions.npz'
            store = PersistentQueryEmbeddingCache(path, 'test-model')
            store.put('question a', [1.0, 0.0])
            store.put('question b', [0.0, 1.0])
            store.flush()
            restored = PersistentQueryEmbeddingCache(path, 'test-model')
            np.testing.assert_array_equal(restored.get('question a'), [1.0, 0.0])
            self.assertIsNone(restored.get('missing'))
            self.assertEqual(restored.snapshot()['cached_questions'], 2)
            with self.assertRaisesRegex(ValueError, 'model mismatch'):
                PersistentQueryEmbeddingCache(path, 'another-model')

    def test_recall_uses_persistent_query_vector_without_api(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory(dir='/data/users/zzy/.tmp') as directory:
            path = Path(directory) / 'questions.npz'
            store = PersistentQueryEmbeddingCache(path, 'test-model')
            store.put('question', [1.0, 0.0])
            store.flush()
            instance = self.recall([2] * 25)
            instance.cache.embeddings = [np.array([1.0, 0.0], dtype='float32')]
            instance.hybrid_search._get_query_embedding = lambda query: instance.cache.get_query_embedding(query)
            with apply_initial_recall_policy('global_layer2', 20,
                    query_embedding_cache=path, query_embedding_model='test-model') as audit:
                recalled = Neo4jHybridRecall.multi_layer_recall_with_expansion(
                    instance, 'question', max_hops=0, expand_limit=0)
                self.assertEqual(len(recalled['layer2']['all_nodes']), 20)
                self.assertEqual(audit.snapshot()['query_embedding_cache']['hits'], 1)
            stats = audit.snapshot()['query_embedding_cache']
            self.assertEqual((stats['hits'], stats['misses'], stats['added']), (1, 0, 0))

    def deferred_run(self, need_more, missing=False):
        audit = RecallAudit('global_layer2', 20, defer_navigation=True)
        plans = []
        current = [{'id': 'event_1', 'type': 'event', 'content': 'visible fact'}]
        semantic = [{'id': 'event_2', 'type': 'event', 'content': 'semantic fact'}]
        instance = SimpleNamespace(max_hops=2, namespace='test_navigation',
            _format_nodes_for_prompt=lambda nodes, max_nodes: '\n'.join(node['id'] + ': ' + node['content'] for node in nodes[:max_nodes]))

        def fake_try(generator, question, context, *args, **kwargs):
            plans.append(dict(context['_retrieval_plan']))
            value = {'need_more_evidence': need_more,
                'expansion_seeds': ['event_1'] if need_more else []}
            return {'retrieval': AnswerGenerator.validate_retrieval_plan(value, context, {},
                answer='Insufficient information' if need_more or missing else 'supported')}

        def fake_answer(qa, question):
            context = {'_retrieval_plan': qa_system.QASystem._fused_retrieval_context(qa, current, [], semantic, 2)}
            results = [AnswerGenerator.try_answer(None, question, context)]
            if results[0]['retrieval']['needs_repair']:
                context['_retrieval_plan']['repair_feedback'] = {'issues': ['deferred_navigation_required']}
                results.append(AnswerGenerator.try_answer(None, question, context))
            return results

        with patch.object(qa_system.QASystem, 'answer_question', fake_answer), \
                patch.object(AnswerGenerator, 'try_answer', fake_try):
            with apply_deferred_navigation(audit):
                results = qa_system.QASystem.answer_question(instance, 'question')
        return results, plans, audit.snapshot()['navigation_records'][0]

    def test_navigation_is_deferred_until_missing_evidence(self):
        results, plans, record = self.deferred_run(True)
        self.assertEqual(len(results), 2)
        self.assertTrue(plans[0]['deferred_navigation'])
        self.assertNotIn('event_2', plans[0]['allowed_seed_ids'])
        self.assertTrue(results[0]['retrieval']['needs_repair'])
        self.assertNotIn('deferred_navigation', plans[1])
        self.assertIn('event_2', plans[1]['allowed_seed_ids'])
        self.assertEqual(plans[1]['repair_feedback']['issues'], ['deferred_navigation_required'])
        self.assertFalse(results[1]['retrieval']['needs_repair'])
        self.assertEqual(record['preview_free_calls'], 1)
        self.assertEqual(record['deferred_repairs'], 1)
        self.assertEqual(record['deferred_decision_calls'], 1)
        self.assertFalse(record['completed_without_navigation'])

    def test_sufficient_answer_never_sees_navigation(self):
        results, plans, record = self.deferred_run(False)
        self.assertEqual(len(results), 1)
        self.assertTrue(plans[0]['deferred_navigation'])
        self.assertEqual(record['preview_free_calls'], 1)
        self.assertEqual(record['deferred_repairs'], 0)
        self.assertEqual(record['deferred_decision_calls'], 0)
        self.assertTrue(record['completed_without_navigation'])

    def test_missing_facts_with_declined_retrieval_also_gets_navigation(self):
        results, plans, record = self.deferred_run(False, missing=True)
        self.assertEqual(len(results), 2)
        self.assertTrue(plans[0]['deferred_navigation'])
        self.assertNotIn('deferred_navigation', plans[1])
        self.assertEqual(record['deferred_repairs'], 1)
        self.assertEqual(record['deferred_decision_calls'], 1)

    def test_matched_evidence_is_unbounded_but_still_filters_and_restores(self):
        from core.search.evidence import SemanticEvidence
        fragment = {'id': 'fragment_1', 'content': '\n'.join(
            [f'[user][Jon] book topic {i}' for i in range(70)] + ['[user][Jon] unrelated'])}
        selector = SemanticEvidence()
        original = SemanticEvidence.select
        with apply_matched_evidence_policy(True):
            views = selector.select('Which book?', [fragment])
            self.assertEqual(len(views), 1)
            self.assertEqual(len(views[0]['blocks']), 70)
            self.assertNotIn('unrelated', views[0]['content'])
            self.assertEqual(selector.last_stats['selection_mode'], 'query_matched_blocks_unbounded')
        self.assertIs(SemanticEvidence.select, original)
        self.assertLessEqual(len(selector.select('Which book?', [fragment])[0]['blocks']), 8)


if __name__ == '__main__':unittest.main()
