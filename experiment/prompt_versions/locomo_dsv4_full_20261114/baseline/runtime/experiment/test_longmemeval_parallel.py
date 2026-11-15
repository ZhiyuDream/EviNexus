"""Concurrency and failure recovery checks without paid API calls.

Run: python -m unittest experiment.test_longmemeval_parallel -v
"""

from experiment import run_longmemeval as runner

import contextlib
import io
import json
import multiprocessing
import tempfile
import threading
import time
import unittest
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import numpy as np
from openai import APIConnectionError, APIStatusError, OpenAI

from core.infrastructure.cache import UnifiedCache
from core.infrastructure.llm import LLMClient
from core.infrastructure.embedding import EmbeddingManager
from core.infrastructure.request_retry import RequestStats, request_with_retry
from experiment.test_qa import evaluate_answer_with_llm_judge
from core.memory import MemoryBuilder, ConversationData
from core.fragment.buffer_manager import BufferManager


def native_worker(task):
    import faiss
    runner.native_single_thread()
    index = faiss.IndexFlatIP(1536)
    vector = np.ones((1, 1536), dtype="float32")
    index.add(vector)
    for _ in range(30):
        distances, ids = index.search(vector, 1)
        assert int(ids[0][0]) == 0
    return task


class ParallelTests(unittest.TestCase):
    def test_shared_threshold_is_used_by_initial_layer3_processor(self):
        from core import memory
        from unittest.mock import Mock
        config=SimpleNamespace(fragment_max_length=6000,storage_dir='/data/users/zzy/.tmp',abstraction_threshold=30)
        with patch.object(memory,'LLMClient'),patch.object(memory,'EmbeddingManager'),patch.object(memory,'Layer1Processor'),patch.object(memory,'Layer2Processor'),patch.object(memory,'Layer3Processor') as layer3:
            memory.MemoryBuilder(config)
        self.assertEqual(layer3.call_args.kwargs['layer2_threshold'],30)

    def test_lme_fused_audit_checks_all_five_types_and_index_isolation(self):
        from experiment.run_strategy_sweep import lme_fused_audit
        kinds = {'temporal-reasoning': 133, 'multi-session': 133, 'knowledge-update': 78,
                 'single-session-preference': 30, 'single-session-assistant': 56}
        rows = [{'question_type': kind, 'qa_ok': True, 'judge_ok': True, 'skipped_build': True,
                 'query_index_stats': {'initial_memory_vectors': 10, 'final_memory_vectors': 10},
                 'stats': {'fused_llm_calls': 1, 'decision_llm_calls': 0, 'total_llm_calls': 1,
                    'answer_llm_calls': 1, 'expansion_calls': 0, 'retrieval_trace': [{'valid': True}]}}
                for kind, n in kinds.items() for _ in range(n)]
        data = {'results': rows}
        self.assertEqual(lme_fused_audit(data)['questions_checked'], 430)
        rows[0]['query_index_stats']['final_memory_vectors'] = 11
        with self.assertRaisesRegex(ValueError, 'source index'):
            lme_fused_audit(data)
        rows[0]['query_index_stats']['final_memory_vectors'] = 10
        rows[0]['question_type'] = 'single-session-user'
        with self.assertRaisesRegex(ValueError, 'category counts'):
            lme_fused_audit(data)

    def test_lme_qa_records_fused_plan_and_rejects_index_mutation(self):
        for mutate in (False, True):
            with self.subTest(mutate=mutate):
                cache = SimpleNamespace(faiss_index=SimpleNamespace(ntotal=10),
                    embeddings=[0] * 10, _query_embedding_cache={'question': None},
                    cache={'nodes': {'e1': {'id': 'e1', 'layer': 2}}, 'edges': {}})
                api = SimpleNamespace(request_stats=SimpleNamespace(snapshot=lambda: {'failures': 0}))
                config = SimpleNamespace(cache_dir='unused', llm_provider='openai')
                neo = SimpleNamespace(close=lambda: None)
                def answer(question):
                    if mutate:
                        cache.faiss_index.ntotal += 1
                    return {'answer': 'May 2023', 'reason': 'source', 'stats': {'fused_llm_calls': 1},
                            'coverage': {'valid': True}, 'retrieval': {'need_more_evidence': False}}
                with patch.object(runner, 'make_config', return_value=config), \
                     patch.object(runner, 'connect_neo4j', return_value=neo), \
                     patch.object(runner, 'completed_build', return_value=True), \
                     patch.object(runner, 'close_api'), \
                     patch('core.infrastructure.UnifiedCache', return_value=cache), \
                     patch('core.infrastructure.LLMClient', return_value=api), \
                     patch('core.infrastructure.EmbeddingManager', return_value=api), \
                     patch('core.search.qa_system.QASystem', return_value=SimpleNamespace(answer_question=answer)):
                    row = runner.qa_one({'question_id': 'test', 'question': 'When?'}, 'gpt-4.1-mini', {})
                if mutate:
                    self.assertFalse(row['qa_ok'])
                    self.assertIn('changed the memory FAISS index', row['qa_error'])
                else:
                    self.assertTrue(row['qa_ok'])
                    self.assertEqual(row['query_index_stats']['final_memory_vectors'], 10)
                    self.assertEqual(row['retrieval']['need_more_evidence'], False)
                    self.assertIn('usage_stats', row)

    def test_query_embeddings_do_not_grow_memory_index_or_crowd_out_retrieval(self):
        def vector(text):
            result = np.zeros(1536, dtype='float32')
            result[:2] = (0.8, 0.6) if text == 'memory' else (1, 0)
            return result
        with tempfile.TemporaryDirectory(dir='/data/users/zzy/.tmp') as directory, contextlib.redirect_stdout(io.StringIO()):
            cache = UnifiedCache(directory, 'test', SimpleNamespace(get_embedding=vector))
            cache.add_node({'id': 'm1', 'content': 'memory', 'layer': 0})
            before = (len(cache.embeddings), cache.faiss_index.ntotal, dict(cache.content_hash_to_idx))
            for i in range(10):
                cache.get_query_embedding('query' + str(i))
            self.assertEqual((len(cache.embeddings), cache.faiss_index.ntotal, cache.content_hash_to_idx), before)
            self.assertEqual(cache.filter_and_search(vector('query'), top_k=1)[0]['node']['id'], 'm1')
            # The old QA call site used the memory-writing API; unmapped queries
            # then occupied every candidate slot ahead of the real memory node.
            for i in range(6):
                cache.get_or_generate_embedding('legacy_query' + str(i))
            self.assertEqual(cache.filter_and_search(vector('query'), top_k=1), [])

    def test_query_embedding_cache_coalesces_threads_and_allows_retry_after_failure(self):
        calls = []
        def embed(text):
            calls.append(text)
            time.sleep(0.02)
            if text == 'retry' and calls.count(text) == 1:
                raise RuntimeError('transient embedding failure')
            return np.ones(1536, dtype='float32')
        with tempfile.TemporaryDirectory(dir='/data/users/zzy/.tmp') as directory, contextlib.redirect_stdout(io.StringIO()):
            cache = UnifiedCache(directory, 'test', SimpleNamespace(get_embedding=embed))
            with ThreadPoolExecutor(max_workers=20) as executor:
                results = list(executor.map(cache.get_query_embedding, ['same'] * 20))
            self.assertEqual(calls.count('same'), 1)
            self.assertTrue(all(np.array_equal(v, results[0]) for v in results))
            with self.assertRaisesRegex(RuntimeError, 'transient'):
                cache.get_query_embedding('retry')
            self.assertEqual(cache.get_query_embedding('retry').shape, (1536,))
            self.assertEqual(calls.count('retry'), 2)
            self.assertEqual(len(cache.embeddings), 0)
            self.assertIsNone(cache.faiss_index)

    def test_paired_analysis_reuses_same_answer_grade_and_preserves_raw_rows(self):
        from experiment.analyze_locomo_ablation import compare_with_shared_judge
        with tempfile.TemporaryDirectory(dir='/data/users/zzy/.tmp') as directory:
            paths = [Path(directory) / name for name in ('reference.json', 'candidate.json')]
            def payload(scores, answers):
                return {'all_conversations': True, 'conversation_results': [{'conversation_idx': 0,
                    'result': {'results': [{'index': i + 1, 'question': 'q' + str(i), 'expected_answer': 'gold',
                        'category': 1, 'answer': answer, 'evaluation': {'score': score}}
                        for i, (score, answer) in enumerate(zip(scores, answers))]}}]}
            original = payload([1, 0], ['old', 'same'])
            candidate = payload([0, 1], ['new', 'same'])
            for path, value in zip(paths, (original, candidate)):
                path.write_text(json.dumps(value))
            baseline = compare_with_shared_judge(*paths, expected_count=2)
            detailed = compare_with_shared_judge(*paths, expected_count=2, include_rows=True)
            rows = detailed.pop('paired_rows')
            self.assertEqual(detailed, baseline)
            self.assertEqual(rows[1]['candidate_score'], 0)
            self.assertEqual(rows[1]['candidate']['evaluation']['score'], 1)
            self.assertEqual(baseline['regressed'], 1)
            self.assertEqual(baseline['rescued'], 0)
            self.assertEqual(json.loads(paths[1].read_text()), candidate)

    def run_fused_case(self, responses, expansion_results, env_overrides=None, graph_edges=None, initial_recalled=None,
                       fragment_metadata_noise=False):
        from core.search.qa_system import QASystem
        from core.search.answer import AnswerGenerator
        from experiment.run_locomo_ablation import SWEEP_BASE, SWEEP_CHANGES
        qa = QASystem.__new__(QASystem)
        qa.cache = SimpleNamespace(faiss_index=SimpleNamespace(ntotal=1))
        qa.namespace, qa.use_hybrid_search, qa.max_hops, qa.default_provider = 'test', True, 2, 'openai'
        initial = {'id': 'e1', 'layer': 2, 'content': 'The museum reopened in May 2023.'}
        semantic = {'id': 's1', 'layer': 2, 'content': 'Navigation-only preview: look for the art fair date.'}
        cached = [initial] + [node for result in expansion_results for node in result]
        qa.cache.cache = {'nodes': {n['id']: {**n, 'embedding_idx': i} for i, n in enumerate(cached)}}
        qa.cache.embeddings = [np.ones(2) for _ in cached]
        calls, expansions = [], []
        def call_llm(prompt, **kwargs):
            calls.append({'prompt': prompt, **kwargs})
            return json.dumps(responses[len(calls) - 1])
        def expand(**kwargs):
            expansions.append(kwargs)
            return expansion_results[len(expansions) - 1]
        qa.recall = SimpleNamespace(
            multi_layer_recall_with_expansion=lambda *a, **k: initial_recalled or {'layer2': {'all_nodes': [initial]}},
            get_fragments_by_nodes=lambda ids: self.fail('QA automatically looked up source Fragments'),
            hybrid_search=SimpleNamespace(cache=SimpleNamespace(filter_and_search=lambda *a, **k:
                self.fail('Graph expansion performed a global Fragment search') if k.get('filters') == {'layer': 0}
                else [{'node': semantic}]),
                _get_query_embedding=lambda q: np.zeros(2),
                vector_search=SimpleNamespace(expand_from_nodes=expand)))
        qa.expansion = SimpleNamespace(find_candidates=lambda **kwargs: ([], []))
        if fragment_metadata_noise:
            original_fragments = qa._context_fragments
            count = [0]
            def changing_metadata(nodes, stats):
                count[0] += 1
                return [{**f, 'similarity_score': count[0]} for f in original_fragments(nodes, stats)]
            qa._context_fragments = changing_metadata
        if graph_edges is not None:
            from core.search.expansion import GraphExpansion
            qa.cache.get_all_edges = lambda: graph_edges
            qa.expansion = GraphExpansion(None, qa.cache)
        qa._make_expansion_decision = lambda *a, **k: self.fail('Fused QA called a separate decision model')
        env = {**SWEEP_BASE, **SWEEP_CHANGES['all'], 'QA_FUSED_ANSWER_DECISION': 'true',
               'QA_DISABLE_EXPANSION': 'false', 'QA_DISABLE_FRAGMENTS': 'false', 'QA_MAX_LAYER': '0',
               'QA_CAPTURE_INITIAL': 'false', 'QA_CAPTURE_CONTEXT': 'false', 'QA_INITIAL_RECALL_SCALE': '1'}
        env.update(env_overrides or {})
        with patch.dict('os.environ', env), contextlib.redirect_stdout(io.StringIO()):
            qa.answer_generator = AnswerGenerator(SimpleNamespace(call_llm=call_llm))
            result = qa.answer_question('When did the art fair take place?')
        self.assertTrue(all(call['call_type'] == 'qa_fused_answer_decision' for call in calls))
        self.assertEqual(result['stats']['decision_llm_calls'], 0)
        self.assertEqual(result['stats']['total_llm_calls'], len(calls))
        return result, calls, expansions

    @staticmethod
    def fused_response(answer='May 2023', source='e1', need_more=False, seeds=None):
        return {'answer': answer, 'reason': 'Visible source',
                'coverage': {'status': 'partial' if need_more else 'supported',
                    'missing_fields': ['art fair date'] if need_more else [],
                    'evidence': [{'id': source, 'quote': answer}]},
                'retrieval': {'need_more_evidence': need_more, 'expansion_seeds': seeds or []}}

    def test_fused_initial_answer_needs_one_call_and_no_decision(self):
        result, calls, expansions = self.run_fused_case([self.fused_response()], [])
        self.assertEqual(result['answer'], 'May 2023')
        self.assertEqual(len(calls), 1)
        self.assertEqual(expansions, [])
        self.assertTrue(result['coverage']['valid'])

    def test_half_initial_budget_keeps_ranked_prefixes_in_both_recall_formats(self):
        from core.search.qa_system import _apply_initial_recall_budget
        base = {0: 2, 1: 10, 2: 20, 3: 5, 'higher': 3}
        nodes = {f'layer{layer}': [{'id': f'{layer}_{i}', 'layer': layer}
                 for i in range(count)] for layer, count in enumerate([2, 10, 20, 5, 3])}
        for hybrid in (False, True):
            recalled = {k: {'all_nodes': v, 'initial_nodes': v, 'expanded_nodes': [], 'total_nodes': len(v)}
                        if hybrid else v for k, v in nodes.items()}
            original = json.dumps(recalled)
            reduced, trace = _apply_initial_recall_budget(recalled, 0.5, base)
            self.assertEqual(list(trace['limits'].values()), [1, 5, 10, 3, 1])
            self.assertEqual(trace['candidate_nodes'], 40)
            self.assertEqual(trace['retained_nodes'], 20)
            self.assertEqual(json.dumps(recalled), original)
            for key, limit in trace['limits'].items():
                actual = reduced[key]['all_nodes'] if hybrid else reduced[key]
                self.assertEqual(actual, nodes[key][:limit])
                if hybrid:
                    self.assertEqual(reduced[key]['initial_nodes'], actual)
                    self.assertEqual(reduced[key]['total_nodes'], limit)
            unchanged, audit = _apply_initial_recall_budget(recalled, 1, base)
            self.assertIs(unchanged, recalled)
            self.assertEqual(audit['candidate_ids_by_layer'], audit['retained_ids_by_layer'])

    def test_half_initial_budget_handles_missing_high_layers_and_insufficient_fragments(self):
        from core.search.qa_system import _apply_initial_recall_budget
        recalled = {f'layer{layer}': [{'id': f'{layer}_{i}', 'layer': layer}
                    for i in range(count)] for layer, count in enumerate([0, 10, 20, 5])}
        reduced, trace = _apply_initial_recall_budget(recalled, .5,
            {0: 2, 1: 10, 2: 20, 3: 5, 'higher': 3})
        self.assertEqual(sum(trace['limits'].values()), 19)
        self.assertEqual(trace['retained_nodes'], 18)
        self.assertEqual(reduced['layer0'], [])

    def test_fused_half_initial_budget_reaches_answer_without_extra_search_or_calls(self):
        nodes = {f'layer{layer}': {'all_nodes': [
            {'id': 'e1' if layer == 2 and i == 0 else f'{layer}_{i}', 'layer': layer,
             'content': 'The museum reopened in May 2023.' if i == 0 else
                        ('DROPPED_EVIDENCE_CANARY' if layer == 2 and i == 19 else 'Other memory')}
            for i in range(count)]} for layer, count in enumerate([2, 10, 20, 5, 3])}
        result, calls, expanded = self.run_fused_case([self.fused_response()], [],
            {'QA_INITIAL_RECALL_SCALE': '0.5'}, initial_recalled=nodes)
        self.assertEqual(result['stats']['recalled_nodes'], 20)
        self.assertEqual(result['stats']['initial_recall']['candidate_nodes'], 40)
        self.assertEqual(len(calls), 1)
        self.assertEqual(expanded, [])
        self.assertNotIn('DROPPED_EVIDENCE_CANARY', calls[0]['prompt'])
        self.assertTrue(result['coverage']['valid'])

    def test_fused_answer_provides_semantic_seed_without_another_decision_call(self):
        responses = [self.fused_response(need_more=True, seeds=['s1']),
                     self.fused_response('June 2024', 'e2')]
        result, calls, expansions = self.run_fused_case(responses,
            [[{'id': 'e2', 'layer': 2, 'content': 'The art fair took place in June 2024.'}]])
        self.assertEqual(result['answer'], 'June 2024')
        self.assertEqual(len(calls), 2)
        self.assertEqual(expansions[0]['node_ids'], ['s1'])
        self.assertTrue(expansions[0]['block_fragment_intermediate'])

    def test_fused_graph_reached_fragment_becomes_evidence_without_global_source_fetch(self):
        responses = [self.fused_response(need_more=True, seeds=['s1']),
                     self.fused_response('June 2024', 'f2')]
        result, calls, expansions = self.run_fused_case(responses,
            [[{'id': 'f2', 'layer': 0, 'content': 'The art fair took place in June 2024.'}]])
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(expansions), 1)
        self.assertTrue(result['coverage']['valid'])
        self.assertEqual(result['stats']['source_fragment_lookup_calls'], 0)
        self.assertEqual(result['stats']['fragment_access_trace'][-1], {
            'retrieved_fragment_ids': ['f2'], 'context_fragment_ids': ['f2']})

    def test_all_reached_fragments_can_supply_evidence_beyond_the_old_top_two(self):
        fragments = [{'id': 'f1', 'layer': 0, 'content': 'An unrelated museum visit.'},
                     {'id': 'f2', 'layer': 0, 'content': 'An unrelated bicycle purchase.'},
                     {'id': 'f3', 'layer': 0, 'content': 'The art fair took place in June 2024.'}]
        responses = [self.fused_response(need_more=True, seeds=['s1']),
                     self.fused_response('June 2024', 'f3')]
        result, calls, expansions = self.run_fused_case(responses, [fragments],
            {'QA_FRAGMENT_VIEW': 'blocks'})
        self.assertTrue(result['coverage']['valid'])
        self.assertEqual(result['stats']['expanded_fragment_trace'][0]['admitted_fragment_ids'],
                         ['f1', 'f2', 'f3'])
        self.assertEqual(result['stats']['expanded_fragment_trace'][0]['policy'], 'window_budget')
        self.assertEqual(result['stats']['fragment_context_count'], 3)
        self.assertEqual(len(calls), 2)

    def test_all_reached_fragments_enter_the_pool_and_window_budget_still_limits_display(self):
        fragments = [{'id': f'f{i:02}', 'layer': 0, 'content': 'Unrelated memories about a bicycle.'}
                     for i in range(20)]
        fragments[-1]['content'] = 'The art fair took place in June 2024.'
        responses = [self.fused_response(need_more=True, seeds=['s1']),
                     self.fused_response('June 2024', 'f19')]
        result, calls, expansions = self.run_fused_case(responses, [fragments + [fragments[0]]],
            {'QA_FRAGMENT_VIEW': 'blocks'})
        selection = result['stats']['evidence_selection_trace'][-1]['selection']
        self.assertTrue(result['coverage']['valid'])
        self.assertEqual(selection['available_fragments'], 20)
        self.assertLessEqual(selection['selected_fragments'], 12)
        self.assertLessEqual(selection['selected_blocks'], 64)
        self.assertLessEqual(selection['selected_tokens'], 8000)
        self.assertEqual(len(result['stats']['expanded_fragment_trace'][0]['admitted_fragment_ids']), 20)
        self.assertEqual(result['stats']['source_fragment_lookup_calls'], 0)

    def test_positive_fragment_top_k_can_reproduce_the_previous_preselection(self):
        fragments = [{'id': f'f{i}', 'layer': 0, 'content': 'Unrelated memory.'} for i in range(3)]
        result, calls, expansions = self.run_fused_case(
            [self.fused_response(need_more=True, seeds=['s1']), self.fused_response()],
            [fragments], {'QA_EXPANDED_FRAGMENT_TOP_K': '2'})
        self.assertEqual(result['stats']['expanded_fragment_trace'][0]['admitted_fragment_ids'], ['f0', 'f1'])
        self.assertEqual(result['stats']['expanded_fragment_trace'][0]['policy'], 'vector_top_k')

    def test_fused_two_expansions_need_at_most_three_answer_decision_calls(self):
        responses = [self.fused_response(need_more=True, seeds=['s1']),
                     self.fused_response(need_more=True, seeds=['e2']),
                     self.fused_response('June 2024', 'e3')]
        result, calls, expansions = self.run_fused_case(responses, [
            [{'id': 'e2', 'layer': 2, 'content': 'The art fair date is mentioned later.'}],
            [{'id': 'e3', 'layer': 2, 'content': 'The art fair took place in June 2024.'}]])
        self.assertEqual(result['answer'], 'June 2024')
        self.assertEqual(len(calls), 3)
        self.assertEqual([e['node_ids'] for e in expansions], [['s1'], ['e2']])
        self.assertEqual([e['block_fragment_intermediate'] for e in expansions], [True, False])
        self.assertIn('Remaining graph expansion calls: 0', calls[-1]['prompt'])
        self.assertEqual(expansions[0]['exclude_node_ids'], ['e1'])
        self.assertEqual(set(expansions[1]['exclude_node_ids']), {'e1', 'e2'})

    def test_second_expansion_refreshes_relations_before_the_last_answer(self):
        responses = [self.fused_response(need_more=True, seeds=['e1']),
                     self.fused_response(need_more=True, seeds=['e2']),
                     self.fused_response('June 2024', 'e4')]
        edges = [{'source': f'e{i}', 'target': f'e{i+1}', 'type': 'NEXT'} for i in range(1, 4)]
        result, calls, expansions = self.run_fused_case(responses, [
            [{'id': 'e2', 'layer': 2, 'content': 'Find the later event.'}],
            [{'id': 'e3', 'layer': 2, 'content': 'An intermediate event.'},
             {'id': 'e4', 'layer': 2, 'content': 'The art fair took place in June 2024.'}]],
            graph_edges=edges)
        self.assertEqual(len(calls), 3)
        self.assertIn('e3 --[NEXT]--> e4', calls[-1]['prompt'])
        self.assertTrue(result['coverage']['valid'])

    def test_insufficient_answer_with_budget_repairs_the_decision_before_expanding(self):
        wrong = self.fused_response('Insufficient information', need_more=False)
        result, calls, expansions = self.run_fused_case([
            wrong, self.fused_response(need_more=True, seeds=['s1']),
            self.fused_response('June 2024', 'e2')],
            [[{'id': 'e2', 'layer': 2, 'content': 'The art fair took place in June 2024.'}]])
        self.assertEqual(len(calls), 3)
        self.assertEqual(result['stats']['retrieval_plan_repair_calls'], 1)
        self.assertEqual(expansions[0]['node_ids'], ['s1'])
        self.assertIn('CORRECT YOUR PREVIOUS RETRIEVAL DECISION', calls[1]['prompt'])
        self.assertEqual(result['answer'], 'June 2024')

    def test_second_round_contradiction_can_be_repaired_without_losing_the_last_graph_step(self):
        result, calls, expansions = self.run_fused_case([
            self.fused_response(need_more=True, seeds=['s1']),
            self.fused_response('Insufficient information', need_more=False),
            self.fused_response(need_more=True, seeds=['e2']),
            self.fused_response('June 2024', 'e3')], [
            [{'id': 'e2', 'layer': 2, 'content': 'A partial clue.'}],
            [{'id': 'e3', 'layer': 2, 'content': 'The art fair took place in June 2024.'}]])
        self.assertEqual(len(calls), 4)
        self.assertEqual(len(expansions), 2)
        self.assertEqual(result['stats']['retrieval_plan_repair_calls'], 1)
        self.assertTrue(result['coverage']['valid'])
        from experiment.run_strategy_sweep import fused_qa_audit
        self.assertEqual(fused_qa_audit({'results': [result]})['qa_calls'], 4)

    def test_missing_seeds_are_repaired_by_the_model_without_inventing_entity_seeds(self):
        result, calls, expansions = self.run_fused_case([
            self.fused_response('Insufficient information', need_more=True),
            self.fused_response(need_more=True, seeds=['s1']),
            self.fused_response('June 2024', 'e2')],
            [[{'id': 'e2', 'layer': 2, 'content': 'The art fair took place in June 2024.'}]])
        self.assertEqual(len(calls), 3)
        self.assertEqual(expansions[0]['node_ids'], ['s1'])
        self.assertEqual(result['stats']['retrieval_plan_repair_calls'], 1)

    def test_no_expansion_arm_never_repairs_or_expands_an_insufficient_answer(self):
        result, calls, expansions = self.run_fused_case([
            self.fused_response('Insufficient information', need_more=False)], [],
            {'QA_DISABLE_EXPANSION': 'true'})
        self.assertEqual(len(calls), 1)
        self.assertEqual(expansions, [])
        self.assertEqual(result['stats']['retrieval_plan_repair_calls'], 0)

    def test_fused_no_new_evidence_stops_without_relaxing_graph_paths(self):
        result, calls, expansions = self.run_fused_case(
            [self.fused_response(need_more=True, seeds=['s1'])], [[]])
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(expansions), 1)
        self.assertEqual(result['stats']['stop_reason'], 'no_new_evidence')
        self.assertTrue(result['stats']['reused_final_answer'])

    def test_fused_invalid_citation_does_not_override_model_finished_decision(self):
        bad = self.fused_response('Navigation-only preview', 's1')
        result, calls, expansions = self.run_fused_case([bad], [])
        self.assertEqual(len(calls), 1)
        self.assertEqual(expansions, [])
        self.assertFalse(result['coverage']['valid'])
        self.assertEqual(result['stats']['stop_reason'], 'model_finished')

    def test_fused_request_without_valid_seeds_never_invents_entity_seeds(self):
        for seeds in ([], ['unknown'], [None]):
            with self.subTest(seeds=seeds):
                result, calls, expansions = self.run_fused_case(
                    [self.fused_response(need_more=True, seeds=seeds)] * 2, [])
                self.assertEqual(len(calls), 2)
                self.assertEqual(expansions, [])
                self.assertEqual(result['stats']['retrieval_plan_repair_calls'], 1)
                self.assertEqual(result['stats']['stop_reason'], 'no_valid_expansion_seeds')
                self.assertEqual(result['stats']['retrieval_trace'][0]['executed_seeds'], [])

    def test_fused_missing_or_malformed_decision_never_implies_expansion(self):
        for decision in (None, {'expansion_seeds': ['s1']},
                         {'need_more_evidence': 'true', 'expansion_seeds': ['s1']}):
            with self.subTest(decision=decision):
                bad = self.fused_response('Unsupported date', 's1')
                bad['retrieval'] = decision
                result, calls, expansions = self.run_fused_case([bad], [])
                self.assertEqual(len(calls), 1)
                self.assertEqual(expansions, [])
                self.assertFalse(result['coverage']['valid'])
                self.assertFalse(result['retrieval']['valid'])

    def test_fused_explicit_request_uses_only_sanitized_allowed_seed_subset(self):
        responses = [self.fused_response(need_more=True, seeds=['unknown', 's1', 's1']),
                     self.fused_response('June 2024', 'e2')]
        result, calls, expansions = self.run_fused_case(responses,
            [[{'id': 'e2', 'layer': 2, 'content': 'The art fair took place in June 2024.'}]])
        self.assertEqual(expansions[0]['node_ids'], ['s1'])
        self.assertEqual(len(calls), 2)
        self.assertFalse(result['stats']['retrieval_trace'][0]['valid'])

    def test_fused_no_expansion_arm_ignores_even_an_explicit_valid_request(self):
        result, calls, expansions = self.run_fused_case(
            [self.fused_response(need_more=True, seeds=['e1'])], [],
            {'QA_DISABLE_EXPANSION': 'true'})
        self.assertEqual(len(calls), 1)
        self.assertEqual(expansions, [])
        self.assertEqual(result['stats']['stop_reason'], 'expansion_disabled')

    def test_fused_seed_validation_rejects_unknown_ids_and_caps_unique_seeds(self):
        from core.search.answer import AnswerGenerator
        ids = ['e' + str(i) for i in range(15)]
        context = {'_retrieval_plan': {'allowed_seed_ids': ids}}
        plan = AnswerGenerator.validate_retrieval_plan({'need_more_evidence': True,
            'expansion_seeds': ['unknown', None, 'e0', 'e0', *ids]}, context, {'valid': False})
        self.assertEqual(plan['expansion_seeds'], ids[:10])
        self.assertEqual(plan['rejected_seed_count'], 2)
        self.assertFalse(plan['valid'])
        missing = AnswerGenerator.validate_retrieval_plan(None, context, {'valid': False})
        self.assertFalse(missing['need_more_evidence'])
        self.assertFalse(missing['valid'])

    def test_fused_audit_rejects_hidden_decision_calls_and_budget_overruns(self):
        from experiment.run_strategy_sweep import fused_qa_audit
        base = {'fused_llm_calls': 1, 'decision_llm_calls': 0, 'total_llm_calls': 1,
                'answer_llm_calls': 1, 'expansion_calls': 0, 'retrieval_trace': [{'valid': True}]}
        for changed in ({'decision_llm_calls': 1}, {'fused_llm_calls': 4},
                        {'total_llm_calls': 2}, {'expansion_calls': 3}):
            with self.subTest(changed=changed):
                data = {'conversation_results': [{'result': {'results': [{'stats': {**base, **changed}}]}}]}
                with self.assertRaises(ValueError):
                    fused_qa_audit(data)
        data = {'conversation_results': [{'result': {'results': [{'stats': base}]}}]}
        self.assertEqual(fused_qa_audit(data)['mean_qa_calls'], 1)

    def test_fused_flag_resets_before_existing_full_variants(self):
        from experiment.run_locomo_ablation import VARIANTS, set_variant_environment
        from experiment.run_longmemeval import qa_options
        with patch.dict('os.environ'):
            set_variant_environment('fused_full')
            self.assertEqual(qa_options(), VARIANTS['fused_full']['qa'])
            set_variant_environment('structural_full')
            self.assertNotIn('QA_FUSED_ANSWER_DECISION', qa_options())

    def test_structural_evidence_audit_rejects_each_ablation_leak(self):
        from experiment.run_strategy_sweep import structural_evidence_audit
        for arm, leaked in [
            ('without_abstraction', {'evidence_nodes_by_layer': {'2': 1, '3': 1}}),
            ('without_fragment', {'evidence_nodes_by_layer': {'0': 1, '2': 1}}),
            ('without_fragment', {'fragment_context_count': 1}),
            ('without_expansion', {'expansion_calls': 1}),
            ('without_expansion', {'expanded_nodes': 1}),
        ]:
            with self.subTest(arm=arm, leaked=leaked):
                stats = {'evidence_nodes_by_layer': {'2': 1}, 'fragment_context_count': 0,
                         'expansion_calls': 0, 'expanded_nodes': 0}
                data = {'conversation_results': [{'result': {'results': [{'stats': stats}]}}]}
                self.assertTrue(structural_evidence_audit(data, arm)['mask_checks_passed'])
                stats.update(leaked)
                with self.assertRaises(ValueError):
                    structural_evidence_audit(data, arm)

    def test_structural_variants_keep_the_current_full_policy_and_clear_masks(self):
        from experiment.run_locomo_ablation import STRUCTURAL_ABLATIONS, SWEEP_BASE, SWEEP_CHANGES, VARIANTS, set_variant_environment
        from experiment.run_longmemeval import qa_options
        full = {**SWEEP_BASE, **SWEEP_CHANGES['all']}
        with patch.dict('os.environ'):
            for arm, mask in STRUCTURAL_ABLATIONS.items():
                self.assertEqual(VARIANTS['structural_' + arm]['qa'], {**full, **mask})
            set_variant_environment('structural_without_abstraction')
            self.assertEqual(qa_options(), {**full, 'QA_MAX_LAYER': '2'})
            set_variant_environment('structural_without_fragment')
            self.assertEqual(qa_options(), {**full, 'QA_DISABLE_FRAGMENTS': 'true'})
            set_variant_environment('structural_without_expansion')
            self.assertEqual(qa_options(), {**full, 'QA_DISABLE_EXPANSION': 'true'})
            set_variant_environment('structural_full')
            self.assertEqual(qa_options(), full)

    def test_structural_cache_masks_remove_incident_edges_and_vector_results_without_saving(self):
        import faiss
        from core.search.expansion import GraphExpansion
        for mask, forbidden in [({'max_layer': 2}, {'a3', 'a4'}),
                                ({'disable_fragments': True}, {'f0'})]:
            with self.subTest(mask=mask), tempfile.TemporaryDirectory(dir='/data/users/zzy/.tmp') as directory:
                cache = UnifiedCache.__new__(UnifiedCache)
                cache.cache = {'nodes': {
                    name: {'id': name, 'layer': layer, 'embedding_idx': i}
                    for i, (name, layer) in enumerate([('f0', 0), ('e1', 1), ('e2', 2), ('a3', 3), ('a4', 4)])},
                    'edges': {name: {'source': 'e2', 'target': name, 'type': 'CONTAINS'}
                              for name in ('f0', 'e1', 'a3', 'a4')}}
                path = Path(directory) / 'cache.json'
                original = json.dumps(cache.cache)
                path.write_text(original)
                cache._index_lock = threading.RLock()
                cache.faiss_index = faiss.IndexFlatIP(5)
                cache.faiss_index.add(np.eye(5, dtype='float32'))
                with contextlib.redirect_stdout(io.StringIO()):
                    view = cache.configure_qa_ablation(**mask)
                    results = cache.filter_and_search(np.ones(5, dtype='float32'), top_k=10)
                    candidates, edges = GraphExpansion(None, cache).find_candidates(['e2'])
                self.assertEqual(view['removed_nodes'], len(forbidden))
                self.assertFalse(forbidden.intersection(r['node']['id'] for r in results))
                self.assertFalse(forbidden.intersection(n['id'] for n in candidates))
                self.assertFalse(any(e['source'] in forbidden or e['target'] in forbidden for e in edges))
                self.assertEqual(path.read_text(), original)

    def test_no_expansion_uses_only_initial_nodes_and_never_looks_up_sources(self):
        from core.search.qa_system import QASystem
        qa = QASystem.__new__(QASystem)
        qa.cache = SimpleNamespace(faiss_index=SimpleNamespace(ntotal=1))
        qa.namespace, qa.use_hybrid_search, qa.max_hops, qa.default_provider = 'test', True, 2, 'openai'
        event = {'id': 'e2', 'layer': 2, 'content': 'Initial event'}
        fragment = {'id': 'f0', 'layer': 0, 'content': 'Original source of the initial event'}
        def forbidden(*args, **kwargs):
            self.fail('Disabled expansion accessed additional candidates or traversed the graph')
        qa.recall = SimpleNamespace(
            multi_layer_recall_with_expansion=lambda *a, **k: {
                'layer0': {'all_nodes': [fragment]}, 'layer2': {'all_nodes': [event]}},
            get_fragments_by_nodes=forbidden,
            hybrid_search=SimpleNamespace(cache=SimpleNamespace(filter_and_search=forbidden),
                                          vector_search=SimpleNamespace(expand_from_nodes=forbidden)))
        qa.expansion = SimpleNamespace(find_candidates=forbidden, expand_nodes=forbidden)
        decisions, answers = [], []
        def decide(question, nodes, candidates, edges, semantic):
            decisions.append((nodes, candidates, semantic))
            return {'selected_module': 'detail_extraction', 'can_answer_early': False, 'expansion_seeds': ['e2']}
        def answer(question, context, **kwargs):
            answers.append(context)
            return {'answer': 'Insufficient information', 'reason': 'missing coverage'}
        qa._make_expansion_decision = decide
        qa.answer_generator = SimpleNamespace(try_answer=answer, generate=answer)
        with patch.dict('os.environ', {'QA_DISABLE_EXPANSION': 'true', 'QA_DECISION_GATE': 'true',
                'QA_EVIDENCE_STOP': 'true', 'QA_GAP_FRAGMENT_FALLBACK': 'true',
                'QA_DISABLE_FRAGMENTS': 'false', 'QA_MAX_LAYER': '0'}), contextlib.redirect_stdout(io.StringIO()):
            result = qa.answer_question('What happened?')
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0][1:], ([], []))
        self.assertEqual(len(answers), 2)
        self.assertTrue(all(c['layer2'] == [event] and c['fragments'] == [fragment] for c in answers))
        self.assertEqual(result['stats']['expanded_nodes'], 0)
        self.assertEqual(result['stats']['expansion_calls'], 0)
        self.assertEqual(result['stats']['source_fragment_lookup_calls'], 0)

    def test_fragment_context_defaults_to_retrieved_nodes_even_with_old_gap_flags(self):
        from core.search.qa_system import QASystem
        qa = QASystem.__new__(QASystem)
        qa.recall = SimpleNamespace(get_fragments_by_nodes=lambda ids: self.fail('Unexpected reverse lookup'))
        fragment = {'id': 'f1', 'layer': 0, 'content': 'Retrieved original'}
        env = {'QA_DISABLE_FRAGMENTS': 'false', 'QA_GAP_FRAGMENT_FALLBACK': 'true',
               'QA_INCLUDE_SEED_FRAGMENTS': 'true'}
        with patch.dict('os.environ', env):
            import os
            os.environ.pop('QA_AUTO_SOURCE_FRAGMENTS', None)
            self.assertEqual(qa._context_fragments([{'id': 'e1', 'layer': 2}]), [])
            self.assertEqual(qa._context_fragments([fragment, fragment, {'id': 'e1', 'layer': 2}]), [fragment])

    def test_automatic_source_lookup_requires_explicit_historical_mode_and_is_counted(self):
        from core.search.qa_system import QASystem
        fragment = {'id': 'f9', 'layer': 0, 'content': 'Automatically fetched source'}
        qa = QASystem.__new__(QASystem)
        qa.recall = SimpleNamespace(get_fragments_by_nodes=lambda ids: [fragment])
        stats = {}
        with patch.dict('os.environ', {'QA_AUTO_SOURCE_FRAGMENTS': 'true', 'QA_DISABLE_FRAGMENTS': 'false'}):
            self.assertEqual(qa._context_fragments([{'id': 'e1', 'layer': 2}], stats), [fragment])
        self.assertEqual(stats['source_fragment_lookup_calls'], 1)

    def test_fragment_access_audit_rejects_unretrieved_raw_sources(self):
        from core.search.qa_system import QASystem
        with self.assertRaisesRegex(RuntimeError, 'unretrieved source'):
            QASystem._record_context_stats({'fragment_access_policy': 'retrieved_only'},
                [{'id': 'e1', 'layer': 2}], [{'id': 'f9', 'layer': 0}])

    def test_no_fragment_blocks_raw_lookup_even_when_gap_and_seed_sources_enabled(self):
        from core.search.qa_system import QASystem
        from core.search.neo4j_hybrid_recall import Neo4jHybridRecall
        from core.search.recall import SearchRecall
        def forbidden(*args, **kwargs):
            self.fail('Fragment ablation performed a raw source lookup')
        qa = QASystem.__new__(QASystem)
        qa.recall = SimpleNamespace(get_fragments_by_nodes=forbidden)
        with patch.dict('os.environ', {'QA_DISABLE_FRAGMENTS': 'true',
                                      'QA_GAP_FRAGMENT_FALLBACK': 'true', 'QA_INCLUDE_SEED_FRAGMENTS': 'true'}):
            self.assertEqual(qa._context_fragments([{'id': 'f0', 'layer': 0}]), [])
            self.assertEqual(Neo4jHybridRecall.__new__(Neo4jHybridRecall).get_fragments_by_nodes(['e2']), [])
            self.assertEqual(SearchRecall.__new__(SearchRecall).get_fragments_by_nodes(['e2']), [])

    def test_neo4j_expansion_excludes_seen_nodes_before_limit_and_deduplicates_nodes(self):
        from core.infrastructure.neo4j_vector_search import Neo4jVectorSearch
        calls = []
        def execute(query, params):
            calls.append((query, params))
            if 'MATCH path' in query:
                return [{'props': {'id': 'new', 'layer': 2}, 'hops': 2},
                        {'props': {'id': 'new', 'layer': 2}, 'hops': 1}]
            return [{'props': {'id': params['node_id'], 'layer': 2}}]
        search = Neo4jVectorSearch.__new__(Neo4jVectorSearch)
        search.client = SimpleNamespace(execute_read=execute); search.namespace = 'test'
        result = search.expand_from_nodes(['seed'], limit=1, exclude_node_ids=['old', 'seed'])
        self.assertEqual([n['id'] for n in result], ['seed', 'new'])
        self.assertEqual(result[-1]['hops'], 1)
        query, params = calls[0]
        self.assertLess(query.index('NOT connected.id IN $exclude_node_ids'), query.index('LIMIT $limit'))
        self.assertIn('min(length(path))', query)
        self.assertEqual(params['exclude_node_ids'], ['old', 'seed'])

    def test_layer_and_fragment_masks_cover_neo4j_paths_and_seed_hydration(self):
        from core.infrastructure.neo4j_vector_search import Neo4jVectorSearch
        queries = []
        search = Neo4jVectorSearch.__new__(Neo4jVectorSearch)
        search.namespace = 'test'
        search.client = SimpleNamespace(execute_read=lambda q, p: queries.append((q, p)) or [])
        with patch.dict('os.environ', {'QA_MAX_LAYER': '2', 'QA_DISABLE_FRAGMENTS': 'true'}):
            search.expand_from_nodes(['e1'], block_fragment_intermediate=False)
        self.assertIn('ALL(node IN nodes(path) WHERE coalesce(node.layer, -1) <= $qa_max_layer)', queries[0][0])
        self.assertIn('ALL(node IN nodes(path) WHERE coalesce(node.layer, -1) <> 0)', queries[0][0])
        self.assertIn('coalesce(n.layer, -1) <= $qa_max_layer', queries[1][0])
        self.assertIn('coalesce(n.layer, -1) <> 0', queries[1][0])
        self.assertTrue(all(params['qa_max_layer'] == 2 for _, params in queries))

    def test_neo4j_recall_mask_stops_high_layer_vector_queries(self):
        from core.infrastructure.neo4j_hybrid_search import Neo4jHybridSearch
        from core.search.neo4j_hybrid_recall import Neo4jHybridRecall
        search = Neo4jHybridSearch.__new__(Neo4jHybridSearch)
        search._get_query_embedding = lambda query: self.fail('Masked layer queried the vector service')
        recall = Neo4jHybridRecall.__new__(Neo4jHybridRecall)
        recall.cache = SimpleNamespace(cache={'nodes': {'e2': {'layer': 2}, 'a4': {'layer': 4}}})
        with patch.dict('os.environ', {'QA_MAX_LAYER': '2', 'QA_DISABLE_FRAGMENTS': 'true'}):
            self.assertEqual(recall._max_layer_present(), 2)
            for layer in (0, 3, 4):
                self.assertEqual(search.hybrid_search('test', layer=layer)['all_nodes'], [])

    def test_duplicate_event_count_uses_namespace_and_id_pairs(self):
        from experiment.analyze_locomo_ablation import duplicate_judgment_statistics
        pairs = [dict(namespace='a', left_id='event_1', right_id='event_2', judgment={'label': 'DUPLICATE'}),
                 dict(namespace='b', left_id='event_1', right_id='event_3', judgment={'label': 'DUPLICATE'})]
        result = duplicate_judgment_statistics(4, pairs)
        self.assertEqual(result['duplicate_events_in_audited_pairs'], 4)
        self.assertEqual(result['duplicate_event_fraction'], 1)
        self.assertEqual(result['judgment_counts'], {'DUPLICATE': 2})

    def test_duplicate_event_count_excludes_distinct_and_uncertain_candidates(self):
        from experiment.analyze_locomo_ablation import duplicate_judgment_statistics
        pairs = [dict(namespace='a', left_id='e1', right_id='e2', judgment={'label': 'DUPLICATE'}),
                 dict(namespace='a', left_id='e2', right_id='e3', judgment={'label': 'DUPLICATE'}),
                 dict(namespace='a', left_id='e3', right_id='e4', judgment={'label': 'DISTINCT'}),
                 dict(namespace='a', left_id='e4', right_id='e5', judgment={'label': 'UNCERTAIN'})]
        result = duplicate_judgment_statistics(5, pairs)
        self.assertEqual(result['duplicate_events_in_audited_pairs'], 3)
        self.assertAlmostEqual(result['duplicate_event_fraction'], 3 / 5)
        self.assertEqual(result['duplicate_pair_fraction_audited'], 1 / 2)

    def test_dispatch_resume_preserves_attempt_history_and_clears_stale_error(self):
        from experiment import run_strategy_sweep as sweep
        with tempfile.TemporaryDirectory(dir='/data/users/zzy/.tmp') as directory:
            root = Path(directory)
            output = root / 'results.json'
            before = {'status': 'complete_with_errors', 'model': 'gpt-4.1',
                      'overall_summary': {'total_evaluated': 1538, 'errors': 2}}
            output.write_text(json.dumps(before))
            job = {'id': 'model', 'command': ['fake'], 'schema': 'locomo_model',
                   'qa_model': 'gpt-4.1', 'expected': 1540, 'output': str(output), 'env': {}}
            (root / 'plan.json').write_text(json.dumps({'sealed': True, 'jobs': [job]}))
            (root / 'status.json').write_text(json.dumps({'completed': [], 'attempts': {'model': 3},
                'status': 'failed', 'active': 'model', 'error': 'old failure'}))
            (root / 'data_availability.json').write_text(json.dumps({'lme_ready': True}))
            def finish():
                output.write_text(json.dumps({'status': 'complete', 'model': 'gpt-4.1',
                    'overall_summary': {'total_evaluated': 1540, 'errors': 0}}))
                return 0
            with patch.object(sweep, 'ROOT', root), patch.object(sweep, 'refresh_markdown_reports'), \
                    patch.object(sweep.subprocess, 'Popen', return_value=SimpleNamespace(pid=999999, wait=finish)):
                sweep.dispatch()
            state = json.loads((root / 'status.json').read_text())
            self.assertEqual(state['status'], 'complete')
            self.assertEqual(state['attempts']['model'], 4)
            self.assertNotIn('error', state)
            self.assertEqual(json.loads((root / 'results.model.before_resume_3.json').read_text()), before)

    def test_answer_parser_merges_separate_answer_and_coverage_documents(self):
        from core.search.answer import AnswerGenerator
        payload = {'answer': 'Kind and resilient', 'reason': 'Explicit traits'}
        evidence = {'coverage': {'status': 'supported', 'missing_fields': [],
                               'evidence': [{'id': 'e1', 'quote': 'Kind and resilient'}]}}
        variants = [json.dumps(payload) + '\n' + json.dumps(evidence),
                    '```json\n' + json.dumps(payload) + '\n```\n```json\n' + json.dumps(evidence) + '\n```',
                    json.dumps([payload, evidence])]
        generator = AnswerGenerator(None)
        for response in variants:
            with contextlib.redirect_stdout(io.StringIO()):
                parsed = generator._parse_answer_response(response)
            self.assertEqual(parsed, {**payload, **evidence})

    def test_answer_parser_rejects_ambiguous_documents_without_picking_answers(self):
        from core.search.answer import AnswerGenerator
        generator = AnswerGenerator(None)
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, 'conflicting answer'):
                generator._parse_answer_response(json.dumps([
                    {'answer': 'A', 'reason': 'first'}, {'answer': 'B', 'reason': 'second'}]))
            with self.assertRaisesRegex(ValueError, 'non-object'):
                generator._parse_answer_response(json.dumps(['A', 'B']))

    def test_answer_parser_preserves_valid_and_singleton_wrapped_objects(self):
        from core.search.answer import AnswerGenerator
        generator = AnswerGenerator(None)
        payload = {'answer': 'A', 'reason': 'source', 'coverage': {'status': 'partial'}}
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(generator._parse_answer_response(json.dumps(payload)), payload)
            self.assertEqual(generator._parse_answer_response(json.dumps([payload])), payload)

    def test_answer_parser_preserves_typed_json_answers_as_text(self):
        from core.search.answer import AnswerGenerator
        generator = AnswerGenerator(None)
        with contextlib.redirect_stdout(io.StringIO()):
            for answer in (['Paris', '上海'], 0, 3.5, True, {'city': 'Paris'}):
                parsed = generator._parse_answer_response(json.dumps({'answer': answer, 'reason': ['one', 'two']}, ensure_ascii=False))
                self.assertIsInstance(parsed['answer'], str)
                self.assertEqual(json.loads(parsed['answer']), answer)
                self.assertEqual(json.loads(parsed['reason']), ['one', 'two'])
            self.assertEqual(generator._parse_answer_response('{"answer": null, "reason": "missing"}')['answer'], '')

    def test_usage_ledger_resume_retains_prior_calls_and_adds_new_calls(self):
        from core.infrastructure.usage_ledger import UsageLedger
        first, resumed, control = UsageLedger(), UsageLedger(), UsageLedger()
        old = dict(operation='qa_fused_answer_decision', model='deepseek-v3.2', input_tokens=100, output_tokens=40, latency_seconds=2)
        new = dict(operation='judge', model='gpt-4o-mini', input_tokens=20, output_tokens=3, latency_seconds=1)
        first.record(**old);control.record(**old);control.record(**new)
        snapshot = first.snapshot()
        resumed.restore_snapshot(snapshot);resumed.record(**new)
        self.assertEqual(resumed.snapshot(), control.snapshot())
        self.assertEqual(snapshot, first.snapshot())

    def test_graph_radius_changes_query_depth_without_changing_round_budget_or_first_prompt(self):
        prompts = []
        for depth in (1, 2, 3, 4):
            with self.subTest(depth=depth):
                e2 = {'id': 'e2', 'layer': 2, 'hops': depth, 'content': 'The art fair took place in June 2024.'}
                e3 = {'id': 'e3', 'layer': 2, 'hops': depth, 'content': 'The art fair took place in July 2025.'}
                responses = [self.fused_response(need_more=True, seeds=['e1']),
                    self.fused_response('June 2024', 'e2', need_more=True, seeds=['e2']),
                    self.fused_response('July 2025', 'e3')]
                result, calls, queries = self.run_fused_case(responses, [[e2], [e3]],
                    {'QA_GRAPH_EXPANSION_DEPTH': str(depth), 'QA_GAP_FRAGMENT_FALLBACK': 'false'})
                prompts.append(calls[0]['prompt'])
                self.assertEqual([q['max_hops'] for q in queries], [depth, depth])
                self.assertEqual([q['limit'] for q in queries], [50, 50])
                self.assertEqual(len(calls), 3)
                self.assertEqual(result['stats']['max_expansion_rounds'], 2)
                self.assertEqual(result['stats']['graph_expansion_depth'], depth)
                traces = result['stats']['graph_expansion_trace']
                self.assertEqual([t['seed_ids'] for t in traces], [['e1'], ['e2']])
                self.assertEqual([t['returned_nodes'][0]['hops'] for t in traces], [depth, depth])
                self.assertTrue(all(t['query_seconds'] >= 0 for t in traces))
        self.assertEqual(prompts, [prompts[0]] * 4)

    def test_graph_radius_rejects_unsupported_depths(self):
        for depth in ('0', '5', '-1', '1.5'):
            with self.subTest(depth=depth), self.assertRaises(ValueError):
                self.run_fused_case([self.fused_response()], [], {'QA_GRAPH_EXPANSION_DEPTH': depth})

    def test_fused_final_answer_reuse_ignores_unrendered_fragment_metadata_changes(self):
        responses = [self.fused_response(need_more=True),
            self.fused_response(need_more=True, seeds=['e1']),
            self.fused_response('June 2024', 'f2', need_more=True, seeds=['f2']),
            self.fused_response('July 2025', 'f3', need_more=True)]
        result, calls, queries = self.run_fused_case(responses,
            [[{'id': 'f2', 'layer': 0, 'content': 'The fair took place in June 2024.'}],
             [{'id': 'f3', 'layer': 0, 'content': 'The fair took place in July 2025.'}]],
            fragment_metadata_noise=True)
        self.assertEqual(len(calls), 4)
        self.assertEqual(len(queries), 2)
        self.assertEqual(result['stats']['retrieval_plan_repair_calls'], 1)
        self.assertTrue(result['stats']['reused_final_answer'])

    def test_structured_node_window_keeps_initial_nodes_and_complete_relevant_units(self):
        from core.search.evidence import SemanticEvidence
        selector = SemanticEvidence({'user_role_bonus': 0})
        initial = {'id': 'initial', 'content': 'Preserved initial evidence. ' * 30}
        wrong = {'id': 'a', 'content': 'Unrelated weather report. ' * 50}
        good = {'id': 'z', 'content': 'Caroline attended the art fair on 8 June 2024.', 'absolute_time': '8 June 2024'}
        render = lambda nodes: '\n'.join(n['id'] + ': ' + n['content'] for n in nodes)
        budget = selector.tokens(render([good]))
        nodes, trace = selector.select_nodes('When did Caroline attend the art fair?', [initial, wrong, good],
            {'initial'}, budget, render)
        self.assertEqual(nodes, [initial, good])
        self.assertIs(nodes[1], good)
        self.assertEqual(trace['omitted_expanded_ids'], ['a'])
        self.assertEqual(trace['selected_expanded_tokens'], budget)
        again, cached = selector.select_nodes('When did Caroline attend the art fair?', [initial, wrong, good],
            {'initial'}, budget, render)
        self.assertEqual(again, nodes)
        self.assertEqual(cached, trace)
        compact = [{'id': str(i), 'content': 'Short fact.'} for i in range(15)]
        grouped_render = lambda values: '### Shared structured evidence header\n' + '\n'.join(n['content'] for n in values) if values else ''
        all_budget = selector.tokens(grouped_render(compact))
        all_nodes, all_trace = selector.select_nodes('Which facts?', compact, set(), all_budget, grouped_render)
        self.assertEqual(all_nodes, compact)
        self.assertEqual(all_trace['omitted_expanded_ids'], [])

    def test_unlimited_fragment_sources_preserve_other_block_and_token_budgets(self):
        from core.search.evidence import SemanticEvidence
        fragments=[{'id':f'f{i}','content':'[user][Person] Common relevant fact.'} for i in range(80)]
        limited=SemanticEvidence({'user_role_bonus':0})
        opened=SemanticEvidence({'user_role_bonus':0,'max_fragments':0})
        self.assertEqual(len(limited.select('Common relevant fact?',fragments)),12)
        self.assertEqual(len(opened.select('Common relevant fact?',fragments)),64)
        self.assertEqual(opened.last_stats['selected_blocks'],64)
        self.assertLessEqual(opened.last_stats['selected_tokens'],8000)
        many=[{'id':'long','content':'[user][Person]\n'+'Common relevant fact.\n\n'*80}]
        opened.select('Common relevant fact?',many)
        self.assertEqual(opened.last_stats['selected_blocks'],8)
        self.assertEqual(limited.select('Common fact?',fragments[:2]),opened.select('Common fact?',fragments[:2]))
        with self.assertRaises(ValueError):SemanticEvidence({'max_fragments':-1})

    def test_bm25_matches_okapi_scores_with_word_length_and_no_extra_bonuses(self):
        import math
        from collections import Counter
        from core.search.evidence import SemanticEvidence
        selector = SemanticEvidence(fragment_ranker='bm25')
        terms = [Counter(apple=3), Counter(apple=1, pear=1), Counter(pear=1, filler=9), Counter(other=2)]
        blocks = [{'id': str(i), 'content': '123 dates and names are not BM25 bonuses',
            'terms': counts, 'tokens': 9000-i, 'role': 'user' if i % 2 else 'assistant',
            'start': 0, 'part': 0} for i, counts in enumerate(terms)]
        ranked = selector.rank_bm25_blocks('Apple pear', blocks)
        by_id = {b['id']: b['score'] for b in ranked}
        average = 17 / 4
        for i, length in enumerate((3, 2, 10, 2)):
            frequencies = ((3,), (1, 1), (1,), ())[i]
            expected = sum(math.log(2) * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * length / average)) for f in frequencies)
            self.assertAlmostEqual(by_id[str(i)], expected, places=12)
        repeated = selector.rank_bm25_blocks('Apple apple pear pear', blocks)
        self.assertEqual(by_id, {b['id']: b['score'] for b in repeated})
        self.assertEqual(selector.rank_bm25_blocks('No match', []), [])
        self.assertTrue(all(b['score'] == 0 for b in selector.rank_bm25_blocks('unmatchedword', blocks)))
        with self.assertRaises(ValueError):
            SemanticEvidence(fragment_ranker='unknown')

    def test_bm25_fragment_dispatch_preserves_budgets_and_structured_node_ranker(self):
        from core.search.evidence import SemanticEvidence
        from core.search.answer import AnswerGenerator
        fragments = [{'id': f'f{i}', 'content': '[user][Person] Apples are fresh.\n\nPears are ripe.'} for i in range(20)]
        selector = SemanticEvidence({'user_role_bonus': 0}, fragment_ranker='bm25')
        with patch.object(selector, 'rank_blocks', side_effect=AssertionError('Fragment BM25 used custom scoring')):
            selected = selector.select('Which apples and pears?', fragments)
        self.assertEqual(len(selected), 12)
        self.assertLessEqual(selector.last_stats['selected_tokens'], 8000)
        self.assertLessEqual(selector.last_stats['selected_blocks'], 64)
        self.assertEqual(selector.last_stats['ranking']['name'], 'bm25')
        trace = AnswerGenerator.trace_copy(selector.last_stats)
        self.assertEqual(selector.select('Which apples and pears?', fragments), selected)
        self.assertEqual(selector.last_stats, trace)
        nodes = [{'id': 'n1', 'content': 'A complete structured fact.'}]
        render = lambda ns: '\n'.join(n['content'] for n in ns)
        with patch.object(selector, 'rank_blocks', wraps=selector.rank_blocks) as original:
            selector.select_nodes('Which fact?', nodes, set(), 8000, render)
        self.assertEqual(original.call_count, 1)
        with patch.dict('os.environ', {'QA_FRAGMENT_RANKER': 'bm25'}):
            answerer = AnswerGenerator(SimpleNamespace(), fragment_view='blocks')
            self.assertEqual(answerer.evidence_selector.fragment_ranker, 'bm25')

    def test_all_neighbor_pool_uses_node_budget_and_masks_unshown_citations(self):
        from core.search.answer import AnswerGenerator
        pool = [{'id': f'e{i}', 'layer': 2, 'hops': 3,
                 'content': 'DISTRACTOR_UNSHOWN_MARKER. ' * 100 if i == 2 else 'Unrelated weather observations.'}
                for i in range(2, 72)]
        pool[-1]['content'] = 'The art fair took place in June 2024.'
        pool += [{'id': 'f2', 'layer': 0, 'hops': 3, 'content': 'An intact original conversation block.'}]
        responses = [self.fused_response(need_more=True, seeds=['e1']), self.fused_response('June 2024', 'e71')]
        result, calls, queries = self.run_fused_case(responses, [pool],
            {'QA_GRAPH_EXPANSION_DEPTH': '3', 'QA_GRAPH_EXPANSION_LIMIT': '0',
             'QA_EXPANDED_NODE_TOKEN_BUDGET': '80', 'QA_FRAGMENT_VIEW': 'blocks', 'QA_CAPTURE_CONTEXT': 'true'})
        self.assertGreater(queries[0]['limit'], 50)
        self.assertEqual(len(result['stats']['graph_expansion_trace'][0]['returned_nodes']), len(pool))
        self.assertEqual(len(calls), 2)
        self.assertTrue(result['coverage']['valid'])
        trace = result['stats']['node_window_trace'][-1]
        self.assertIn('e1', trace['pinned_initial_ids'])
        self.assertIn('e71', trace['selected_expanded_ids'])
        self.assertNotIn('e2', trace['selected_expanded_ids'])
        self.assertLessEqual(trace['selected_expanded_tokens'], 80)
        context = result['replay_context']['context']
        self.assertIn('f2', [f['id'] for f in context['fragments']])
        self.assertNotIn('DISTRACTOR_UNSHOWN_MARKER', calls[-1]['prompt'])
        generator = AnswerGenerator(None)
        rejected = generator.validate_coverage({'status': 'supported', 'missing_fields': [],
            'evidence': [{'id': 'e2', 'quote': 'DISTRACTOR_UNSHOWN_MARKER.'}]}, context, 'When?')
        self.assertFalse(rejected['valid'])
        _, control_calls, _ = self.run_fused_case(responses, [pool], {'QA_FRAGMENT_VIEW': 'blocks'})
        self.assertEqual(calls[0]['prompt'], control_calls[0]['prompt'])

    def test_graph_depth_metrics_distinguish_seed_hydration_neighbors_and_category_usage(self):
        from experiment.analyze_locomo_ablation import graph_depth_metrics
        from core.infrastructure.usage_ledger import UsageLedger
        ledger = UsageLedger()
        ledger.record(operation='qa_fused_answer_decision', model='gpt-4.1-mini', input_tokens=100, output_tokens=20)
        stats = {'graph_expansion_trace': [{'query_seconds': 0.5, 'query_depth': 3, 'seed_ids': ['seed'],
            'returned_nodes': [{'id': 'seed', 'hops': 0, 'layer': 2, 'was_in_evidence': False},
                {'id': 'neighbor', 'hops': 3, 'layer': 0, 'was_in_evidence': False}]}],
            'expansion_calls': 1, 'answer_llm_calls': 1, 'expanded_nodes': 2, 'recalled_nodes': 1,
            'phase_timing_seconds': {'initial_recall': 0.1, 'initial_navigation': 0.2},
            'stop_reason': 'supported', 'evidence_selection_trace': [{'selection': {'selected_tokens': 500}}],
            'evidence_nodes_by_layer': {'0': 1, '2': 1}}
        row = {'stats': stats, 'question_usage': ledger.snapshot(), 'category': 1, 'evaluation': {'score': 1},
            'timing': {key: 1 for key in ('qa_seconds', 'judge_seconds', 'qa_and_judge_seconds',
                'queue_wait_seconds', 'submission_to_scored_seconds')}}
        data = {'all_conversations': True, 'conversation_results': [{'result': {
            'results': [row], 'usage_stats': ledger.snapshot()}}],
            'batch_measurements': {'attempts': [{'seconds': 10}]}}
        metrics = graph_depth_metrics(data)
        self.assertTrue(metrics['per_question_usage_reconciles'])
        self.assertEqual(metrics['usage']['total']['total_tokens'], 120)
        self.assertEqual(metrics['expansion']['returned_neighbor_hops'], {'3': 1})
        self.assertEqual(metrics['expansion']['hydrated_seeds_new_to_evidence'], 1)
        self.assertEqual(metrics['by_category']['2']['questions'], 0)
        self.assertEqual(metrics['scored_questions_per_minute'], 6)

    def test_question_usage_and_timing_are_isolated_across_concurrent_workers(self):
        from core.infrastructure.usage_ledger import UsageLedger
        from experiment import test_qa as locomo
        ledger = UsageLedger(); barrier = threading.Barrier(2)
        client = SimpleNamespace(config=SimpleNamespace(strict_api_errors=False, usage_ledger=ledger))
        def answer(question):
            barrier.wait(timeout=10)
            ledger.record(operation='qa_fused_answer_decision', model='gpt-4.1-mini',
                          input_tokens=int(question), output_tokens=1)
            return {'answer': 'visible evidence', 'stats': {}}
        def judge(**kwargs):
            ledger.record(operation='judge', model='gpt-4o-mini', input_tokens=10, output_tokens=2)
            return {'label': 'CORRECT', 'score': 1}
        qa = SimpleNamespace(answer_question=answer)
        encoding = SimpleNamespace(encode=lambda text: list(text))
        def work(number):
            return locomo.process_single_qa({'question': str(number), 'answer': 'gold'},
                qa, client, encoding, number, 2, submitted_at=time.perf_counter() - 1)
        with patch.object(locomo, 'evaluate_answer_with_llm_judge', side_effect=judge), \
                contextlib.redirect_stdout(io.StringIO()), ThreadPoolExecutor(max_workers=2) as executor:
            rows = list(executor.map(work, (100, 200)))
        for number, row in zip((100, 200), rows):
            self.assertNotIn('error', row)
            self.assertEqual(row['question_usage']['by_model']['gpt-4.1-mini']['input_tokens'], number)
            self.assertEqual(row['question_usage']['by_operation']['judge']['calls'], 1)
            self.assertEqual(row['question_usage']['total']['calls'], 2)
            self.assertGreaterEqual(row['timing']['queue_wait_seconds'], 1)
            self.assertGreaterEqual(row['timing']['submission_to_scored_seconds'], row['timing']['qa_and_judge_seconds'])
        self.assertEqual(ledger.snapshot()['total']['calls'], 4)

    def test_gap_fallback_reopens_empty_first_expansion_and_respects_two_call_budget(self):
        from core.search.qa_system import QASystem
        qa = QASystem.__new__(QASystem)
        qa.cache = SimpleNamespace(faiss_index=SimpleNamespace(ntotal=1))
        qa.namespace, qa.use_hybrid_search, qa.max_hops, qa.default_provider = 'test', True, 2, 'openai'
        calls = []
        def expand(**kwargs):
            calls.append(kwargs['block_fragment_intermediate'])
            return [] if kwargs['block_fragment_intermediate'] else [{'id': 'event2', 'layer': 2}]
        qa.recall = SimpleNamespace(get_fragments_by_nodes=lambda ids: [],
            hybrid_search=SimpleNamespace(vector_search=SimpleNamespace(expand_from_nodes=expand)))
        qa.expansion = SimpleNamespace(find_candidates=lambda **k: ([], []))
        qa._make_expansion_decision = lambda *a, **k: {'selected_module': 'detail_extraction', 'expansion_seeds': ['e1']}
        qa.answer_generator = SimpleNamespace(try_answer=lambda *a, **k: {'answer': 'Insufficient information'},
            generate=lambda *a, **k: {'answer': 'Insufficient information', 'reason': 'missing'})
        initial = {'recalled': {'layer1': [{'id': 'e1', 'layer': 1}]}, 'candidates': [], 'connecting_edges': [],
            'semantic_candidates': [], 'decision': {'selected_module': 'detail_extraction', 'expansion_seeds': ['e1']}}
        with patch.dict('os.environ', {'QA_GAP_FRAGMENT_FALLBACK': 'true', 'QA_DECISION_GATE': 'false',
            'QA_EVIDENCE_STOP': 'false', 'QA_CAPTURE_INITIAL': 'false'}), contextlib.redirect_stdout(io.StringIO()):
            qa.answer_question('missing fact?', initial_state=initial)
        self.assertEqual(calls, [True, False])

    def test_coverage_rejects_hidden_or_invented_quotes_and_accepts_visible_sources(self):
        from core.search.answer import AnswerGenerator
        with patch.dict('os.environ', {'QA_EVIDENCE_COVERAGE': 'true', 'QA_FRAGMENT_SOURCE_TIME': 'true'}):
            generator = AnswerGenerator(None, fragment_view='prefix')
            context = {'layer2': [{'id': 'event_1', 'content': 'The museum reopened.', 'absolute_time': '10 May 2023'}],
                       'fragments': [{'id': 'fragment_1', 'content': 'ordinary text ' * 40 + 'hidden secret', 'time': '8 May 2023'}]}
            def status(citation):
                return generator.validate_coverage({'status': 'supported', 'missing_fields': [], 'evidence': [citation]}, context, 'when?')
            self.assertTrue(status({'id': 'event_1', 'quote': 'museum reopened'})['valid'])
            self.assertTrue(status({'id': 'fragment_1', 'quote': '8 May 2023'})['valid'])
            self.assertFalse(status({'id': 'fragment_1', 'quote': 'hidden secret'})['valid'])
            self.assertFalse(status({'id': 'unknown', 'quote': 'museum reopened'})['valid'])
            self.assertIn('[event_1]', generator._format_context(context, 'when?'))

    def test_short_answer_stop_and_initial_replay_skip_initial_search(self):
        from core.search.qa_system import QASystem
        qa = QASystem.__new__(QASystem)
        qa.cache = SimpleNamespace(faiss_index=SimpleNamespace(ntotal=1))
        qa.namespace, qa.use_hybrid_search, qa.max_hops = 'test', False, 2
        qa.default_provider = 'openai'
        qa.recall = SimpleNamespace(get_fragments_by_nodes=lambda ids: [],
            multi_layer_recall=lambda *a, **k: self.fail('Frozen initial recall was ignored'))
        qa.expansion = SimpleNamespace(find_candidates=lambda **k: self.fail('Frozen candidates were ignored'))
        qa._make_expansion_decision = lambda *a, **k: self.fail('Frozen decision was ignored')
        qa.answer_generator = SimpleNamespace(try_answer=lambda *a, **k: {'answer': '1987', 'reason': 'source'})
        initial = {'recalled': {'layer1': [{'id': 'e1', 'layer': 1}]}, 'candidates': [], 'connecting_edges': [],
                   'semantic_candidates': [], 'decision': {'selected_module': 'time_handling', 'expansion_seeds': ['e1']}}
        with patch.dict('os.environ', {'QA_SHORT_ANSWER_OK': 'true', 'QA_DECISION_GATE': 'false',
                                      'QA_EVIDENCE_STOP': 'false', 'QA_CAPTURE_INITIAL': 'true'}), contextlib.redirect_stdout(io.StringIO()):
            result = qa.answer_question('Which year?', initial_state=initial)
        self.assertEqual(result['answer'], '1987')
        self.assertEqual(result['stats']['expanded_nodes'], 0)
        self.assertEqual(result['initial_state'], initial)

    def test_fragment_hub_per_call_override_can_reopen_without_environment_mutation(self):
        from core.infrastructure.neo4j_vector_search import Neo4jVectorSearch
        queries = []
        search = Neo4jVectorSearch.__new__(Neo4jVectorSearch)
        search.namespace = 'test'
        search.client = SimpleNamespace(execute_read=lambda q, p: queries.append(q) or [])
        with patch.dict('os.environ', {'QA_BLOCK_FRAGMENT_INTERMEDIATE': 'true'}):
            search.expand_from_nodes(['e1'], block_fragment_intermediate=True)
            self.assertIn('nodes(path)[1..-1]', queries[0])
            queries.clear()
            search.expand_from_nodes(['e1'], block_fragment_intermediate=False)
            self.assertNotIn('nodes(path)[1..-1]', queries[0])

    def test_lme_qa_flags_change_answer_checkpoint_but_not_build_fingerprint(self):
        sample = {'question_id': 'test'}
        config = runner.make_config('gpt-4.1-mini', {'api_attempts': 1, 'api_timeout': 1, 'fragment_max_length': 25000})
        with patch.dict('os.environ', {'QA_FRAGMENT_VIEW': 'prefix'}):
            before = runner.checkpoint_signature([sample], config, 'gpt-4o-mini')
            build = runner.fingerprint(sample, config)
        with patch.dict('os.environ', {'QA_FRAGMENT_VIEW': 'rank_window'}):
            self.assertNotEqual(before, runner.checkpoint_signature([sample], config, 'gpt-4o-mini'))
            self.assertEqual(build, runner.fingerprint(sample, config))

    def test_replay_identical_requests_share_one_call(self):
        from experiment.run_locomo_context_replay import SharedCalls
        cache = SharedCalls()
        calls = []
        def work():
            calls.append(1)
            time.sleep(0.02)
            return {'label': 'CORRECT', 'score': 1}
        with ThreadPoolExecutor(max_workers=20) as pool:
            results = list(pool.map(lambda _: cache.get('same', work), range(50)))
        self.assertEqual(len(calls), 1)
        self.assertEqual(sum(not hit for _, hit in results), 1)
        self.assertTrue(all(value['score'] == 1 for value, _ in results))

    def test_replay_failed_shared_request_can_retry_and_resume_conflicts_reject(self):
        from experiment.run_locomo_context_replay import SharedCalls
        cache = SharedCalls()
        def fail():
            raise RuntimeError('upstream unavailable')
        with self.assertRaises(RuntimeError):
            cache.get('request', fail)
        self.assertEqual(cache.get('request', lambda: 'recovered')[0], 'recovered')
        cache.seed('judge', {'score': 0})
        with self.assertRaises(AssertionError):
            cache.seed('judge', {'score': 1})

    def test_fragment_windows_recover_late_fact_without_changing_other_evidence(self):
        from core.search.answer import AnswerGenerator
        text = ('Caroline and Melanie discussed their daily routines. ' * 25
                + 'Caroline recommended the book Becoming Nicole to Melanie. '
                + 'They also discussed local museums. ' * 10)
        context = {'layer1': [{'id': 'e1', 'type': 'entity', 'content': 'unchanged entity'}],
                   'fragments': [{'id': 'f1', 'content': text}]}
        before = json.dumps(context)
        prefix = AnswerGenerator(None, fragment_view='prefix')
        window = AnswerGenerator(None, fragment_view='window')
        question = 'What book did Caroline recommend to Melanie?'
        old = prefix._format_context(context, question)
        new = window._format_context(context, question)
        self.assertNotIn('Becoming Nicole', old)
        self.assertIn('Becoming Nicole', new)
        self.assertEqual(old.split('### Original Conversations')[0], new.split('### Original Conversations')[0])
        views = window.fragment_views(question, context['fragments'])
        self.assertEqual(len(views[0]['content']), 300)
        self.assertEqual(views[0]['content'], text[views[0]['start']:views[0]['end']])
        self.assertEqual(json.dumps(context), before)

    def test_fragment_ranking_respects_original_short_prefix_total_budget(self):
        from core.search.answer import AnswerGenerator
        fragments = [{'id': f'f{i}', 'content': 'unrelated ' * 2} for i in range(3)]
        fragments.append({'id': 'relevant', 'content': 'Museum membership grants annual admission. ' * 20})
        budget = sum(len(f['content'][:300]) for f in fragments[:3])
        views = AnswerGenerator(None, fragment_view='rank_window').fragment_views('What does museum membership grant?', fragments)
        self.assertEqual(views[0]['id'], 'relevant')
        self.assertLessEqual(sum(len(v['content']) for v in views), budget)
        self.assertLessEqual(len(views), 3)
        self.assertTrue(all(len(v['content']) <= 300 for v in views))

    def test_fragment_window_without_matching_query_preserves_prefix(self):
        from core.search.answer import AnswerGenerator
        fragments = [{'id': 'f', 'content': 'ordinary unrelated prose ' * 40}]
        prefix = AnswerGenerator(None, fragment_view='prefix').fragment_views('zebra', fragments)
        window = AnswerGenerator(None, fragment_view='window').fragment_views('zebra', fragments)
        self.assertEqual(prefix[0]['content'], window[0]['content'])
        self.assertEqual(window[0]['start'], 0)

    def test_capture_context_is_detached_and_default_prompt_unchanged(self):
        from core.search.answer import AnswerGenerator
        client = SimpleNamespace(call_llm=lambda *args, **kwargs: '{"answer":"Becoming Nicole","reason":"source"}')
        generator = AnswerGenerator(client, fragment_view='prefix')
        context = {'fragments': [{'id': 'f1', 'content': 'original source'}]}
        with patch.dict('os.environ', {'QA_CAPTURE_CONTEXT': 'false'}), contextlib.redirect_stdout(io.StringIO()):
            original = generator.generate('book?', context, ['detail_extraction'])
        with patch.dict('os.environ', {'QA_CAPTURE_CONTEXT': 'true'}), contextlib.redirect_stdout(io.StringIO()):
            captured = generator.generate('book?', context, ['detail_extraction'])
        self.assertEqual(original['prompt_used'], captured['prompt_used'])
        self.assertNotIn('replay_context', original)
        context['fragments'][0]['content'] = 'later mutation'
        self.assertEqual(captured['replay_context']['context']['fragments'][0]['content'], 'original source')

    def test_judge_import_with_legacy_llm_module_without_model_helper(self):
        import runpy
        import core.infrastructure.llm as llm_module
        with patch.dict(llm_module.__dict__):
            llm_module.__dict__.pop('is_reasoning_model', None)
            namespace = runpy.run_path(str(Path(__file__).with_name('test_qa.py')),
                                      run_name='legacy_judge_import_probe')
            client = SimpleNamespace(call_llm=lambda **kwargs: '{"label":"CORRECT"}')
            evaluation = namespace['evaluate_answer_with_llm_judge']('q', 'a', 'a', client, raise_on_error=True)
            self.assertEqual(evaluation['score'], 1)

    def test_saved_answers_are_judged_without_repeating_qa(self):
        samples = [{'question_id': str(i), 'question': 'q', 'answer': 'gold'} for i in range(3)]
        results = {s['question_id']: {'build_ok': True, 'qa_ok': True, 'answer': 'saved answer',
                    'judge_ok': False, 'judge_error': 'legacy import failed'} for s in samples}
        existing = {'label': 'WRONG', 'score': 0}
        results['2'].update(judge_ok=True, evaluation=existing)
        results['2'].pop('judge_error')
        class FakeLLM:
            def __init__(self, config):
                self.request_stats = RequestStats()
                self.clients = {}
            def call_llm(self, **kwargs):
                self.request_stats.increment('calls')
                return '{"label":"CORRECT"}'
        args = SimpleNamespace(qa_parallel=50, judge_parallel=50, model='gpt-4.1-mini', skip_judge=False)
        settings = {'api_attempts': 1, 'api_timeout': 1, 'fragment_max_length': 25000, 'judge_model': 'gpt-4o-mini'}
        with patch('core.infrastructure.LLMClient', FakeLLM), patch.object(runner, 'qa_one') as qa, \
                contextlib.redirect_stdout(io.StringIO()):
            runner.run_qa_judge(samples, results, args, settings, lambda: None)
        qa.assert_not_called()
        self.assertTrue(all(r['judge_ok'] and r['answer'] == 'saved answer' for r in results.values()))
        self.assertFalse(any(r.get('judge_error') for r in results.values()))
        self.assertIs(results['2']['evaluation'], existing)

    def test_entity_link_endpoint_lists_preserve_relations_and_legacy_links(self):
        from core.layer1.extractor import Layer1Extractor
        extractor = Layer1Extractor(None)
        result = extractor._parse_llm_response(json.dumps({'entities': [
            {'name': 'new', 'content': 'detail', 'link_to_existing': [
                {'existing_entity_id': ['entity_1', ' entity_2 '], 'relation_type': 'RELATED_TO', 'relation_content': 'detail'},
                ['existing'], 'entity_3']}], 'relationships': []}))
        links = result['entities'][0]['link_to_existing']
        self.assertEqual([link.get('existing_entity_id') if isinstance(link, dict) else link for link in links],
                         ['entity_1', 'entity_2', 'existing', 'entity_3'])
        self.assertEqual([link['relation_content'] for link in links[:2]], ['detail', 'detail'])
        self.assertEqual(result['entities'][0]['content'], 'detail')

    def test_locomo_all_namespaces_share_exactly_50_question_workers(self):
        import experiment.test_qa as locomo
        original = locomo.test_qa
        barrier, lock = threading.Barrier(50), threading.Lock()
        active = launched = peak = 0
        executors = set()
        def work():
            nonlocal active, launched, peak
            with lock:
                active += 1
                launched += 1
                number = launched
                peak = max(peak, active)
            if number <= 50:
                barrier.wait(timeout=10)
            with lock:
                active -= 1
            return {'category': 4, 'evaluation': {'label': 'CORRECT', 'score': 1}}
        def conversation(**kwargs):
            executor = kwargs['_shared_executor']
            with lock:
                executors.add(id(executor))
            futures = [executor.submit(work) for _ in range(10)]
            return {'results': [future.result() for future in futures]}
        output = str(Path(self.directory.name) / 'results.json')
        with patch.object(locomo, 'load_locomo_dataset', return_value=[{}] * 10), \
                patch.object(locomo, 'test_qa', side_effect=conversation):
            result = original(all_conversations=True, model='gpt-6-luna', parallel=50, output_file=output)
        self.assertEqual(peak, 50)
        self.assertEqual(len(executors), 1)
        self.assertEqual(result['overall_summary']['total_evaluated'], 100)
        self.assertEqual(result['overall_summary']['total_correct'], 100)

    def test_relationship_endpoint_lists_preserve_every_binary_relation(self):
        from core.layer1.extractor import Layer1Extractor
        extractor = Layer1Extractor(None)
        result = extractor._parse_llm_response(json.dumps({'entities': [], 'relationships': [
            {'source': [' S1 ', 'S2'], 'target': ['T1', ' T2 '], 'content': 'knows', 'action': 'create_new'},
            {'source': 'S3', 'target': 'T3', 'content': 'original', 'action': 'create_new'}]}))
        self.assertEqual([(r['source'], r['target']) for r in result['relationships']],
                         [('S1', 'T1'), ('S1', 'T2'), ('S2', 'T1'), ('S2', 'T2'), ('S3', 'T3')])
        self.assertTrue(all(r['content'] == 'knows' for r in result['relationships'][:4]))

    def test_locomo_resume_preserves_wrong_and_reruns_errors(self):
        from experiment.test_qa import resumable_questions
        questions = [{'question': 'q1', 'answer': 'a'}, {'question': 'q2', 'answer': 7},
                     {'question': 'q3', 'answer': 'c'}]
        rows = [{'index': 1, 'question': 'q1', 'expected_answer': 'a',
                 'evaluation': {'label': 'WRONG', 'score': 0}},
                {'index': 2, 'question': 'q2', 'expected_answer': '7',
                 'evaluation': {'label': 'CORRECT', 'score': 1}},
                {'index': 3, 'question': 'q3', 'error': '429'}]
        previous = {'model': 'gpt-6-luna', 'namespace': 'locomo_conv_0', 'results': rows,
                    'qa_options': {'QA_AUTO_SOURCE_FRAGMENTS': 'false', 'QA_EXPANDED_FRAGMENT_TOP_K': '0',
                                   'QA_REPAIR_RETRIEVAL_PLAN': 'true'}}
        self.assertEqual(resumable_questions(previous, questions, 'gpt-6-luna', 'locomo_conv_0'), rows[:2])
        with self.assertRaises(ValueError):
            resumable_questions(previous, questions, 'gpt-4.1-mini', 'locomo_conv_0')
        with self.assertRaises(ValueError):
            resumable_questions(previous, [{'question': 'changed', 'answer': 'a'}] + questions[1:],
                                'gpt-6-luna', 'locomo_conv_0')
        with self.assertRaisesRegex(ValueError, 'Fragment access policy'):
            resumable_questions({**previous, 'qa_options': {}}, questions, 'gpt-6-luna', 'locomo_conv_0')
        with self.assertRaisesRegex(ValueError, 'expanded Fragment policy'):
            resumable_questions({**previous, 'qa_options': {'QA_AUTO_SOURCE_FRAGMENTS': 'false'}},
                                questions, 'gpt-6-luna', 'locomo_conv_0')
        with patch.dict('os.environ', {'QA_INITIAL_RECALL_SCALE': '0.5'}):
            with self.assertRaisesRegex(ValueError, 'initial recall budget'):
                resumable_questions(previous, questions, 'gpt-6-luna', 'locomo_conv_0')
            half = {**previous, 'qa_options': {**previous['qa_options'], 'QA_INITIAL_RECALL_SCALE': '0.5'}}
            self.assertEqual(resumable_questions(half, questions, 'gpt-6-luna', 'locomo_conv_0'), rows[:2])
        with patch.dict('os.environ', {'QA_GRAPH_EXPANSION_DEPTH': '3'}):
            with self.assertRaisesRegex(ValueError, 'graph query depth'):
                resumable_questions(previous, questions, 'gpt-6-luna', 'locomo_conv_0')
            triple = {**previous, 'qa_options': {**previous['qa_options'], 'QA_GRAPH_EXPANSION_DEPTH': '3'}}
            self.assertEqual(resumable_questions(triple, questions, 'gpt-6-luna', 'locomo_conv_0'), rows[:2])
        for key, value in (('QA_GRAPH_EXPANSION_LIMIT', '0'), ('QA_EXPANDED_NODE_TOKEN_BUDGET', '8000'),
                           ('QA_FRAGMENT_MAX_FRAGMENTS','0')):
            with patch.dict('os.environ', {key: value}), self.assertRaisesRegex(ValueError, 'candidate/window policy'):
                resumable_questions(previous, questions, 'gpt-6-luna', 'locomo_conv_0')
        with patch.dict('os.environ', {'QA_FRAGMENT_RANKER': 'bm25'}):
            with self.assertRaisesRegex(ValueError, 'Fragment ranker'):
                resumable_questions(previous, questions, 'gpt-6-luna', 'locomo_conv_0')

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(dir="/data/users/zzy/.tmp")
        self.addCleanup(self.directory.cleanup)

    def fragment_builder(self, splitter):
        builder = MemoryBuilder.__new__(MemoryBuilder)
        builder.config = SimpleNamespace(llm_split_on_session_change=True,
                                         strict_api_errors=True, content_filter_fallback=True)
        builder.buffer_manager = BufferManager(max_length=25000)
        builder.fragment_processor = SimpleNamespace(should_split=splitter)
        builder.llm_client = SimpleNamespace(request_stats=RequestStats())
        builder.embedding_manager = SimpleNamespace(request_stats=RequestStats())
        return builder

    def test_boundary_reviews_complete_old_session_after_length_decline(self):
        calls = []
        responses = iter([None, 1])
        def split(turns, **kwargs):
            calls.append([turn['content'] for turn in turns])
            return next(responses)
        builder = self.fragment_builder(split)
        turns = [{"role": "user", "content": "a" * 13000, "timestamp": "old"},
                 {"role": "assistant", "content": "b" * 13000, "timestamp": "old"},
                 {"role": "user", "content": "new session", "timestamp": "new"}]
        fragments = list(builder._iter_fragments(turns))
        self.assertEqual(calls, [["a" * 13000, "b" * 13000]] * 2)
        self.assertEqual(len(fragments), 3)
        self.assertEqual([fragment['time'] for fragment in fragments], ["old", "old", "new"])
        self.assertIn("a" * 13000, fragments[0]['content'])
        self.assertIn("b" * 13000, fragments[1]['content'])
        self.assertNotIn("new session", fragments[1]['content'])

    def test_boundary_decline_keeps_full_text_and_date(self):
        calls = []
        def split(turns, **kwargs):
            calls.append([turn['content'] for turn in turns])
            return None
        builder = self.fragment_builder(split)
        fragments = list(builder._iter_fragments([
            {"role": "user", "content": "first", "timestamp": "old"},
            {"role": "assistant", "content": "second", "timestamp": "old"},
            {"role": "user", "content": "third", "timestamp": "new"}]))
        self.assertEqual(calls, [["first", "second"]])
        self.assertEqual(len(fragments), 2)
        self.assertIn("first", fragments[0]['content'])
        self.assertIn("second", fragments[0]['content'])
        self.assertEqual(fragments[0]['time'], 'old')

    def test_content_filter_retries_three_times_then_reports_failure(self):
        request = httpx.Request('POST', 'https://invalid.local')
        error = APIStatusError('filtered', response=httpx.Response(400, request=request), body={'code': 'content_filter'})
        calls = []
        def operation():
            calls.append('unchanged request')
            raise error
        stats = RequestStats()
        with patch('core.infrastructure.request_retry.time.sleep'):
            with self.assertRaises(APIStatusError):
                request_with_retry(operation, attempts=6, base_delay=1, stats=stats,
                                   name='test', content_filter_retries=3)
        self.assertEqual(calls, ['unchanged request'] * 4)
        self.assertEqual(stats.snapshot(), {'calls': 4, 'retries': 3, 'failures': 1})

    def test_legacy_manifest_can_be_reused_only_with_explicit_fingerprint(self):
        sample = {'question_id': 'legacy', 'question': 'When?'}
        old = runner.make_config('gpt-4.1-mini', {'api_attempts': 6, 'api_timeout': 1,
            'fragment_max_length': 30000, 'build_version': 2, 'session_boundary_llm': False, 'content_filter_retries': 0})
        old.cache_dir = self.directory.name
        directory = Path(old.cache_dir) / 'lme_legacy'
        directory.mkdir()
        for name in runner.CACHE_FILES:
            (directory / name).write_text('test')
        old_fingerprint = runner.fingerprint(sample, old)
        runner.atomic_json(directory / 'lme_complete.json', {'fingerprint': old_fingerprint,
            'files': {name: 4 for name in runner.CACHE_FILES}, 'graph_counts': {'nodes': 2, 'fragments': 1}})
        new = runner.make_config('gpt-4.1-mini', {'api_attempts': 6, 'api_timeout': 1, 'fragment_max_length': 25000})
        new.cache_dir = self.directory.name
        client = SimpleNamespace(execute_read=lambda *args: [{'nodes': 2, 'fragments': 1}])
        self.assertIsNone(runner.completed_build(sample, new, client))
        new.accepted_build_fingerprints = {sample['question_id']: old_fingerprint}
        self.assertIsNotNone(runner.completed_build(sample, new, client))

    def test_content_filter_then_transient_errors_cannot_return_none(self):
        request = httpx.Request('POST', 'https://invalid.local')
        filtered = APIStatusError('filtered', response=httpx.Response(400, request=request), body={'code': 'content_filter'})
        connection = APIConnectionError(request=request)
        values = iter([connection, filtered, connection, filtered, filtered, filtered])
        def operation():
            raise next(values)
        stats = RequestStats()
        with patch('core.infrastructure.request_retry.time.sleep'):
            with self.assertRaises(APIStatusError):
                request_with_retry(operation, attempts=6, base_delay=1, stats=stats,
                                   name='test', content_filter_retries=3)
        self.assertEqual(stats.snapshot(), {'calls': 6, 'retries': 5, 'failures': 1})

    def test_filtered_extraction_keeps_raw_fragment_and_build_continues(self):
        config = runner.make_config('gpt-4.1-mini', {'api_attempts': 6, 'api_timeout': 1, 'fragment_max_length': 25000})
        config.cache_dir = self.directory.name
        config.content_filter_fallback = True
        builder = MemoryBuilder(config)
        self.addCleanup(runner.close_api, builder.llm_client, builder.embedding_manager)
        request = httpx.Request('POST', 'https://invalid.local')
        error = APIStatusError('filtered', response=httpx.Response(400, request=request), body={'code': 'content_filter'})
        raw = 'Yesterday I bought the amber notebook.'
        def connect(client):
            client.driver = object()
            client.is_community_edition = True
            return True
        def embeddings(inputs, model, attempts):
            return [[1.0] + [0.0] * 1535 for _ in inputs]
        with patch.object(builder.llm_client, '_call_provider', side_effect=error), \
             patch.object(builder.embedding_manager, '_request_embeddings', side_effect=embeddings), \
             patch('core.infrastructure.request_retry.time.sleep'), \
             patch('core.infrastructure.neo4j_client.Neo4jClient.connect', connect), \
             patch('core.infrastructure.neo4j_client.Neo4jClient.execute_read', return_value=[{'entities': 0, 'events': 0, 'clusters': 0}]), \
             patch('core.infrastructure.neo4j_client.Neo4jClient.execute_write', return_value=[{'n': {}}]) as write, \
             contextlib.redirect_stdout(io.StringIO()):
            result = builder.build_memory(ConversationData(messages=[
                {'role': 'user', 'content': raw, 'timestamp': '8 May 2023', 'metadata': {'session_time': '8 May 2023'}}]),
                namespace='lme_offline_filter_test')
        self.assertEqual(result.total_fragments, 1)
        node = builder.cache.cache['nodes']['fragment_1']
        self.assertIn(raw, node['content'])
        self.assertEqual(node['conversation_time'], '8 May 2023')
        self.assertEqual(node['extraction_status'], 'content_filter_partial')
        self.assertEqual(builder.llm_client.request_stats.snapshot(), {'calls': 8, 'retries': 6, 'failures': 2})
        self.assertTrue(builder.content_filter_warnings[0]['raw_text_preserved'])
        self.assertTrue(any(raw in str(call.args) for call in write.call_args_list))

    def test_cache_concurrent_deduplication(self):
        class Embedding:
            calls = 0

            def get_embedding(self, content):
                self.calls += 1
                time.sleep(0.01)
                return [1.0] * 1536

        embedding = Embedding()
        cache = UnifiedCache(self.directory.name, "concurrent", embedding)
        barrier = threading.Barrier(50)

        def recall(_):
            runner.native_single_thread()
            barrier.wait(timeout=20)
            vector, index, _ = cache.get_or_generate_embedding("same fragment")
            cache.filter_and_search(vector)
            cache.search_similar_nodes(vector)
            return index

        with ThreadPoolExecutor(max_workers=50) as pool:
            self.assertEqual(list(pool.map(recall, range(50))), [0] * 50)
        self.assertEqual(embedding.calls, 1)
        self.assertEqual(cache.faiss_index.ntotal, 1)
        self.assertEqual(len(cache.embeddings), 1)

    def test_distinct_embeddings_reach_50_concurrent_requests(self):
        barrier = threading.Barrier(50)
        class Embedding:
            def get_embedding(self, content):
                barrier.wait(timeout=20)
                return [1.0] + [0.0] * 1535
        cache = UnifiedCache(self.directory.name, 'distinct', Embedding())
        with ThreadPoolExecutor(max_workers=50) as pool:
            results = list(pool.map(cache.get_or_generate_embedding, [f'question {i}' for i in range(50)]))
        self.assertEqual(len({row[1] for row in results}), 50)
        self.assertEqual(cache.faiss_index.ntotal, 50)
        self.assertEqual(len(cache.embeddings), 50)

    def test_failed_inflight_embedding_can_be_retried(self):
        calls = []
        def embedding(content):
            calls.append(content)
            if len(calls) == 1:
                raise RuntimeError('temporary error')
            return [1.0] + [0.0] * 1535
        cache = UnifiedCache(self.directory.name, 'failure', SimpleNamespace(get_embedding=embedding))
        with self.assertRaises(RuntimeError):
            cache.get_or_generate_embedding('same')
        self.assertEqual(cache.get_or_generate_embedding('same')[1], 0)
        self.assertEqual(cache.faiss_index.ntotal, 1)
        self.assertEqual(calls, ['same', 'same'])

    def test_native_50_spawned_processes_and_50_threads(self):
        with ProcessPoolExecutor(max_workers=50, mp_context=multiprocessing.get_context("spawn")) as pool:
            self.assertEqual(list(pool.map(native_worker, range(100))), list(range(100)))
        with ThreadPoolExecutor(max_workers=50) as pool:
            self.assertEqual(list(pool.map(native_worker, range(100))), list(range(100)))

    def test_retry_429_and_timeout_then_success(self):
        request = httpx.Request("POST", "https://invalid.local")
        response = httpx.Response(429, request=request, headers={"retry-after": "4"})
        outcomes = iter([APIStatusError("busy", response=response, body={}),
                         APIConnectionError(request=request), "ok"])

        def operation():
            value = next(outcomes)
            if isinstance(value, Exception):
                raise value
            return value

        stats = RequestStats()
        with patch("core.infrastructure.request_retry.time.sleep") as sleep:
            self.assertEqual(request_with_retry(operation, attempts=6, base_delay=1, stats=stats, name="test"), "ok")
        self.assertGreaterEqual(sleep.call_args_list[0].args[0], 4)
        self.assertEqual(stats.snapshot(), {"calls": 3, "retries": 2, "failures": 0})

    def test_permanent_error_is_not_retried(self):
        request = httpx.Request("POST", "https://invalid.local")
        response = httpx.Response(401, request=request)
        stats = RequestStats()
        def operation():
            raise APIStatusError("unauthorized", response=response, body={})
        with patch("core.infrastructure.request_retry.time.sleep") as sleep:
            with self.assertRaises(APIStatusError):
                request_with_retry(operation, attempts=6, base_delay=1, stats=stats, name="test")
            sleep.assert_not_called()
        self.assertEqual(stats.snapshot(), {"calls": 1, "retries": 0, "failures": 1})

    def test_exhausted_llm_failure_is_latched(self):
        config = runner.make_config("gpt-4.1-mini", {"api_attempts": 2, "api_timeout": 1, "fragment_max_length": 30000})
        client = LLMClient(config)
        self.addCleanup(runner.close_api, client)
        request = httpx.Request("POST", "https://invalid.local")
        with patch.object(client, "_call_provider", side_effect=APIConnectionError(request=request)), patch("core.infrastructure.request_retry.time.sleep"):
            with self.assertRaises(APIConnectionError):
                client.call_llm("test")
        self.assertEqual(client.request_stats.snapshot(), {"calls": 2, "retries": 1, "failures": 1})

    def test_embedding_retries_only_failed_batch(self):
        config = runner.make_config("gpt-4.1-mini", {"api_attempts": 3, "api_timeout": 1, "fragment_max_length": 30000})
        config.embedding_batch_size = 2
        manager = EmbeddingManager(config)
        self.addCleanup(runner.close_api, manager)
        calls = []
        def transport(request):
            payload = json.loads(request.content)
            batch = payload["input"]
            calls.append(batch)
            if batch == ["c", "d"] and calls.count(batch) == 1:
                return httpx.Response(503, json={"error": {"message": "busy"}})
            return httpx.Response(200, json={"data": [{"index": i, "embedding": [1.0] * 1536, "object": "embedding"} for i in range(len(batch))], "model": "text-embedding-3-small", "object": "list", "usage": {"prompt_tokens": 1, "total_tokens": 1}})
        manager.client.close()
        manager.client = OpenAI(api_key="test", base_url="https://invalid.local/v1", max_retries=0,
                                http_client=httpx.Client(transport=httpx.MockTransport(transport)))
        with patch("core.infrastructure.request_retry.time.sleep"):
            self.assertEqual(len(manager.batch_get_embeddings(["a", "b", "c", "d"])), 4)
        self.assertEqual(calls, [["a", "b"], ["c", "d"], ["c", "d"]])

    def test_luna_wire_parameters_and_pinned_judge(self):
        config = runner.make_config('gpt-6-luna', {'api_attempts': 1, 'api_timeout': 1, 'fragment_max_length': 25000})
        client = LLMClient(config)
        self.addCleanup(runner.close_api, client)
        payloads = []
        def transport(request):
            payload = json.loads(request.content)
            payloads.append(payload)
            return httpx.Response(200, json={'id': 'test', 'object': 'chat.completion', 'created': 0,
                'model': payload['model'], 'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': '{"ok": true}'}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2}})
        runner.close_api(client)
        client.clients[config.llm_provider] = OpenAI(api_key='test', base_url='https://invalid.local/v1', max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(transport)))
        self.assertEqual(client.call_llm('JSON please'), '{"ok": true}')
        self.assertEqual(client.call_llm('Judge please', model='gpt-4o-mini'), '{"ok": true}')
        self.assertEqual(payloads[0]['model'], 'gpt-6-luna')
        self.assertEqual(payloads[0]['reasoning_effort'], 'medium')
        self.assertEqual(payloads[0]['max_completion_tokens'], 8192)
        self.assertNotIn('temperature', payloads[0])
        self.assertNotIn('max_tokens', payloads[0])
        self.assertEqual(payloads[1]['model'], 'gpt-4o-mini')
        self.assertEqual(payloads[1]['max_tokens'], 2000)
        self.assertIn('temperature', payloads[1])

    def test_deepseek_thinking_wire_parameters_and_pinned_judge(self):
        config = runner.make_config('deepseek-v3.2', {'api_attempts': 1, 'api_timeout': 1, 'fragment_max_length': 25000})
        client = LLMClient(config)
        self.addCleanup(runner.close_api, client)
        payloads = []
        def transport(request):
            payload = json.loads(request.content)
            payloads.append(payload)
            return httpx.Response(200, json={'id': 'test', 'object': 'chat.completion', 'created': 0,
                'model': payload['model'], 'choices': [{'index': 0, 'message': {'role': 'assistant',
                'content': '{"ok": true}'}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2}})
        runner.close_api(client)
        client.clients[config.llm_provider] = OpenAI(api_key='test', base_url='https://invalid.local/v1', max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(transport)))
        with patch.dict('os.environ', {'DEEPSEEK_QA_MODEL': 'deepseek-v3.2',
                'DEEPSEEK_THINKING_MODE': 'enabled', 'DEEPSEEK_MAX_OUTPUT_TOKENS': '8192',
                'DEEPSEEK_THINKING_PARAMETER': 'thinking', 'DEEPSEEK_REASONING_EFFORT': ''}):
            client.call_llm('JSON please')
            client.call_llm('Judge please', model='gpt-4o-mini')
            with patch.dict('os.environ', {'DEEPSEEK_THINKING_MODE': 'disabled'}):
                client.call_llm('JSON please')
            with patch.dict('os.environ', {'DEEPSEEK_THINKING_PARAMETER': 'enable_thinking'}):
                client.call_llm('JSON please')
                with patch.dict('os.environ', {'DEEPSEEK_THINKING_MODE': 'disabled'}):
                    client.call_llm('JSON please')
        for index, mode in ((0, 'enabled'), (2, 'disabled')):
            self.assertEqual(payloads[index]['thinking'], {'type': mode})
            self.assertEqual(payloads[index]['max_tokens'], 8192)
            self.assertNotIn('max_completion_tokens', payloads[index])
            self.assertNotIn('reasoning_effort', payloads[index])
        self.assertNotIn('temperature', payloads[0])
        self.assertIn('temperature', payloads[2])
        self.assertNotIn('thinking', payloads[1])
        self.assertEqual(payloads[1]['model'], 'gpt-4o-mini')
        self.assertEqual(payloads[1]['max_tokens'], 2000)
        self.assertIs(payloads[3]['enable_thinking'], True)
        self.assertIs(payloads[4]['enable_thinking'], False)
        self.assertNotIn('thinking', payloads[3])
        self.assertNotIn('temperature', payloads[3])
        self.assertIn('temperature', payloads[4])
        metadata = client.response_metadata_snapshot()
        self.assertEqual(metadata['deepseek-v3.2']['calls'], 4)
        self.assertEqual(metadata['deepseek-v3.2']['requested_thinking_modes'], {'enabled': 2, 'disabled': 2})
        self.assertEqual(metadata['gpt-4o-mini']['calls'], 1)
        self.assertEqual(metadata['gpt-4o-mini']['requested_thinking_modes'], {'unspecified': 1})
        client.restore_response_metadata(metadata)
        restored = client.response_metadata_snapshot()
        self.assertEqual(restored['deepseek-v3.2']['calls'], 8)
        self.assertEqual(restored['deepseek-v3.2']['requested_thinking_modes'], {'enabled': 4, 'disabled': 4})
        self.assertEqual(sum(restored['deepseek-v3.2']['response_models'].values()), 8)
        self.assertEqual(restored['gpt-4o-mini']['calls'], 2)

    def test_deepseek_v4_effort_is_scoped_to_qa_and_preserves_judge(self):
        config = runner.make_config('deepseek-v4-flash', {'api_attempts': 1, 'api_timeout': 1, 'fragment_max_length': 25000})
        client = LLMClient(config)
        self.addCleanup(runner.close_api, client)
        payloads = []
        def transport(request):
            p = json.loads(request.content);payloads.append(p)
            return httpx.Response(200, json={'id': 'test', 'object': 'chat.completion', 'created': 0,
                'model': p['model'], 'choices': [{'index': 0, 'message': {'role': 'assistant',
                'content': '{"ok":true}'}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2}})
        runner.close_api(client)
        client.clients[config.llm_provider] = OpenAI(api_key='test', base_url='https://invalid.local/v1', max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(transport)))
        for model in ('deepseek-v4-flash', 'deepseek-v4-pro'):
            with patch.dict('os.environ', {'DEEPSEEK_QA_MODEL': model, 'DEEPSEEK_THINKING_MODE': 'enabled',
                    'DEEPSEEK_MAX_OUTPUT_TOKENS': '32768', 'DEEPSEEK_THINKING_PARAMETER': 'thinking',
                    'DEEPSEEK_REASONING_EFFORT': 'high'}):
                client.call_llm('JSON please', model=model)
                client.call_llm('Judge please', model='gpt-4o-mini')
        for p in payloads[::2]:
            self.assertEqual(p['thinking'], {'type':'enabled'})
            self.assertEqual(p['reasoning_effort'], 'high')
            self.assertEqual(p['max_tokens'], 32768)
            self.assertNotIn('temperature', p)
            self.assertNotIn('max_completion_tokens', p)
        for p in payloads[1::2]:
            self.assertEqual(p['model'], 'gpt-4o-mini')
            self.assertEqual(p['max_tokens'], 2000)
            self.assertNotIn('thinking', p)
            self.assertNotIn('reasoning_effort', p)

    def test_empty_reasoning_response_usage_is_recorded_before_retry(self):
        from core.infrastructure.usage_ledger import UsageLedger
        config = runner.make_config('deepseek-v4-flash', {'api_attempts': 2, 'api_timeout': 1, 'fragment_max_length': 25000})
        config.usage_ledger = UsageLedger()
        client = LLMClient(config);self.addCleanup(runner.close_api, client)
        calls = []
        def transport(request):
            p = json.loads(request.content);calls.append(p)
            first = len(calls) == 1
            return httpx.Response(200, json={'id':'test','object':'chat.completion','created':0,
                'model':p['model'],'choices':[{'index':0,'message':{'role':'assistant',
                'content':None if first else '{"ok":true}','reasoning_content':'fixture'},
                'finish_reason':'length' if first else 'stop'}],
                'usage':{'prompt_tokens':5,'completion_tokens':8192 if first else 3,
                         'total_tokens':8197 if first else 8,
                         'completion_tokens_details':{'reasoning_tokens':8192 if first else 1}}})
        runner.close_api(client)
        client.clients[config.llm_provider] = OpenAI(api_key='test',base_url='https://invalid.local/v1',max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(transport)))
        with patch('core.infrastructure.request_retry.time.sleep'):
            self.assertEqual(client.call_llm('test'), '{"ok":true}')
        usage = config.usage_ledger.snapshot()['by_model']['deepseek-v4-flash']
        meta = client.response_metadata_snapshot()['deepseek-v4-flash']
        self.assertEqual(usage['calls'], 2)
        self.assertEqual(usage['output_tokens'], 8195)
        self.assertEqual(meta['calls'], 2)
        self.assertEqual(meta['empty_content_responses'], 1)
        self.assertEqual(meta['finish_reasons'], {'length':1,'stop':1})
        self.assertEqual(client.request_stats.snapshot(), {'calls':2,'retries':1,'failures':0})

    def test_unpriced_model_cost_is_unknown_instead_of_zero(self):
        from experiment.analyze_locomo_ablation import empty_usage, usage_cost
        usage = empty_usage()
        usage['models']['deepseek-v3.2'] = [1, 100, 20]
        with self.assertRaises(ValueError):
            usage_cost(usage)
        self.assertIsNone(usage_cost(usage, allow_unpriced=True))

    def test_long_embedding_keeps_all_tokens_and_pools_vectors(self):
        config = runner.make_config("gpt-4.1-mini", {"api_attempts": 3, "api_timeout": 1, "fragment_max_length": 30000})
        manager = EmbeddingManager(config)
        self.addCleanup(runner.close_api, manager)
        text = " notebook" * 9000
        import tiktoken
        tokens = tiktoken.encoding_for_model(config.embedding_model).encode(text)
        calls = []
        def embeddings(inputs, model, attempts):
            calls.extend(inputs)
            vectors = []
            for i in range(len(inputs)):
                vector = [0.0] * 1536
                vector[i] = 1.0
                vectors.append(vector)
            return vectors
        with patch.object(manager, "_request_embeddings", embeddings):
            vector = manager.get_embedding(text)
        self.assertEqual([token for chunk in calls for token in chunk], tokens)
        self.assertTrue(all(len(chunk) <= 8191 for chunk in calls))
        self.assertAlmostEqual(np.linalg.norm(vector), 1)
        self.assertAlmostEqual(vector[0] / vector[1], len(calls[0]) / len(calls[1]))

    def test_failure_records_content_filter_code(self):
        request = httpx.Request("POST", "https://invalid.local")
        response = httpx.Response(400, request=request)
        error = APIStatusError("filtered", response=response, body={"code": "content_filter"})
        stats = RequestStats()
        stats.record_failure(error)
        self.assertEqual(stats.failure_details()[0]["code"], "content_filter")

    def test_qa_judge_independent_50_and_resume(self):
        samples = [{"question_id": str(i), "question_type": "temporal-reasoning"} for i in range(100)]
        results = {sample["question_id"]: {**sample, "build_ok": True} for sample in samples}
        barriers = {stage: threading.Barrier(50) for stage in ("qa", "judge")}
        calls = {"qa": 0, "judge": 0}
        lock = threading.Lock()
        def qa(sample, model, settings):
            with lock:
                calls["qa"] += 1
            barriers["qa"].wait(timeout=30)
            return {"qa_ok": True, "answer": sample["question_id"]}
        def judge(sample, answer, model, settings):
            self.assertEqual(answer, sample["question_id"])
            with lock:
                calls["judge"] += 1
            barriers["judge"].wait(timeout=30)
            return {"judge_ok": True, "evaluation": {"label": "CORRECT"}}
        args = SimpleNamespace(qa_parallel=50, judge_parallel=50, model="test", skip_judge=False)
        checkpoints = []
        with patch.object(runner, "qa_one", qa), patch.object(runner, "judge_one", judge), contextlib.redirect_stdout(io.StringIO()):
            runner.run_qa_judge(samples, results, args, {}, lambda: checkpoints.append(1))
            self.assertTrue(all(r.get("judge_ok") for r in results.values()))
            runner.run_qa_judge(samples, results, args, {}, lambda: checkpoints.append(1))
        self.assertEqual(calls, {"qa": 100, "judge": 100})
        self.assertEqual(len(checkpoints), 200)

    def test_partial_build_is_not_complete(self):
        config = runner.make_config("gpt-4.1-mini", {"api_attempts": 2, "api_timeout": 1, "fragment_max_length": 30000})
        config.cache_dir = self.directory.name
        sample = {"question_id": "partial"}
        directory = Path(config.cache_dir) / "lme_partial"
        directory.mkdir()
        client = SimpleNamespace(execute_read=lambda *args: [{"nodes": 200, "fragments": 2}])
        self.assertIsNone(runner.completed_build(sample, config, client))
        for name in runner.CACHE_FILES:
            (directory / name).write_text("test")
        runner.atomic_json(directory / "lme_complete.json", {"fingerprint": runner.fingerprint(sample, config),
            "files": {name: 4 for name in runner.CACHE_FILES}, "graph_counts": {"nodes": 200, "fragments": 2}})
        self.assertIsNotNone(runner.completed_build(sample, config, client))
        (directory / "faiss_index.bin").write_text("corrupt")
        self.assertIsNone(runner.completed_build(sample, config, client))

    def test_session_date_reaches_builder(self):
        sample = {"haystack_dates": ["2023/05/08 (Mon) 10:00"],
                  "haystack_sessions": [[{"role": "user", "content": "Yesterday"}]]}
        message = runner.sample_to_messages(sample)[0]
        self.assertEqual(message["metadata"]["session_time"], "8 May 2023 10:00")
        self.assertEqual(message["timestamp"], message["metadata"]["session_time"])

    def test_judge_failure_does_not_become_wrong(self):
        client = SimpleNamespace(call_llm=lambda **kwargs: "service unavailable")
        with self.assertRaises(ValueError):
            evaluate_answer_with_llm_judge("q", "a", "a", client, raise_on_error=True)

    def test_support_edge_ablation_and_jsonl_checkpoint(self):
        from experiment.run_longmemeval_adapted import ABLATIONS, Checkpoint
        self.assertEqual(ABLATIONS['without_support_edges'],
                         {'QA_DISABLE_ABSTRACTION_SUPPORT_EDGES': 'true'})
        with tempfile.TemporaryDirectory(dir='/data/users/zzy/.tmp') as directory:
            output = Path(directory) / 'result.json'
            base = {'question_id': 'q', 'question_type': 'temporal-reasoning'}
            results = {'q': dict(base)}
            checkpoint = Checkpoint(output, 'signature', results, {})
            checkpoint(force=True)
            results['q'].update(qa_ok=True, judge_ok=True, answer='May',
                                evaluation={'label': 'CORRECT', 'score': 1})
            checkpoint()
            self.assertTrue(output.with_name('result_journal.jsonl').exists())
            self.assertFalse(output.with_name('result_journal').exists())
            restored = {'q': dict(base)}
            Checkpoint(output, 'signature', restored, {})
            self.assertEqual(restored['q']['answer'], 'May')
            self.assertEqual(restored['q']['evaluation']['score'], 1)

    def test_support_edge_view_removes_only_downward_contains(self):
        cache = UnifiedCache.__new__(UnifiedCache)
        cache.cache = {
            'nodes': {'high': {'layer': 3}, 'low': {'layer': 2}, 'peer': {'layer': 3}},
            'edges': {
                'support': {'source': 'high', 'target': 'low', 'type': 'CONTAINS'},
                'upward': {'source': 'low', 'target': 'high', 'type': 'CONTAINS'},
                'peer': {'source': 'high', 'target': 'peer', 'type': 'CONTAINS'},
                'other': {'source': 'high', 'target': 'low', 'type': 'RELATED'},
            },
        }
        with contextlib.redirect_stdout(io.StringIO()):
            view = cache.configure_qa_ablation(disable_support_edges=True)
        self.assertEqual(view, {'removed_nodes': 0, 'removed_edges': 1})
        self.assertEqual(set(cache.cache['edges']), {'upward', 'peer', 'other'})
        self.assertEqual(set(cache.cache['nodes']), {'high', 'low', 'peer'})

    def test_acceptance_uses_all_questions(self):
        results = {str(i): {"question_type": "temporal-reasoning", "judge_ok": i < 80,
                           "evaluation": {"label": "CORRECT"}} for i in range(133)}
        summary = runner.summarize(results)["temporal-reasoning"]
        self.assertEqual(summary["scored"], 80)
        self.assertAlmostEqual(summary["accuracy"], 80 / 133)
        self.assertEqual(summary["scored_accuracy"], 1)


if __name__ == "__main__":
    unittest.main()
