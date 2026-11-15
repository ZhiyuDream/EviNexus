"""Offline label-flow and mask checks using the real QA/answer/Judge pipeline."""
from experiment import run_longmemeval as runner

import contextlib
import copy
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from core.infrastructure.cache import UnifiedCache
from core.search.answer import AnswerGenerator
from core.search.qa_system import QASystem
from experiment.test_memory_building import convert_conversation_to_hamem_format
from experiment import test_qa as qa_runner


class LabelFlowTests(unittest.TestCase):
    def test_recursive_pattern_types_are_masked_by_layer_with_every_incident_edge(self):
        for ceiling in (2,3):
            with self.subTest(ceiling=ceiling):
                cache=UnifiedCache.__new__(UnifiedCache)
                cache.cache={'nodes':{str(i):{'id':str(i),'layer':i,'type':'pattern' if i%2 else 'behavior_rule','embedding_idx':i} for i in range(7)},
                    'edges':{str(i):{'id':str(i),'source':str(i),'target':str(i-1),'type':'CUSTOM','embedding_idx':i} for i in range(1,7)}}
                cache.configure_qa_ablation(max_layer=ceiling)
                self.assertEqual(set(cache.cache['nodes']),{str(i) for i in range(ceiling+1)})
                self.assertEqual(set(cache.cache['edges']),{str(i) for i in range(1,ceiling+1)})
                self.assertTrue(all(nid in cache.cache['nodes'] for ids in cache.idx_to_node_id.values() for nid in ids))

    def test_recursive_layer_qa_profile_uses_new_source_and_three_requested_masks(self):
        from experiment import run_locomo_fragment_access as profile
        from experiment import run_locomo_adapted as builder
        saved={k:v for k,v in vars(profile).items() if k.isupper()}
        source_saved={k:v for k,v in vars(builder).items() if k.isupper()}
        try:
            profile.configure_recursive_layer_qa()
            self.assertEqual(profile.ARMS,{'full_2':{},'layer3_only_2':{'QA_MAX_LAYER':'3'},'without_abstraction_2':{'QA_MAX_LAYER':'2'}})
            self.assertEqual(profile.expected_namespaces(),{f'locomo_recursive_patterns_t30_20261109_{i}' for i in range(10)})
            self.assertEqual(profile.CACHE_ROOT,builder.CACHE)
            self.assertNotEqual(profile.OUTPUT,builder.OUTPUT)
            self.assertTrue(all(profile.flags(a)['QA_AUTO_SOURCE_FRAGMENTS']=='false' for a in profile.ARMS))
        finally:
            for k,v in saved.items():setattr(profile,k,v)
            for k,v in source_saved.items():setattr(builder,k,v)

    def test_layer3_ceiling_removes_all_incident_edge_types_and_keeps_layer3(self):
        cache=UnifiedCache.__new__(UnifiedCache)
        cache.cache={'nodes':{str(i):{'id':str(i),'layer':i} for i in range(5)},
            'edges':{'up':{'source':'3','target':'4','type':'CONTAINS'},
                     'down':{'source':'4','target':'2','type':'CUSTOM'},
                     'lower':{'source':'3','target':'2','type':'CONTAINS'},
                     'lower_back':{'source':'1','target':'3','type':'CUSTOM'}}}
        result=cache.configure_qa_ablation(max_layer=3)
        self.assertEqual(result,{'removed_nodes':1,'removed_edges':2})
        self.assertEqual(set(cache.cache['nodes']),{'0','1','2','3'})
        self.assertEqual(set(cache.cache['edges']),{'lower','lower_back'})

    @staticmethod
    def run_case(record, *, mask=None, insufficient=False):
        from experiment.run_locomo_ablation import VARIANTS
        env = {**runner.QA_OPTION_DEFAULTS, **VARIANTS['adapted_rebuilt_blocks']['qa'],
               'QA_CAPTURE_INITIAL': 'false', 'QA_CAPTURE_CONTEXT': 'false',
               'QA_REPLAY_INITIAL_FILE': '', 'LOCOMO_QA_CATEGORIES': '', **(mask or {})}
        calls, requests = [], []
        class Client:
            config = SimpleNamespace(strict_api_errors=False)
            def call_llm(self, prompt, **kwargs):
                calls.append({'prompt': prompt, **kwargs})
                if kwargs.get('call_type') == 'judge':
                    return '{"label":"CORRECT"}'
                return json.dumps({'answer': 'Insufficient information' if insufficient else 'Boise',
                    'reason': 'Memory evidence only', 'coverage': {
                        'status': 'partial' if insufficient else 'supported',
                        'missing_fields': ['missing field'] if insufficient else [],
                        'evidence': [{'id': 'e1', 'quote': 'Melanie went to Boise.'}]},
                    'retrieval': {'need_more_evidence': insufficient, 'expansion_seeds': ['e1'] if insufficient else []}})
        class RequestOnlyQA(QASystem):
            def answer_question(self, question, **kwargs):
                requests.append({'question': question, 'kwargs': kwargs})
                if kwargs:
                    raise AssertionError('Unexpected non-question QA request input')
                return super().answer_question(question)
        nodes = {
            'f0': {'id': 'f0', 'layer': 0, 'content': '[assistant][Melanie] RAW_ONLY_CANARY. I went to Boise.'},
            'e1': {'id': 'e1', 'layer': 2, 'content': 'Melanie went to Boise.'},
            'p3': {'id': 'p3', 'layer': 3, 'content': 'HIGHER_ONLY_CANARY: frequent journeys.'}}
        cache = UnifiedCache.__new__(UnifiedCache)
        cache.cache = {'nodes': copy.deepcopy(nodes), 'edges': {}}
        cache.faiss_index = SimpleNamespace(ntotal=3)
        cache.embedding_manager = None
        client = Client()
        with patch.dict('os.environ', env), contextlib.redirect_stdout(io.StringIO()):
            cache.configure_qa_ablation(max_layer=int(env['QA_MAX_LAYER']),
                                       disable_fragments=env['QA_DISABLE_FRAGMENTS'] == 'true')
            qa = RequestOnlyQA(cache, None, client, 'offline_audit')
            qa.recall = SimpleNamespace(
                multi_layer_recall=lambda *a, **k: {
                    f'layer{layer}': [n for n in cache.cache['nodes'].values() if n['layer'] == layer]
                    for layer in (0, 1, 2, 3)},
                get_fragments_by_nodes=Mock(return_value=[nodes['f0']]))
            qa.expansion = SimpleNamespace(find_candidates=Mock(return_value=([], [])),
                                           expand_nodes=Mock(side_effect=AssertionError('Unexpected expansion')))
            if env['QA_DISABLE_EXPANSION'] == 'true':
                qa.expansion.find_candidates.side_effect = AssertionError('Initial-only QA fetched graph candidates')
            if env['QA_DISABLE_FRAGMENTS'] == 'true':
                qa.recall.get_fragments_by_nodes.side_effect = AssertionError('Fragment source accessed under mask')
            elif env['QA_AUTO_SOURCE_FRAGMENTS'] == 'false':
                qa.recall.get_fragments_by_nodes.side_effect = AssertionError('Unexpected automatic source lookup')
            qa.answer_generator.conversation_speakers = {'user': 'Caroline', 'assistant': 'Melanie'}
            result = qa_runner.process_single_qa(record, qa, client,
                SimpleNamespace(encode=lambda text: list(text)), 1, 1)
        return result, calls, requests

    def test_qa_prompt_is_invariant_to_gold_category_and_evidence_annotations(self):
        records = [
            {'question': 'Where did Melanie go?', 'answer': 'GOLD_CANARY_ALPHA_7d6a',
             'category': 1, 'evidence': ['EVIDENCE_CANARY_ALPHA_2cc1']},
            {'question': 'Where did Melanie go?', 'answer': 'GOLD_CANARY_BETA_8f51',
             'category': 4, 'evidence': ['EVIDENCE_CANARY_BETA_a58c']}]
        outcomes = [self.run_case(record) for record in records]
        prompts = [[call['prompt'] for call in calls if call.get('call_type') != 'judge']
                   for result, calls, requests in outcomes]
        self.assertEqual(prompts[0], prompts[1])
        self.assertEqual(len(prompts[0]), 1)
        self.assertNotIn('CANARY_ALPHA', prompts[0][0])
        self.assertNotIn('CANARY_BETA', prompts[0][0])
        for record, (result, calls, requests) in zip(records, outcomes):
            self.assertNotIn('error', result)
            self.assertEqual(requests, [{'question': record['question'], 'kwargs': {}}])
            judge = [call for call in calls if call.get('call_type') == 'judge']
            self.assertEqual(len(judge), 1)
            self.assertIn(record['answer'], judge[0]['prompt'])
            self.assertNotIn(record['evidence'][0], judge[0]['prompt'])

    def test_memory_conversion_ignores_all_benchmark_supervision(self):
        base = {'conversation': {'speaker_a': 'Caroline', 'speaker_b': 'Melanie',
            'session_1': [{'speaker': 'Melanie', 'text': 'I went to Boise.'}],
            'session_1_date_time': '2 January 2023'}}
        first = {**base, 'qa': [{'question': 'Q_CANARY_1', 'answer': 'GOLD_CANARY_1', 'category': 1,
                               'evidence': ['EVIDENCE_CANARY_1']}],
                 'observation': 'OBSERVATION_CANARY_1', 'event_summary': 'SUMMARY_CANARY_1'}
        second = {**base, 'qa': [{'question': 'Q_CANARY_2', 'answer': 'GOLD_CANARY_2', 'category': 4,
                                'evidence': ['EVIDENCE_CANARY_2']}],
                  'observation': 'OBSERVATION_CANARY_2', 'event_summary': 'SUMMARY_CANARY_2'}
        converted = convert_conversation_to_hamem_format(first)
        self.assertEqual(converted, convert_conversation_to_hamem_format(second))
        self.assertNotIn('CANARY', json.dumps(converted))
        self.assertEqual(set(converted), {'messages', 'metadata'})

    def test_fragment_mask_prevents_initial_and_reverse_source_access(self):
        result, calls, _ = self.run_case({'question': 'Where did Melanie go?', 'answer': 'Boise', 'category': 1},
                                       mask={'QA_DISABLE_FRAGMENTS': 'true'})
        self.assertNotIn('error', result)
        self.assertEqual(result['stats']['fragment_context_count'], 0)
        self.assertEqual(result['stats']['evidence_nodes_by_layer'].get('0', 0), 0)
        self.assertEqual(result['stats']['evidence_selection_trace'][0]['selection']['selected_tokens'], 0)
        self.assertNotIn('RAW_ONLY_CANARY', calls[0]['prompt'])

    def test_abstraction_mask_preserves_lower_layers_and_hides_layer3_plus(self):
        result, calls, _ = self.run_case({'question': 'Where did Melanie go?', 'answer': 'Boise', 'category': 1},
                                       mask={'QA_MAX_LAYER': '2'})
        self.assertNotIn('error', result)
        self.assertTrue(all(int(layer) <= 2 for layer in result['stats']['evidence_nodes_by_layer']))
        self.assertGreater(result['stats']['fragment_context_count'], 0)
        self.assertNotIn('HIGHER_ONLY_CANARY', calls[0]['prompt'])

    def test_initial_only_qa_uses_one_fused_call_even_if_evidence_is_insufficient(self):
        result, calls, _ = self.run_case({'question': 'Where did Melanie go?', 'answer': 'Boise', 'category': 1},
            mask={'QA_DISABLE_EXPANSION': 'true'}, insufficient=True)
        self.assertNotIn('error', result)
        self.assertEqual(result['stats']['fused_llm_calls'], 1)
        self.assertEqual(result['stats']['expansion_calls'], 0)
        self.assertEqual(result['stats']['expanded_nodes'], 0)
        qa_calls = [c for c in calls if c.get('call_type') != 'judge']
        self.assertEqual(len(qa_calls), 1)
        self.assertIn('Remaining graph expansion calls: 0', qa_calls[0]['prompt'])


if __name__ == '__main__':
    unittest.main()
