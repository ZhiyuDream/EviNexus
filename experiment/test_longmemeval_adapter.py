"""Offline checks for dataset adaptation, extractive evidence, and durable resume."""
from experiment import run_longmemeval as runner

import json
import os
import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from experiment.longmemeval_adapter import (
    LongMemEvalAnswerGenerator, MemoryQuestion, SemanticEvidence)
from experiment.run_longmemeval_adapted import (
    Checkpoint, graph_snapshot, fresh_build_row, set_ablation_environment, ABLATIONS)


class AdaptationTests(unittest.TestCase):
    def test_fresh_build_row_drops_prior_answers_and_judge_results(self):
        sample = {'question_id': 'q1', 'question_type': 'multi-session',
                  'question': 'Where?', 'question_date': '2023/04/10', 'answer': 'gold'}
        row = fresh_build_row(sample, {'result': {'build_ok': True, 'build_tokens': 123,
            'qa_ok': True, 'judge_ok': True, 'answer': 'OLD_ANSWER_CANARY', 'evaluation': {'score': 1}}})
        self.assertEqual(row['build_tokens'], 123)
        self.assertTrue(row['build_ok'] and row['skipped_build'])
        self.assertNotIn('qa_ok', row)
        self.assertNotIn('judge_ok', row)
        self.assertNotIn('evaluation', row)
        self.assertNotIn('OLD_ANSWER_CANARY', json.dumps(row))

    def test_lme_full_resets_previous_masks_and_half_recall_setting(self):
        with patch.dict('os.environ', {'QA_MAX_LAYER': '2', 'QA_DISABLE_FRAGMENTS': 'true',
                                      'QA_INITIAL_RECALL_SCALE': '0.5'}):
            options = set_ablation_environment('full')
            self.assertEqual(runner.qa_options(), options)
            self.assertEqual(os.getenv('QA_INITIAL_RECALL_SCALE', '1'), '1')
            self.assertEqual(os.getenv('QA_MAX_LAYER', '0'), '0')
            self.assertEqual(os.getenv('QA_DISABLE_FRAGMENTS', 'false'), 'false')

    def test_qa_entry_applies_memory_only_layer_masks_before_factory(self):
        from core.infrastructure import UnifiedCache
        from core.infrastructure.request_retry import RequestStats
        for arm, hidden in [('full', set()), ('without_fragment', {'f0'}),
                            ('without_abstraction', {'a3', 'a4'}), ('layer3_only', {'a4'})]:
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as directory:
                nodes = {name: {'id': name, 'layer': layer, 'embedding_idx': i}
                         for i, (name, layer) in enumerate([('f0', 0), ('e1', 1), ('e2', 2), ('a3', 3), ('a4', 4)])}
                cache = UnifiedCache.__new__(UnifiedCache)
                cache.cache = {'nodes': nodes, 'edges': {'edge': {'source': 'e2', 'target': 'a4'}}}
                cache.faiss_index = SimpleNamespace(ntotal=5); cache.embeddings = [1] * 5
                cache._query_embedding_cache = {}
                disk = Path(directory) / 'cache.json'; disk.write_text(json.dumps(cache.cache))
                original = disk.read_bytes(); received = []
                def factory(**kwargs):
                    received.append(set(kwargs['cache'].cache['nodes']))
                    return SimpleNamespace(answer_question=lambda question: {'answer': 'Boise', 'stats': {}})
                config = SimpleNamespace(cache_dir=directory, llm_provider='openai')
                api = lambda *args, **kwargs: SimpleNamespace(request_stats=RequestStats(), clients={})
                with patch.dict('os.environ', {**runner.QA_OPTION_DEFAULTS, **ABLATIONS[arm]}), \
                        patch.object(runner, 'native_single_thread'), \
                        patch.object(runner, 'make_config', return_value=config), \
                        patch.object(runner, 'connect_neo4j', return_value=SimpleNamespace(close=lambda: None)), \
                        patch.object(runner, 'completed_build', return_value={'complete': True}), \
                        patch('core.infrastructure.UnifiedCache', return_value=cache), \
                        patch('core.infrastructure.LLMClient', side_effect=api), \
                        patch('core.infrastructure.EmbeddingManager', side_effect=lambda config: api()), \
                        contextlib.redirect_stdout(io.StringIO()):
                    result = runner.qa_one({'question_id': 'q1', 'question': 'Where?'},
                        'gpt-4.1-mini', {'build_model': 'gpt-4.1-mini'}, qa_factory=factory)
                self.assertTrue(result['qa_ok'], result)
                self.assertEqual(received, [set(nodes) - hidden])
                self.assertEqual(result['qa_graph_view']['removed_nodes'], len(hidden))
                self.assertEqual(result['query_index_stats']['initial_memory_vectors'], 5)
                self.assertEqual(result['query_index_stats']['final_memory_vectors'], 5)
                self.assertEqual(disk.read_bytes(), original)

    def test_request_whitelist_and_reference_date_survive_every_round(self):
        sample = {'question': 'How many days ago was the visit?',
                  'question_date': '2023/04/10 (Mon) 10:28', 'question_type': 'temporal-reasoning',
                  'answer': 'secret gold', 'answer_session_ids': ['secret evidence']}
        request = MemoryQuestion.from_sample(sample)
        changed = {**sample, 'answer': 'other gold', 'answer_session_ids': [], 'question_type': 'multi-session'}
        self.assertEqual(request, MemoryQuestion.from_sample(changed))
        self.assertEqual(set(request.__dict__), {'question', 'question_timestamp'})
        generator = LongMemEvalAnswerGenerator(None, request)
        for remaining in (2, 1, 0):
            context = {'fragments': [{'id': 'fragment_1', 'content': '[user][] I visited today.',
                                      'conversation_time': '6 April 2023 22:22'}],
                       '_retrieval_plan': {'allowed_seed_ids': ['fragment_1'], 'candidate_context': '',
                                           'semantic_context': '', 'remaining_expansions': remaining}}
            prompt = generator._build_answer_prompt(request.question, context, ['detail_extraction'])
            self.assertIn('QUESTION REFERENCE DATE: 2023-04-10', prompt)
            self.assertIn('conversation date: 6 April 2023 22:22', prompt)
            self.assertNotIn('secret', prompt)
            self.assertNotIn('temporal-reasoning', prompt)
            self.assertNotIn('multi-session', prompt)
        with self.assertRaisesRegex(ValueError, 'question changed'):
            generator._build_answer_prompt('changed question', context, [])

    def test_source_placeholder_is_not_reinterpreted_as_template(self):
        request = MemoryQuestion('Recall the placeholder', '2023/04/10 10:28')
        generator = LongMemEvalAnswerGenerator(None, request)
        context = {'fragments': [{'id': 'fragment_1', 'content': '[user][] Literal {{SEED_IDS}}.'}],
            '_retrieval_plan': {'allowed_seed_ids': [], 'candidate_context': '',
                                'semantic_context': '', 'remaining_expansions': 2}}
        prompt = generator._build_answer_prompt(request.question, context, [])
        self.assertIn('Literal {{SEED_IDS}}.', prompt)

    def test_entity_block_keeps_detail_after_long_irrelevant_passage(self):
        selector = SemanticEvidence({'max_blocks': 1})
        exact = 'The Plesiosaur has a blue scaly body, a long neck, and four flippers.'
        text = '[assistant][] ' + ('Generic advice for your story. ' * 90) + '\n\n### Plesiosaur\n\n' + exact
        views = selector.select('What color was the Plesiosaur body?', [{'id': 'fragment_1', 'content': text}])
        self.assertIn(exact, views[0]['content'])
        self.assertIn('### Plesiosaur', views[0]['content'])
        self.assertIn('[speaker: assistant]', views[0]['content'])
        self.assertNotIn('Generic advice', views[0]['content'])

    def test_long_paragraph_has_no_300_character_cut(self):
        selector = SemanticEvidence()
        text = 'My hiking plan has details. ' * 40 + 'The final reservation number is ZX1284.'
        views = selector.select('What is my reservation number?', [{'id': 'fragment_1', 'content': text}])
        self.assertIn(text, views[0]['content'])
        self.assertGreater(len(views[0]['content']), 900)

    def test_verbose_advice_does_not_crowd_out_user_fact(self):
        selector = SemanticEvidence({'blocks_per_fragment': 3, 'max_blocks': 3})
        advice = '\n\n'.join('Maintain your bike and check your bike for safe cycling.' for _ in range(20))
        text = '[assistant][] ' + advice + '\n[user][] I bought my bike helmet for $95.'
        views = selector.select('What are my bike expenses?', [{'id': 'fragment_1', 'content': text}])
        self.assertIn('I bought my bike helmet for $95.', views[0]['content'])

    def test_sentence_packing_preserves_verbatim_spacing(self):
        selector = SemanticEvidence({'block_tokens': 18})
        text = 'First full sentence has six ordinary words.  Second sentence has seven ordinary words here. Third sentence closes.'
        chunks = selector._bounded_units(text)
        self.assertEqual(''.join(chunks), text)
        self.assertGreater(len(chunks), 1)

    def test_table_and_code_keep_rows_fences_and_speaker(self):
        selector = SemanticEvidence({'block_tokens': 45, 'blocks_per_fragment': 20, 'max_blocks': 30})
        table = '| Employee | Sunday |\n|---|---|\n' + ''.join(f'| Person{i} | 08:00-16:00 |\n' for i in range(14))
        code = '```pgn\n' + ''.join(f'{i}. e4 e5\n' for i in range(1, 22)) + '```'
        fragment = {'id': 'fragment_1', 'content': '[assistant][]\n' + table + '\n\n' + code}
        blocks = selector.blocks(fragment)
        for row in table.splitlines()[2:]:
            self.assertTrue(any(row in b['content'] for b in blocks))
        for block in blocks:
            self.assertEqual(block['role'], 'assistant')
            if 'Employee' in block['content']:
                self.assertTrue(block['content'].startswith('| Employee | Sunday |\n|---|---|'))
            if '```pgn' in block['content']:
                self.assertTrue(block['content'].endswith('```'))
        self.assertTrue(any('21. e4 e5' in b['content'] for b in blocks))

    def test_multiple_blocks_same_source_support_coverage_and_budget(self):
        request = MemoryQuestion('What colors are the dinosaur toys?', '2023/04/10')
        generator = LongMemEvalAnswerGenerator(None, request, {'token_budget': 100})
        fragments = [{'id': 'fragment_1', 'content': '[user][] Plesiosaur is blue.\n\nPterodactyl is green.'}]
        views = generator.fragment_views(request.question, fragments)
        self.assertEqual(len(views), 1)
        self.assertEqual(len(views[0]['blocks']), 2)
        coverage = generator.validate_coverage({'status': 'supported', 'missing_fields': [],
            'evidence': [{'id': 'fragment_1', 'quote': 'Plesiosaur is blue.'},
                         {'id': 'fragment_1', 'quote': 'Pterodactyl is green.'}]},
            {'fragments': fragments}, request.question)
        self.assertTrue(coverage['valid'])
        self.assertEqual(len(coverage['evidence']), 2)
        self.assertLessEqual(sum(generator.selector.tokens(v['content']) for v in views), 100)
        oversized = [{'id': 'fragment_2', 'content': 'single_unbreakable_blob_' * 300}]
        self.assertEqual(generator.fragment_views(request.question, oversized), [])
        self.assertGreater(generator.selector.last_stats['oversized_units_omitted'], 0)

    def test_batch_graph_snapshot_keeps_namespace_counts(self):
        class Client:
            def execute_read(self, query, parameters):
                self_query.append((query, parameters))
                return [{'ns': 'lme_q1', 'nodes': 25, 'fragments': 3}]
        self_query = []
        self.assertEqual(graph_snapshot(Client(), [{'question_id': 'q1'}]),
                         {'lme_q1': {'nodes': 25, 'fragments': 3}})
        self.assertEqual(self_query[0][1], {'namespaces': ['lme_q1']})

    def test_checkpoint_journal_resumes_wrong_and_requires_signature(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'run.json'
            initial = {'q1': {'question_id': 'q1', 'question_type': 'multi-session', 'build_ok': True}}
            checkpoint = Checkpoint(output, 'signature', initial, {})
            checkpoint(force=True)
            initial['q1'].update(qa_ok=True, judge_ok=True, answer='incorrect answer',
                                 evaluation={'label': 'WRONG'})
            checkpoint()  # Journal is durable even before the aggregate cadence.
            stale = json.loads(output.read_text())
            self.assertEqual(stale['scored'], 0)
            resumed = {'q1': {'question_id': 'q1', 'question_type': 'multi-session'}}
            Checkpoint(output, 'signature', resumed, {})
            self.assertTrue(resumed['q1']['judge_ok'])
            self.assertEqual(resumed['q1']['evaluation']['label'], 'WRONG')
            with self.assertRaisesRegex(ValueError, 'signature differs'):
                Checkpoint(output, 'different', resumed, {})


if __name__ == '__main__':
    unittest.main()
