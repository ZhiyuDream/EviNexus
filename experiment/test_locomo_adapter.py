"""Offline regression checks for LOCOMO session/name/evidence repairs."""
from experiment import run_longmemeval as runner

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from core.fragment.buffer_manager import BufferManager
from core.search.answer import AnswerGenerator
from core.search.evidence import SemanticEvidence
from experiment.test_memory_building import convert_conversation_to_hamem_format
from experiment import run_locomo_adapted as adapted


def conversation():
    return {'conversation': {'speaker_a': 'Caroline', 'speaker_b': 'Melanie',
        'session_10': [{'speaker': 'Melanie', 'text': 'I painted a cat.', 'dia_id': 'D10:1'}],
        'session_10_date_time': '10 January 2023',
        'session_2': [{'speaker': 'Caroline', 'text': 'I adopted a dog.', 'dia_id': 'D2:1'}],
        'session_2_date_time': '2 January 2023',
        'session_1': [{'speaker': 'Melanie', 'text': 'I went hiking.', 'dia_id': 'D1:1'}],
        'session_1_date_time': '1 January 2023', 'session_summary': 'ignore this'},
        'qa': [{'question': 'secret question', 'answer': 'secret answer', 'evidence': ['secret']} ]}


class LocomoAdapterTests(unittest.TestCase):
    def test_converter_numeric_order_dates_and_metadata_without_labels(self):
        result = convert_conversation_to_hamem_format(conversation())
        self.assertEqual([m['metadata']['session'] for m in result['messages']], ['session_1', 'session_2', 'session_10'])
        self.assertEqual([m['metadata']['speaker'] for m in result['messages']], ['Melanie', 'Caroline', 'Melanie'])
        self.assertEqual(result['messages'][1]['timestamp'], '2 January 2023')
        self.assertEqual(result['messages'][1]['metadata']['dia_id'], 'D2:1')
        self.assertNotIn('secret', json.dumps(result))

    def test_buffer_names_and_anonymous_backwards_compatibility(self):
        buffer = BufferManager()
        messages = convert_conversation_to_hamem_format(conversation())['messages']
        self.assertEqual(buffer._format_fragment_content(messages[:1]), '[assistant][Melanie] I went hiking.')
        self.assertEqual(buffer._format_fragment_content([{'role': 'user', 'content': 'Hello'}]), '[user][] Hello')

    def test_two_people_receive_equal_priority_and_original_names(self):
        with patch.dict('os.environ', {'QA_FRAGMENT_VIEW': 'blocks'}):
            generator = AnswerGenerator(None)
        generator.conversation_speakers = {'user': 'Caroline', 'assistant': 'Melanie'}
        original = {'id': 'fragment_1', 'content': '[user][] I adopted a dog.\n[assistant][] I adopted a dog.'}
        views = generator.fragment_views('What pet was adopted?', [original])
        self.assertIn('[speaker: Caroline;', views[0]['content'])
        self.assertIn('[speaker: Melanie;', views[0]['content'])
        blocks = views[0]['blocks']
        self.assertEqual(blocks[0]['score'], blocks[1]['score'])
        self.assertEqual(generator.evidence_selector.policy['user_role_bonus'], 0)
        self.assertEqual(original['content'], '[user][] I adopted a dog.\n[assistant][] I adopted a dog.')

    def test_named_speaker_can_anchor_a_first_person_statement(self):
        selector = SemanticEvidence({'user_role_bonus': 0, 'max_blocks': 1})
        views = selector.select('Where did Caroline go hiking?', [{'id': 'fragment_1',
            'content': '[assistant][Melanie] I went hiking in Utah.\n[user][Caroline] I went hiking in Arizona.'}])
        self.assertIn('I went hiking in Arizona.', views[0]['content'])
        self.assertNotIn('I went hiking in Utah.', views[0]['content'])

    def test_full_block_rendering_and_exact_citation_near_end(self):
        with patch.dict('os.environ', {'QA_FRAGMENT_VIEW': 'blocks', 'QA_EVIDENCE_COVERAGE': 'true'}):
            generator = AnswerGenerator(None)
        generator.conversation_speakers = {'user': 'Caroline', 'assistant': 'Melanie'}
        text = '[assistant][] ' + ('The trip had many stages. ' * 35) + 'The final destination was Boise.'
        context = {'fragments': [{'id': 'fragment_1', 'content': text, 'conversation_time': '2 January 2023'}]}
        visible = generator._format_context(context, 'What was the final destination?')
        self.assertIn('The final destination was Boise.', visible)
        self.assertIn('speaker: Melanie', visible)
        self.assertIn('conversation date: 2 January 2023', visible)
        coverage = generator.validate_coverage({'status': 'supported', 'missing_fields': [],
            'evidence': [{'id': 'fragment_1', 'quote': 'The final destination was Boise.'}]},
            context, 'What was the final destination?')
        self.assertTrue(coverage['valid'])

    def test_selection_statistics_are_isolated_between_qa_threads(self):
        selector = SemanticEvidence({'user_role_bonus': 0})
        barrier = threading.Barrier(2)
        def work(count):
            fragments = [{'id': f'fragment_{i}', 'content': '[user][Caroline] I adopted a cat.'}
                         for i in range(count)]
            selector.select('What animal was adopted?', fragments)
            barrier.wait(timeout=5)
            return selector.last_stats['available_fragments']
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(list(pool.map(work, [1, 3])), [1, 3])

    def test_named_participant_prompt_reaches_fused_model_and_records_selection(self):
        class Client:
            def call_llm(self, prompt, **kwargs):
                calls.append((prompt, kwargs))
                return json.dumps({'answer': 'Boise', 'reason': 'Melanie said so.',
                    'coverage': {'status': 'supported', 'missing_fields': [],
                        'evidence': [{'id': 'fragment_1', 'quote': 'I went to Boise.'}]},
                    'retrieval': {'need_more_evidence': False, 'expansion_seeds': []}})
        calls = []
        with patch.dict('os.environ', {'QA_FRAGMENT_VIEW': 'blocks', 'QA_EVIDENCE_COVERAGE': 'true'}):
            generator = AnswerGenerator(Client())
        generator.conversation_speakers = {'user': 'Caroline', 'assistant': 'Melanie'}
        context = {'fragments': [{'id': 'fragment_1', 'content': '[assistant][] I went to Boise.'}],
            '_retrieval_plan': {'allowed_seed_ids': [], 'candidate_context': '',
                                'semantic_context': '', 'remaining_expansions': 2}}
        result = generator.generate('Where did Melanie go?', context, [])
        self.assertEqual(len(calls), 1)
        self.assertIn('"assistant": "Melanie"', calls[0][0])
        self.assertEqual(calls[0][1]['call_type'], 'qa_fused_answer_decision')
        self.assertTrue(result['coverage']['valid'])
        self.assertEqual(result['evidence_selection']['selection']['policy']['user_role_bonus'], 0)

    def test_raw_audit_detects_order_errors_and_missing_text(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory);dataset = root / 'dataset.json'
            item = conversation();dataset.write_text(json.dumps([item]))
            messages = convert_conversation_to_hamem_format(item)['messages']
            nodes = {f'fragment_{i+1}': {'id': f'fragment_{i+1}', 'layer': 0,
                    'conversation_time': message['timestamp'],
                    'content': BufferManager()._format_fragment_content([message])}
                     for i, message in enumerate(messages)}
            cache = root / f'{adapted.PREFIX}_0/cache.json';cache.parent.mkdir()
            cache.write_text(json.dumps({'nodes': nodes}))
            with patch.object(adapted, 'CACHE', root), patch.object(adapted, 'DATASET', dataset):
                self.assertTrue(adapted.raw_audit(0)['all_raw_turns_and_speaker_names_preserved'])
                nodes['fragment_1']['content'] = '[assistant][Melanie] missing original text'
                cache.write_text(json.dumps({'nodes': nodes}))
                with self.assertRaisesRegex(ValueError, 'preservation failed'):
                    adapted.raw_audit(0)
                nodes['fragment_1']['conversation_time'] = '10 January 2023'
                cache.write_text(json.dumps({'nodes': nodes}))
                with self.assertRaisesRegex(ValueError, 'session order/coverage failed'):
                    adapted.raw_audit(0)


if __name__ == '__main__':
    unittest.main()
