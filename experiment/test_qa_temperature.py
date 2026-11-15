import unittest
from unittest.mock import patch
from openai.resources.chat.completions import Completions
from experiment.qa_temperature import force_temperature_zero


class TemperatureTests(unittest.TestCase):
    def test_every_request_is_forced_to_zero_and_method_restored(self):
        received = []
        def create(instance, **kwargs):
            received.append(kwargs)
            return kwargs
        with patch.object(Completions, 'create', create):
            with force_temperature_zero() as audit:
                Completions.create(object(), model='gpt-4.1-mini', temperature=0.1)
                Completions.create(object(), model='gpt-4o-mini', temperature=0.1)
            self.assertIs(Completions.create, create)
        self.assertEqual([call['temperature'] for call in received], [0, 0])
        snapshot = audit.snapshot()
        self.assertEqual(snapshot['calls'], 2)
        self.assertEqual(snapshot['calls_by_model'], {'gpt-4.1-mini': 1, 'gpt-4o-mini': 1})
        self.assertTrue(snapshot['all_requests_forced_to_zero'])

    def test_exception_restores_original_method(self):
        original = Completions.create
        with self.assertRaises(RuntimeError):
            with force_temperature_zero():
                raise RuntimeError('controlled failure')
        self.assertIs(Completions.create, original)


if __name__ == '__main__':
    unittest.main()
