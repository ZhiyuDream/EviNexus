"""Process-local deterministic decoding controls for isolated QA experiments."""
from collections import Counter
from contextlib import contextmanager
import threading
from unittest.mock import patch


class TemperatureAudit:
    def __init__(self):
        self.lock = threading.Lock()
        self.calls = []

    def record(self, model, previous):
        with self.lock:
            self.calls.append({'model': model, 'previous_temperature': previous, 'temperature': 0})

    def snapshot(self):
        with self.lock:
            calls = list(self.calls)
        return {'temperature': 0, 'calls': len(calls),
            'calls_by_model': dict(Counter(call['model'] for call in calls)),
            'previous_temperatures': dict(Counter(str(call['previous_temperature']) for call in calls)),
            'all_requests_forced_to_zero': all(call['temperature'] == 0 for call in calls),
            'request_records': calls,
            'scope': 'Only this experiment process is patched; no production default changes.'}


@contextmanager
def force_temperature_zero(audit=None):
    from openai.resources.chat.completions import Completions
    audit = audit or TemperatureAudit()
    original = Completions.create

    def create(instance, **kwargs):
        previous = kwargs.get('temperature', 'unspecified')
        kwargs['temperature'] = 0
        audit.record(kwargs.get('model'), previous)
        return original(instance, **kwargs)

    with patch.object(Completions, 'create', create):
        yield audit
