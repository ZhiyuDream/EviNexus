"""Thread-safe API usage totals for experiment cost accounting."""


from collections import defaultdict
import threading


def merge_usage_snapshots(*snapshots):
    """Add persisted aggregate ledgers without inventing operation/model pairs."""
    merged = {'total': {}, 'by_operation': {}, 'by_model': {}}
    for snapshot in snapshots:
        if not snapshot:
            continue
        for key, value in snapshot.get('total', {}).items():
            merged['total'][key] = merged['total'].get(key, 0) + value
        for group in ('by_operation', 'by_model'):
            for name, row in snapshot.get(group, {}).items():
                target = merged[group].setdefault(name, {})
                for key, value in row.items():
                    target[key] = target.get(key, 0) + value
    return merged


def _empty_usage_row():
    return {
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "latency_seconds": 0.0,
        }


def _aggregate_rows(rows):
    by_operation, by_model = {}, {}
    total = _empty_usage_row()
    for (operation, model), row in rows.items():
        for target, key in ((by_operation, operation), (by_model, model)):
            aggregate = target.setdefault(key, _empty_usage_row())
            for field in total:
                aggregate[field] += row[field]
        for field in total:
            total[field] += row[field]
    return {'total': total, 'by_operation': by_operation, 'by_model': by_model}


class UsageLedger:
    def __init__(self):
        self._lock = threading.Lock()
        self._restored = None
        self._rows = defaultdict(_empty_usage_row)
        self._thread_rows = defaultdict(lambda: defaultdict(_empty_usage_row))

    def record(self, *, operation, model, input_tokens=0, output_tokens=0,
               total_tokens=None, latency_seconds=0.0):
        key = (operation or "llm", model or "unknown")
        with self._lock:
            for row in (self._rows[key], self._thread_rows[threading.get_ident()][key]):
                row["calls"] += 1
                row["input_tokens"] += int(input_tokens or 0)
                row["output_tokens"] += int(output_tokens or 0)
                row["total_tokens"] += int(total_tokens if total_tokens is not None
                                             else (input_tokens or 0) + (output_tokens or 0))
                row["latency_seconds"] += float(latency_seconds or 0.0)

    def snapshot(self):
        with self._lock:
            rows = {key: dict(value) for key, value in self._rows.items()}
            restored = self._restored
        return merge_usage_snapshots(restored, _aggregate_rows(rows))

    def snapshot_for_thread(self, thread_id=None):
        """Current-process counters for one worker; restored totals have no thread owner."""
        thread_id = threading.get_ident() if thread_id is None else thread_id
        with self._lock:
            rows = {key: dict(value) for key, value in self._thread_rows.get(thread_id, {}).items()}
        return _aggregate_rows(rows)

    def restore_snapshot(self, snapshot):
        """Carry prior successful API usage into a resumed evaluation."""
        with self._lock:
            self._restored = merge_usage_snapshots(self._restored, snapshot)
