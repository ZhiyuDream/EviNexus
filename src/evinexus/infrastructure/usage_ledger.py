"""Thread-safe API usage totals by operation and model."""

from collections import defaultdict
import threading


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
    return {"total": total, "by_operation": by_operation, "by_model": by_model}


class UsageLedger:
    def __init__(self):
        self._lock = threading.Lock()
        self._rows = defaultdict(_empty_usage_row)

    def record(
        self,
        *,
        operation,
        model,
        input_tokens=0,
        output_tokens=0,
        total_tokens=None,
        latency_seconds=0.0,
    ):
        with self._lock:
            row = self._rows[operation, model]
            row["calls"] += 1
            row["input_tokens"] += input_tokens or 0
            row["output_tokens"] += output_tokens or 0
            row["total_tokens"] += (
                total_tokens
                if total_tokens is not None
                else (input_tokens or 0) + (output_tokens or 0)
            )
            row["latency_seconds"] += latency_seconds

    def snapshot(self):
        with self._lock:
            return _aggregate_rows(self._rows)
