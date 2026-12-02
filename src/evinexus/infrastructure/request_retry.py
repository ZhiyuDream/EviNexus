"""One retry policy for chat and embedding calls; SDK retries are disabled."""

import logging

logger = logging.getLogger(__name__)

import random
import threading
import time

from openai import APIConnectionError, APIStatusError


class EmptyAPIResponse(RuntimeError):
    pass


class RequestStats:
    def __init__(self):
        self._lock = threading.Lock()
        self.calls = self.retries = self.failures = 0
        self._failure_details = []

    def increment(self, key):
        with self._lock:
            setattr(self, key, getattr(self, key) + 1)

    def snapshot(self):
        with self._lock:
            return {key: getattr(self, key) for key in ("calls", "retries", "failures")}

    def record_failure(self, error):
        code = getattr(error, "code", None)
        if not code and "maximum context length" in str(error).lower():
            code = "context_length_exceeded"
        with self._lock:
            self.failures += 1
            self._failure_details.append(
                {
                    "type": type(error).__name__,
                    "code": code,
                    "status_code": getattr(error, "status_code", None),
                    "thread_id": threading.get_ident(),
                }
            )

    def failure_details(self):
        with self._lock:
            return list(self._failure_details)


def retryable(error):
    if isinstance(error, (APIConnectionError, EmptyAPIResponse)):
        return True
    return isinstance(error, APIStatusError) and (
        error.status_code in (408, 409, 429) or error.status_code >= 500
    )


def request_with_retry(operation, *, attempts, base_delay, stats, name, content_filter_retries=0):
    attempts = max(1, attempts)
    filtered_attempts = ordinary_failures = attempt = 0
    while True:
        attempt += 1
        stats.increment("calls")
        try:
            return operation()
        except Exception as error:
            filtered = getattr(error, "code", None) == "content_filter"
            if filtered:
                filtered_attempts += 1
                exhausted = filtered_attempts > content_filter_retries
            else:
                ordinary_failures += 1
                exhausted = ordinary_failures >= attempts or not retryable(error)
            if exhausted:
                stats.record_failure(error)
                raise
            # Retry the exact same request; never modify rejected content.
            delay = min(30.0, base_delay * 2 ** (attempt - 1)) * random.uniform(0.5, 1.5)
            headers = getattr(getattr(error, "response", None), "headers", {})
            try:
                delay = max(delay, float(headers.get("retry-after", 0)))
            except (ValueError, TypeError):
                pass
            stats.increment("retries")
            number = filtered_attempts if filtered else ordinary_failures
            limit = content_filter_retries if filtered else attempts - 1
            reason = " content_filter" if filtered else ""
            logger.warning(
                f"⚠️ {name} {type(error).__name__}{reason}, retry {number}/{limit} in {delay:.1f}s"
            )
            time.sleep(delay)
