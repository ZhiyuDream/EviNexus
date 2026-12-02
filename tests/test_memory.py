"""Offline regressions for chronological assignment and retrieval authorization."""

import json
import unittest

import numpy as np

from evinexus.layer3.builder import build_clusters
from evinexus.search.answer import AnswerGenerator


class DeferredClient:
    def __init__(self):
        self.batches = []

    def call_llm(self, prompt, **kwargs):
        payload = json.loads(prompt.rsplit("\n", 1)[1])
        self.batches.append(payload)
        return json.dumps(
            {"existing": [], "new": [], "deferred_entries": [row[0] for row in payload["entries"]]}
        ), {}


class MemoryTests(unittest.TestCase):
    def test_later_evidence_can_reopen_previously_unassigned_records(self):
        nodes = {f"event_{i}": {"layer": 2, "content": f"Activity {i}"} for i in range(61)}
        vectors = np.eye(61, dtype=np.float32)
        vectors[-1] = vectors[17]
        client = DeferredClient()
        snapshot = build_clusters("sample", {"nodes": nodes}, "digest", vectors, client)
        batches = [batch["entries"] for batch in client.batches]
        self.assertEqual([sum(row[1] == "new" for row in batch) for batch in batches], [60, 1])
        self.assertIn(17, [row[0] for row in batches[1] if row[1] == "historical_candidate"])
        self.assertEqual(set(nodes), set(snapshot["deferred"]))

    def test_expansion_uses_only_displayed_seeds(self):
        context = {"_retrieval_plan": {"allowed_seed_ids": ["event_a"], "remaining_expansions": 1}}
        plan = AnswerGenerator.validate_retrieval_plan(
            {"need_more_evidence": True, "expansion_seeds": ["not_visible"]}, context, {}, answer=""
        )
        self.assertEqual(plan["expansion_seeds"], [])
        self.assertIn("retrieval_requested_without_legal_seeds", plan["issues"])


if __name__ == "__main__":
    unittest.main()
