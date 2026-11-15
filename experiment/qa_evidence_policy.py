"""Experimental evidence-window policies; production defaults stay unchanged."""
from contextlib import contextmanager
from unittest.mock import patch

from core.search.answer import AnswerGenerator


@contextmanager
def apply_matched_evidence_policy(enabled):
    if not enabled:
        yield None
        return
    from core.search.evidence import SemanticEvidence

    def select(self, question, fragments):
        rank = self.rank_bm25_blocks if self.fragment_ranker == 'bm25' else self.rank_blocks
        blocks = rank(question, [dict(block) for fragment in fragments for block in self.blocks(fragment)])
        selected = [block for block in blocks if block['score'] > 0]
        views = self._views(selected)
        self.last_stats = {
            'available_fragments': len(fragments),
            'available_blocks': len(blocks),
            'selected_fragments': len(views),
            'selected_blocks': len(selected),
            'selected_tokens': sum(self.tokens(view['content']) for view in views),
            'oversized_units_omitted': 0,
            'policy': self.policy,
            'selection_mode': 'query_matched_blocks_unbounded',
        }
        return AnswerGenerator.trace_copy(views)

    with patch.object(SemanticEvidence, 'select', select):
        yield {'selection_mode': 'query_matched_blocks_unbounded'}
