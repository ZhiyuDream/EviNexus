"""LongMemEval input/prompt/evidence adaptation; no benchmark-label routing."""

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re


from core.search.answer import AnswerGenerator
from core.search.evidence import DEFAULT_EVIDENCE_POLICY, SemanticEvidence
from core.search.qa_system import QASystem


PROFILE = 'lme_fused_semantic_blocks_v1_20261107'
PROMPT_PATH = Path(__file__).resolve().parents[1] / 'core/search/prompt/longmemeval_fused.txt'



@dataclass(frozen=True)
class MemoryQuestion:
    question: str
    question_timestamp: str

    @classmethod
    def from_sample(cls, sample):
        # Deliberately whitelist inputs: category, gold and labeled answer-session
        # IDs never enter the QA request or its prompt/evidence selection.
        request = cls(str(sample['question']), str(sample['question_date']))
        request.reference_date
        return request

    @property
    def reference_date(self):
        return datetime.strptime(self.question_timestamp[:10], '%Y/%m/%d').date().isoformat()


class LongMemEvalAnswerGenerator(AnswerGenerator):
    def __init__(self, llm_client, request, policy=None, default_provider='openai'):
        super().__init__(llm_client, default_provider=default_provider, fragment_view='rank_window')
        self.request = request
        self.coverage = self.source_ids = self.time_grounding = True
        self.selector = SemanticEvidence(policy)
        self.template = PROMPT_PATH.read_text()
        self.evidence_trace = []

    def fragment_views(self, question, fragments):
        return self.selector.select(question, fragments)

    def _format_context(self, context, question=''):
        body = super()._format_context({**context, 'fragments': []}, question)
        return body + self.selector.format_views(
            self.fragment_views(question, context.get('fragments', [])), context.get('fragments', []))

    def _build_answer_prompt(self, question, context, selected_modules):
        if question != self.request.question:
            raise ValueError('Request question changed after input adaptation')
        planning = context.get('_retrieval_plan')
        if planning is None:
            raise ValueError('LongMemEval adapter requires fused answer/retrieval mode')
        evidence = self._format_context(context, question)
        fields = {'REFERENCE_DATE': self.request.reference_date,
            'QUESTION_TIMESTAMP': self.request.question_timestamp, 'QUESTION': question,
            'EVIDENCE': evidence, 'SEED_IDS': json.dumps(planning['allowed_seed_ids']),
            'NEIGHBORS': planning['candidate_context'], 'SEMANTIC': planning['semantic_context'],
            'REMAINING': str(planning['remaining_expansions']),
            'FINAL_INSTRUCTION': ('The retrieval budget is exhausted. Return the best supported answer now; '
                'state limits without guessing. Return expansion_seeds=[].') if not planning['remaining_expansions'] else ''}
        prompt = re.sub(r'\{\{([A-Z_]+)\}\}', lambda match: fields[match.group(1)], self.template)
        self.evidence_trace.append({'reference_date': self.request.reference_date,
            'question_timestamp': self.request.question_timestamp, 'selection': dict(self.selector.last_stats),
            'views': self.fragment_views(question, context.get('fragments', [])),
            'prompt': prompt,
            'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest()})
        return prompt


class LongMemEvalQASystem(QASystem):
    def __init__(self, *, request, evidence_policy=None, **kwargs):
        super().__init__(**kwargs)
        self.answer_generator = LongMemEvalAnswerGenerator(self.llm_client, request, evidence_policy,
                                                         default_provider=self.default_provider)
