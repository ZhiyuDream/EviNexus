"""
Answer Generator module

Generate answers based on recalled context and specialized modules
"""

import json
import os
import copy
import math
import re
import hashlib
from collections import Counter
from typing import List, Dict, Any
from core.infrastructure import LLMClient, parse_llm_json


class AnswerGenerator:
    """
    Combine base_answer prompt with specialized modules to generate the final answer
    """
    @staticmethod
    def trace_copy(value):
        if isinstance(value, dict):
            return {k: AnswerGenerator.trace_copy(v) for k, v in value.items() if k != 'embedding'}
        if isinstance(value, list):
            return [AnswerGenerator.trace_copy(v) for v in value]
        return copy.deepcopy(value)
    
    def __init__(self, llm_client: LLMClient, prompt_dir: str = None, default_provider: str = "openai",
                 fragment_view: str = None):
        """
        Args:
            llm_client: LLM client
            prompt_dir: prompt directory (defaults to core/search/prompt)
            default_provider: 默认LLM提供商 ("openai" 或 "deepseek")
        """
        self.llm_client = llm_client
        self.default_provider = default_provider
        self.fragment_view = fragment_view or os.getenv('QA_FRAGMENT_VIEW', 'prefix')
        self.coverage = os.getenv('QA_EVIDENCE_COVERAGE', 'false').lower() == 'true'
        self.source_ids = self.coverage or os.getenv('QA_SOURCE_IDS', 'false').lower() == 'true'
        self.time_grounding = os.getenv('QA_TIME_GROUNDING', 'false').lower() == 'true'
        self.conversation_speakers = {}
        if self.fragment_view not in ('prefix', 'window', 'rank_window', 'blocks'):
            raise ValueError(f'Unknown fragment view: {self.fragment_view}')
        if self.fragment_view == 'blocks':
            from .evidence import SemanticEvidence
            # LOCOMO has two human participants; neither record role is
            # privileged as factual evidence over the other participant.
            self.evidence_selector = SemanticEvidence({'user_role_bonus': 0,
                'max_fragments': int(os.getenv('QA_FRAGMENT_MAX_FRAGMENTS', '12'))},
                fragment_ranker=os.getenv('QA_FRAGMENT_RANKER', 'weighted_terms').lower())
        
        if prompt_dir is None:
            # Default prompt directory
            current_dir = os.path.dirname(os.path.abspath(__file__))
            self.prompt_dir = os.path.join(current_dir, 'prompt')
        else:
            self.prompt_dir = prompt_dir
    
    def try_answer(
        self,
        question: str,
        context: Dict[str, Any],
        selected_modules: List[str] = None
    ) -> Dict[str, str]:
        """
        Try to answer (used when can_answer_early=true)
        
        Args:
            question: Question text
            context: Context dictionary
            selected_modules: Pre-selected specialized modules (from expansion decision)
                            If None, uses default module
        """
        print(f"\n💬 Trying to answer...")
        
        # 使用传入的模块（来自扩展决策），不再进行路由
        if selected_modules is None:
            selected_modules = ['detail_extraction']
            print(f"  🎯 Using default modules: {selected_modules}")
        else:
            print(f"  🎯 Using selected modules: {selected_modules}")
        
        # 直接生成答案
        return self.generate(question, context, selected_modules)
    
    def generate(
        self,
        question: str,
        context: Dict[str, Any],
        selected_modules: List[str] = None
    ) -> Dict[str, str]:
        """
        Generate an answer
        """
        print(f"\n💬 Generating answer...")
        
        # 如果没有指定modules，默认为空列表
        if selected_modules is None:
            selected_modules = []
        
        # Build answer prompt
        prompt = self._build_answer_prompt(question, context, selected_modules)
        
        # One response can contain both the answer and the next retrieval action.
        fused = '_retrieval_plan' in context
        response = self.llm_client.call_llm(
            prompt, provider=self.default_provider,
            call_type="qa_fused_answer_decision" if fused else "qa_answer_generation")
        
        # Parse result
        result = self._parse_answer_response(response)
        answer = result.get('answer', 'No answer generated')
        coverage = self.validate_coverage(result.get('coverage'), context, question) if self.coverage else None
        retrieval = self.validate_retrieval_plan(result.get('retrieval'), context, coverage, answer=answer) if fused else None
        reason = result.get('reason', 'No reasoning provided')
        
        print(f"  ✅ Answer generation completed")
        print(f"  📝 Answer length: {len(answer)} chars")
        
        return {
            'answer': answer,
            'reason': reason,
            'prompt_used': prompt,
            **({'evidence_selection': {'selection': dict(self.evidence_selector.last_stats),
                'speaker_mapping': dict(self.conversation_speakers),
                'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest()}}
               if self.fragment_view == 'blocks' else {}),
            **({'coverage': coverage} if self.coverage else {}),
            **({'retrieval': retrieval} if fused else {}),
            **({'replay_context': {'context': self.trace_copy(context),
                                   'selected_modules': list(selected_modules), 'prompt': prompt}}
               if os.getenv('QA_CAPTURE_CONTEXT', 'false').lower() == 'true' else {})
        }
    
    def _build_answer_prompt(
        self,
        question: str,
        context: Dict[str, Any],
        selected_modules: List[str]
    ) -> str:
        """
        Build the answer-generation prompt
        """
        # Load base_answer prompt
        base_prompt = self._load_prompt('base_answer.txt')
        if self.time_grounding:
            base_prompt = base_prompt.replace(
                '- If no timestamps, use the highest node ID number (newer nodes have higher IDs)',
                '- Node ID numbers are not evidence of event dates')
            base_prompt = base_prompt.replace(
                '- Always prefer the most recent information when conflicts exist',
                '- Use recency for current-state questions; historical questions must match the requested event and time')
        
        # Load specialized modules
        specialized_prompts = []
        for module in selected_modules:
            module_prompt = self._load_prompt(f'modules/{module}.txt')
            if module_prompt:
                specialized_prompts.append(module_prompt)
        
        # Format context
        context_str = self._format_context(context, question=question)
        
        # Debug: show context chunk passed to LLM
        print(f"  🔍 Context passed to LLM:")
        print(f"    {context_str[:500]}...")
        
        # Compose prompt
        specialized_section = "\n\n".join(specialized_prompts) if specialized_prompts else ""
        if os.getenv('QA_COMPLETE_ANSWER', 'false').lower() == 'true':
            specialized_section += """

ANSWER COMPLETENESS AND PRECISION:
- For list or enumeration requests, inspect every recalled layer and fragment and collect every distinct directly supported item. Do not stop at the first relevant node or replace a list with a generic category.
- Preserve exact names, objects, actions, locations, ingredients and reasons. Concise means avoiding repetition, not omitting requested details.
- For direct fact and list questions, do not guess from similar events. If only partial information is supported, state the supported part and its limitation instead of substituting another event.
"""
        
        # Note: prompt may use {query} or {question}
        full_prompt = base_prompt.format(
            query=question,  # 兼容 {query}
            question=question,  # 兼容 {question}
            context=context_str,
            specialized_modules=specialized_section if specialized_section else ""
        )
        if self.fragment_view == 'blocks' and self.conversation_speakers:
            full_prompt += ('\nThese records are a conversation between two human participants: '
                + json.dumps(self.conversation_speakers, ensure_ascii=False)
                + '. user/assistant are storage role labels for those people. Both participants report '
                  'their own facts; associate each statement with its named speaker. '
                  'Use full original evidence blocks for precise facts; quote their exact visible text.\n')
        if self.time_grounding:
            full_prompt += """

TIME EVIDENCE:
- Distinguish the date an event happened from the conversation/session date.
- Resolve relative expressions against that fragment's session date, never a different session.
- Match the exact event, participant and requested period before selecting a date.
- Prefer explicit event dates; do not replace them with a newer but different event.
"""
        if self.coverage:
            full_prompt += """

EVIDENCE COVERAGE RESPONSE:
Return JSON with answer, reason, and coverage:
{"coverage":{"status":"supported|partial|insufficient","missing_fields":[],
"evidence":[{"id":"exact displayed source ID","quote":"short verbatim supporting quote"}]}}
The answer must still be concise. Include the answer and reason keys as usual.
For each requested detail or list item, locate direct supporting evidence. Cite only
displayed source IDs and verbatim text. Use partial when only some requested fields
are supported; identify the missing fields precisely. Never invent a quotation.
"""
        
        if '_retrieval_plan' in context:
            planning = context['_retrieval_plan']
            full_prompt += """

COMBINED ANSWER AND RETRIEVAL DECISION:
Use the answering modules above as appropriate for this question. In ONE JSON object,
return answer, reason, coverage, and this additional field:
"retrieval": {"need_more_evidence": true, "expansion_seeds": ["exact allowed node ID"]}
First give the best answer supported by the answer evidence, even if only partial.
Use "Insufficient information" only when no requested fact is supported.
Check all requested fields. If evidence is insufficient or ambiguous, identify the
missing fields in coverage, set need_more_evidence=true, and select up to 10 distinct
allowed seed IDs whose graph neighborhoods are most likely to supply those facts.
If all requested facts are supported, set need_more_evidence=false and expansion_seeds=[].
The navigation previews below are ONLY for choosing expansion seeds. Their text is
not answer evidence: do not answer or cite a source from a preview unless that fact
is also supported by a source in the answer evidence above. Cite verbatim visible
answer evidence only. Do not invent IDs. No separate decision model will be called.
"""
            full_prompt += '\nALLOWED EXPANSION SEED IDS: ' + json.dumps(planning['allowed_seed_ids'])
            full_prompt += '\nNEIGHBOR NAVIGATION PREVIEWS:\n' + planning['candidate_context']
            full_prompt += '\nSEMANTIC NAVIGATION PREVIEWS:\n' + planning['semantic_context']
            full_prompt += '\nRemaining graph expansion calls: ' + str(planning['remaining_expansions'])
            if planning.get('repair_feedback'):
                full_prompt += ('\nCORRECT YOUR PREVIOUS RETRIEVAL DECISION:\n' +
                    json.dumps(planning['repair_feedback'], ensure_ascii=False) +
                    '\nReturn a corrected combined answer, coverage and retrieval JSON. '
                    'When facts are still missing and budget remains, set need_more_evidence=true '
                    'and choose nonempty exact IDs from ALLOWED EXPANSION SEED IDS. '
                    'Use only the displayed answer evidence for factual claims.')
            if not planning['remaining_expansions']:
                full_prompt += ('\nThe retrieval budget is exhausted. Return the best supported answer now; '
                                'state limitations rather than guessing. Return expansion_seeds=[].')
        return full_prompt

    @staticmethod
    def validate_retrieval_plan(value, context, coverage, answer=''):
        value = value if isinstance(value, dict) else {}
        suggested = value.get('expansion_seeds', [])
        allowed = set(context['_retrieval_plan']['allowed_seed_ids'])
        seeds = []
        rejected = 0
        if isinstance(suggested, list):
            for seed in suggested:
                if not isinstance(seed, str) or seed not in allowed:
                    rejected += 1
                elif seed not in seeds and len(seeds) < 10:
                    seeds.append(seed)
        need_more = value.get('need_more_evidence')
        valid = isinstance(need_more, bool) and isinstance(suggested, list) and rejected == 0
        if not isinstance(need_more, bool):
            # A missing/malformed decision does not authorize graph expansion.
            # Coverage validation is diagnostic; it must not invent a request.
            need_more = False
        remaining = context['_retrieval_plan'].get('remaining_expansions', 0)
        issues = []
        # Only the model's own admission of missing facts requires correction.
        # An invalid citation alone does not authorize additional retrieval.
        missing_facts = ('insufficient information' in str(answer).lower() or
                         '信息不足' in str(answer) or bool((coverage or {}).get('missing_fields')))
        if remaining > 0:
            if missing_facts and not need_more:
                issues.append('missing_facts_but_retrieval_declined')
            if need_more and not seeds:
                issues.append('retrieval_requested_without_legal_seeds')
        return {'need_more_evidence': need_more, 'expansion_seeds': seeds,
                'valid': valid and not issues, 'rejected_seed_count': rejected,
                'remaining_expansions': remaining, 'needs_repair': bool(issues), 'issues': issues}

    def validate_coverage(self, value, context, question):
        value = value if isinstance(value, dict) else {}
        sources = {}
        for key, nodes in context.items():
            if key.startswith('layer') and isinstance(nodes, list):
                for n in nodes:
                    sources[n.get('id')] = ' '.join(str(n.get(f, '')) for f in
                        ('content', 'name', 'absolute_time', 'conversation_time', 'relative_time'))
        fragments = context.get('fragments', [])
        for view in self.fragment_views(question, fragments):
            source = view['content']
            if os.getenv('QA_FRAGMENT_SOURCE_TIME', 'false').lower() == 'true':
                original = next((f for f in fragments if f.get('id') == view['id']), {})
                source += ' ' + str(original.get('conversation_time') or original.get('time') or original.get('session_time') or '')
            sources[view['id']] = source
        normalize = lambda s: ' '.join(s.split()).casefold()
        valid = []
        for citation in value.get('evidence', []) if isinstance(value.get('evidence'), list) else []:
            if not isinstance(citation, dict):
                continue
            quote = citation.get('quote', '')
            source = sources.get(citation.get('id')) if isinstance(citation.get('id'), str) else None
            if isinstance(quote, str) and len(quote.strip()) >= 3 and source and normalize(quote) in normalize(source):
                valid.append(citation)
        missing = value.get('missing_fields', [])
        missing = [str(x) for x in missing] if isinstance(missing, list) else ['Malformed missing_fields']
        status = value.get('status', 'insufficient')
        return {'status': status, 'missing_fields': missing, 'evidence': valid,
                'valid': status == 'supported' and not missing and bool(valid)}
    
    @staticmethod
    def _query_terms(text):
        stop = set('a an the what which who when where why how did does do is are was were '
                   'has have had of to in on at for from with and or as by it its this that '
                   'these those their his her they them he she you your i my s kind type'.split())
        def stem(term):
            if len(term) > 5 and term.endswith('ing'):
                return term[:-3]
            if len(term) > 4 and term.endswith('ed'):
                return term[:-2]
            if len(term) > 4 and term.endswith('s'):
                return term[:-1]
            return term
        return [stem(t) for t in re.findall(r'[^\W_]+', text.casefold()) if t not in stop]

    def fragment_views(self, question, fragments):
        """Extractive views, bounded by the original first-three prefix budget.

        window keeps the same three fragments; rank_window additionally chooses
        among already retrieved fragments. Neither performs extra retrieval.
        """
        if self.fragment_view == 'blocks':
            # Restore speaker labels in old immutable caches using only the
            # dataset's participant metadata, never gold/evidence annotations.
            named = []
            for fragment in fragments:
                content = re.sub(r'(?im)^\[(user|assistant)\]\[\]',
                    lambda match: '[' + match.group(1) + '][' + self.conversation_speakers.get(match.group(1).lower(), '') + ']',
                    fragment.get('content', ''))
                named.append({**fragment, 'content': content})
            return self.evidence_selector.select(question, named)
        budget = sum(min(300, len(f.get('content', ''))) for f in fragments[:3])
        if self.fragment_view == 'prefix':
            return [{'id': f.get('id', 'unknown'), 'content': f.get('content', '')[:300],
                     'start': 0, 'end': min(300, len(f.get('content', '')))} for f in fragments[:3]]
        query = set(self._query_terms(question))
        pool = fragments[:3] if self.fragment_view == 'window' else fragments
        candidates = []
        for i, fragment in enumerate(pool):
            text = fragment.get('content', '')
            starts = {0}
            if query and len(text) > 300:
                for match in re.finditer(r'[^\W_]+', text):
                    if set(self._query_terms(match.group())) & query:
                        starts.add(max(0, min(len(text) - 300, match.start() - 100)))
            for start in sorted(starts):
                snippet = text[start:start + 300]
                candidates.append((i, start, snippet, Counter(self._query_terms(snippet))))
        df = Counter()
        for _, _, _, terms in candidates:
            df.update(query & terms.keys())
        weights = {t: math.log(1 + len(candidates) / (1 + df[t])) for t in query}
        best = {}
        for i, start, snippet, terms in candidates:
            # Favor coverage over repeated names, and keep matching facts away
            # from the character boundary so their objects are not cut off.
            centrality = {}
            for match in re.finditer(r'[^\W_]+', snippet):
                for term in set(self._query_terms(match.group())) & query:
                    center = (match.start() + match.end()) / 2
                    value = 1 - abs(center - len(snippet) / 2) / max(1, len(snippet) / 2)
                    centrality[term] = max(centrality.get(term, 0), value)
            score = sum(weights[t] * (1 + 0.05 * centrality.get(t, 0)) for t in sorted(query & terms.keys()))
            if i not in best or score > best[i][0]:
                best[i] = (score, start, snippet)
        order = list(best)
        if self.fragment_view == 'rank_window':
            order.sort(key=lambda i: (-best[i][0], i))
        views = []
        for i in order[:3]:
            score, start, snippet = best[i]
            snippet = snippet[:min(300, budget)]
            budget -= len(snippet)
            views.append({'id': pool[i].get('id', 'unknown'), 'content': snippet,
                          'start': start, 'end': start + len(snippet), 'score': score})
        return views

    def _format_context(self, context: Dict[str, Any], question: str = '') -> str:
        """
        Format context to string
        """
        sections = []
        
        # Layer1: Entities & Relationships
        layer1_nodes = context.get('layer1', [])
        if layer1_nodes:
            sections.append("### Entities and Relationships\n")
            for node in layer1_nodes:
                node_type = node.get('type', 'unknown')
                node_id = node.get('id', 'unknown')
                content = node.get('content', '')
                name = node.get('name', '')
                
                if name:
                    sections.append(f"- {node_id} ({node_type}): {name} - {content}\n")
                else:
                    sections.append(f"- {node_id} ({node_type}): {content}\n")
        
        # Layer2: Events/States/Context
        layer2_nodes = context.get('layer2', [])
        if layer2_nodes:
            sections.append("\n### Timeline Information\n")
            for node in layer2_nodes:
                node_type = node.get('type', 'unknown').upper()
                content = node.get('content', '')
                absolute_time = node.get('absolute_time', '')
                conversation_time = node.get('conversation_time', '')
                relative_time = node.get('relative_time', '')
                participants = node.get('participants', [])
                location = node.get('location', '')

                # Build time info: 优先使用构建期已换算好的绝对时间
                time_parts = []
                if os.environ.get("LEGACY_TIME_RENDER"):
                    # 受控实验：旧版渲染（conversation_time 优先，忽略 absolute_time）
                    if conversation_time:
                        time_parts.append(f"time: {conversation_time}")
                    if relative_time:
                        time_parts.append(f"relative: {relative_time}")
                else:
                    if absolute_time:
                        time_parts.append(f"time: {absolute_time}")
                        # 同时保留session时间，让模型可交叉验证换算结果
                        if conversation_time:
                            time_parts.append(f"session: {conversation_time}")
                    elif conversation_time:
                        time_parts.append(f"time: {conversation_time}")
                    if relative_time and relative_time != absolute_time:
                        time_parts.append(f"relative: {relative_time}")
                
                time_str = f" ({', '.join(time_parts)})" if time_parts else ""
                
                # Participants
                participants_str = f" [participants: {', '.join(participants)}]" if participants else ""
                
                # Location
                location_str = f" [location: {location}]" if location and location != "not specified" else ""
                
                source_id = f"[{node.get('id')}] " if self.source_ids else ''
                sections.append(f"- {source_id}{node_type}{time_str}{participants_str}{location_str}: {content}\n")
        
        # Layer3: Patterns/Rules
        layer3_nodes = context.get('layer3', [])
        if layer3_nodes:
            sections.append("\n### Patterns and Rules\n")
            for node in layer3_nodes:
                node_type = node.get('type', 'unknown').upper()
                content = node.get('content', '')
                source_id = f"[{node.get('id')}] " if self.source_ids else ''
                sections.append(f"- {source_id}{node_type}: {content}\n")

        # Layer>=4: 递归高层抽象节点（动态key：layer4, layer5, ...）
        for key in sorted(context.keys()):
            if not (key.startswith('layer') and key[5:].isdigit()):
                continue
            layer_num = int(key[5:])
            if layer_num < 4:
                continue
            higher_nodes = context.get(key, [])
            if not higher_nodes:
                continue
            sections.append(f"\n### High-level Abstractions (Layer {layer_num})\n")
            for node in higher_nodes:
                content = node.get('content', '')
                themes = node.get('themes', [])
                significance = node.get('significance', '')
                themes_str = f" [themes: {', '.join(str(t) for t in themes)}]" if themes else ""
                sig_str = f" (significance: {significance})" if significance else ""
                source_id = f"[{node.get('id')}] " if self.source_ids else ''
                kind = node.get('type', 'abstraction')
                kind_str = f"{kind.upper()} " if kind != 'abstraction' else ''
                person_str = f"[person: {node['person']}] " if node.get('person') else ''
                sections.append(f"- {source_id}{kind_str}{person_str}{content}{themes_str}{sig_str}\n")
        
        # Edges
        edges = context.get('edges', [])
        if edges:
            sections.append("\n### Relationships\n")
            for edge in edges[:20]:  # show up to 20 edges
                source = edge.get('source', 'unknown')
                target = edge.get('target', 'unknown')
                content = edge.get('content', '')
                edge_type = edge.get('type', 'relationship')
                
                if content:
                    sections.append(f"- {source} --[{edge_type}]--> {target}: {content}\n")
                else:
                    sections.append(f"- {source} --[{edge_type}]--> {target}\n")
        
        # Fragments
        fragments = context.get('fragments', [])
        if fragments and self.fragment_view == 'blocks':
            sections.append(self.evidence_selector.format_views(self.fragment_views(question, fragments), fragments))
        elif fragments:
            sections.append("\n### Original Conversations\n")
            for frag in self.fragment_views(question, fragments):
                frag_id = frag['id']
                content = frag['content']
                session = ''
                if os.getenv('QA_FRAGMENT_SOURCE_TIME', 'false').lower() == 'true':
                    original = next((f for f in fragments if f.get('id') == frag_id), {})
                    date = original.get('conversation_time') or original.get('time') or original.get('session_time')
                    if date:
                        session = f" [session: {date}]"
                sections.append(f"- {frag_id}{session}: {content}...\n")
        
        return "".join(sections)
    
    def _load_prompt(self, filename: str) -> str:
        """
        Load prompt file; return '' if missing
        """
        filepath = os.path.join(self.prompt_dir, filename)
        
        if not os.path.exists(filepath):
            print(f"  ⚠️  Prompt file not found: {filepath}")
            return ""
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            print(f"  ⚠️  Failed to read prompt file {filepath}: {e}")
            return ""
    
    def _parse_answer_response(self, response: str) -> Dict[str, str]:
        """
        Parse LLM answer response
        """
        default_result = {
            'answer': 'Unable to generate answer',
            'reason': 'Failed to parse LLM response'
        }
        
        result = parse_llm_json(
            response,
            expected_keys=['answer', 'reason'],
            default=default_result
        )
        
        if result is None:
            return default_result

        # Some providers emit the answer and coverage as separate JSON objects.
        # json_repair represents those documents as a list; combine only fields
        # that agree, never choose between competing candidate answers.
        if isinstance(result, list):
            merged = {}
            for part in result:
                if not isinstance(part, dict):
                    raise ValueError('Answer response contains a non-object JSON document')
                for key, value in part.items():
                    if key in merged and merged[key] != value:
                        raise ValueError(f'Answer response contains conflicting {key} fields')
                    merged[key] = value
            if not all(key in merged for key in ('answer', 'reason')):
                raise ValueError('Answer response documents lack answer/reason fields')
            result = merged
        if not isinstance(result, dict):
            raise ValueError('Answer response must be a JSON object')
        # Providers can encode an enumeration/count as a JSON list/number even
        # when the prompt requests text. Preserve every value without another
        # model call; downstream sufficiency checks and Judge expect strings.
        for key in ('answer', 'reason'):
            value = result.get(key, default_result[key])
            if value is None:
                result[key] = ''
            elif not isinstance(value, str):
                result[key] = json.dumps(value, ensure_ascii=False)
        return result

