"""
Answer Generator module

Generate answers based on recalled context and specialized modules
"""

import json
from pathlib import Path
import re
import hashlib
from typing import List, Dict, Any
from evinexus.infrastructure import LLMClient, parse_llm_json


class AnswerGenerator:
    """
    Combine base_answer prompt with specialized modules to generate the final answer
    """

    def __init__(
        self, llm_client: LLMClient, prompt_dir: str = None, default_provider: str = "openai"
    ):
        """
        Args:
            llm_client: LLM client
            prompt_dir: directory containing the packaged answer instructions
            default_provider: 默认LLM提供商 ("openai" 或 "deepseek")
        """
        self.llm_client = llm_client
        self.default_provider = default_provider
        from .evidence import SemanticEvidence

        self.fragment_view = "blocks"
        self.coverage = True
        self.source_ids = True
        self.time_grounding = True
        self.conversation_speakers = {}
        self.fragment_context_aware = True
        self.evidence_selector = SemanticEvidence({"user_role_bonus": 0, "max_fragments": 12})
        self.prompt_dir = Path(prompt_dir) if prompt_dir else Path(__file__).parent / "prompt"

    def generate(
        self, question: str, context: Dict[str, Any], selected_modules: List[str] = None
    ) -> Dict[str, str]:
        """
        Generate an answer
        """

        # 如果没有指定modules，默认为空列表
        if selected_modules is None:
            selected_modules = []

        # Build answer prompt
        prompt = self._build_answer_prompt(question, context, selected_modules)

        # One response can contain both the answer and the next retrieval action.
        fused = "_retrieval_plan" in context
        response = self.llm_client.call_llm(
            prompt,
            provider=self.default_provider,
            call_type="qa_fused_answer_decision" if fused else "qa_answer_generation",
        )

        # Parse result
        result = self._parse_answer_response(response)
        answer = result.get("answer", "No answer generated")
        coverage = (
            self.validate_coverage(result.get("coverage"), context, question)
            if self.coverage
            else None
        )
        retrieval = (
            self.validate_retrieval_plan(result.get("retrieval"), context, coverage, answer=answer)
            if fused
            else None
        )
        reason = result.get("reason", "No reasoning provided")

        return {
            "answer": answer,
            "reason": reason,
            "prompt_used": prompt,
            **(
                {
                    "evidence_selection": {
                        "selection": dict(self.evidence_selector.last_stats),
                        "speaker_mapping": dict(self.conversation_speakers),
                        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                        **(
                            {
                                "window_missing_fields": list(
                                    context.get("_fragment_missing_fields", ())
                                )
                            }
                            if self.fragment_context_aware
                            else {}
                        ),
                    }
                }
                if self.fragment_view == "blocks"
                else {}
            ),
            **({"coverage": coverage} if self.coverage else {}),
            **({"retrieval": retrieval} if fused else {}),
        }

    def _build_answer_prompt(
        self, question: str, context: Dict[str, Any], selected_modules: List[str]
    ) -> str:
        """
        Build the answer-generation prompt
        """
        # Load base_answer prompt
        base_prompt = self._load_prompt("base_answer.txt")

        # Load specialized modules
        specialized_prompts = []
        for module in selected_modules:
            module_prompt = self._load_prompt(f"modules/{module}.txt")
            if module_prompt:
                specialized_prompts.append(module_prompt)

        # Format context
        context_str = self._format_context(context, question=question)

        # Compose prompt
        specialized_section = "\n\n".join(specialized_prompts) if specialized_prompts else ""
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
            specialized_modules=specialized_section if specialized_section else "",
        )
        if self.fragment_view == "blocks" and self.conversation_speakers:
            full_prompt += (
                "\nThese records are a conversation between two human participants: "
                + json.dumps(self.conversation_speakers, ensure_ascii=False)
                + ". user/assistant are storage role labels for those people. Both participants report "
                "their own facts; associate each statement with its named speaker. "
                "Use full original evidence blocks for precise facts; quote their exact visible text.\n"
            )
        if self.time_grounding:
            full_prompt += """

TIME EVIDENCE:
- Distinguish the date an event happened from the conversation/session date.
- Resolve relative expressions against that fragment's session date, never a different session.
- Match the exact event, participant and requested period before selecting a date.
- Prefer explicit event dates; do not replace them with a newer but different event.
"""
        if self.fragment_context_aware:
            full_prompt += """

CONVERSATION CONTEXT:
- Resolve a reply's pronouns through the immediately surrounding turns. Check who spoke,
  who did the action or owned the object, and which occurrence is being discussed.
  Cite the preceding turn too when it establishes the referent.
- If a date or duration can be derived from a supported time anchor and elapsed time,
  show the short calculation in reason. Give an approximate date or range when the
  evidence supports only that precision. Use source dates for relative expressions.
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

        if "_retrieval_plan" in context:
            planning = context["_retrieval_plan"]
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
Choose expansion seeds from the displayed evidence. Cite verbatim visible answer
evidence only. Do not invent IDs. No separate decision model will be called.
"""
            full_prompt += "\nALLOWED EXPANSION SEED IDS: " + json.dumps(
                planning["allowed_seed_ids"]
            )
            full_prompt += "\nRemaining graph expansion calls: " + str(
                planning["remaining_expansions"]
            )
            if planning.get("repair_feedback"):
                full_prompt += (
                    "\nCORRECT YOUR PREVIOUS RETRIEVAL DECISION:\n"
                    + json.dumps(planning["repair_feedback"], ensure_ascii=False)
                    + "\nReturn a corrected combined answer, coverage and retrieval JSON. "
                    "When facts are still missing and budget remains, set need_more_evidence=true "
                    "and choose nonempty exact IDs from ALLOWED EXPANSION SEED IDS. "
                    "Use only the displayed answer evidence for factual claims."
                )
            if not planning["remaining_expansions"]:
                full_prompt += (
                    "\nThe retrieval budget is exhausted. Return the best supported answer now; "
                    "state limitations rather than guessing. Return expansion_seeds=[]."
                )
        full_prompt += self._load_prompt("granularity.txt")
        dates = [
            {
                key: value
                for key, value in {
                    "source_id": node["id"],
                    "event_date": node.get("absolute_time"),
                    "session_date": node.get("conversation_time"),
                    "relative_expression": node.get("relative_time"),
                }.items()
                if value
            }
            for node in context.get("layer2", [])
            if node.get("type") == "event"
            and (node.get("absolute_time") or node.get("relative_time"))
        ]
        full_prompt += self._load_prompt("time.txt") + json.dumps(dates, ensure_ascii=False)
        if context.get("layer3"):
            full_prompt += self._load_prompt("clusters.txt")
        return full_prompt + self._load_prompt("records.txt")

    @staticmethod
    def validate_retrieval_plan(value, context, coverage, answer=""):
        value = value if isinstance(value, dict) else {}
        suggested = value.get("expansion_seeds", [])
        allowed = set(context["_retrieval_plan"]["allowed_seed_ids"])
        seeds = []
        rejected = 0
        if isinstance(suggested, list):
            for seed in suggested:
                if not isinstance(seed, str) or seed not in allowed:
                    rejected += 1
                elif seed not in seeds and len(seeds) < 10:
                    seeds.append(seed)
        need_more = value.get("need_more_evidence")
        valid = isinstance(need_more, bool) and isinstance(suggested, list) and rejected == 0
        if not isinstance(need_more, bool):
            # A missing/malformed decision does not authorize graph expansion.
            # Coverage validation is diagnostic; it must not invent a request.
            need_more = False
        remaining = context["_retrieval_plan"].get("remaining_expansions", 0)
        issues = []
        # Only the model's own admission of missing facts requires correction.
        # An invalid citation alone does not authorize additional retrieval.
        missing_facts = (
            "insufficient information" in str(answer).lower()
            or "信息不足" in str(answer)
            or bool((coverage or {}).get("missing_fields"))
        )
        if remaining > 0:
            if missing_facts and not need_more:
                issues.append("missing_facts_but_retrieval_declined")
            if need_more and not seeds:
                issues.append("retrieval_requested_without_legal_seeds")
        return {
            "need_more_evidence": need_more,
            "expansion_seeds": seeds,
            "valid": valid and not issues,
            "rejected_seed_count": rejected,
            "remaining_expansions": remaining,
            "needs_repair": bool(issues),
            "issues": issues,
        }

    def validate_coverage(self, value, context, question):
        value = value if isinstance(value, dict) else {}
        sources = {}
        for key, nodes in context.items():
            if key.startswith("layer") and isinstance(nodes, list):
                for n in nodes:
                    sources[n.get("id")] = " ".join(
                        str(n.get(f, ""))
                        for f in (
                            "content",
                            "name",
                            "absolute_time",
                            "conversation_time",
                            "relative_time",
                        )
                    )
        fragments = context.get("fragments", [])
        for view in self.context_fragment_views(question, context):
            source = view["content"]
            original = next((f for f in fragments if f.get("id") == view["id"]), {})
            source += " " + str(
                original.get("conversation_time")
                or original.get("time")
                or original.get("session_time")
                or ""
            )
            sources[view["id"]] = source
        normalize = lambda s: " ".join(s.split()).casefold()
        valid = []
        for citation in (
            value.get("evidence", []) if isinstance(value.get("evidence"), list) else []
        ):
            if not isinstance(citation, dict):
                continue
            quote = citation.get("quote", "")
            source = (
                sources.get(citation.get("id")) if isinstance(citation.get("id"), str) else None
            )
            if (
                isinstance(quote, str)
                and len(quote.strip()) >= 3
                and source
                and normalize(quote) in normalize(source)
            ):
                valid.append(citation)
        missing = value.get("missing_fields", [])
        missing = (
            [str(x) for x in missing] if isinstance(missing, list) else ["Malformed missing_fields"]
        )
        status = value.get("status", "insufficient")
        return {
            "status": status,
            "missing_fields": missing,
            "evidence": valid,
            "valid": status == "supported" and not missing and bool(valid),
        }

    def context_fragment_views(self, question, context):
        fragments = context.get("fragments", [])
        if self.fragment_context_aware and context.get("_fragment_missing_fields"):
            return self.fragment_views(
                question, fragments, missing_fields=context["_fragment_missing_fields"]
            )
        return self.fragment_views(question, fragments)

    def fragment_views(self, question, fragments, *, missing_fields=()):
        """Select original speaker-labelled blocks for the current question."""
        named = []
        for fragment in fragments:
            content = re.sub(
                r"(?im)^\[(user|assistant)\]\[\]",
                lambda match: (
                    "["
                    + match.group(1)
                    + "]["
                    + self.conversation_speakers.get(match.group(1).lower(), "")
                    + "]"
                ),
                fragment.get("content", ""),
            )
            named.append({**fragment, "content": content})
        if missing_fields:
            return self.evidence_selector.select(question, named, missing_fields=missing_fields)
        return self.evidence_selector.select(question, named)

    def _format_context(self, context: Dict[str, Any], question: str = "") -> str:
        """
        Format context to string
        """
        sections = []

        # Layer1: Entities & Relationships
        layer1_nodes = context.get("layer1", [])
        if layer1_nodes:
            sections.append("### Entities and Relationships\n")
            for node in layer1_nodes:
                node_type = node.get("type", "unknown")
                node_id = node.get("id", "unknown")
                content = node.get("content", "")
                name = node.get("name", "")

                if name:
                    sections.append(f"- {node_id} ({node_type}): {name} - {content}\n")
                else:
                    sections.append(f"- {node_id} ({node_type}): {content}\n")

        # Layer2: Events/States/Context
        layer2_nodes = context.get("layer2", [])
        if layer2_nodes:
            sections.append("\n### Timeline Information\n")
            for node in layer2_nodes:
                node_type = node.get("type", "unknown").upper()
                content = node.get("content", "")
                absolute_time = node.get("absolute_time", "")
                conversation_time = node.get("conversation_time", "")
                relative_time = node.get("relative_time", "")
                participants = node.get("participants", [])
                location = node.get("location", "")

                # Build time info: 优先使用构建期已换算好的绝对时间
                time_parts = []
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
                participants_str = (
                    f" [participants: {', '.join(participants)}]" if participants else ""
                )

                # Location
                location_str = (
                    f" [location: {location}]" if location and location != "not specified" else ""
                )

                source_id = f"[{node.get('id')}] " if self.source_ids else ""
                sections.append(
                    f"- {source_id}{node_type}{time_str}{participants_str}{location_str}: {content}\n"
                )

        # Layer3: Patterns/Rules
        layer3_nodes = context.get("layer3", [])
        if layer3_nodes:
            sections.append("\n### Patterns and Rules\n")
            for node in layer3_nodes:
                node_type = node.get("type", "unknown").upper()
                content = node.get("content", "")
                source_id = f"[{node.get('id')}] " if self.source_ids else ""
                sections.append(f"- {source_id}{node_type}: {content}\n")

        # Edges
        edges = context.get("edges", [])
        if edges:
            sections.append("\n### Relationships\n")
            for edge in edges[:20]:  # show up to 20 edges
                source = edge.get("source", "unknown")
                target = edge.get("target", "unknown")
                content = edge.get("content", "")
                edge_type = edge.get("type", "relationship")

                if content:
                    sections.append(f"- {source} --[{edge_type}]--> {target}: {content}\n")
                else:
                    sections.append(f"- {source} --[{edge_type}]--> {target}\n")

        # Fragments
        fragments = context.get("fragments", [])
        if fragments and self.fragment_view == "blocks":
            sections.append(
                self.evidence_selector.format_views(
                    self.context_fragment_views(question, context), fragments
                )
            )
        return "".join(sections)

    def _load_prompt(self, filename: str) -> str:
        return (self.prompt_dir / filename).read_text(encoding="utf-8")

    def _parse_answer_response(self, response: str) -> Dict[str, str]:
        """
        Parse LLM answer response
        """
        default_result = {
            "answer": "Unable to generate answer",
            "reason": "Failed to parse LLM response",
        }

        result = parse_llm_json(
            response, expected_keys=["answer", "reason"], default=default_result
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
                    raise ValueError("Answer response contains a non-object JSON document")
                for key, value in part.items():
                    if key in merged and merged[key] != value:
                        raise ValueError(f"Answer response contains conflicting {key} fields")
                    merged[key] = value
            if not all(key in merged for key in ("answer", "reason")):
                raise ValueError("Answer response documents lack answer/reason fields")
            result = merged
        if not isinstance(result, dict):
            raise ValueError("Answer response must be a JSON object")
        # Providers can encode an enumeration/count as a JSON list/number even
        # when the prompt requests text. Preserve every value without another
        # model call; downstream sufficiency checks and Judge expect strings.
        for key in ("answer", "reason"):
            value = result.get(key, default_result[key])
            if value is None:
                result[key] = ""
            elif not isinstance(value, str):
                result[key] = json.dumps(value, ensure_ascii=False)
        return result
