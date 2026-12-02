"""Answer with source windows, following explicit requests for graph expansion."""

import time
from .initial import initial_recall
from .answer import AnswerGenerator
from evinexus.infrastructure.neo4j_vector_search import Neo4jVectorSearch

ANSWER_MODULES = [
    "time_handling",
    "state_analysis",
    "opinion_sentiment",
    "inference_prediction",
    "detail_extraction",
    "factual_lookup",
]


class QASystem:
    def __init__(self, cache, client, graph, scopes, namespace, speakers):
        self.cache = cache
        self.namespace = namespace
        self.max_hops = 2
        self.graph = Neo4jVectorSearch(graph, namespace)
        self.scopes = scopes
        self.answer_generator = AnswerGenerator(client, default_provider=client.llm_config.provider)
        self.answer_generator.conversation_speakers = speakers

    def _refocus_fragment_windows(self, question, context, fields, stats):
        """Retry after an empty graph query only if the gap search exposes fresh text."""
        if not fields or not context["fragments"]:
            return False
        generator = self.answer_generator

        def locations(views):
            return {
                (view["id"], block["start"], block["part"])
                for view in views
                for block in view["blocks"]
            }

        before = locations(generator.context_fragment_views(question, context))
        focused = generator.context_fragment_views(
            question, {**context, "_fragment_missing_fields": fields}
        )
        if not generator.evidence_selector.last_stats.get("focused_blocks"):
            return False
        added = locations(focused) - before
        if not added:
            return False
        stats.setdefault("fragment_window_reselections", []).append(
            {"after_expansion": stats["expansion_calls"], "new_blocks": len(added)}
        )
        return True

    @staticmethod
    def _record_graph_query(
        stats,
        seeds,
        nodes,
        depth,
        seen,
        elapsed,
        neighbor_limit=50,
        neighbor_policy="capped",
        fragment_intermediate_blocked=False,
    ):
        stats["graph_expansion_trace"].append(
            {
                "call": stats["expansion_calls"],
                "query_depth": depth,
                "neighbor_limit": neighbor_limit,
                "neighbor_policy": neighbor_policy,
                "block_fragment_intermediate": fragment_intermediate_blocked,
                "seed_ids": list(seeds),
                "seen_before_ids": sorted(seen),
                "query_seconds": elapsed,
                "returned_nodes": [
                    {
                        "id": n["id"],
                        "layer": n.get("layer"),
                        "hops": n.get("hops"),
                        "is_seed": n["id"] in seeds,
                        "was_in_evidence": n["id"] in seen,
                    }
                    for n in nodes
                ],
            }
        )

    @staticmethod
    def _record_answer_call(stats, result):
        if "evidence_selection" in result:
            stats.setdefault("evidence_selection_trace", []).append(result["evidence_selection"])
        stats["llm_calls"] += 1
        stats["answer_llm_calls"] += 1
        stats["total_llm_calls"] += 1
        stats["fused_llm_calls"] += 1
        plan = result.get("retrieval", {})
        stats["retrieval_trace"].append(
            {
                "call": stats["fused_llm_calls"],
                "need_more_evidence": plan.get("need_more_evidence"),
                "expansion_seeds": list(plan.get("expansion_seeds", [])),
                "valid": plan.get("valid", False),
                "rejected_seed_count": plan.get("rejected_seed_count", 0),
                "remaining_expansions": plan.get("remaining_expansions"),
                "needs_repair": plan.get("needs_repair", False),
                "issues": list(plan.get("issues", [])),
                "repair": result.get("retrieval_repair", False),
                "executed_seeds": [],
                "answer": result.get("answer", ""),
                "coverage_valid": result.get("coverage", {}).get("valid", False),
            }
        )

    def answer_question(self, question):
        if self.cache.faiss_index is None or self.cache.faiss_index.ntotal == 0:
            raise ValueError(f"The memory {self.namespace} has an empty search index")
        started = time.perf_counter()
        vector = self.cache.get_query_embedding(question)
        recalled, recall_trace = initial_recall(self.cache, vector)
        _, scope_trace = self.scopes.route(question, vector)
        recall_trace["layer3"] = scope_trace
        nodes = [node for layer in ("layer0", "layer2") for node in recalled[layer]["all_nodes"]]
        stats = {
            "llm_calls": 0,
            "total_llm_calls": 0,
            "answer_llm_calls": 0,
            "fused_llm_calls": 0,
            "expansion_calls": 0,
            "expanded_nodes": 0,
            "retrieval_plan_repair_calls": 0,
            "retrieval_trace": [],
            "graph_expansion_trace": [],
            "initial_recall": recall_trace,
            "recalled_nodes": len(nodes),
            "max_expansion_rounds": self.max_hops,
            "phase_timing_seconds": {"initial_recall": time.perf_counter() - started},
        }
        edges = self.cache.cache.get("edges", {}).values()
        missing_fields = ()
        scope_evidence = None
        while True:
            visible = {n["id"] for n in nodes}
            fragments = list({n["id"]: n for n in nodes if n["layer"] == 0}.values())
            if scope_evidence is None:
                scope_evidence = self.scopes.evidence(
                    question, vector, self.answer_generator, fragments, scope_trace
                )
            context = {
                "edges": [
                    e for e in edges if e.get("source") in visible and e.get("target") in visible
                ],
                "fragments": fragments,
            }
            if scope_evidence:
                context["layer3"] = scope_evidence
            if missing_fields:
                context["_fragment_missing_fields"] = missing_fields
            for layer in sorted({n["layer"] for n in nodes if n["layer"] >= 1}):
                context[f"layer{layer}"] = [n for n in nodes if n["layer"] == layer]
            remaining = self.max_hops - stats["expansion_calls"]
            planning = {
                "allowed_seed_ids": list(dict.fromkeys(n["id"] for n in nodes)),
                "remaining_expansions": remaining,
            }
            context["_retrieval_plan"] = planning
            answer = self.answer_generator.generate(question, context, ANSWER_MODULES)
            self._record_answer_call(stats, answer)
            plan = answer["retrieval"]
            if plan["needs_repair"] and remaining and not stats["retrieval_plan_repair_calls"]:
                stats["retrieval_plan_repair_calls"] += 1
                planning["repair_feedback"] = {
                    "issues": plan["issues"],
                    "previous_answer": answer["answer"],
                    "previous_retrieval": plan,
                }
                answer = self.answer_generator.generate(question, context, ANSWER_MODULES)
                answer["retrieval_repair"] = True
                self._record_answer_call(stats, answer)
                plan = answer["retrieval"]
            seeds = [seed for seed in plan["expansion_seeds"] if seed in visible]
            if remaining and plan["needs_repair"]:
                reason = "inconsistent_retrieval_plan" if seeds else "no_valid_expansion_seeds"
                break
            if not plan["need_more_evidence"]:
                reason = "model_finished"
                break
            if not remaining:
                reason = "expansion_budget_exhausted"
                break
            if not seeds:
                reason = "no_valid_expansion_seeds"
                break
            stats["retrieval_trace"][-1]["executed_seeds"] = seeds
            missing_fields = tuple(answer["coverage"].get("missing_fields", ()))
            graph_started = time.perf_counter()
            first_round = stats["expansion_calls"] == 0
            limit = len(self.cache.cache["nodes"])
            reached = self.graph.expand_from_nodes(
                node_ids=seeds,
                max_hops=2,
                limit=limit,
                exclude_node_ids=list(visible),
                block_fragment_intermediate=first_round,
            )
            stats["expansion_calls"] += 1
            self._record_graph_query(
                stats,
                seeds,
                reached,
                2,
                visible,
                time.perf_counter() - graph_started,
                limit,
                "all_namespace",
                first_round,
            )
            fresh = {n["id"]: n for n in reached if n["id"] not in visible}
            if fresh:
                nodes.extend(n for n in fresh.values() if n["layer"] != 0)
                nodes.extend(n for n in fresh.values() if n["layer"] == 0)
                stats["expanded_nodes"] += len(fresh)
            elif not self._refocus_fragment_windows(question, context, missing_fields, stats):
                reason = "no_new_evidence"
                break

        stats["stop_reason"] = reason
        return {
            "question": question,
            "answer": answer["answer"],
            "reason": answer["reason"],
            "coverage": answer["coverage"],
            "retrieval": answer["retrieval"],
            "stats": stats,
        }
