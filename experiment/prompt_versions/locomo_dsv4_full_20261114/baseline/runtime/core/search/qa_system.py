"""
QA System main class

Coordinates recall, expansion, routing, and answer generation
"""

import os
import copy
import math
import time
import numpy as np
from typing import Dict, Any, List, Optional
from core.infrastructure import LLMClient, UnifiedCache, parse_llm_json
from .recall import SearchRecall
from .expansion import GraphExpansion
from .router import QuestionRouter
from .answer import AnswerGenerator

ANSWER_MODULES = ['time_handling', 'state_analysis', 'opinion_sentiment',
                  'inference_prediction', 'detail_extraction', 'factual_lookup']


def _sorted_layer_keys(d):
    """返回字典中 layerN 键按层数排序后的列表（layer0, layer1, layer2, ...）"""
    keys = [k for k in d if k.startswith('layer') and k[5:].isdigit()]
    return sorted(keys, key=lambda k: int(k[5:]))


_EXPANDED_CROSS_ENCODERS = {}


def _rank_expanded_nodes(nodes, cache, query_embedding, limit, question=None, reranker_model=''):
    if reranker_model and question:
        # cross-encoder重排：(query, node_text)逐对打分，比双塔向量相似更准
        model = _EXPANDED_CROSS_ENCODERS.get(reranker_model)
        if model is None:
            from sentence_transformers import CrossEncoder
            model = CrossEncoder(reranker_model,
                device=os.getenv('RERANKER_DEVICE', 'cpu'))
            _EXPANDED_CROSS_ENCODERS[reranker_model] = model
        from experiment.qa_recall_policy import rerank_text
        texts = [rerank_text(node) for node in nodes]
        scores = model.predict([[question, text] for text in texts],
                               batch_size=32, show_progress_bar=False)
        ranked = sorted(zip(nodes, scores), key=lambda item: -float(item[1]))
        return [node for node, _ in ranked[:limit]]

    def similarity(node):
        cached = cache.cache['nodes'].get(node.get('id'), {})
        idx = cached.get('embedding_idx', -1)
        if idx < 0 or idx >= len(cache.embeddings):
            return -1.0
        embedding = cache.embeddings[idx]
        denominator = np.linalg.norm(query_embedding) * np.linalg.norm(embedding)
        return float(np.dot(query_embedding, embedding) / (denominator + 1e-12))
    return sorted(nodes, key=similarity, reverse=True)[:limit]


def _apply_initial_recall_budget(recalled, scale, base_limits):
    """Limit evidence seeds after the unchanged vector candidate search."""
    if not 0 < scale <= 1:
        raise ValueError('QA_INITIAL_RECALL_SCALE must be in (0, 1]')
    keys = _sorted_layer_keys(recalled)
    baseline = {key: base_limits.get(int(key[5:]), base_limits['higher']) for key in keys}
    limits = {key: math.floor(limit * scale) for key, limit in baseline.items()}
    total = math.floor(sum(baseline.values()) * scale + 0.5)
    # Largest remainders; lower layers break ties deterministically.
    order = sorted(keys, key=lambda key: (-(baseline[key] * scale - limits[key]), int(key[5:])))
    for key in order[:total - sum(limits.values())]:
        limits[key] += 1
    result = dict(recalled) if scale < 1 else recalled
    before, after = {}, {}
    for key in keys:
        data = recalled[key]
        nodes = data.get('all_nodes', []) if isinstance(data, dict) else data
        retained = nodes[:limits[key]] if scale < 1 else nodes
        before[key] = [n['id'] for n in nodes]
        after[key] = [n['id'] for n in retained]
        if scale < 1:
            if isinstance(data, dict):
                ids = set(after[key])
                reduced = {**data, 'all_nodes': retained}
                for field in ('initial_nodes', 'expanded_nodes'):
                    if field in data:
                        reduced[field] = [n for n in data[field] if n['id'] in ids]
                if 'total_nodes' in data:
                    reduced['total_nodes'] = len(retained)
                result[key] = reduced
            else:
                result[key] = retained
    return result, {'scale': scale, 'baseline_limits': baseline, 'limits': limits,
        'candidate_ids_by_layer': before, 'retained_ids_by_layer': after,
        'candidate_nodes': sum(map(len, before.values())), 'retained_nodes': sum(map(len, after.values())),
        'candidate_pool_policy': 'unchanged_baseline_vector_search'}


class QASystem:
    """
    End-to-end QA pipeline:
    1. Initial recall (FAISS)
    2. Intelligent expansion (LLM decision + graph traversal)
    3. Question routing (LLM)
    4. Answer generation (LLM)
    """
    
    def __init__(
        self,
        cache: UnifiedCache,
        storage,
        llm_client: LLMClient,
        namespace: str,
        max_hops: int = 2,
        use_hybrid_search: bool = False,
        neo4j_client = None,
        default_provider: str = "openai"
    ):
        """
        Args:
            cache: UnifiedCache (embeddings + FAISS indexes)
            storage: Storage instance
            llm_client: LLM client
            namespace: Namespace
            max_hops: Maximum number of expansion rounds (not the radius of a graph query)
            use_hybrid_search: 是否使用混合检索（FAISS + Neo4j）
            neo4j_client: Neo4j 客户端（如果使用混合检索）
            default_provider: 默认LLM提供商 ("openai" 或 "deepseek")
        """
        self.cache = cache
        self.storage = storage
        self.llm_client = llm_client
        self.namespace = namespace
        self.max_hops = max_hops
        self.use_hybrid_search = use_hybrid_search
        self.default_provider = default_provider
        
        # Initialize submodules
        if use_hybrid_search and neo4j_client:
            # 使用混合检索
            from .neo4j_hybrid_recall import Neo4jHybridRecall
            self.recall = Neo4jHybridRecall(cache, neo4j_client, namespace)
            self.hybrid_recall = self.recall  # 保存引用以便访问混合检索功能
            # 扩展仍然使用原有的 GraphExpansion（基于 UnifiedCache）
            self.expansion = GraphExpansion(storage, cache)
        else:
            # 使用原有检索
            self.recall = SearchRecall(cache, storage)
            self.expansion = GraphExpansion(storage, cache)
        
        self.router = QuestionRouter(llm_client, default_provider=default_provider)
        self.answer_generator = AnswerGenerator(llm_client, default_provider=default_provider)

    def _context_fragments(self, current_nodes, stats=None):
        if os.getenv('QA_DISABLE_FRAGMENTS', 'false').lower() == 'true':
            return []
        if os.getenv('QA_AUTO_SOURCE_FRAGMENTS', 'false').lower() != 'true':
            # Fragment evidence must itself have entered the retrieved node set.
            # Recalling an entity/event does not authorize fetching its sources.
            return list({n['id']: n for n in current_nodes if n.get('layer') == 0}.values())
        if stats is not None:
            stats['source_fragment_lookup_calls'] = stats.get('source_fragment_lookup_calls', 0) + 1
        fragments = self.recall.get_fragments_by_nodes([n['id'] for n in current_nodes])
        if (os.getenv('QA_INCLUDE_SEED_FRAGMENTS', 'false').lower() == 'true'
                or os.getenv('QA_GAP_FRAGMENT_FALLBACK', 'false').lower() == 'true'):
            seen = {f['id'] for f in fragments}
            fragments = list(fragments)
            for node in current_nodes:
                if node.get('layer') == 0 and node.get('id') not in seen:
                    fragments.append(node)
                    seen.add(node['id'])
        return fragments

    def _answer_evidence_nodes(self, question, current_nodes, stats):
        budget = stats['expanded_node_token_budget']
        if not budget or not stats['expansion_calls']:
            return current_nodes
        if not hasattr(self.answer_generator, 'evidence_selector'):
            raise ValueError('Structured evidence windows require the existing block selector')
        started = time.perf_counter()
        pinned = {nid for ids in stats['initial_recall']['retained_ids_by_layer'].values() for nid in ids}
        structured = [n for n in current_nodes if n.get('layer', 0) >= 1]
        def render_nodes(nodes):
            context = {f'layer{layer}': [n for n in nodes if n['layer'] == layer]
                for layer in sorted({n['layer'] for n in nodes})}
            return self.answer_generator._format_context(context, question=question)
        selected, trace = self.answer_generator.evidence_selector.select_nodes(
            question, structured, pinned, budget, render_nodes)
        trace.update(after_expansion_calls=stats['expansion_calls'], selection_seconds=time.perf_counter() - started)
        stats['node_window_trace'].append(trace)
        visible = {n['id'] for n in selected}
        # All graph-reached Fragments still enter their existing independent block selector.
        return [n for n in current_nodes if n.get('layer') == 0 or n['id'] in visible]

    @staticmethod
    def _record_context_stats(stats, current_nodes, fragments):
        """Keep an auditable account of the evidence supplied to the answerer."""
        layers = {}
        for node in current_nodes:
            layer = node.get('layer', 0)
            layers[str(layer)] = layers.get(str(layer), 0) + 1
        stats['evidence_nodes_by_layer'] = layers
        stats['fragment_context_count'] = len(fragments)
        retrieved_ids = sorted({n['id'] for n in current_nodes if n.get('layer') == 0})
        context_ids = sorted({f['id'] for f in fragments})
        stats.setdefault('fragment_access_trace', []).append({
            'retrieved_fragment_ids': retrieved_ids, 'context_fragment_ids': context_ids})
        if (stats.get('fragment_access_policy') == 'retrieved_only'
                and context_ids != retrieved_ids):
            raise RuntimeError('Fragment context contains an unretrieved source')
        max_layer = int(os.getenv('QA_MAX_LAYER', '0'))
        if max_layer > 0 and any(int(layer) > max_layer for layer in layers):
            raise RuntimeError('QA ablation leaked evidence above the permitted layer')
        if os.getenv('QA_DISABLE_FRAGMENTS', 'false').lower() == 'true' and (layers.get('0') or fragments):
            raise RuntimeError('QA ablation leaked Fragment evidence')

    def _fused_retrieval_context(self, current_nodes, candidates, semantic_candidates, remaining):
        return {'allowed_seed_ids': list(dict.fromkeys(
                    n['id'] for n in current_nodes + semantic_candidates if isinstance(n.get('id'), str))),
                'candidate_context': self._format_nodes_for_prompt(candidates, max_nodes=30),
                'semantic_context': self._format_nodes_for_prompt(semantic_candidates, max_nodes=30),
                'remaining_expansions': max(0, remaining)}

    @staticmethod
    def _record_graph_query(stats, seeds, nodes, depth, seen, elapsed, neighbor_limit=50,
                            neighbor_policy='capped', fragment_intermediate_blocked=False):
        stats['graph_expansion_trace'].append({
            'call': stats['expansion_calls'], 'query_depth': depth, 'neighbor_limit': neighbor_limit,
            'neighbor_policy': neighbor_policy, 'block_fragment_intermediate': fragment_intermediate_blocked,
            'seed_ids': list(seeds), 'seen_before_ids': sorted(seen),
            'query_seconds': elapsed,
            'returned_nodes': [{'id': n['id'], 'layer': n.get('layer'), 'hops': n.get('hops'),
                'is_seed': n['id'] in seeds, 'was_in_evidence': n['id'] in seen} for n in nodes]})

    @staticmethod
    def _record_answer_call(stats, result, fused):
        if 'evidence_selection' in result:
            stats.setdefault('evidence_selection_trace', []).append(result['evidence_selection'])
        stats['llm_calls'] += 1  # Historical field counts answer generation only.
        stats['answer_llm_calls'] += 1
        stats['total_llm_calls'] += 1
        if fused:
            stats['fused_llm_calls'] += 1
            plan = result.get('retrieval', {})
            stats['retrieval_trace'].append({'call': stats['fused_llm_calls'],
                'need_more_evidence': plan.get('need_more_evidence'),
                'expansion_seeds': list(plan.get('expansion_seeds', [])),
                'valid': plan.get('valid', False),
                'rejected_seed_count': plan.get('rejected_seed_count', 0),
                'remaining_expansions': plan.get('remaining_expansions'),
                'needs_repair': plan.get('needs_repair', False),
                'issues': list(plan.get('issues', [])),
                'repair': result.get('retrieval_repair', False),
                'executed_seeds': [],
                'answer': result.get('answer', ''),
                'coverage_valid': result.get('coverage', {}).get('valid', False)})
    
    def answer_question(self, question: str, initial_state=None) -> Dict[str, Any]:
        """
        Answer a question via full pipeline.
        Flow: Recall → Decide → Try answer → (Return or Expand) → Loop
        """
        disable_support_edges = os.getenv(
            'QA_DISABLE_ABSTRACTION_SUPPORT_EDGES', 'false').lower() == 'true'
        disable_expansion = os.getenv('QA_DISABLE_EXPANSION', 'false').lower() == 'true'
        fused = os.getenv('QA_FUSED_ANSWER_DECISION', 'false').lower() == 'true'
        repair_plans = os.getenv('QA_REPAIR_RETRIEVAL_PLAN', 'true').lower() == 'true'
        disable_fragments = os.getenv('QA_DISABLE_FRAGMENTS', 'false').lower() == 'true'
        expanded_fragment_top_k = int(os.getenv('QA_EXPANDED_FRAGMENT_TOP_K', '0'))
        graph_depth = int(os.getenv('QA_GRAPH_EXPANSION_DEPTH', '2'))
        graph_limit = int(os.getenv('QA_GRAPH_EXPANSION_LIMIT', '50'))
        node_budget = int(os.getenv('QA_EXPANDED_NODE_TOKEN_BUDGET', '0'))
        if graph_limit < 0 or node_budget < 0:
            raise ValueError('Graph expansion limit and structured-node token budget must be nonnegative')
        if not graph_limit and not self.use_hybrid_search:
            raise ValueError('All-neighbor retrieval requires the Neo4j backend')
        if graph_depth not in (1, 2, 3, 4):
            raise ValueError('QA_GRAPH_EXPANSION_DEPTH must be 1, 2, 3 or 4')
        if graph_depth != 2 and not self.use_hybrid_search:
            raise ValueError('Non-default graph depth requires the Neo4j expansion backend')
        if expanded_fragment_top_k < 0:
            raise ValueError('QA_EXPANDED_FRAGMENT_TOP_K must be nonnegative; 0 uses the window budget')
        layer0_top_k = 0 if disable_fragments else int(os.getenv('QA_LAYER0_TOP_K', '2'))
        initial_scale = float(os.getenv('QA_INITIAL_RECALL_SCALE', '1'))
        if not 0 < initial_scale <= 1:
            raise ValueError('QA_INITIAL_RECALL_SCALE must be in (0, 1]')
        if initial_state and initial_scale != 1:
            raise ValueError('Reduced initial recall requires fresh retrieval; initial-state replay is unsupported')
        print(f"\n{'='*60}")
        print(f"❓ Question: {question}")
        print(f"{'='*60}")
        
        stats = {
            'llm_calls': 0,
            'total_llm_calls': 0,
            'decision_llm_calls': 0,
            'answer_llm_calls': 0,
            'fused_llm_calls': 0,
            'retrieval_plan_repair_calls': 0,
            'recalled_nodes': 0,
            'expanded_nodes': 0,
            'expansion_calls': 0,
            'graph_expansion_depth': graph_depth,
            'graph_expansion_limit': graph_limit,
            'expanded_node_token_budget': node_budget,
            'node_window_trace': [],
            'max_expansion_rounds': self.max_hops,
            'graph_expansion_trace': [],
            'source_fragment_lookup_calls': 0,
            'expanded_fragment_top_k': expanded_fragment_top_k,
            'expanded_fragment_trace': [],
            'fragment_access_policy': ('automatic_sources' if
                os.getenv('QA_AUTO_SOURCE_FRAGMENTS', 'false').lower() == 'true'
                else 'retrieved_only'),
            'hops': 0
        }
        expansion_calls = 0
        last_fused_result = None
        last_answered_expanded_nodes = None
        if fused:
            stats['retrieval_trace'] = []
            stats['expansion_policy'] = 'explicit_model_request'
        gap_fallback = os.getenv('QA_GAP_FRAGMENT_FALLBACK', 'false').lower() == 'true'
        
        # Stage 1: Initial recall
        initial_started = time.perf_counter()
        print(f"\n📍 Stage 1: Initial recall")
        
        # 检查 cache 是否为空
        if self.cache.faiss_index is None or self.cache.faiss_index.ntotal == 0:
            print(f"⚠️  警告: FAISS索引为空 (namespace: {self.namespace})")
            print(f"   💡 提示: 请确保已使用正确的 namespace 调用 build_memory()")
            print(f"   💡 如果数据在其他 namespace，请在调用 ask_question() 时指定正确的 namespace 参数")
            return {
                'question': question,
                'answer': '抱歉，无法找到相关记忆。请检查是否使用了正确的 namespace，或先调用 build_memory() 构建记忆。',
                'reason': f'FAISS索引为空 (namespace: {self.namespace})',
                'stats': stats
            }
        
        if self.use_hybrid_search and hasattr(self.recall, 'multi_layer_recall_with_expansion'):
            # 使用混合检索（FAISS + Neo4j 图扩展）
            print(f"  🔍 使用混合检索模式（FAISS + Neo4j）")
            recalled = copy.deepcopy(initial_state['recalled']) if initial_state else self.recall.multi_layer_recall_with_expansion(
                question,
                layer0_top_k=layer0_top_k,
                layer1_top_k=10,
                layer2_top_k=int(os.getenv('QA_LAYER2_TOP_K', '20')),
                layer3_top_k=5,
                max_hops=0,  # 初始召回纯向量，不带图扩展
                expand_limit=0
            )
        else:
            # 使用原有检索（包括Layer0）
            recalled = copy.deepcopy(initial_state['recalled']) if initial_state else self.recall.multi_layer_recall(
                question,
                layer0_top_k=layer0_top_k,
                layer1_top_k=10,
                layer2_top_k=int(os.getenv('QA_LAYER2_TOP_K', '20')),
                layer3_top_k=5
            )
        recalled, stats['initial_recall'] = _apply_initial_recall_budget(recalled, initial_scale,
            {0: layer0_top_k, 1: 10, 2: int(os.getenv('QA_LAYER2_TOP_K', '20')), 3: 5, 'higher': 3})
        current_nodes = []
        for layer_key in _sorted_layer_keys(recalled):
            data = recalled[layer_key]
            current_nodes.extend(data.get('all_nodes', []) if isinstance(data, dict) else data)
        
        stats['recalled_nodes'] = len(current_nodes)
        stats['phase_timing_seconds'] = {'initial_recall': time.perf_counter() - initial_started}
        
        # Show recalled node IDs (完整列表)
        print(f"\n📋 Recalled node IDs:")
        if self.use_hybrid_search and hasattr(self.recall, 'multi_layer_recall_with_expansion'):
            # 混合检索格式（包括Layer0，动态支持Layer4+）
            for layer_key in _sorted_layer_keys(recalled):
                layer_data = recalled[layer_key]
                layer_nodes = layer_data.get('all_nodes', [])
                layer_name = layer_key.upper()
                node_ids = [n.get('id', 'unknown') for n in layer_nodes]
                print(f"  {layer_name}: {node_ids} (共 {len(node_ids)} 个)")
        else:
            # 原有检索格式（动态支持Layer4+）
            for layer_key in _sorted_layer_keys(recalled):
                layer_nodes = recalled.get(layer_key, [])
                layer_name = layer_key.upper()
                node_ids = [n.get('id', 'unknown') for n in layer_nodes]
                print(f"  {layer_name}: {node_ids} (共 {len(node_ids)} 个)")
        
        all_edges = []
        all_fragments = []
        
        # Stage 2: LLM决策（选module + 选扩展seed）→ 试答 → 不足则沿seed扩展
        print(f"\n📍 Stage 2: Decision + Answer Generation")
        
        # 2.0: LLM决策：选specialized module + 选扩展seed
        navigation_started = time.perf_counter()
        if disable_expansion:
            candidates, connecting_edges = [], []
        else:
            candidates, connecting_edges = (copy.deepcopy(initial_state['candidates']), copy.deepcopy(initial_state['connecting_edges'])) if initial_state else self.expansion.find_candidates(
                current_node_ids=[n['id'] for n in current_nodes],
                max_candidates=50,
                disable_support_edges=disable_support_edges
            )
        # 语义候选：FAISS全库top中与问题相关但未进入召回集的节点（图断裂节点的发现通道）
        semantic_candidates = []
        if initial_state and not disable_expansion:
            semantic_candidates = copy.deepcopy(initial_state['semantic_candidates'])
        elif (not disable_expansion and self.use_hybrid_search and hasattr(self.recall, 'hybrid_search') and
                os.getenv('QA_DISABLE_SEMANTIC_CANDIDATES', 'false').lower() != 'true'):
            try:
                query_embedding = self.recall.hybrid_search._get_query_embedding(question)
                recalled_ids = {n['id'] for n in current_nodes}
                for cand in self.recall.hybrid_search.cache.filter_and_search(
                    query_embedding, filters=None, top_k=40
                ):
                    node = cand.get('node', {})
                    if node and node.get('id') not in recalled_ids and node.get('layer', 0) >= 1:
                        semantic_candidates.append(node)
            except Exception as ex:
                print(f"  ⚠️  Failed to collect semantic candidates: {ex}")
        candidate_ids = {i for ids in stats['initial_recall']['candidate_ids_by_layer'].values() for i in ids}
        retained_ids = {n['id'] for n in current_nodes}
        graph_preview = [n['id'] for n in candidates[:30]]
        semantic_preview = [n['id'] for n in semantic_candidates[:30]]
        stats['initial_navigation'] = {'graph_preview_ids': graph_preview,
            'semantic_preview_ids': semantic_preview,
            'discarded_seed_ids_in_preview': sorted((candidate_ids - retained_ids)
                & set(graph_preview + semantic_preview))}
        stats['phase_timing_seconds']['initial_navigation'] = time.perf_counter() - navigation_started
        if fused:
            decision = {'can_answer_early': True, 'expansion_seeds': []}
        else:
            decision = copy.deepcopy(initial_state['decision']) if initial_state and not disable_expansion else self._make_expansion_decision(
                question, current_nodes, candidates, all_edges, semantic_candidates
            )
            if not (initial_state and not disable_expansion):
                stats['decision_llm_calls'] += 1
                stats['total_llm_calls'] += 1
        if (os.getenv('QA_ADAPTIVE_SUPPORT_EDGES', 'false').lower() == 'true' and
                decision.get('use_abstraction_support') is False):
            disable_support_edges = True
            print("  🧭 Decision disables abstraction support edges for this question")
        selected_modules = list(ANSWER_MODULES) if fused else [decision.get('selected_module', 'detail_extraction')]
        pending_seeds = decision.get('expansion_seeds', [])
        captured_initial = None
        if os.getenv('QA_CAPTURE_INITIAL', 'false').lower() == 'true':
            captured_initial = AnswerGenerator.trace_copy({'recalled': recalled, 'candidates': candidates,
                'connecting_edges': connecting_edges, 'semantic_candidates': semantic_candidates, 'decision': decision})
        print(f"  🎯 Using selected module: {selected_modules}")
        print(f"  🌱 Expansion seeds from decision: {pending_seeds}")
        
        answer_rounds = self.max_hops + 1 if fused else self.max_hops
        for hop in range(answer_rounds):
            print(f"\n🔄 Answer round {hop + 1}/{answer_rounds}")
            
            print(f"  📊 Nodes used: {len(current_nodes)}")
            if fused and hop > 0 and not disable_expansion:
                candidates, connecting_edges = self.expansion.find_candidates(
                    current_node_ids=[n['id'] for n in current_nodes], max_candidates=50,
                    disable_support_edges=disable_support_edges)
            
            # 2.2: Try to answer directly (with decision-selected module)
            print(f"  🚀 Attempting to generate answer directly...")
            
            # Get fragments
            all_fragments = self._context_fragments(current_nodes, stats)
            evidence_nodes = self._answer_evidence_nodes(question, current_nodes, stats)
            self._record_context_stats(stats, evidence_nodes, all_fragments)
            
            # Build context（动态按层分组，支持Layer4+）
            context = {
                'edges': all_edges + connecting_edges,
                'fragments': all_fragments
            }
            for layer_num in sorted({n.get('layer') for n in evidence_nodes
                                     if isinstance(n.get('layer'), int) and n.get('layer') >= 1}):
                context[f'layer{layer_num}'] = [n for n in evidence_nodes if n.get('layer') == layer_num]
            if fused:
                context['_retrieval_plan'] = self._fused_retrieval_context(
                    evidence_nodes, candidates, semantic_candidates,
                    0 if disable_expansion else self.max_hops - expansion_calls)
                
            force_expand = (not fused and not disable_expansion and hop == 0 and
                            os.getenv('QA_DECISION_GATE', 'false').lower() == 'true' and
                            decision.get('can_answer_early') is False)
            if force_expand:
                print("  🧭 Decision requires expansion before the first answer")
                answer_result = {
                    'answer': 'Insufficient information',
                    'reason': 'Decision gate required graph expansion before answering',
                    'prompt_used': ''
                }
            else:
                answer_result = self.answer_generator.try_answer(
                    question,
                    context,
                    selected_modules=selected_modules
                )
                self._record_answer_call(stats, answer_result, fused)
                if fused:
                    plan = answer_result.get('retrieval', {})
                    if (repair_plans and plan.get('needs_repair')
                            and context['_retrieval_plan']['remaining_expansions'] > 0
                            and stats['retrieval_plan_repair_calls'] == 0):
                        stats['retrieval_plan_repair_calls'] += 1
                        context['_retrieval_plan']['repair_feedback'] = {
                            'issues': plan['issues'], 'previous_answer': answer_result.get('answer', ''),
                            'previous_retrieval': plan}
                        print('  🛠️ Correcting an inconsistent combined retrieval decision')
                        answer_result = self.answer_generator.try_answer(
                            question, context, selected_modules=selected_modules)
                        answer_result['retrieval_repair'] = True
                        self._record_answer_call(stats, answer_result, True)
                    last_fused_result = answer_result
                    # Retrieval pools only grow. Similarity/cache metadata may change
                    # in another worker and must not authorize another answer call.
                    last_answered_expanded_nodes = stats['expanded_nodes']
            
            answer = answer_result.get('answer', '')
            reason = answer_result.get('reason', '')
            
            # Check if answer is sufficient (not "Insufficient information")
            is_insufficient = (
                'insufficient information' in answer.lower() or
                '信息不足' in answer.lower() or
                not answer.strip() or
                (len(answer.strip()) < 10 and os.getenv('QA_SHORT_ANSWER_OK', 'false').lower() != 'true')
            )
            if os.getenv('QA_EVIDENCE_STOP', 'false').lower() == 'true':
                is_insufficient = (not answer.strip() or 'insufficient information' in answer.lower()
                                   or not answer_result.get('coverage', {}).get('valid', False))
            if fused:
                plan = answer_result.get('retrieval', {})
                remaining = context['_retrieval_plan']['remaining_expansions']
                if remaining > 0 and plan.get('needs_repair'):
                    stats['stop_reason'] = ('no_valid_expansion_seeds' if not plan.get('expansion_seeds')
                                            else 'inconsistent_retrieval_plan')
                    break
                if plan.get('need_more_evidence') is True and remaining == 0:
                    stats['stop_reason'] = 'expansion_disabled' if disable_expansion else 'expansion_budget_exhausted'
                    break
                # The merged call owns both the answer and the retrieval decision.
                # Invalid citations do not authorize an unrequested expansion.
                is_insufficient = plan.get('need_more_evidence') is True
                if not is_insufficient:
                    stats['stop_reason'] = 'model_finished'
                elif not disable_expansion and not plan.get('expansion_seeds'):
                    stats['stop_reason'] = 'no_valid_expansion_seeds'
                    print('  🛑 Model requested evidence without valid seeds; keep the current answer')
                    break
            
            if not is_insufficient:
                # Answer is sufficient, return it
                print(f"  ✅ Answer generated successfully!")
                stats['hops'] = hop + 1
                
                print(f"\n{'='*60}")
                print(f"✅ QA completed (hop {hop + 1})")
                print(f"📊 Stats: {stats['llm_calls']} LLM calls, "
                      f"{stats['recalled_nodes']} recalled, "
                      f"{stats['expanded_nodes']} expanded, "
                      f"{stats['hops']} hops")
                print(f"{'='*60}")
                
                return {
                    'question': question,
                    'answer': answer,
                    'reason': reason,
                    'prompt_used': answer_result.get('prompt_used', ''),
                    **({'replay_context': answer_result['replay_context']}
                       if 'replay_context' in answer_result else {}),
                    **({'initial_state': captured_initial} if captured_initial else {}),
                    **({'coverage': answer_result['coverage']} if 'coverage' in answer_result else {}),
                    **({'retrieval': answer_result['retrieval']} if 'retrieval' in answer_result else {}),
                    'stats': stats
                }
            else:
                # Answer is insufficient: expand along LLM-selected seeds from recalled nodes
                if disable_expansion:
                    stats['stop_reason'] = 'expansion_disabled'
                    print("  🧪 Expansion disabled; final answer uses only the initial recalled evidence")
                    break
                print("  🔎 Executing the model's retrieval request..." if fused else
                      "  ⚠️  Answer insufficient, attempting Neo4j expansion...")
                if gap_fallback and expansion_calls >= self.max_hops:
                    break
                
                if fused or hop == 0:
                    nodes_to_expand = list(answer_result.get('retrieval', {}).get('expansion_seeds', [])
                                           if fused else pending_seeds)
                    if not nodes_to_expand and not fused:
                        # 决策未给出seed时的兜底：按向量相似度取前10个非Fragment召回节点
                        nodes_to_expand = [n['id'] for n in current_nodes
                                           if n.get('layer', 0) >= 1][:10]
                        print(f"  🌱 Decision gave no seeds, fallback to top-10 recalled non-fragment nodes")
                    if fused:
                        stats['retrieval_trace'][-1]['executed_seeds'] = list(nodes_to_expand)
                else:
                    # 基于扩展后的节点集重新决策选seed
                    candidates, connecting_edges = self.expansion.find_candidates(
                        current_node_ids=[n['id'] for n in current_nodes],
                        max_candidates=50,
                        disable_support_edges=disable_support_edges
                    )
                    decision = self._make_expansion_decision(
                        question, current_nodes, candidates, all_edges, semantic_candidates,
                        missing_fields=answer_result.get('coverage', {}).get('missing_fields')
                        if os.getenv('QA_GAP_FRAGMENT_FALLBACK', 'false').lower() == 'true' else None
                    )
                    stats['decision_llm_calls'] += 1
                    stats['total_llm_calls'] += 1
                    selected_modules = [decision.get('selected_module', 'detail_extraction')]
                    nodes_to_expand = decision.get('expansion_seeds', [])
                    if not nodes_to_expand:
                        print(f"  ⚠️  No seeds selected on re-decision, stop")
                        break
                
                if not nodes_to_expand:
                    print(f"  ⚠️  No seeds to expand, stop")
                    break
                
                print(f"  🔗 Expanding from {len(nodes_to_expand)} LLM-selected seeds via Neo4j...")
                
                # 使用Neo4j扩展（如果可用）
                if self.use_hybrid_search and hasattr(self.recall, 'hybrid_search'):
                    # 使用Neo4j的expand_from_nodes方法
                    # recall.hybrid_search 是 Neo4jHybridSearch 实例
                    # recall.hybrid_search.vector_search 是 Neo4jVectorSearch 实例
                    graph_started = time.perf_counter()
                    seen_before = {n['id'] for n in current_nodes}
                    # No arbitrary endpoint-count cutoff in all-neighbor mode: the
                    # number of nodes in this namespace bounds every possible result.
                    actual_limit = graph_limit or len(self.cache.cache['nodes'])
                    expanded_nodes_list = self.recall.hybrid_search.vector_search.expand_from_nodes(
                        node_ids=nodes_to_expand,
                        max_hops=graph_depth,
                        limit=actual_limit,
                        disable_support_edges=disable_support_edges,
                        exclude_node_ids=[n['id'] for n in current_nodes],
                        **({'block_fragment_intermediate': hop == 0}
                           if os.getenv('QA_GAP_FRAGMENT_FALLBACK', 'false').lower() == 'true' else {})
                    )
                    expansion_calls += 1
                    stats['expansion_calls'] = expansion_calls
                    self._record_graph_query(stats, nodes_to_expand, expanded_nodes_list,
                        graph_depth, seen_before, time.perf_counter() - graph_started,
                        neighbor_limit=actual_limit, neighbor_policy='capped' if graph_limit else 'all_namespace',
                        fragment_intermediate_blocked=hop == 0 if gap_fallback else
                            os.getenv('QA_BLOCK_FRAGMENT_INTERMEDIATE', 'false').lower() == 'true')
                    
                    # 分离Layer1/Layer2/Layer3节点和Fragment节点（layer=0）
                    old_node_ids = {n['id'] for n in current_nodes}
                    if os.getenv('QA_RERANK_EXPANDED', 'false').lower() == 'true':
                        if os.getenv('QA_EXPANDED_RERANKER', 'vector') == 'cross_encoder':
                            expanded_nodes_list = _rank_expanded_nodes(
                                [n for n in expanded_nodes_list if n.get('id') not in old_node_ids],
                                self.cache, None,
                                int(os.getenv('QA_EXPANDED_LIMIT', '20')),
                                question=question,
                                reranker_model=os.getenv('QA_RERANKER_MODEL', ''))
                        else:
                            query_embedding = self.recall.hybrid_search._get_query_embedding(question)
                            expanded_nodes_list = _rank_expanded_nodes(
                                [n for n in expanded_nodes_list if n.get('id') not in old_node_ids],
                                self.cache,
                                query_embedding,
                                int(os.getenv('QA_EXPANDED_LIMIT', '20')),
                            )
                        print(f"  🎯 Reranked and capped expanded nodes to {len(expanded_nodes_list)}")
                    
                    # Layer1/Layer2/Layer3节点：过滤掉已存在的节点
                    new_nodes = list({n['id']: n for n in expanded_nodes_list
                        if n.get('id') not in old_node_ids and n.get('layer') != 0}.values())
                    
                    # Fragment candidates actually reached by the graph query.
                    fragment_nodes = [
                        n for n in expanded_nodes_list 
                        if n.get('layer') == 0 and n.get('id') not in old_node_ids
                    ]
                    
                    # Let the existing block selector allocate the context budget.
                    # A positive top_k is retained for reproducing historical runs.
                    top_fragments = []
                    if not disable_fragments and fragment_nodes and hasattr(self.recall, 'hybrid_search'):
                        if (os.getenv('QA_AUTO_SOURCE_FRAGMENTS', 'false').lower() != 'true'
                                and expanded_fragment_top_k == 0):
                            top_fragments = list({n['id']: n for n in fragment_nodes}.values())
                        else:
                            try:
                                query_embedding = self.recall.hybrid_search._get_query_embedding(question)
                                if os.getenv('QA_AUTO_SOURCE_FRAGMENTS', 'false').lower() == 'true':
                                    # Retain the historical route only for explicit reproduction.
                                    fragment_candidates = self.recall.hybrid_search.cache.filter_and_search(
                                        query_embedding, filters={'layer': 0}, top_k=2)
                                    top_fragments = [c['node'] for c in fragment_candidates
                                        if c.get('node') and c['node'].get('id') not in old_node_ids]
                                else:
                                    top_fragments = _rank_expanded_nodes(
                                        fragment_nodes, self.cache, query_embedding, expanded_fragment_top_k)
                            except Exception as e:
                                print(f"  ⚠️  Failed to rank Fragment nodes: {e}")
                                top_fragments = fragment_nodes[:expanded_fragment_top_k or 2]
                    stats['expanded_fragment_trace'].append({
                        'call': expansion_calls,
                        'graph_fragment_ids': sorted({n['id'] for n in fragment_nodes}),
                        'admitted_fragment_ids': sorted({n['id'] for n in top_fragments}),
                        'top_k': expanded_fragment_top_k,
                        'policy': ('legacy_global_top2' if
                            os.getenv('QA_AUTO_SOURCE_FRAGMENTS', 'false').lower() == 'true'
                            else 'window_budget' if expanded_fragment_top_k == 0 else 'vector_top_k')})
                    print(f"  📄 Retained {len(top_fragments)} reached Fragments for context selection")
                    
                    # 合并所有新节点
                    all_new_nodes = new_nodes + top_fragments
                    
                    if all_new_nodes:
                        current_nodes.extend(all_new_nodes)
                        stats['expanded_nodes'] += len(all_new_nodes)
                        stats['hops'] = hop + 1
                        print(f"  ✅ Expanded {len(new_nodes)} nodes + {len(top_fragments)} fragments via Neo4j")
                        if all_new_nodes:
                            new_node_ids = [n['id'] for n in all_new_nodes]
                            print(f"     Expanded node IDs: {new_node_ids[:10]}... (共 {len(new_node_ids)} 个)")
                        # 继续下一轮循环，重新尝试生成答案
                        continue
                    else:
                        if not fused and gap_fallback and expansion_calls < self.max_hops:
                            graph_started = time.perf_counter()
                            relaxed = self.recall.hybrid_search.vector_search.expand_from_nodes(
                                node_ids=nodes_to_expand, max_hops=graph_depth, limit=actual_limit,
                                disable_support_edges=disable_support_edges, block_fragment_intermediate=False)
                            expansion_calls += 1
                            stats['expansion_calls'] = expansion_calls
                            self._record_graph_query(stats, nodes_to_expand, relaxed,
                                graph_depth, old_node_ids, time.perf_counter() - graph_started,
                                neighbor_limit=actual_limit, neighbor_policy='capped' if graph_limit else 'all_namespace')
                            extra = {n['id']: n for n in relaxed if n.get('id') not in old_node_ids}
                            if extra:
                                current_nodes.extend(extra.values())
                                stats['expanded_nodes'] += len(extra)
                                stats['hops'] = hop + 1
                                continue
                        stats['stop_reason'] = 'no_new_evidence'
                        print(f"  ⚠️  Neo4j expansion yielded no new nodes, stop")
                        break
                else:
                    # 降级到原有的expansion方法
                    expanded_nodes, expanded_edges = self.expansion.expand_nodes(
                        nodes_to_expand,
                        max_neighbors=20,
                        disable_support_edges=disable_support_edges
                    )
                    expansion_calls += 1
                    stats['expansion_calls'] = expansion_calls
                    
                    if not expanded_nodes:
                        stats['stop_reason'] = 'no_new_evidence'
                        print(f"  ⚠️  Expansion yielded no new nodes, stop")
                        break
                    
                    # Update node set
                    old_node_ids = {n['id'] for n in current_nodes}
                    new_nodes = [n for n in expanded_nodes if n['id'] not in old_node_ids]
                    
                    current_nodes.extend(new_nodes)
                    all_edges.extend(expanded_edges)
                    stats['expanded_nodes'] += len(new_nodes)
                    stats['hops'] = hop + 1
                    
                    print(f"  ✅ Expanded {len(new_nodes)} new nodes")
                    if new_nodes:
                        new_node_ids = [n['id'] for n in new_nodes]
                        print(f"     Expanded node IDs: {new_node_ids} (共 {len(new_node_ids)} 个)")
                        # 继续下一轮循环，重新尝试生成答案
                        continue
                    else:
                        stats['stop_reason'] = 'no_new_evidence'
                        print(f"  ⚠️  No new nodes after expansion, stop")
                        break
        
        if fused and expansion_calls >= self.max_hops:
            stats.setdefault('stop_reason', 'expansion_budget_exhausted')
        # Stage 3: Final answer generation
        print(f"\n📍 Stage 3: Final answer generation")
        
        all_fragments = self._context_fragments(current_nodes, stats)
        evidence_nodes = self._answer_evidence_nodes(question, current_nodes, stats)
        self._record_context_stats(stats, evidence_nodes, all_fragments)
        
        context = {
            'edges': all_edges + connecting_edges if fused else all_edges,
            'fragments': all_fragments
        }
        for layer_num in sorted({n.get('layer') for n in evidence_nodes
                                 if isinstance(n.get('layer'), int) and n.get('layer') >= 1}):
            context[f'layer{layer_num}'] = [n for n in evidence_nodes if n.get('layer') == layer_num]
        
        # Final generation (with all modules available)
        print(f"\n💬 Generating answer...")
        
        # 使用所有模块，让LLM自动选择和应用
        all_modules = list(ANSWER_MODULES)
        print(f"  🎯 Using all modules (LLM will auto-select): {all_modules}")
        
        if (fused and last_fused_result is not None
                and stats['expanded_nodes'] == last_answered_expanded_nodes):
            answer_result = last_fused_result
            stats['reused_final_answer'] = True
            print('  ♻️ No new evidence; reuse the answer and retrieval decision already generated')
        else:
            if fused:
                context['_retrieval_plan'] = self._fused_retrieval_context(
                    evidence_nodes, candidates, semantic_candidates, 0)
            answer_result = self.answer_generator.generate(question, context, selected_modules=all_modules)
            self._record_answer_call(stats, answer_result, fused)
        
        print(f"\n{'='*60}")
        print(f"✅ QA completed (final generation)")
        print(f"📊 Stats: {stats['llm_calls']} LLM calls, "
              f"{stats['recalled_nodes']} recalled, "
              f"{stats['expanded_nodes']} expanded, "
              f"{stats['hops']} hops")
        print(f"{'='*60}")
        
        return {
            'question': question,
            'answer': answer_result['answer'],
            'reason': answer_result['reason'],
            'prompt_used': answer_result.get('prompt_used', ''),
            **({'replay_context': answer_result['replay_context']}
               if 'replay_context' in answer_result else {}),
            **({'initial_state': captured_initial} if captured_initial else {}),
            **({'coverage': answer_result['coverage']} if 'coverage' in answer_result else {}),
            **({'retrieval': answer_result['retrieval']} if 'retrieval' in answer_result else {}),
            'stats': stats
        }
    
    def _make_expansion_decision(
        self,
        question: str,
        current_nodes: List[Dict],
        candidates: List[Dict],
        edges: List[Dict],
        semantic_candidates: List[Dict] = None,
        missing_fields=None
    ) -> Dict[str, Any]:
        """
        LLM decision: node filtering, whether to expand, and targets
        """
        print(f"  🤖 调用LLM进行扩展决策...")
        if semantic_candidates:
            print(f"    语义候选节点: {len(semantic_candidates)}个")

        # 构建决策prompt
        prompt = self._build_decision_prompt(
            question,
            current_nodes,
            candidates,
            edges,
            semantic_candidates
        )
        if missing_fields:
            prompt += '\nKNOWN MISSING EVIDENCE TO TARGET: ' + str(missing_fields)

        # 调用LLM
        response = self.llm_client.call_llm(
            prompt, provider=self.default_provider, call_type="qa_decision")

        # 解析决策（传入question用于辅助检查；seed校验池=召回节点∪语义候选）
        seed_pool = list(current_nodes) + list(semantic_candidates or [])
        decision = self._parse_decision_response(response, current_nodes, candidates, question, seed_pool)
        
        print(f"    选择模块: {decision.get('selected_module', 'unknown')}")
        print(f"    提前回答: {decision.get('can_answer_early', False)}")
        
        return decision
    
    def _build_decision_prompt(
        self,
        question: str,
        current_nodes: List[Dict],
        candidates: List[Dict],
        edges: List[Dict],
        semantic_candidates: List[Dict] = None
    ) -> str:
        """
        Build decision prompt (using base_decision.txt)
        """
        # 加载base_decision prompt
        prompt_file = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            'prompt',
            'base_decision.txt'
        )

        if not os.path.exists(prompt_file):
            print(f"  ⚠️  Decision prompt not found, using simplified version")
            return self._build_simple_decision_prompt(question, current_nodes, candidates)

        with open(prompt_file, 'r', encoding='utf-8') as f:
            template = f.read()

        # 格式化recalled context
        recalled_context = self._format_nodes_for_prompt(current_nodes, max_nodes=30)

        # 格式化candidate context
        candidate_context = self._format_nodes_for_prompt(candidates, max_nodes=30)

        # 语义相关但未召回的节点（向量top，图断裂节点的发现通道）
        semantic_context = self._format_nodes_for_prompt(semantic_candidates or [], max_nodes=30)

        # Fragments信息（暂时留空，可以后续扩展）
        fragment_info = ""

        return template.format(
            query=question,
            recalled_context=recalled_context,
            candidate_context=candidate_context,
            semantic_context=semantic_context,
            fragment_info=fragment_info
        )
    
    def _format_nodes_for_prompt(self, nodes: List[Dict], max_nodes: int = 30) -> str:
        """Format nodes as prompt string"""
        if not nodes:
            return "  (no nodes)"
        
        result = ""
        for node in nodes[:max_nodes]:
            node_id = node.get('id', 'unknown')
            node_type = node.get('type', 'unknown')
            content = node.get('content', '')[:150]
            result += f"  - {node_id} ({node_type}): {content}...\n"
        
        if len(nodes) > max_nodes:
            result += f"  ... ({len(nodes) - max_nodes} more nodes not shown)\n"
        
        return result
    
    def _build_simple_decision_prompt(
        self,
        question: str,
        current_nodes: List[Dict],
        candidates: List[Dict]
    ) -> str:
        """Simplified decision prompt (fallback)"""
        current_str = self._format_nodes_for_prompt(current_nodes, 20)
        candidates_str = self._format_nodes_for_prompt(candidates, 30)
        
        return f"""
Analyze question and decide on information retrieval strategy.

QUESTION: {question}

RECALLED NODES:
{current_str}

CANDIDATES:
{candidates_str}

"""
    
    def _parse_decision_response(
        self,
        response: str,
        current_nodes: List[Dict],
        candidates: List[Dict],
        question: str = "",
        seed_pool: List[Dict] = None
    ) -> Dict[str, Any]:
        """
        Parse LLM decision JSON
        """
        default_result = {
            'selected_module': 'detail_extraction',
            'can_answer_early': False,
            'use_abstraction_support': True,
            'reasoning': 'Default: insufficient information'
        }
        
        result = parse_llm_json(
            response,
            expected_keys=['selected_module', 'can_answer_early', 'use_abstraction_support'],
            default=default_result
        )
        
        if result is None:
            result = default_result
        if not isinstance(result.get('use_abstraction_support'), bool):
            result['use_abstraction_support'] = True
        
        # 校验 expansion_seeds：必须是seed池（召回节点∪语义候选）中的 id，最多10个
        pool = seed_pool if seed_pool is not None else current_nodes
        valid_ids = {n.get('id') for n in pool}
        raw_seeds = result.get('expansion_seeds', [])
        if not isinstance(raw_seeds, list):
            raw_seeds = []
        result['expansion_seeds'] = [s for s in raw_seeds if s in valid_ids][:10]
        
        # 辅助检查：如果问题明显是时间相关的，但LLM没有选择time_handling，强制选择
        if question:
            time_keywords = [
                'when', 'what time', 'which day', 'which date', 'which year', 'which month',
                'how long', 'how long ago', 'how many days', 'how many years', 'how many months',
                'since when', 'since', 'ago', 'yesterday', 'last week', 'last month', 'last year',
                'start', 'begin', 'end', 'finish', 'occur', 'happen', 'took place'
            ]
            question_lower = question.lower()
            is_time_question = any(keyword in question_lower for keyword in time_keywords)
            
            if is_time_question and result.get('selected_module') != 'time_handling':
                # 如果明显是时间问题但LLM没有选择time_handling，强制选择
                result['selected_module'] = 'time_handling'
                if result.get('reasoning'):
                    result['reasoning'] = f"Time-related question detected. {result['reasoning']}"
        
        return result

