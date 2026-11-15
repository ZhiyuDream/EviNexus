"""Isolated initial-recall policies; source graphs and default QA stay unchanged."""
from collections import Counter
from contextlib import contextmanager, ExitStack
import fcntl
import hashlib
import os
from pathlib import Path
import tempfile
import threading
import time
from unittest.mock import patch

import numpy as np


class PersistentQueryEmbeddingCache:
    def __init__(self, path, model_id):
        self.path = Path(path)
        self.model_id = model_id
        self.lock = threading.RLock()
        self.hits = 0
        self.misses = 0
        self.added = 0
        self.vectors = {}
        if self.path.exists():
            with np.load(self.path, allow_pickle=False) as data:
                stored_model = str(data['model_id'].item())
                if stored_model != model_id:
                    raise ValueError(f'Query embedding model mismatch: {stored_model} != {model_id}')
                keys = data['question_sha256']
                vectors = data['vectors']
                if len(keys) != len(vectors) or len(set(keys)) != len(keys):
                    raise ValueError('Invalid persistent query embedding cache')
                self.vectors = {str(key): np.asarray(vector, dtype='float32')
                    for key, vector in zip(keys, vectors)}

    @staticmethod
    def key(question):
        return hashlib.sha256(question.encode('utf-8')).hexdigest()

    def get(self, question):
        with self.lock:
            vector = self.vectors.get(self.key(question))
            self.hits += vector is not None
            self.misses += vector is None
            return None if vector is None else vector.copy()

    def put(self, question, vector):
        vector = np.asarray(vector, dtype='float32')
        if vector.ndim != 1 or not np.isfinite(vector).all():
            raise ValueError('Invalid query embedding vector')
        with self.lock:
            key = self.key(question)
            previous = self.vectors.get(key)
            if previous is not None:
                if not np.array_equal(previous, vector):
                    raise ValueError('Conflicting vectors for the same question and model')
                return
            self.vectors[key] = vector.copy()
            self.added += 1

    def flush(self):
        with self.lock:
            if not self.added:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            lock_path = self.path.with_suffix(self.path.suffix + '.lock')
            with lock_path.open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                merged = dict(self.vectors)
                if self.path.exists():
                    with np.load(self.path, allow_pickle=False) as data:
                        if str(data['model_id'].item()) != self.model_id:
                            raise ValueError('Query embedding model changed during execution')
                        for key, vector in zip(data['question_sha256'], data['vectors']):
                            key = str(key)
                            if key in merged and not np.array_equal(merged[key], vector):
                                raise ValueError('Conflicting persistent query vectors')
                            merged[key] = np.asarray(vector, dtype='float32')
                keys = sorted(merged)
                dimensions = {len(merged[key]) for key in keys}
                if len(dimensions) > 1:
                    raise ValueError('One query cache cannot contain multiple vector dimensions')
                matrix = (np.stack([merged[key] for key in keys]).astype('float32')
                          if keys else np.empty((0, 0), dtype='float32'))
                handle, temporary = tempfile.mkstemp(prefix=self.path.name + '.', dir=self.path.parent)
                try:
                    with os.fdopen(handle, 'wb') as output:
                        np.savez(output, model_id=np.asarray(self.model_id),
                            question_sha256=np.asarray(keys), vectors=matrix)
                        output.flush()
                        os.fsync(output.fileno())
                    os.replace(temporary, self.path)
                finally:
                    if os.path.exists(temporary):
                        os.unlink(temporary)
                self.added = 0

    def snapshot(self):
        with self.lock:
            return {'path': str(self.path), 'model_id': self.model_id,
                'hits': self.hits, 'misses': self.misses, 'added': self.added,
                'cached_questions': len(self.vectors)}


class RecallAudit:
    def __init__(self, policy, top_k, defer_navigation=False, rerank_candidate_k=0, reranker_model=''):
        self.policy, self.top_k = policy, top_k
        self.defer_navigation = defer_navigation
        self.rerank_candidate_k = rerank_candidate_k
        self.reranker_model = reranker_model
        self.lock = threading.Lock()
        self.records = []
        self.navigation_records = []
        self.query_embedding_cache = None

    def snapshot(self):
        with self.lock:
            return {'policy': self.policy, 'global_top_k': self.top_k,
                'defer_navigation': self.defer_navigation,
                'rerank_candidate_k': self.rerank_candidate_k,
                'reranker_model': self.reranker_model,
                'query_embedding_cache': self.query_embedding_cache,
                'records': list(self.records), 'navigation_records': list(self.navigation_records),
                'scope': 'Experimental initial recall and optional deferred navigation; source graphs and default QA unchanged.'}


def global_node_recall(recall, query, top_k):
    """Use the existing FAISS ranker over all visible node layers, without quotas.

    The shared index also holds edge vectors. If the initial overfetch does not
    expose enough nodes, widen it until the node top-k is complete. No graph
    queries, source-fragment lookups or additional embedding requests are made.
    """
    started = time.perf_counter()
    cache = recall.cache
    embedding = recall.hybrid_search._get_query_embedding(query)
    searchable = sum(0 <= node.get('embedding_idx', -1) < cache.faiss_index.ntotal
        for node in cache.cache['nodes'].values())
    expected = min(top_k, searchable)
    probe = top_k
    ceiling = max(top_k, cache.faiss_index.ntotal, len(cache.cache['nodes']))
    search_calls = 0
    while True:
        candidates = cache.filter_and_search(embedding, filters=None, top_k=probe)
        search_calls += 1
        if len(candidates) >= expected or probe >= ceiling:
            break
        probe = min(ceiling, probe * 2)
    selected = candidates[:top_k]
    if len(selected) != expected:
        raise ValueError(f'Global node recall incomplete: {len(selected)} != {expected}')
    ranked = []
    result = {}
    for candidate in selected:
        node = dict(candidate['node'])
        node['similarity_score'] = float(candidate['similarity'])
        key = 'layer' + str(node['layer'])
        group = result.setdefault(key, {'initial_nodes': [], 'expanded_nodes': [],
            'all_nodes': [], 'total_nodes': 0, 'search_method': 'FAISS global node ranking'})
        group['initial_nodes'].append(node)
        group['all_nodes'].append(node)
        group['total_nodes'] += 1
        ranked.append({'id': node['id'], 'layer': node['layer'], 'similarity': node['similarity_score']})
    by_layer = {key: [node['id'] for node in group['all_nodes']] for key, group in result.items()}
    trace = {'scale': 1.0, 'baseline_limits': {}, 'limits': {},
        'candidate_ids_by_layer': by_layer, 'retained_ids_by_layer': by_layer,
        'candidate_nodes': len(selected), 'retained_nodes': len(selected),
        'candidate_pool_policy': 'global_vector_top_k_no_layer_quotas',
        'global_top_k': top_k, 'ranked_nodes': ranked,
        'faiss_search_calls': search_calls, 'faiss_requested_top_k': probe,
        'searchable_nodes': searchable, 'selection_seconds': time.perf_counter() - started,
        'layer_quotas': False, 'initial_graph_queries': 0}
    result['_global_recall_trace'] = trace
    return result


def global_rerank_node_recall(recall, query, top_k, rerank_candidate_k, reranker_model=''):
    cache = recall.cache
    started = time.perf_counter()
    global_ranked = rank_nodes(recall, query, rerank_candidate_k, lambda node: True)
    selected = rerank_layer2_nodes(query, global_ranked, reranker_model)[:top_k]
    selected_ids = {node['id'] for node in selected}
    layer2_selected_ids = {node['id'] for node in selected if node.get('layer') == 2}
    fragment_ids = sorted({edge['source'] for edge in cache.cache['edges'].values()
        if edge.get('source') in cache.cache['nodes'] and edge.get('target') in layer2_selected_ids
        and cache.cache['nodes'][edge['source']]['layer'] == 0
        and str(edge.get('type', '')).casefold() == 'contains'})
    fragment_ids = [nid for nid in fragment_ids if nid not in selected_ids]
    result = {}
    for layer in sorted({node['layer'] for node in selected} | ({0} if fragment_ids else set())):
        nodes = [node for node in selected if node['layer'] == layer]
        if layer == 0:
            nodes = nodes + [cache.cache['nodes'][nid] for nid in fragment_ids]
        if not nodes:
            continue
        result[f'layer{layer}'] = {'initial_nodes': nodes, 'expanded_nodes': [],
            'all_nodes': nodes, 'total_nodes': len(nodes),
            'search_method': 'experimental_global_rerank'}
    by_layer = {key: [node['id'] for node in group['all_nodes']]
        for key, group in sorted(result.items(), key=lambda item: int(item[0][5:]))}
    baseline_ids = [node['id'] for node in global_ranked[:top_k]]
    trace = {'candidate_pool_policy': 'global_rerank', 'global_top_k': top_k,
        'global_candidate_ids': [node['id'] for node in global_ranked],
        'global_candidate_k': len(global_ranked),
        'global_candidate_ids_by_layer': {}, 'faiss_top_k_ids': baseline_ids,
        'rerank_candidate_k': len(global_ranked),
        'rerank_policy': (f'cross_encoder:{reranker_model}' if reranker_model else 'weighted_terms_global_nodes'),
        'rerank_added_ids': [node['id'] for node in selected if node['id'] not in baseline_ids],
        'rerank_removed_ids': [nid for nid in baseline_ids if nid not in selected_ids],
        'candidate_nodes': len(global_ranked), 'retained_nodes': len(selected),
        'candidate_ids_by_layer': by_layer, 'retained_ids_by_layer': by_layer,
        'ranked_nodes': [{'id': node['id'], 'layer': node['layer'],
            'similarity': node['similarity_score']} for node in selected],
        'layer_quotas': False, 'initial_graph_queries': 0,
        'source_fragment_ids': fragment_ids,
        'routing_seconds': time.perf_counter() - started}
    for node in global_ranked:
        trace['global_candidate_ids_by_layer'].setdefault(f'layer{node["layer"]}', []).append(node['id'])
    result['_global_recall_trace'] = trace
    return result


def rank_nodes(recall, query, top_k, predicate):
    cache = recall.cache
    embedding = recall.hybrid_search._get_query_embedding(query)
    searchable = sum(0 <= node.get('embedding_idx', -1) < cache.faiss_index.ntotal and predicate(node)
                     for node in cache.cache['nodes'].values())
    expected = min(top_k, searchable)
    probe, search_calls = top_k, 0
    eligible, seen = [], set()
    while True:
        candidates = cache.filter_and_search(embedding, filters=None, top_k=probe)
        search_calls += 1
        for candidate in candidates:
            node = candidate.get('node', {})
            if predicate(node) and node.get('id') not in seen:
                eligible.append(candidate)
                seen.add(node.get('id'))
        if len(eligible) >= expected or probe >= max(top_k, cache.faiss_index.ntotal, len(cache.cache['nodes'])):
            break
        probe = min(max(top_k, cache.faiss_index.ntotal, len(cache.cache['nodes'])), probe * 2)
    alpha = float(os.getenv('QA_ENTITY_STRENGTH_ALPHA', '0') or 0)
    if alpha > 0:
        # 实体强度加权：仅在实体（layer1）上，相似度 + alpha*log1p(mention_count)，
        # 让反复提及的实体在相关性接近时优先；其余层不受影响
        import math
        def boosted(candidate):
            node = candidate.get('node', {})
            if node.get('layer') != 1:
                return float(candidate['similarity'])
            return float(candidate['similarity']) + alpha * math.log1p(int(node.get('mention_count') or 0))
        eligible = sorted(eligible, key=boosted, reverse=True)
    selected = eligible[:top_k]
    if len(selected) != expected:
        raise ValueError(f'Layer-filtered recall incomplete: {len(selected)} != {expected}')
    return [{**candidate['node'], 'similarity_score': float(candidate['similarity'])}
            for candidate in selected]


def layer2_descendants(cache, high_ids):
    nodes, edges = cache.cache['nodes'], list(cache.cache['edges'].values())
    descendants, coverage = {}, {}
    for high_id in high_ids:
        visited, covered, queue = set(), set(), [high_id]
        while queue:
            current = queue.pop(0)
            for edge in edges:
                if edge.get('source') != current or str(edge.get('type', '')).casefold() != 'contains':
                    continue
                target = edge.get('target')
                if target not in nodes or nodes[target]['layer'] >= nodes[current]['layer']:
                    continue
                if target in visited:
                    continue
                visited.add(target)
                if nodes[target]['layer'] == 2:
                    descendants[target] = nodes[target]
                    covered.add(target)
                elif nodes[target]['layer'] > 2:
                    queue.append(target)
        coverage[high_id] = sorted(covered)
    return descendants, coverage


def format_layer2_recall(cache, selected, trace):
    selected_ids = {node['id'] for node in selected}
    fragment_ids = sorted({edge['source'] for edge in cache.cache['edges'].values()
        if edge.get('source') in cache.cache['nodes'] and edge.get('target') in selected_ids
        and cache.cache['nodes'][edge['source']]['layer'] == 0
        and str(edge.get('type', '')).casefold() == 'contains'})
    result = {}
    for layer, nodes in ((0, [cache.cache['nodes'][nid] for nid in fragment_ids]),
                         (2, [node for node in selected])):
        result[f'layer{layer}'] = {'initial_nodes': nodes, 'expanded_nodes': [],
            'all_nodes': nodes, 'total_nodes': len(nodes), 'search_method': 'experimental_layer2_routing'}
    ids = {f'layer{layer}': [node['id'] for node in result[f'layer{layer}']['all_nodes']] for layer in (0, 2)}
    trace.update({'candidate_ids_by_layer': ids, 'retained_ids_by_layer': ids,
        'candidate_nodes': len(selected), 'retained_nodes': len(selected),
        'candidate_pool_policy': trace['candidate_pool_policy'], 'ranked_nodes': [
            {'id': node['id'], 'layer': node['layer'], 'similarity': node['similarity_score']} for node in selected],
        'layer_quotas': False, 'initial_graph_queries': 0,
        'source_fragment_ids': fragment_ids})
    if 'routing_started' in trace:
        trace['routing_seconds'] = time.perf_counter() - trace.pop('routing_started')
    result['_global_recall_trace'] = trace
    return result


_CROSS_ENCODERS = {}
_CROSS_ENCODER_LOCK = threading.Lock()


def rerank_text(node):
    fields = ('type', 'name', 'content', 'absolute_time', 'conversation_time',
        'relative_time', 'participants', 'location')
    return ' '.join(str(node.get(field) or '') for field in fields)


def rerank_layer2_nodes(query, nodes, model_name='', model=None):
    by_id = {node['id']: node for node in nodes}
    if model_name or model:
        with _CROSS_ENCODER_LOCK:
            if model is None:
                if model_name not in _CROSS_ENCODERS:
                    from sentence_transformers import CrossEncoder
                    _CROSS_ENCODERS[model_name] = CrossEncoder(model_name,
                        device=os.getenv('RERANKER_DEVICE', 'cpu'))
                model = _CROSS_ENCODERS[model_name]
            scores = model.predict([[query, rerank_text(node)] for node in nodes],
                batch_size=32, show_progress_bar=False)
        ranked = sorted(zip(nodes, scores), key=lambda item: (-float(item[1]), item[0]['id']))
        selected = []
        for rank, (source, score) in enumerate(ranked):
            node = dict(source)
            node['query_rerank_score'] = float(score)
            node['query_rerank_position'] = rank + 1
            selected.append(node)
        return selected
    from core.search.evidence import SemanticEvidence
    selector = SemanticEvidence({'user_role_bonus': 0}, fragment_ranker='weighted_terms')
    units = []
    for node in nodes:
        text = rerank_text(node)
        units.append({'id': node['id'], 'content': text,
            'terms': Counter(selector.terms(text)), 'tokens': selector.tokens(text),
            'role': 'unspecified', 'start': 0, 'part': 0})
    selected = []
    for rank, unit in enumerate(selector.rank_blocks(query, units)):
        node = dict(by_id[unit['id']])
        node['query_rerank_score'] = unit['score']
        node['query_rerank_position'] = rank + 1
        selected.append(node)
    return selected


def routed_node_recall(recall, query, policy, top_k, rerank_candidate_k=0, reranker_model=''):
    cache = recall.cache
    started = time.perf_counter()
    if rerank_candidate_k and policy not in ('global_layer2', 'global_fragment'):
        raise ValueError('Initial reranking requires global_layer2 or global_fragment')
    candidate_k = max(top_k, rerank_candidate_k)
    if policy == 'global_fragment':
        global_ranked = rank_nodes(recall, query, candidate_k, lambda node: node.get('layer') == 0)
        selected = (rerank_layer2_nodes(query, global_ranked, reranker_model)[:top_k]
                    if rerank_candidate_k else global_ranked[:top_k])
        trace = {'candidate_pool_policy': policy, 'global_top_k': top_k,
            'global_candidate_ids': [node['id'] for node in global_ranked],
            'candidate_nodes': len(global_ranked), 'retained_nodes': len(selected),
            'candidate_ids_by_layer': {'layer0': [node['id'] for node in global_ranked]},
            'retained_ids_by_layer': {'layer0': [node['id'] for node in selected]},
            'ranked_nodes': [{'id': node['id'], 'layer': 0,
                'similarity': node['similarity_score']} for node in selected],
            'layer_quotas': False, 'initial_graph_queries': 0,
            'source_fragment_ids': [node['id'] for node in selected],
            'routing_seconds': time.perf_counter() - started}
        if rerank_candidate_k:
            baseline_ids = [node['id'] for node in global_ranked[:top_k]]
            trace.update(rerank_candidate_k=len(global_ranked),
                rerank_policy=(f'cross_encoder:{reranker_model}' if reranker_model else 'weighted_terms_whole_fragment'),
                faiss_top_k_ids=baseline_ids,
                rerank_added_ids=[node['id'] for node in selected if node['id'] not in baseline_ids],
                rerank_removed_ids=[nid for nid in baseline_ids if nid not in {node['id'] for node in selected}])
        result = {'layer0': {'initial_nodes': selected, 'expanded_nodes': [], 'all_nodes': selected,
            'total_nodes': len(selected), 'search_method': 'experimental_fragment_routing'},
            '_global_recall_trace': trace}
        return result
    global_ranked = rank_nodes(recall, query, candidate_k, lambda node: node.get('layer') == 2)
    trace = {'candidate_pool_policy': policy, 'global_top_k': top_k, 'routing_started': started,
        'global_candidate_ids': [node['id'] for node in global_ranked],
        'total_layer2_nodes': sum(node.get('layer') == 2 for node in cache.cache['nodes'].values()),
        'high_initial': [], 'high_coverage': {}, 'high_candidate_layer2': 0,
        'zero_high_descendant_count': 0}
    if policy == 'global_layer2':
        if rerank_candidate_k:
            baseline_ids = [node['id'] for node in global_ranked[:top_k]]
            selected = rerank_layer2_nodes(query, global_ranked, reranker_model)[:top_k]
            trace.update(rerank_candidate_k=len(global_ranked),
                rerank_policy=(f'cross_encoder:{reranker_model}' if reranker_model else 'weighted_terms_whole_layer2'),
                faiss_top_k_ids=baseline_ids,
                rerank_added_ids=[node['id'] for node in selected if node['id'] not in baseline_ids],
                rerank_removed_ids=[nid for nid in baseline_ids if nid not in {node['id'] for node in selected}])
            return format_layer2_recall(cache, selected, trace)
        return format_layer2_recall(cache, global_ranked, trace)
    high_ranked = rank_nodes(recall, query, 5, lambda node: node.get('layer', 0) >= 3)
    descendants, coverage = layer2_descendants(cache, [node['id'] for node in high_ranked])
    trace.update(high_initial=[{'id': node['id'], 'layer': node['layer'], 'score': node['similarity_score']}
        for node in high_ranked], high_coverage={nid: len(ids) for nid, ids in coverage.items()},
        high_candidate_layer2=len(descendants),
        zero_high_descendant_count=sum(not ids for ids in coverage.values()))
    trace['high_candidate_ratio'] = len(descendants) / max(1, trace['total_layer2_nodes'])
    high_ranked_layer2 = (rank_nodes(recall, query, len(descendants),
        lambda node: node['id'] in descendants) if descendants else [])
    if policy == 'hierarchical':
        selected = high_ranked_layer2[:top_k]
        trace['hierarchical_global_overlap'] = len({node['id'] for node in global_ranked} & set(descendants))
        return format_layer2_recall(cache, selected, trace)
    if policy != 'hybrid':
        raise ValueError(f'Unknown routed recall policy: {policy}')
    high_quota, global_quota = top_k // 2, top_k - top_k // 2
    selected, seen = [], set()
    for node in high_ranked_layer2[:high_quota] + global_ranked[:global_quota]:
        if node['id'] not in seen:
            selected.append(node); seen.add(node['id'])
    remaining = sorted([node for node in high_ranked_layer2 + global_ranked if node['id'] not in seen],
        key=lambda node: (-node.get('similarity_score', 0), node['id']))
    for node in remaining:
        if len(selected) >= top_k:
            break
        if node['id'] in seen:
            continue
        selected.append(node); seen.add(node['id'])
    trace.update(high_quota=high_quota, global_quota=global_quota,
        hierarchical_global_overlap=len({node['id'] for node in global_ranked} & set(descendants)),
        selected_path_counts={path: sum((node['id'] in descendants) == (path == 'hierarchical')
            for node in selected) for path in ('hierarchical', 'global')})
    return format_layer2_recall(cache, selected, trace)


@contextmanager
def apply_deferred_navigation(audit):
    from core.search.qa_system import QASystem
    from core.search.answer import AnswerGenerator
    original_answer = QASystem.answer_question
    original_fused = QASystem._fused_retrieval_context
    original_try = AnswerGenerator.try_answer
    original_validate = AnswerGenerator.validate_retrieval_plan
    local = threading.local()

    def answer(instance, question, *args, **kwargs):
        record = {'namespace': instance.namespace,
            'question_sha256': hashlib.sha256(question.encode()).hexdigest(),
            'preview_free_calls': 0, 'deferred_repairs': 0, 'deferred_decision_calls': 0}
        with audit.lock:
            audit.navigation_records.append(record)
        previous = getattr(local, 'record', None)
        local.record = record
        local.initial_answer_done = False
        local.full_planning = None
        try:
            return original_answer(instance, question, *args, **kwargs)
        finally:
            record['completed_without_navigation'] = record['deferred_decision_calls'] == 0
            local.record = previous

    def fused(instance, current_nodes, candidates, semantic_candidates, remaining):
        result = original_fused(instance, current_nodes, candidates, semantic_candidates, remaining)
        record = getattr(local, 'record', None)
        if record is not None and not local.initial_answer_done and remaining == instance.max_hops:
            local.full_planning = dict(result)
            result = dict(result)
            result['allowed_seed_ids'] = list(dict.fromkeys(
                node['id'] for node in current_nodes if isinstance(node.get('id'), str)))
            result['candidate_context'] = '(deferred until the answer evidence is found insufficient)'
            result['semantic_context'] = '(deferred until the answer evidence is found insufficient)'
            result['deferred_navigation'] = True
            record['preview_free_calls'] += 1
        return result

    def try_answer(instance, question, context, *args, **kwargs):
        record = getattr(local, 'record', None)
        planning = context.get('_retrieval_plan', {})
        if record is not None and local.initial_answer_done and planning.get('deferred_navigation'):
            repair_feedback = planning.get('repair_feedback')
            planning.clear()
            planning.update(local.full_planning)
            if repair_feedback is not None:
                planning['repair_feedback'] = repair_feedback
            record['deferred_decision_calls'] += 1
        result = original_try(instance, question, context, *args, **kwargs)
        local.initial_answer_done = True
        return result

    def validate(value, context, coverage, answer=''):
        result = original_validate(value, context, coverage, answer=answer)
        planning = context.get('_retrieval_plan', {})
        if (planning.get('deferred_navigation')
                and (result.get('need_more_evidence') or result.get('needs_repair'))
                and planning.get('remaining_expansions', 0) > 0):
            result = dict(result)
            result['needs_repair'] = True
            result['valid'] = False
            result['issues'] = list(result.get('issues', [])) + ['deferred_navigation_required']
            local.record['deferred_repairs'] += 1
        return result

    with ExitStack() as stack:
        stack.enter_context(patch.object(QASystem, 'answer_question', answer))
        stack.enter_context(patch.object(QASystem, '_fused_retrieval_context', fused))
        stack.enter_context(patch.object(AnswerGenerator, 'try_answer', try_answer))
        stack.enter_context(patch.object(AnswerGenerator, 'validate_retrieval_plan', staticmethod(validate)))
        yield


@contextmanager
def apply_initial_recall_policy(policy='layered', top_k=20, defer_navigation=False, rerank_candidate_k=0,
        reranker_model='', query_embedding_cache='', query_embedding_model=''):
    """Patch only this experimental process, restoring defaults even on failure."""
    if policy not in ('layered', 'global', 'global_rerank', 'global_layer2', 'global_fragment', 'hierarchical', 'hybrid') or top_k < 1:
        raise ValueError('Unknown initial recall policy or nonpositive global top-k')
    if defer_navigation and policy == 'layered':
        raise ValueError('Deferred navigation requires an explicit initial recall policy')
    if rerank_candidate_k and (policy not in ('global_rerank', 'global_layer2', 'global_fragment') or rerank_candidate_k <= top_k):
        raise ValueError('Initial reranking requires a supported global/single-layer policy and overfetch larger than top-k')
    if reranker_model and not rerank_candidate_k:
        raise ValueError('A cross-encoder requires initial candidate overfetch')
    if bool(query_embedding_cache) != bool(query_embedding_model):
        raise ValueError('Persistent query caching requires both a file path and a model ID')
    audit = RecallAudit(policy, top_k, defer_navigation, rerank_candidate_k, reranker_model)
    query_cache = (PersistentQueryEmbeddingCache(query_embedding_cache, query_embedding_model)
                   if query_embedding_cache else None)
    if query_cache is not None:
        audit.query_embedding_cache = query_cache.snapshot()
    if policy == 'layered':
        yield audit
        return
    from core.infrastructure.cache import UnifiedCache
    from core.search.neo4j_hybrid_recall import Neo4jHybridRecall
    from core.search import qa_system
    original_budget = qa_system._apply_initial_recall_budget
    original_query_embedding = UnifiedCache.get_query_embedding

    def get_query_embedding(cache, content):
        if query_cache is None or not content or not content.strip():
            return original_query_embedding(cache, content)
        cached = query_cache.get(content)
        if cached is not None:
            expected_dim = len(cache.embeddings[0]) if cache.embeddings else cached.shape[0]
            if cached.shape != (expected_dim,):
                raise ValueError(f'Persistent query vector has dimension {cached.shape}, expected {(expected_dim,)}')
            audit.query_embedding_cache = query_cache.snapshot()
            return cached
        vector = original_query_embedding(cache, content)
        query_cache.put(content, vector)
        audit.query_embedding_cache = query_cache.snapshot()
        return vector

    def recall(instance, query, *args, **kwargs):
        if kwargs.get('max_hops', 0) or kwargs.get('expand_limit', 0):
            raise ValueError('Global recall adapter is restricted to zero-hop initial recall')
        result = (global_node_recall(instance, query, top_k) if policy == 'global'
                  else global_rerank_node_recall(instance, query, top_k, rerank_candidate_k, reranker_model)
                  if policy == 'global_rerank' else
                  routed_node_recall(instance, query, policy, top_k, rerank_candidate_k, reranker_model))
        with audit.lock:
            audit.records.append({'namespace': instance.cache.namespace,
                'question_sha256': hashlib.sha256(query.encode()).hexdigest(),
                **result['_global_recall_trace']})
        return result

    def budget(recalled, scale, base_limits):
        if '_global_recall_trace' not in recalled:
            return original_budget(recalled, scale, base_limits)
        if scale != 1:
            raise ValueError('Global top-k cannot be combined with per-layer budget scaling')
        result = dict(recalled)
        trace = result.pop('_global_recall_trace')
        return result, trace

    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(Neo4jHybridRecall, 'multi_layer_recall_with_expansion', recall))
            stack.enter_context(patch.object(qa_system, '_apply_initial_recall_budget', budget))
            if query_cache is not None:
                stack.enter_context(patch.object(UnifiedCache, 'get_query_embedding', get_query_embedding))
            if defer_navigation:
                stack.enter_context(apply_deferred_navigation(audit))
            yield audit
    finally:
        if query_cache is not None:
            query_cache.flush()
            audit.query_embedding_cache = query_cache.snapshot()
