"""Validate and report a global-top-k run using existing LOCOMO accounting."""
import sys
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from experiment import run_locomo_detail_grounding as experiment
from experiment.run_locomo_repaired_ablations import audit_data
from experiment.results.strategy_sweep_20261105.locomo_v2_full_control_20261109.analyze_full import conditional, indexed


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def recall_summary(rows):
    layers = Counter()
    node_types = Counter()
    cache_nodes = {}
    distinct_embeddings = distinct_texts = 0
    totals, fragments = Counter(), Counter()
    for (conversation, _), row in rows.items():
        trace = row['stats']['initial_recall']
        counts = {key: len(ids) for key, ids in trace['retained_ids_by_layer'].items()}
        layers.update(counts)
        totals[sum(counts.values())] += 1
        fragments[counts.get('layer0', 0)] += 1
        if conversation not in cache_nodes:
            namespace = f'locomo_recursive_patterns_t30_20261109_{conversation}'
            cache_nodes[conversation] = experiment.runner.read(experiment.runner.CACHE_ROOT / namespace / 'cache.json')['nodes']
        nodes = [cache_nodes[conversation][nid] for ids in trace['retained_ids_by_layer'].values() for nid in ids]
        node_types.update(node.get('type', 'unknown') for node in nodes)
        distinct_embeddings += len({node['embedding_idx'] for node in nodes})
        distinct_texts += len({' '.join(node.get('content', '').casefold().split()) for node in nodes})
    n = len(rows)
    return {'questions': n, 'mean_nodes': sum(k * v for k, v in totals.items()) / n,
        'mean_by_layer': {key: value / n for key, value in sorted(layers.items())},
        'mean_by_type': {key: value / n for key, value in sorted(node_types.items())},
        'mean_distinct_embedding_rows': distinct_embeddings / n,
        'mean_distinct_normalized_content': distinct_texts / n,
        'nodes_histogram': dict(totals), 'initial_fragment_histogram': dict(fragments),
        'questions_without_initial_fragment': fragments[0],
        'questions_with_initial_layer4plus': sum(any(ids for key, ids in row['stats']['initial_recall']['retained_ids_by_layer'].items()
            if int(key[5:]) >= 4) for row in rows.values())}


def expected_view(namespace, ablation):
    if ablation in ('none', 'no_fragment_hub', 'no_expansion', 'no_fragment_hub_no_expansion'):
        return {'removed_nodes': 0, 'removed_edges': 0}
    cache = experiment.runner.read(experiment.runner.CACHE_ROOT / namespace / 'cache.json')
    nodes = cache['nodes']
    if ablation == 'fragments_only':
        hidden = {nid for nid, node in nodes.items() if node.get('layer', -1) != 0}
        removed_edges = sum(edge.get('source') in hidden or edge.get('target') in hidden
            for edge in cache['edges'].values())
        return {'removed_nodes': len(hidden), 'removed_edges': removed_edges}
    minimum_layer = 3 if ablation in ('without_abstraction', 'without_abstraction_edges') else 4
    high = {nid for nid, node in nodes.items() if node.get('layer', -1) >= minimum_layer}
    removed_nodes = 0 if ablation == 'without_abstraction_edges' else len(high)
    removed_edges = sum(edge.get('source') in high or edge.get('target') in high
        for edge in cache['edges'].values())
    return {'removed_nodes': removed_nodes, 'removed_edges': removed_edges}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    directory = args.output.resolve()
    r = experiment.runner
    plan = r.read(directory / 'plan.json')
    outcome = r.read(directory / 'outcome.json')
    top_k = plan['initial_global_top_k']
    assert isinstance(top_k, int) and top_k > 0
    assert outcome['status'] == 'complete' and plan['expected_per_mode'] == 1540
    assert plan['initial_recall_policy'] in ('global', 'global_layer2', 'hierarchical', 'hybrid') and top_k > 0
    ablation = plan['qa_ablation']
    defer_navigation = plan.get('defer_navigation', False)
    rerank_candidate_k = plan.get('rerank_initial_candidates', 0)
    reranker_model = plan.get('reranker_model', '')
    assert isinstance(defer_navigation, bool) and isinstance(rerank_candidate_k, int) and isinstance(reranker_model, str)
    assert not rerank_candidate_k or (plan['initial_recall_policy'] == 'global_layer2' and rerank_candidate_k > top_k)
    assert not reranker_model or rerank_candidate_k
    assert ablation in ('none', 'layer3_only', 'without_abstraction', 'without_abstraction_edges', 'no_fragment_hub', 'fragments_only', 'no_expansion', 'no_fragment_hub_no_expansion')
    assert plan['capture_full_context'] is False
    assert r.sha(directory / 'executed_script.py') == plan['diagnostic_script_sha256']
    recall_code_changed = r.sha(PROJECT / 'experiment/qa_recall_policy.py') != plan['initial_recall_code_sha256']
    if recall_code_changed and plan['initial_recall_policy'] == 'hybrid':
        raise RuntimeError('Hybrid merge logic changed during this run')
    assert all(r.sha(Path(p)) == h for p, h in plan['protected_results_sha256'].items())
    experiment.load_prompt_pack(PROJECT / 'experiment/prompt_versions/locomo_recursive_full_20261109/v2/prompt_pack.json')
    if not r.RECURSIVE_LAYER_QA:
        r.configure_recursive_layer_qa()
    experiment.frozen_experiment()
    value = outcome['results']['detail_time']
    path = Path(value['qa']['path'])
    assert r.sha(path) == value['result_sha256']
    data, rows = indexed(path)
    assert value['tokens']['ledger_complete']
    usage_reconciled = value['metrics']['per_question_usage_reconciles']
    if not usage_reconciled:
        recovery = outcome.get('resume_recovery', {})
        differences = value['metrics']['global_minus_scored_question_usage']
        assert recovery.get('resumed_rows') == 27
        assert differences == recovery.get('unscored_attempt_usage') and differences
        assert all(amount >= 0 for amount in differences.values())
        assert not any('judge' in key or 'gpt-4o-mini' in key for key in differences)
    expected_removed_nodes = sum(expected_view(f'locomo_recursive_patterns_t30_20261109_{i}', ablation)['removed_nodes']
        for i in range(10))
    audit = audit_data(data, 'full_repeat', expected_options=plan['qa_options'], expected_removed_nodes=expected_removed_nodes)
    dataset = r.read(PROJECT / 'locomo/data/locomo10.json')
    categories, metadata, requests, recorded = Counter(), {}, Counter(), Counter()
    for conversation in data['conversation_results']:
        i = conversation['conversation_idx']
        result = conversation['result']
        namespace = f'locomo_recursive_patterns_t30_20261109_{i}'
        assert result['namespace'] == namespace and result['ablation_view'] == expected_view(namespace, ablation)
        source = [q for q in dataset[i]['qa'] if q['category'] != 5]
        for row in result['results']:
            q = source[row['index'] - 1]
            assert (row['question'], row['expected_answer'], row['category']) == (q['question'], str(q['answer']), q['category'])
            assert not row.get('error') and row['evaluation']['score'] == int(row['evaluation']['label'] == 'CORRECT')
            categories[str(row['category'])] += 1
            stats = row['stats']
            trace = stats['initial_recall']
            policy = trace['candidate_pool_policy']
            assert policy in ('global_vector_top_k_no_layer_quotas', 'global_layer2', 'hierarchical', 'hybrid')
            assert trace['global_top_k'] == top_k
            routed = policy in ('global_layer2', 'hierarchical', 'hybrid')
            if ablation == 'fragments_only':
                assert trace['candidate_nodes'] == trace['retained_nodes'] == stats['recalled_nodes'] <= top_k
                assert stats['expansion_calls'] == 0 and set(stats['evidence_nodes_by_layer']) <= {'0'}
            elif routed:
                if policy == 'hierarchical':
                    assert trace['candidate_nodes'] == trace['retained_nodes'] <= top_k
                else:
                    assert trace['candidate_nodes'] == trace['retained_nodes'] == top_k
                assert stats['recalled_nodes'] == trace['retained_nodes'] + len(trace['source_fragment_ids'])
                if ablation in ('no_expansion', 'no_fragment_hub_no_expansion'):
                    assert stats['expansion_calls'] == 0 and set(stats['evidence_nodes_by_layer']) <= {'0', '2'}
            else:
                assert trace['candidate_nodes'] == trace['retained_nodes'] == stats['recalled_nodes'] == top_k
                if ablation == 'no_fragment_hub_no_expansion':
                    assert stats['expansion_calls'] == 0
            assert not trace.get('limits', {}) and not trace.get('baseline_limits', {}) and not trace['layer_quotas']
            ranked = trace['ranked_nodes']
            assert len(ranked) == len({node['id'] for node in ranked}) == trace['retained_nodes']
            if policy != 'hybrid' and not rerank_candidate_k:
                assert all(a['similarity'] >= b['similarity'] - 1e-6 for a, b in zip(ranked, ranked[1:]))
            expected_ids = set(trace['retained_ids_by_layer']['layer2']) if routed else {
                nid for ids in trace['retained_ids_by_layer'].values() for nid in ids}
            assert {node['id'] for node in ranked} == expected_ids
            assert not trace['initial_graph_queries'] and not stats['source_fragment_lookup_calls']
            assert stats['fragment_access_policy'] == 'retrieved_only'
            assert stats['graph_expansion_depth'] == 2 and stats['graph_expansion_limit'] == 50
            assert len(stats['graph_expansion_trace']) == stats['expansion_calls'] <= 2
            assert sum(bool(p['executed_seeds']) for p in stats['retrieval_trace']) == stats['expansion_calls']
            assert all(p['need_more_evidence'] is True and set(p['executed_seeds']) <= set(p['expansion_seeds'])
                for p in stats['retrieval_trace'] if p['executed_seeds'])
            assert all(t['retrieved_fragment_ids'] == t['context_fragment_ids'] for t in stats['fragment_access_trace'])
            for t in stats['evidence_selection_trace']:
                s = t['selection']
                assert s['policy']['token_budget'] == 8000 and s['policy']['max_fragments'] == 12 and s['policy']['max_blocks'] == 64
                if s.get('selection_mode') == 'query_matched_blocks_unbounded':
                    assert s['selected_fragments'] <= s['available_fragments'] and s['selected_blocks'] <= s['available_blocks']
                else:
                    assert s['selected_tokens'] <= 8000 and s['selected_fragments'] <= 12 and s['selected_blocks'] <= 64
            recorded[namespace, hashlib.sha256(row['question'].encode()).hexdigest(), digest(trace)] += 1
        for model, info in result['model_response_metadata'].items():
            assert info['calls'] == result['usage_stats']['by_model'][model]['calls']
            target = metadata.setdefault(model, {'calls': 0, 'response_models': Counter(), 'finish_reasons': Counter()})
            target['calls'] += info['calls']
            target['response_models'].update(info['response_models'])
            target['finish_reasons'].update(info['finish_reasons'])
        for kind, info in result['request_stats'].items():
            requests.update({kind + '_' + key: v for key, v in info.items()})
    assert len(rows) == 1540 and categories == Counter({'1': 282, '2': 321, '3': 96, '4': 841})
    view_trace = Counter()
    for row in rows.values():
        stats = row['stats']
        if ablation == 'without_abstraction':
            assert all(node['layer'] <= 2 for node in stats['initial_recall']['ranked_nodes'])
        for trace in stats['graph_expansion_trace']:
            view_trace['queries'] += 1
            returned = trace['returned_nodes']
            view_trace['returned_nodes'] += len(returned)
            if ablation == 'without_abstraction':
                assert all(node['layer'] <= 2 for node in returned)
            elif ablation == 'without_abstraction_edges':
                assert all(node['hops'] == 0 or node['layer'] < 3 for node in returned)
            elif ablation in ('no_fragment_hub', 'no_fragment_hub_no_expansion'):
                assert trace['block_fragment_intermediate'] is True
    if ablation in ('no_fragment_hub', 'no_fragment_hub_no_expansion'):
        view_audit = r.read(directory / 'detail_time_2_view_audit.json')
        view_trace['audited_attempt_queries'] = len(view_audit['positive_path_queries'])
        assert view_trace['audited_attempt_queries'] >= view_trace['queries']
        assert all(row['block_fragment_intermediate_forced'] and
            row.get('fragment_endpoints_allowed_at_any_hop', True)
            for row in view_audit['positive_path_queries'])
    temperature_audit = None
    if plan.get('temperature_zero'):
        assert data.get('temperature_zero') is True
        temperature_audit = r.read(directory / 'detail_time_2_temperature_audit.json')
        assert temperature_audit['temperature'] == 0 and temperature_audit['all_requests_forced_to_zero']
        assert temperature_audit['calls'] == requests['llm_calls']
        assert set(temperature_audit['calls_by_model']) <= {'gpt-4.1-mini', 'gpt-4o-mini'}
        assert temperature_audit['calls_by_model'].get('gpt-4.1-mini', 0) >= metadata['gpt-4.1-mini']['calls']
        assert temperature_audit['calls_by_model'].get('gpt-4o-mini', 0) >= 1540
        assert all(call['temperature'] == 0 for call in temperature_audit['request_records'])
    runtime = r.read(directory / 'detail_time_2_recall_audit.json')
    intercepted = Counter()
    for entry in runtime['records']:
        trace = {key: v for key, v in entry.items() if key not in ('namespace', 'question_sha256')}
        intercepted[entry['namespace'], entry['question_sha256'], digest(trace)] += 1
    assert intercepted == recorded and len(runtime['records']) == 1540
    policy_audit = {}
    navigation = runtime.get('navigation_records', [])
    if defer_navigation:
        expected_navigation = Counter((entry['namespace'], entry['question_sha256']) for entry in runtime['records'])
        actual_navigation = Counter((entry['namespace'], entry['question_sha256']) for entry in navigation)
        assert actual_navigation == expected_navigation and len(navigation) == 1540
        by_key = {}
        for entry in navigation:
            by_key.setdefault((entry['namespace'], entry['question_sha256']), []).append(entry)
        for (conversation, _), row in rows.items():
            key = (f'locomo_recursive_patterns_t30_20261109_{conversation}', hashlib.sha256(row['question'].encode()).hexdigest())
            entry = by_key[key].pop(0)
            assert entry['preview_free_calls'] == 1
            assert entry['deferred_repairs'] == entry['deferred_decision_calls'] <= 1
            assert entry['completed_without_navigation'] == (entry['deferred_decision_calls'] == 0)
            if entry['deferred_repairs']:
                assert 'deferred_navigation_required' in row['stats']['retrieval_trace'][0]['issues']
                assert row['stats']['retrieval_plan_repair_calls'] == 1
        assert all(not remaining for remaining in by_key.values())
        policy_audit['navigation'] = {'questions': len(navigation),
            'completed_without_navigation': sum(entry['completed_without_navigation'] for entry in navigation),
            'deferred_decision_calls': sum(entry['deferred_decision_calls'] for entry in navigation)}
    else:
        assert not navigation
    if rerank_candidate_k:
        expected_rerank_policy = f'cross_encoder:{reranker_model}' if reranker_model else 'weighted_terms_whole_layer2'
        for entry in runtime['records']:
            assert entry['rerank_candidate_k'] == rerank_candidate_k
            assert entry['rerank_policy'] == expected_rerank_policy
            assert len(entry['global_candidate_ids']) == rerank_candidate_k
            assert len(entry['faiss_top_k_ids']) == top_k
            assert set(entry['rerank_added_ids']) <= set(entry['retained_ids_by_layer']['layer2'])
            assert not set(entry['rerank_added_ids']) & set(entry['faiss_top_k_ids'])
        policy_audit['rerank'] = {'candidate_k': rerank_candidate_k, 'model': reranker_model,
            'questions_with_added_nodes': sum(bool(entry['rerank_added_ids']) for entry in runtime['records']),
            'added_nodes': sum(len(entry['rerank_added_ids']) for entry in runtime['records'])}
    assert metadata['gpt-4.1-mini']['calls'] == value['tokens']['calls'] and metadata['gpt-4o-mini']['calls'] == 1540
    full_path = Path(plan['reference_results']['v2_full_control'])
    _, reference = indexed(full_path)
    pair = outcome['reference_comparisons']['detail_time_vs_v2_full_control']
    paired_path = directory / 'detail_time_vs_v2_full_control_rows.json'
    if paired_path.exists():
        paired_rows = r.read(paired_path)
    else:
        with (directory / 'paired_rows.jsonl').open(encoding='utf-8') as handle:
            paired_rows = [record['data'] for record in map(json.loads, handle)
                if record['comparison'] == 'detail_time_vs_v2_full_control']
    by_category = {}
    for category in ('1', '2', '3', '4'):
        group = [p for p in paired_rows if str(p['reference']['category']) == category]
        by_category[category] = {'questions': len(group),
            'reference_shared_correct': sum(p['reference_score'] for p in group),
            'candidate_shared_correct': sum(p['candidate_score'] for p in group),
            'rescued': sum(p['reference_score'] < p['candidate_score'] for p in group),
            'regressed': sum(p['reference_score'] > p['candidate_score'] for p in group)}
    analysis = {'status': 'complete', 'reference': str(full_path), 'pair': pair, 'paired_by_category': by_category,
        'recall': {'full': recall_summary(reference), f'global_top{top_k}': recall_summary(rows)},
        'conditional_metrics': {'full': conditional(reference), f'global_top{top_k}': conditional(rows)},
        'audit': audit, 'request_stats': dict(requests), 'model_response_metadata': metadata,
        'view_trace_compliance': dict(view_trace), 'experimental_policy': policy_audit,
        'limitations': ['Both per-layer distribution and total initial node budget change.',
            'Full1338 is the existing same-prompt run; generation/Judge and cross-time API variability remain.',
            f'Navigation previews and subsequent explicit expansion may select nodes outside initial top{top_k}.',
            'All layers compete including Fragments; no minimum Fragment quota or content-deduplication rule.',
            'Configured-cost estimate, not provider billing. Default Full unchanged.']}
    r.write(directory / 'global_recall_analysis.json', analysis)
    artifact_names = ['plan.json', 'outcome.json', 'executed_script.py', 'detail_time_2_recall_audit.json',
        'global_recall_analysis.json', 'preflight.json', 'per_question_metrics.csv', 'per_category_metrics.csv']
    if temperature_audit is not None:
        artifact_names.append('detail_time_2_temperature_audit.json')
    if (directory / 'model_preflight.json').exists():
        artifact_names.append('model_preflight.json')
    r.write(directory / 'final_validation.json', {'status': 'complete', 'checked_at': datetime.now().isoformat(),
        'questions': 1540, 'categories': dict(categories), 'errors': 0, f'initial_global_top{top_k}_verified': True,
        'runtime_audit_matches_all_1540_questions': True, 'provider_usage_reconciled': usage_reconciled,
        'provider_usage_fully_accounted': True,
        'unscored_attempt_usage': None if usage_reconciled else value['metrics']['global_minus_scored_question_usage'],
        'old_full_and_source_preserved': True, 'request_stats': dict(requests),
        'temperature_zero_verified': temperature_audit is not None,
        'recall_code_changed_since_execution': recall_code_changed,
        'recall_code_change_scope': None if not recall_code_changed else 'Hybrid merge deduplication only; A/B behavior unchanged',
        'new_model_calls_in_validation': 0,
        'artifacts_sha256': {str(directory / name): r.sha(directory / name) for name in artifact_names}})
    print({'status': 'complete', 'correct': value['qa']['correct'], 'qa_tokens': value['tokens']['total_tokens'],
        'paired_by_category': by_category, 'recall': analysis['recall']}, flush=True)


if __name__ == '__main__':
    main()
