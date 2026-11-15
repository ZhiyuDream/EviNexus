"""Aggregate LOCOMO ablation accuracy, usage, latency and integration audits."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
import hashlib
import os
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import Config
from core.infrastructure import LLMClient, UnifiedCache, UsageLedger, parse_llm_json
from experiment.run_longmemeval import atomic_json


PRICES = {
    'gpt-4.1-mini': (0.40, 1.60),
    'gpt-4.1': (2.00, 8.00),
    'gpt-5-mini': (0.25, 2.00),
    'gpt-4o-mini': (0.15, 0.60),
    'text-embedding-3-small': (0.02, 0.0),
}
QUERY_COUNTS = [1, 10, 100, 1000, 10000]


def empty_usage():
    return {'models': defaultdict(lambda: [0, 0, 0]),
            'operations': defaultdict(lambda: [0, 0, 0, 0])}


def add_usage(target, usage):
    for model, row in usage.get('by_model', {}).items():
        target['models'][model][0] += row['calls']
        target['models'][model][1] += row['input_tokens']
        target['models'][model][2] += row['output_tokens']
    for operation, row in usage.get('by_operation', {}).items():
        target['operations'][operation][0] += row['calls']
        target['operations'][operation][1] += row['input_tokens']
        target['operations'][operation][2] += row['output_tokens']
        target['operations'][operation][3] += row['latency_seconds']


def model_cost(model, input_tokens, output_tokens):
    if model not in PRICES:
        raise ValueError(f'No price configured for {model}')
    input_price, output_price = PRICES[model]
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


def usage_cost(usage, exclude_judge=False, allow_unpriced=False):
    if allow_unpriced and any(model not in PRICES for model in usage['models']):
        return None
    cost = sum(model_cost(model, row[1], row[2]) for model, row in usage['models'].items())
    if exclude_judge:
        row = usage['operations'].get('judge', [0, 0, 0, 0])
        cost -= model_cost('gpt-4o-mini', row[1], row[2])
    return cost


def serializable_usage(usage):
    return {
        'by_model': {key: {'calls': row[0], 'input_tokens': row[1], 'output_tokens': row[2]}
                     for key, row in usage['models'].items()},
        'by_operation': {key: {'calls': row[0], 'input_tokens': row[1],
                               'output_tokens': row[2], 'latency_seconds': row[3]}
                         for key, row in usage['operations'].items()},
    }


def percentile(values, q):
    return float(np.percentile(np.asarray(values, dtype=float), q)) if values else None


def flatten_qa(data):
    if data.get('all_conversations'):
        return [row for conversation in data['conversation_results']
                for row in conversation['result']['results']]
    return data['results']


def distribution(values):
    """Keep distribution units in the caller's field name; empty samples stay empty."""
    values = list(values)
    return {'count': len(values), 'sum': float(sum(values)),
        'mean': float(np.mean(values)) if values else None,
        'std': float(np.std(values)) if values else None,
        'min': float(min(values)) if values else None, 'max': float(max(values)) if values else None,
        **{f'p{q}': percentile(values, q) for q in (50, 90, 95, 99)}}


def graph_depth_metrics(data, qa_model='gpt-4.1-mini'):
    """Read-only summaries of question-local counters and executed graph-query traces."""
    from core.infrastructure.usage_ledger import merge_usage_snapshots
    rows = flatten_qa(data)
    def summarize(group):
        traces = [t for r in group for t in r['stats']['graph_expansion_trace']]
        positive_nodes = [n for t in traces for n in t['returned_nodes'] if n['hops'] > 0]
        seed_nodes = [n for t in traces for n in t['returned_nodes'] if n['hops'] == 0]
        usage = merge_usage_snapshots(*(r['question_usage'] for r in group))
        timing = {key: distribution(r['timing'][key] for r in group) for key in (
            'qa_seconds', 'judge_seconds', 'qa_and_judge_seconds',
            'queue_wait_seconds', 'submission_to_scored_seconds')}
        timing.update({key + '_seconds': distribution(r['stats']['phase_timing_seconds'][key] for r in group)
            for key in ('initial_recall', 'initial_navigation')})
        timing['graph_query_seconds'] = distribution(t['query_seconds'] for t in traces)
        timing['graph_seconds_per_question'] = distribution(
            sum(t['query_seconds'] for t in r['stats']['graph_expansion_trace']) for r in group)
        selections = [s['selection'] for r in group for s in r['stats']['evidence_selection_trace']]
        correct = sum(r['evaluation']['score'] for r in group)
        return {'questions': len(group), 'correct': correct,
            'accuracy': correct / len(group) if group else None,
            'latency': timing, 'usage': usage,
            'per_question': {model: {key: distribution(
                r['question_usage']['by_model'].get(model, {}).get(key, 0) for r in group)
                for key in ('calls', 'input_tokens', 'output_tokens', 'total_tokens', 'latency_seconds')}
                for model in (qa_model, 'gpt-4o-mini', 'text-embedding-3-small')},
            'expansion': {'calls': len(traces),
                'questions_expanded': sum(bool(r['stats']['expansion_calls']) for r in group),
                'round_count_distribution': dict(Counter(str(r['stats']['expansion_calls']) for r in group)),
                'logical_qa_calls_distribution': dict(Counter(str(r['stats']['answer_llm_calls']) for r in group)),
                'added_nodes_per_question': distribution(r['stats']['expanded_nodes'] for r in group),
                'returned_new_neighbors_per_query': distribution(
                    sum(n['hops'] > 0 for n in t['returned_nodes']) for t in traces),
                'seed_count_per_query': distribution(len(t['seed_ids']) for t in traces),
                'returned_neighbor_hops': dict(Counter(str(n['hops']) for n in positive_nodes)),
                'returned_neighbor_layers': dict(Counter(str(n['layer']) for n in positive_nodes)),
                'hydrated_seeds': len(seed_nodes),
                'hydrated_seeds_new_to_evidence': sum(not n['was_in_evidence'] for n in seed_nodes),
                'new_neighbor_cap_hits': sum(t.get('neighbor_policy', 'capped') == 'capped' and
                    sum(n['hops'] > 0 for n in t['returned_nodes']) == t.get('neighbor_limit', 50) for t in traces),
                'queries_above_prior_50_neighbors': sum(sum(n['hops'] > 0 for n in t['returned_nodes']) > 50 for t in traces),
                'queries_reaching_max_depth': sum(any(n['hops'] == t['query_depth'] for n in t['returned_nodes']) for t in traces),
                'zero_new_evidence_queries': sum(not any(not n['was_in_evidence'] for n in t['returned_nodes']) for t in traces)},
            'decisions': {'repair_calls': sum(r['stats'].get('retrieval_plan_repair_calls', 0) for r in group),
                'stop_reasons': dict(Counter(r['stats']['stop_reason'] for r in group))},
            'node_windows': {'contexts': sum(len(r['stats'].get('node_window_trace', [])) for r in group),
                **{key: distribution(t[key] for r in group for t in r['stats'].get('node_window_trace', []))
                    for key in ('selected_expanded_tokens', 'selected_structured_tokens', 'selection_seconds')},
                **{key: distribution(len(t[key]) for r in group for t in r['stats'].get('node_window_trace', []))
                    for key in ('candidate_expanded_ids', 'selected_expanded_ids', 'omitted_expanded_ids')},
                'retained_full_pool_nodes_per_question': distribution(r['stats']['recalled_nodes'] + r['stats']['expanded_nodes'] for r in group),
                'displayed_structured_nodes_per_question': distribution(sum(v for k, v in r['stats']['evidence_nodes_by_layer'].items() if k != '0') for r in group)},
            'evidence_windows': {key: distribution(s.get(key, 0) for s in selections) for key in (
                'available_fragments', 'selected_fragments', 'selected_blocks', 'selected_tokens')},
            'final_evidence_nodes_by_layer': dict(sum((Counter(r['stats']['evidence_nodes_by_layer']) for r in group), Counter()))}
    overall = summarize(rows)
    overall['by_category'] = {str(c): summarize([r for r in rows if r['category'] == c]) for c in (1, 2, 3, 4)}
    overall['expanded_questions'] = summarize([r for r in rows if r['stats']['expansion_calls']])
    global_usage = merge_usage_snapshots(*(c['result']['usage_stats'] for c in data['conversation_results']))
    differences = {}
    for group in ('by_model', 'by_operation'):
        for name in global_usage[group].keys() | overall['usage'][group].keys():
            for key in ('calls', 'input_tokens', 'output_tokens', 'total_tokens'):
                delta = global_usage[group].get(name, {}).get(key, 0) - overall['usage'][group].get(name, {}).get(key, 0)
                if delta:
                    differences[f'{group}/{name}/{key}'] = delta
    overall['per_question_usage_reconciles'] = not differences
    overall['global_minus_scored_question_usage'] = differences
    overall['global_usage_including_any_unscored_attempts'] = global_usage
    overall['batch_measurements'] = data.get('batch_measurements', {})
    wall = sum(a['seconds'] for a in overall['batch_measurements'].get('attempts', []))
    overall['batch_wall_seconds'] = wall
    overall['scored_questions_per_minute'] = 60 * len(rows) / wall if wall else None
    overall['measurement_scope'] = {
        'question_usage': 'Synchronous per-thread deltas include QA/Judge/embedding and returned retry usage. Global differences identify usage outside scored rows.',
        'graph': 'One trace per executed graph call, before evidence-window selection. New endpoints are filtered before cap; hydrated seeds have hops=0.',
        'latency': 'Monotonic wall time; QA excludes Judge/queue. API latency sums may overlap across workers. Batch includes cache/setup and scoring.',
        'evidence': 'Window distributions are per answer call, including planning corrections.',
        'resources': 'Worker process CPU deltas and process-lifetime peak RSS; Neo4j/remote API resources are outside this process.',
        'retry_limit': 'Failed attempts without returned provider usage have unknown token cost.'}
    return overall


def export_graph_depth_metrics(directory, results, qa_model='gpt-4.1-mini', max_layer=4):
    """Export the existing raw traces and summaries, without regenerating answers or grades."""
    import csv
    directory = Path(directory)
    max_depth = max(int(arm.rsplit('_', 1)[1]) for arm in results)
    questions, categories = [], []
    for arm, value in results.items():
        path = directory / arm / 'qa_full/results.json'
        data = json.loads(path.read_text()); metrics = value['metrics']
        atomic_json(path.parent / 'metrics.json', metrics)
        for conv in data['conversation_results']:
            for row in conv['result']['results']:
                stats = row['stats']; traces = stats['graph_expansion_trace']
                nodes = [n for t in traces for n in t['returned_nodes']]
                returned_new = sum(not n['was_in_evidence'] for n in nodes)
                # rerank/cap是有意的证据筛选，允许返回数>入上下文数；只拦截真正的丢失
                if returned_new < stats['expanded_nodes']:
                    raise ValueError('Returned new nodes were lost before evidence admission')
                first, last = [stats['evidence_selection_trace'][i]['selection'] for i in (0, -1)]
                record = {'arm': arm, 'depth': int(arm.rsplit('_', 1)[1]),
                    'conversation': conv['conversation_idx'], 'index': row['index'],
                    'source_question_index': (data['source_indices_by_conversation'][str(conv['conversation_idx'])][row['index']-1]
                        if data.get('source_indices_by_conversation') else row['index']),
                    'namespace': conv['result']['namespace'], 'category': row['category'],
                    'correct': row['evaluation']['score'], 'question': row['question'],
                    'expected_answer': row['expected_answer'], 'answer': row['answer'], **row['timing'],
                    **{k + '_seconds': v for k, v in stats['phase_timing_seconds'].items()},
                    'logical_qa_calls': stats['answer_llm_calls'], 'expansion_calls': stats['expansion_calls'],
                    'graph_seconds': sum(t['query_seconds'] for t in traces), 'expanded_nodes': stats['expanded_nodes'],
                    'retrieved_pool_nodes': stats['recalled_nodes'] + stats['expanded_nodes'],
                    'displayed_structured_nodes': sum(v for k, v in stats['evidence_nodes_by_layer'].items() if k != '0'),
                    'new_seed_evidence_nodes': sum(n['hops'] == 0 and not n['was_in_evidence'] for n in nodes),
                    'neighbor_cap_hits': sum(t.get('neighbor_policy', 'capped') == 'capped' and
                        sum(n['hops'] > 0 for n in t['returned_nodes']) == t.get('neighbor_limit', 50) for t in traces),
                    **{'returned_distance_' + str(h): sum(n['hops'] == h for n in nodes) for h in range(max_depth + 1)},
                    **{'neighbor_layer_' + str(h): sum(n['hops'] > 0 and n['layer'] == h for n in nodes) for h in range(max_layer+1)},
                    'initial_recalled_nodes': stats['recalled_nodes'],
                    'final_evidence_nodes': sum(stats['evidence_nodes_by_layer'].values()),
                    'final_evidence_fragments': stats['fragment_context_count'],
                    'initial_raw_tokens': first['selected_tokens'], 'final_raw_tokens': last['selected_tokens'],
                    'final_raw_blocks': last['selected_blocks'], 'final_raw_fragments': last['selected_fragments'],
                    'repair_calls': stats['retrieval_plan_repair_calls'], 'stop_reason': stats['stop_reason'],
                    'coverage_format_valid': row.get('coverage', {}).get('valid'),
                    'first_prompt_sha256': stats['evidence_selection_trace'][0]['prompt_sha256']}
                for label, model in [('qa', qa_model), ('judge', 'gpt-4o-mini'), ('embedding', 'text-embedding-3-small')]:
                    for key in ('calls', 'input_tokens', 'output_tokens', 'total_tokens', 'latency_seconds'):
                        record[label + '_api_' + key] = row['question_usage']['by_model'].get(model, {}).get(key, 0)
                questions.append(record)
        for category, group in [('all', metrics), *metrics['by_category'].items()]:
            usage = group['usage']['by_model'].get(qa_model, {}); lat = group['latency']['qa_seconds']; e = group['expansion']
            categories.append({'arm': arm, 'depth': int(arm.rsplit('_', 1)[1]), 'category': category,
                'questions': group['questions'], 'correct': group['correct'], 'accuracy_percent': 100 * group['accuracy'],
                **{'qa_' + k: usage.get(k, 0) for k in ('calls', 'input_tokens', 'output_tokens', 'total_tokens')},
                **{'qa_' + k + '_seconds': lat[k] for k in ('mean', 'p50', 'p95', 'p99')},
                'judge_mean_seconds': group['latency']['judge_seconds']['mean'],
                'expanded_questions': e['questions_expanded'], 'graph_calls': e['calls'],
                'graph_mean_seconds': group['latency']['graph_query_seconds']['mean'],
                'neighbor_cap_hits': e['new_neighbor_cap_hits'], 'zero_new_evidence_queries': e['zero_new_evidence_queries'],
                **{'returned_distance_' + str(h): e['returned_neighbor_hops'].get(str(h), 0) for h in range(1, max_depth + 1)}})
    exports = {}
    for name, rows in [('per_question_metrics.csv', questions), ('per_category_metrics.csv', categories)]:
        path = directory / name
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        exports[name] = {'rows': len(rows), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    return exports


def compare_with_shared_judge(reference_path, candidate_path, expected_count=1540, include_rows=False):
    """Offline paired view with one grade per exact question/gold/answer.

    Reference grades seed the snapshot in dataset order, including WRONG.
    Raw model outputs and historical headline scores are never overwritten.
    """
    def read(path):
        data = json.loads(Path(path).read_text())
        if 'conversation_results' in data:
            rows = {(c['conversation_idx'], r['index']): r
                    for c in data['conversation_results'] for r in c['result']['results']}
        else:
            rows = {r['question_id']: r for r in data['results']}
        assert len(rows) == expected_count
        return rows
    reference, candidate = read(reference_path), read(candidate_path)
    assert reference.keys() == candidate.keys()
    for key in reference:
        kind = 'category' if 'category' in reference[key] else 'question_type'
        assert all(reference[key][f] == candidate[key][f] for f in ('question', 'expected_answer', kind))
    cache, normalized, conflicts, reused = {}, {}, [], 0
    for name, rows in [('reference', reference), ('candidate', candidate)]:
        normalized[name] = {}
        for position in sorted(rows):
            row = rows[position]
            key = hashlib.sha256(json.dumps([row['question'], row['expected_answer'], row['answer']],
                                           ensure_ascii=False).encode()).hexdigest()
            score = row['evaluation']['score']
            if key in cache:
                if cache[key]['score'] != score:
                    conflicts.append({'source': name, 'position': position, 'raw_score': score,
                                      'snapshot_score': cache[key]['score']})
                if name == 'candidate' and cache[key]['source'] == 'reference':
                    reused += 1
            else:
                cache[key] = {'score': score, 'source': name}
            normalized[name][position] = cache[key]['score']
    before, after = normalized['reference'], normalized['candidate']
    result = {'reference': str(reference_path), 'candidate': str(candidate_path), 'total': expected_count,
            'policy': 'exact question/gold/answer; first reference grade by dataset position, including WRONG; candidate-only keys use first candidate grade',
            'reference_raw_correct': sum(r['evaluation']['score'] for r in reference.values()),
            'candidate_raw_correct': sum(r['evaluation']['score'] for r in candidate.values()),
            'reference_snapshot_correct': sum(before.values()), 'candidate_snapshot_correct': sum(after.values()),
            'rescued': sum(not before[k] and after[k] for k in before),
            'regressed': sum(before[k] and not after[k] for k in before),
            'candidate_answers_reusing_reference_grade': reused, 'conflicting_raw_grades': conflicts,
            'scope': 'derived evaluation view; raw answers and grades unchanged; no new judge calls'}
    if include_rows:
        result['paired_rows'] = [{'position': list(key) if isinstance(key, tuple) else key,
                                 'reference': reference[key], 'candidate': candidate[key],
                                 'reference_score': before[key], 'candidate_score': after[key]}
                                for key in sorted(reference)]
    return result


def analyze_expansion_effects(root):
    """Descriptive paired audit; no QA, embedding, or Judge calls."""
    root = Path(root)
    directory = root / 'locomo_repaired_ablations_20261107'
    paths = {arm: directory / ('repaired_qa_' + arm) / 'qa_full/results.json'
             for arm in ('full_repeat', 'without_expansion')}
    pair = compare_with_shared_judge(paths['full_repeat'], paths['without_expansion'], include_rows=True)
    rows = pair.pop('paired_rows')
    groups = defaultdict(Counter)
    cases = []
    for row in rows:
        full, initial = row['reference'], row['candidate']
        category = str(full['category'])
        expanded = full['stats']['expansion_calls'] > 0
        full_score, initial_score = row['reference_score'], row['candidate_score']
        first = full['stats']['retrieval_trace'][0]
        for name in (category, 'all', category + ('_expanded' if expanded else '_not_expanded'),
                     'all' + ('_expanded' if expanded else '_not_expanded')):
            stats = groups[name]
            stats['questions'] += 1
            stats['full_correct'] += full_score
            stats['initial_only_correct'] += initial_score
            stats['full_only_correct'] += bool(full_score and not initial_score)
            stats['initial_only_correct_flip'] += bool(initial_score and not full_score)
            stats['answer_text_changed'] += full['answer'] != initial['answer']
            if expanded:
                stats['first_plan_requested_more'] += first['need_more_evidence'] is True
                stats['first_plan_did_not_request_more'] += first['need_more_evidence'] is False
                stats['first_plan_had_no_seeds'] += not first['expansion_seeds']
                stats['first_executed_seeds_all_entities'] += bool(first.get('executed_seeds')) and all(
                    seed.startswith('entity_') for seed in first['executed_seeds'])
        if full_score != initial_score:
            cases.append(row)
    for stats in groups.values():
        stats['net_full_minus_initial'] = stats['full_correct'] - stats['initial_only_correct']
    caches = {}
    def node(conv, node_id, quote=''):
        if conv not in caches:
            path = root / 'locomo_adaptation_20261107/cache' / f'locomo_adapt_fixed_20261107_{conv}/cache.json'
            caches[conv] = json.loads(path.read_text())['nodes']
        value = caches[conv].get(node_id)
        if value is None:
            return None
        content = value.get('content', '')
        if len(content) > 1100:
            location = content.find(quote) if quote else 0
            location = max(0, location)
            content = content[max(0, location - 150):location + 550]
        return {'id': node_id, 'layer': value.get('layer'), 'conversation_time': value.get('conversation_time'),
                'absolute_time': value.get('absolute_time'), 'relative_time': value.get('relative_time'),
                'content_excerpt': content}
    notes = {
        (0, 1): 'Neither run expanded. Initial-only reason derives 7 May but answer says 6 May; cannot attribute this flip to graph expansion.',
        (0, 81): 'Full returns 21 October from fragment_19 dated 22 October: figurines bought yesterday. Initial-only abstains.',
        (3, 73): 'Full cites a correct 10 November planned visit plus an 11 November chat about turtles at the beach; final answer says 11 November. Related-event/date interference is a plausible mechanism, not a proven within-run overwrite.',
        (6, 40): 'Full reason correctly derives August 2019 from leaving in August 2022 after three years, but answer says August 2022.',
        (7, 13): 'event_5 already has absolute_time=26 January; Full reason also says 26 January, but answer says 25 January.',
        (8, 75): 'Original conversation and event_60 both say last Tuesday, 12 December. Gold says Thursday. Full and initial-only both answer 12 December, yet receive opposite grades: source/gold conflict and semantic grading inconsistency.',
        (9, 49): 'Original chat is 8 October and says last Friday; event_82 normalizes it to 29 September instead of 6 October. Both answers inherit the stored date; differing grades do not isolate expansion harm.',
        (1, 68): 'Full supplies clipboard usage and initial-only abstains; inspect event_54 and state_48 for actual supporting facts.',
        (9, 87): 'Full answers skiing while initial-only answers car restoration; fragment_9 explicitly links skiing to the Frank Ocean tour.',
        (4, 172): 'Full substitutes a forest photograph for a Middle-earth map after expansion: object/episode mismatch in the final evidence.',
        (0, 72): 'Multi-hop-labelled question retrieves a book title after expansion; the category is not a count of online retrieval rounds.',
        (5, 19): 'Multi-hop-labelled Pixie question is answered with breeder after expansion; initial-only abstains.'}
    examples = []
    all_by_position = {tuple(row['position']): row for row in rows}
    for position, note in notes.items():
        row = all_by_position[position]
        example = {'position': list(position), 'note': note,
            'category': row['reference']['category'], 'question': row['reference']['question'],
            'gold': row['reference']['expected_answer']}
        for side in ('reference', 'candidate'):
            answer = row[side]
            sources = [node(position[0], citation['id'], citation['quote'])
                       for citation in answer.get('coverage', {}).get('evidence', [])]
            example['full' if side == 'reference' else 'initial_only'] = {
                'answer': answer['answer'], 'reason': answer.get('reason'),
                'score': row[side + '_score'], 'expansion_calls': answer['stats']['expansion_calls'],
                'retrieval_trace': answer['stats']['retrieval_trace'], 'cited_memory_sources': sources}
        examples.append(example)
    dataset = json.loads((PROJECT_ROOT / 'locomo/data/locomo10.json').read_text())
    original_quotes = []
    import re
    for conv, expression in [(8, r'accident last Tuesday'), (9, r'Last Friday I went to the car show')]:
        conversation = dataset[conv]['conversation']
        for key, turns in conversation.items():
            if not re.fullmatch(r'session_\d+', key):
                continue
            for turn in turns:
                if re.search(expression, turn.get('text', ''), re.I):
                    original_quotes.append({'conversation': conv, 'session': key,
                        'date': conversation[key + '_date_time'], 'speaker': turn['speaker'], 'text': turn['text']})
    temporal_harmed_expanded = [r for r in cases if r['reference']['category'] == 2
        and r['reference']['stats']['expansion_calls'] > 0 and r['candidate_score'] > r['reference_score']]
    result = {'status': 'complete', 'recorded_at': datetime.now().isoformat(),
        'source_sha256': {arm: hashlib.sha256(path.read_bytes()).hexdigest() for arm, path in paths.items()},
        'paired_comparison': pair, 'groups': {key: dict(value) for key, value in groups.items()},
        'disagreements': cases, 'reviewed_examples': examples, 'original_conversation_checks': original_quotes,
        'temporal_expanded_harm_first_plans': [{'position': r['position'],
            **r['reference']['stats']['retrieval_trace'][0]} for r in temporal_harmed_expanded],
        'implementation_findings': [
            'Full fetches candidate connecting edges and neighbor/semantic previews before its first answer; initial-only omits those and sets remaining expansion budget to zero.',
            'Thus zero executed expansions does not imply identical initial model input across the two runs.',
            'Default fallback takes the first ten recalled non-Fragment nodes. Recall is concatenated by layer, so ten Layer1 entities can occupy this entire seed list.',
            'A failed sufficiency/citation check can trigger fallback even when the model returns need_more_evidence=false.',
            'Coverage validation verifies source IDs and quote substrings, not event/date entailment or answer/reason consistency.'],
        'limitations': [
            'Independent runs with different prompts and retrieval policies; descriptive subgroup comparisons are not isolated causal effects of executing expansion.',
            'Historical per-round answer text and full evidence windows were not saved. We cannot assert that a particular Full run answered correctly before expansion and then overwrote it.',
            'Reviewed cases expose some source/gold conflicts, normalization errors and semantic grading inconsistencies; original headline scores remain unchanged.',
            'Question category labels are used only for offline analysis; no category-based QA routing.'],
        'new_qa_calls': 0, 'new_embedding_calls': 0, 'new_judge_calls': 0}
    output = root / 'locomo_expansion_effect_audit_20261107.json'
    atomic_json(output, result)
    return result


def summarize_lme_structural(directory):
    """Audit layer masks and compare five matched LME QA arms, without API calls."""
    from experiment.run_longmemeval_adapted import ABLATIONS
    from experiment.run_strategy_sweep import lme_fused_audit, lme_adapter_audit
    directory = Path(directory); plan = json.loads((directory / 'plan.json').read_text())
    paths = {arm: directory / (arm + '.json') for arm in plan['arms']}
    result = {'status': 'complete', 'recorded_at': datetime.now().isoformat(), 'directory': str(directory),
        'source_unchanged': True, 'results': {}, 'pairs': {}, 'new_analysis_model_calls': 0}
    source_layers = defaultdict(dict)
    for row in plan['source']['layers']:
        source_layers[row['namespace']][str(row['layer'])] = row['count']
    for arm, path in paths.items():
        data = json.loads(path.read_text()); rows = data['results']
        if (data['status'] != 'complete' or data['scored'] != 430 or len(rows) != 430
                or data['settings']['qa_options'] != plan['arms'][arm]
                or data['code_sha256'] != plan['code_sha256']
                or data['qa_model'] != plan['models']['qa'] or data['judge_model'] != plan['models']['judge']):
            raise ValueError('Incomplete or mixed LME structural arm: ' + arm)
        calls = lme_fused_audit(data); adapter = lme_adapter_audit(data)
        usage, judge_usage = empty_usage(), empty_usage()
        removed = expanded_questions = source_lookups = repair_calls = 0
        for row in rows:
            stats = row['stats']; view = row['qa_graph_view']; ns = 'lme_' + row['question_id']
            expected_source = source_layers[ns]
            if view['source_nodes_by_layer'] != expected_source:
                raise ValueError('Cache/Neo4j source layers differ: ' + ns)
            maximum = int(ABLATIONS[arm].get('QA_MAX_LAYER', '0'))
            no_fragment = arm == 'without_fragment'
            visible = {k: v for k, v in expected_source.items()
                       if (not maximum or int(k) <= maximum) and (not no_fragment or k != '0')}
            if view['visible_nodes_by_layer'] != visible or view['removed_nodes'] != sum(expected_source.values()) - sum(visible.values()):
                raise ValueError('Memory-only graph mask differs from source layers')
            removed += view['removed_nodes']; expanded_questions += bool(stats['expansion_calls'])
            source_lookups += stats['source_fragment_lookup_calls']; repair_calls += stats['retrieval_plan_repair_calls']
            if stats['fragment_access_policy'] != 'retrieved_only' or stats['source_fragment_lookup_calls']:
                raise ValueError('LME ablation used automatic source retrieval')
            if stats['initial_recall']['scale'] != 1:
                raise ValueError('LME structural arms inherited the half-recall setting')
            if any(maximum and int(layer) > maximum for layer in stats['evidence_nodes_by_layer']):
                raise ValueError('Masked abstract evidence reached the answer')
            if no_fragment and (stats['fragment_context_count'] or stats['evidence_nodes_by_layer'].get('0')):
                raise ValueError('Fragment evidence reached the Fragment ablation')
            for access in stats['fragment_access_trace']:
                if access['retrieved_fragment_ids'] != access['context_fragment_ids']:
                    raise ValueError('An unretrieved source Fragment reached the answer')
            if arm == 'without_expansion' and (stats['fused_llm_calls'] != 1 or stats['expansion_calls']
                    or stats['expanded_nodes'] or any(stats['initial_navigation'].values())):
                raise ValueError('Initial-only LME accessed navigation or expanded evidence')
            if no_fragment and any(s['selected_tokens'] or s['available_fragments'] for s in row['adapter']['selection']):
                raise ValueError('Raw selected text reached the Fragment ablation')
            for trace in stats['retrieval_trace']:
                eligible = (trace['need_more_evidence'] is True and trace['expansion_seeds']
                            and trace['remaining_expansions'] > 0 and not trace.get('needs_repair'))
                if eligible and not trace['executed_seeds']:
                    raise ValueError('A legal affordable expansion request was dropped')
            add_usage(usage, row['usage_stats']); add_usage(judge_usage, row['judge_usage_stats'])
        serial = serializable_usage(usage); qa = serial['by_model'][data['qa_model']]
        if qa['calls'] != calls['qa_calls']:
            raise ValueError('QA provider usage differs from actual merged-call count')
        original = [r for r in rows if r['question_type'] != 'single-session-assistant']
        result['results'][arm] = {'correct': data['correct'], 'scored': data['scored'],
            'accuracy': data['correct'] / 430, 'summary': data['summary'],
            'original_four': {'correct': sum(r['evaluation']['score'] for r in original), 'total': 374},
            'temporal_acceptance': data['temporal_acceptance'], 'elapsed_seconds': data['elapsed_seconds'],
            'calls': calls, 'adapter_audit': adapter, 'masked_nodes': removed,
            'expanded_questions': expanded_questions, 'repair_calls': repair_calls, 'source_lookups': source_lookups,
            'qa_usage': qa, 'qa_total_tokens': qa['input_tokens'] + qa['output_tokens'],
            'qa_cost_usd': model_cost(data['qa_model'], qa['input_tokens'], qa['output_tokens']),
            'usage': serial, 'judge_usage': serializable_usage(judge_usage),
            'result_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        pair = compare_with_shared_judge(paths['full'], path, expected_count=430, include_rows=True)
        groups = defaultdict(Counter)
        for item in pair.pop('paired_rows'):
            ref, candidate = item['reference'], item['candidate']
            layer4 = any(int(k) > 3 and v for k, v in ref['qa_graph_view']['source_nodes_by_layer'].items())
            for label in ('all', 'category_' + ref['question_type'], 'with_layer4' if layer4 else 'without_layer4'):
                g = groups[label]; g['questions'] += 1
                g['full_correct'] += item['reference_score']; g['ablation_correct'] += item['candidate_score']
                g['rescued'] += not item['reference_score'] and bool(item['candidate_score'])
                g['regressed'] += bool(item['reference_score']) and not item['candidate_score']
        result['pairs'][arm] = {**pair, 'groups': {k: dict(v) for k, v in groups.items()}}
    result['scope'] = 'Same immutable graphs, original seed budget, current strict Fragment access, common LME date/prompt/window adapter. QA-view masks leave offline construction intact. Initial-only also disables graph/semantic navigation previews.'
    result['limitations'] = ['Independent answer generation and navigation traversal can vary.',
        'Only 102 Layer4 nodes exist; layer3-only differences on graphs without Layer4 measure run variation, not a Layer4 effect.']
    return result


def analyze_initial_budget_effects(root):
    """Offline paired analysis of evidence budget, navigation and expansion."""
    root = Path(root)
    directory = root / 'locomo_initial_budget_20261107'
    paths = {arm: directory / arm / 'qa_full/results.json' for arm in ('full', 'half_initial')}
    pair = compare_with_shared_judge(paths['full'], paths['half_initial'], include_rows=True)
    rows = pair.pop('paired_rows')
    groups = defaultdict(Counter); different_pools = []; examples = []
    for r in rows:
        full, half = r['reference'], r['candidate']
        fs, hs = full['stats'], half['stats']
        if fs['initial_recall']['candidate_ids_by_layer'] != hs['initial_recall']['candidate_ids_by_layer']:
            different_pools.append(r['position'])
        expanded = bool(fs['expansion_calls'] or hs['expansion_calls'])
        half_expanded = bool(hs['expansion_calls'])
        preview = bool(hs['initial_navigation']['discarded_seed_ids_in_preview'])
        labels = ['all', 'category_' + str(full['category']),
                  'either_expanded' if expanded else 'neither_expanded',
                  'half_expanded' if half_expanded else 'half_not_expanded',
                  'discarded_seeds_previewed' if preview else 'discarded_seeds_not_previewed']
        if half_expanded and not fs['expansion_calls']:
            labels.append('only_half_expanded')
        for label in labels:
            g = groups[label]; g['questions'] += 1
            g['full_correct'] += r['reference_score']; g['half_correct'] += r['candidate_score']
            g['rescued'] += not r['reference_score'] and bool(r['candidate_score'])
            g['regressed'] += bool(r['reference_score']) and not r['candidate_score']
            g['full_expanded_questions'] += bool(fs['expansion_calls'])
            g['half_expanded_questions'] += half_expanded
            g['full_qa_calls'] += fs['fused_llm_calls']; g['half_qa_calls'] += hs['fused_llm_calls']
            g['full_initial_nodes'] += fs['recalled_nodes']; g['half_initial_nodes'] += hs['recalled_nodes']
        if r['reference_score'] != r['candidate_score'] and len(examples) < 12:
            examples.append({'position': r['position'], 'question': full['question'],
                'gold_for_offline_review': full['expected_answer'], 'full_answer': full['answer'],
                'half_answer': half['answer'], 'full_score': r['reference_score'],
                'half_score': r['candidate_score'], 'full_initial_nodes': fs['recalled_nodes'],
                'half_initial_nodes': hs['recalled_nodes'], 'full_expansions': fs['expansion_calls'],
                'half_expansions': hs['expansion_calls'],
                'discarded_seed_ids_in_preview': hs['initial_navigation']['discarded_seed_ids_in_preview']})
    result = {'status': 'complete', 'recorded_at': datetime.now().isoformat(), 'paired': pair,
        'groups': {key: dict(value) for key, value in groups.items()}, 'review_examples': examples,
        'initial_candidate_pools': {'checked': len(rows), 'identical': len(rows) - len(different_pools),
                                    'different_positions': different_pools},
        'new_qa_calls': 0, 'new_judge_calls': 0, 'new_embedding_calls': 0,
        'source_sha256': {arm: hashlib.sha256(path.read_bytes()).hexdigest() for arm, path in paths.items()},
        'scope': 'Initial direct evidence budget is halved after the same vector search. Navigation preview and expansion budgets are unchanged; dropped seeds may still appear as truncated navigation previews. Actual prompt tokens are not constrained to half.',
        'limitations': ['Fresh independent QA runs include generation and navigation traversal variation.',
            'Expansion subsets are selected by model behavior and are descriptive, not causal estimates.']}
    atomic_json(root / 'locomo_initial_budget_pair_audit_20261107.json', result)
    return result


def analyze_event_graph_impact(root):
    """Offline matched-graph comparison; audit labels never enter QA."""
    root = Path(root)
    directory = root / 'locomo_event_graphs_full_20261107'
    paths = {arm: directory / arm / 'qa_full/results.json'
             for arm in ('event_merge', 'event_current')}
    data = {arm: json.loads(path.read_text()) for arm, path in paths.items()}
    pair = compare_with_shared_judge(paths['event_current'], paths['event_merge'], include_rows=True)
    rows = pair.pop('paired_rows')
    audit_path = PROJECT_ROOT / 'experiment/results/locomo_ablations/audit/event_merge_decisions.json'
    source = json.loads(audit_path.read_text())
    key = lambda d: (d['_cache_namespace'], d['existing_event_id'])
    wrong = {key(d) for d in source['decisions'] if d['judgment']['label'] == 'WRONG_MERGE'}
    last = {}
    for decision in source['decisions']:
        last[key(decision)] = decision
    last_wrong = {k for k, d in last.items() if d['judgment']['label'] == 'WRONG_MERGE'}
    namespaces = {c['conversation_idx']: c['result']['namespace']
                  for c in data['event_merge']['conversation_results']}
    caches = {ns: json.loads((PROJECT_ROOT / 'cache' / ns / 'cache.json').read_text())['nodes']
              for ns in namespaces.values()}
    exact_final = {k for k in last_wrong if caches[k[0]][k[1]]['content'].strip()
                   == last[k]['updated_content'].strip()}
    event_count = sum(n.get('type') == 'event' for nodes in caches.values() for n in nodes.values())
    groups = defaultdict(Counter)
    examples, positions, ordering_grade_conflicts = [], [], []
    for paired in rows:
        control, merge = paired['reference'], paired['candidate']
        conv, index = paired['position']; ns = namespaces[conv]
        comma_items = lambda answer: sorted(item.strip().casefold().rstrip('.')
                                            for item in answer.split(','))
        same_answer_items = (',' in control['answer'] and ',' in merge['answer']
                             and comma_items(control['answer']) == comma_items(merge['answer']))
        if same_answer_items and paired['reference_score'] != paired['candidate_score']:
            ordering_grade_conflicts.append({'position': [conv, index], 'question': merge['question'],
                'control_answer': control['answer'], 'merge_answer': merge['answer'],
                'control_score': paired['reference_score'], 'merge_score': paired['candidate_score'],
                'note': 'Same comma-separated items in a different order; retain raw grades, do not attribute this grading difference to EVENT merge.'})
        context = merge['replay_context']['context']
        event_ids = {n['id'] for n in context.get('layer2', [])}
        visible = sorted(i for i in event_ids if (ns, i) in wrong)
        final_visible = sorted(i for i in event_ids if (ns, i) in exact_final)
        citations = {c['id'] for c in merge.get('coverage', {}).get('evidence', [])}
        wrong_cited = sorted(i for i in citations if (ns, i) in wrong)
        final_wrong_cited = sorted(i for i in citations if (ns, i) in exact_final)
        raw_cited = any(i in caches[ns] and caches[ns][i].get('layer') == 0 for i in citations)
        labels = ['all', 'category_' + str(merge['category']),
                  'ever_wrong_event_visible' if visible else 'no_ever_wrong_event_visible',
                  'exact_final_wrong_visible' if final_visible else 'no_exact_final_wrong_visible']
        if wrong_cited:
            labels.append('ever_wrong_event_cited')
        if final_wrong_cited:
            labels.append('exact_final_wrong_cited')
        if visible and raw_cited:
            labels.append('wrong_event_visible_and_original_cited')
        for label in labels:
            g = groups[label]; g['questions'] += 1
            g['control_correct'] += paired['reference_score']; g['merge_correct'] += paired['candidate_score']
            g['raw_control_correct'] += control['evaluation']['score']; g['raw_merge_correct'] += merge['evaluation']['score']
            g['rescued'] += not paired['reference_score'] and bool(paired['candidate_score'])
            g['regressed'] += bool(paired['reference_score']) and not paired['candidate_score']
        positions.append({'position': [conv, index], 'category': merge['category'],
            'visible_ever_wrong_event_ids': visible, 'visible_exact_final_wrong_event_ids': final_visible,
            'cited_ever_wrong_event_ids': wrong_cited, 'cited_exact_final_wrong_event_ids': final_wrong_cited,
            'original_fragment_cited': raw_cited,
            'control_score': paired['reference_score'], 'merge_score': paired['candidate_score']})
        if visible and paired['reference_score'] and not paired['candidate_score']:
            examples.append({'position': [conv, index], 'question': merge['question'],
                'gold_for_offline_review': merge['expected_answer'], 'control_answer': control['answer'],
                'merge_answer': merge['answer'], 'merge_reason': merge['reason'],
                'same_comma_separated_answer_items': same_answer_items,
                'visible_ever_wrong_event_ids': visible, 'cited_ever_wrong_event_ids': wrong_cited,
                'cited_exact_final_wrong_event_ids': final_wrong_cited,
                'merge_validated_citations': merge.get('coverage', {}).get('evidence', []),
                'audited_updates': [{'event_id': event_id, 'final_content_excerpt': caches[ns][event_id]['content'][:1200],
                    'final_absolute_time': caches[ns][event_id].get('absolute_time'),
                    'last_update_label': last[(ns, event_id)]['judgment']['label'],
                    'last_update_reason': last[(ns, event_id)]['judgment'].get('reason', ''),
                    'last_update_previous_content': last[(ns, event_id)]['previous_content'],
                    'last_update_source_fragment': last[(ns, event_id)]['fragment_id']}
                    for event_id in visible]})
    raw_comparison = []
    for conv in range(10):
        merge = caches[namespaces[conv]]
        control = json.loads((PROJECT_ROOT / 'cache' / f'locomo_ab_event_current_{conv}/cache.json').read_text())['nodes']
        fragments = lambda nodes: {n['id']: (n['content'], n.get('conversation_time'))
                                   for n in nodes.values() if n.get('layer') == 0}
        a, b = fragments(merge), fragments(control)
        raw_comparison.append({'conversation': conv, 'merge_fragments': len(a), 'control_fragments': len(b),
                               'identical_fragment_ids_text_and_dates': a == b})
    result = {'status': 'complete', 'recorded_at': datetime.now().isoformat(), 'paired': pair,
        'operation_audit': {'path': str(audit_path), 'sha256': hashlib.sha256(audit_path.read_bytes()).hexdigest(),
            'updates': len(source['decisions']), 'judgments': source['judgment_counts'],
            'unique_updated_events': len(last),
            'final_event_nodes': event_count,
            'fraction_of_events_matching_last_wrong_update': len(exact_final) / event_count,
            'unique_events_ever_wrong': len(wrong), 'last_audited_update_wrong_events': len(last_wrong),
            'last_wrong_update_exactly_matches_final_content': len(exact_final)},
        'groups': {k: dict(v) for k, v in groups.items()}, 'question_exposure': positions,
        'review_examples': sorted(examples, key=lambda r: (
            bool(r['same_comma_separated_answer_items']),
            -bool(r['cited_exact_final_wrong_event_ids']), -bool(r['cited_ever_wrong_event_ids']),
            r['position']))[:12],
        'ordering_grade_conflicts': ordering_grade_conflicts,
        'example_selection': 'Control-correct/merge-wrong with a historically wrong event visible; prioritize validated citations to final exact wrong-update text, then other cited historically wrong events, then dataset position. Offline only.',
        'raw_fragment_comparison': raw_comparison,
        'source_sha256': {arm: hashlib.sha256(path.read_bytes()).hexdigest() for arm, path in paths.items()},
        'new_qa_calls': 0, 'new_embedding_calls': 0, 'new_judge_calls': 0,
        'scope': 'Same current QA on matched historical graph builds. Exposure uses the final actually supplied Layer2 context and validated citations; 52 labels concern update operations, not necessarily distinct final corrupted nodes.',
        'limitations': ['Historical audit labels are reused, not independently re-audited.',
            'Exposure checks final supplied Layer2 nodes; navigation previews and indirect effects through higher abstractions are outside this grouping.',
            'Independent offline builds also contain extraction and abstraction randomness.',
            'Exposure subsets are descriptive; visibility/citation alone does not prove a wrong update caused an answer error.',
            'The 1318 repaired-graph Full differs in preprocessing/build version and is only a cross-build reference.']}
    atomic_json(root / 'locomo_event_graphs_impact_audit_20261107.json', result)
    return result


def analyze_fused_errors(root, judge_repeats=3, parallel=50):
    """Audit fixed answer disagreements; do not generate new QA answers or replace scores."""
    from core.infrastructure import EmbeddingManager
    from core.search.answer import AnswerGenerator
    from core.search.qa_system import QASystem, _sorted_layer_keys
    from core.search.neo4j_hybrid_recall import Neo4jHybridRecall
    from experiment.llm_judge import ACCURACY_PROMPT, evaluate_answer_with_llm_judge
    from experiment.run_locomo_ablation import set_variant_environment, verify_qa_source
    from experiment.run_longmemeval import connect_neo4j, close_api

    root = Path(root)
    plan = json.loads((root / 'fused_full_plan.json').read_text())
    reference, candidate = Path(plan['reference']), Path(plan['output'])
    paired = compare_with_shared_judge(reference, candidate, include_rows=True)
    rows = paired.pop('paired_rows')
    work = root / 'fused_error_analysis'
    work.mkdir(parents=True, exist_ok=True)
    output = root / 'fused_error_analysis.json'
    status_path = work / 'status.json'
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest()
              for name, path in [('reference', reference), ('candidate', candidate)]}
    state = {'status': 'running', 'stage': 'offline_pairs', 'started_at': datetime.now().isoformat(),
             'pid': os.getpid(), 'source_hashes': hashes, 'judge_repeats': judge_repeats}
    atomic_json(status_path, state)

    def group_stats(group):
        return {'questions': len(group),
            'categories': dict(sorted(Counter(str(r['reference']['category']) for r in group).items())),
            'fused_call_distribution': dict(sorted(Counter(r['candidate']['stats']['fused_llm_calls'] for r in group).items())),
            'full_answer_generation_distribution': dict(sorted(Counter(r['reference']['stats']['llm_calls'] for r in group).items())),
            'fused_no_expansion': sum(r['candidate']['stats']['expansion_calls'] == 0 for r in group),
            'full_expanded_fused_did_not': sum(r['reference']['stats']['expanded_nodes'] > 0
                                             and r['candidate']['stats']['expansion_calls'] == 0 for r in group),
            'fused_supported_early_stop': sum(r['candidate']['stats']['fused_llm_calls'] == 1
                and r['candidate']['stats']['expansion_calls'] == 0
                and r['candidate'].get('coverage', {}).get('valid', False) for r in group),
            'fused_final_coverage_invalid': sum(not r['candidate'].get('coverage', {}).get('valid', False) for r in group)}

    groups = {'original_only_correct': [r for r in rows if r['reference_score'] and not r['candidate_score']],
              'fused_only_correct': [r for r in rows if not r['reference_score'] and r['candidate_score']],
              'both_correct': [r for r in rows if r['reference_score'] and r['candidate_score']],
              'both_wrong': [r for r in rows if not r['reference_score'] and not r['candidate_score']]}
    cases = [r for r in rows if r['reference']['evaluation']['score'] != r['candidate']['evaluation']['score']]
    result = {'status': 'running', 'source_hashes': hashes, 'paired_comparison': paired,
        'groups': {name: group_stats(group) for name, group in groups.items()}, 'cases': cases,
        'scope': 'Offline fixed-answer audit. Category labels are used only for analysis, never QA routing. Original headline grades and answers are immutable.',
        'limitations': ['Original per-question stats.llm_calls counts answer generation only; exact per-question decision-call counts were not saved.',
            'Initial contexts below are reconstructed from unchanged graphs and freshly computed query embeddings, not historical prompt captures.',
            'Repeated judging of originally discordant answers diagnoses grading instability; it cannot be extrapolated into a new full-benchmark accuracy or isolate generation variance.']}
    atomic_json(output, result)
    set_variant_environment('structural_full')
    verify_qa_source(root / 'locomo_source_graph_snapshot.json')
    config = Config()
    config.set_llm_model('gpt-4.1-mini')
    config.strict_api_errors, config.max_retries, config.api_timeout = True, 10, 120
    config.usage_ledger = UsageLedger()
    embedding = EmbeddingManager(config)
    neo4j = connect_neo4j(config)
    recalls = {}
    renderer = AnswerGenerator(None, fragment_view='rank_window')
    try:
        for conv in sorted({r['position'][0] for r in cases}):
            namespace = f'locomo_ab_event_current_{conv}'
            cache = UnifiedCache(cache_dir=config.cache_dir, namespace=namespace, embedding_manager=embedding)
            recalls[conv] = Neo4jHybridRecall(cache, neo4j, namespace)
        state.update(stage='reconstruct_initial_context', total_cases=len(cases), reconstructed=0)
        atomic_json(status_path, state)

        def replay(row):
            conv, index = row['position']
            path = work / 'initial_contexts' / f'conv_{conv}_q_{index}.json'
            signature = hashlib.sha256(json.dumps([hashes, row['reference']['question']], sort_keys=True).encode()).hexdigest()
            if path.exists():
                cached = json.loads(path.read_text())
                assert cached['signature'] == signature
                return row['position'], cached
            recall = recalls[conv]
            question = row['reference']['question']
            recalled = recall.multi_layer_recall_with_expansion(question, layer0_top_k=2,
                layer1_top_k=10, layer2_top_k=20, layer3_top_k=5, max_hops=0, expand_limit=0)
            nodes = [n for key in _sorted_layer_keys(recalled) for n in recalled[key]['all_nodes']]
            qa = QASystem.__new__(QASystem); qa.recall = recall
            context = {'edges': [], 'fragments': qa._context_fragments(nodes)}
            for layer in sorted({n['layer'] for n in nodes if n.get('layer', 0) >= 1}):
                context[f'layer{layer}'] = [n for n in nodes if n.get('layer') == layer]
            visibility = {}
            for side in ('reference', 'candidate'):
                citations = row[side].get('coverage', {}).get('evidence', [])
                visibility[side] = [{**citation, 'visible_in_reconstructed_initial': renderer.validate_coverage(
                    {'status': 'supported', 'missing_fields': [], 'evidence': [citation]}, context, question)['valid']}
                    for citation in citations]
            early = row['candidate']['stats']['expansion_calls'] == 0
            compatible = (len(nodes) == row['candidate']['stats']['recalled_nodes']
                          and (not early or all(c['visible_in_reconstructed_initial'] for c in visibility['candidate'])))
            value = {'signature': signature, 'position': row['position'], 'question': question,
                'context': AnswerGenerator.trace_copy(context), 'initial_node_ids': [n['id'] for n in nodes],
                'visibility': visibility, 'compatible_with_saved_early_answer': compatible,
                'evidence_context_sha256': hashlib.sha256(renderer._format_context(context, question).encode()).hexdigest()}
            atomic_json(path, value)
            return row['position'], value

        with ThreadPoolExecutor(max_workers=min(parallel, 8)) as executor:
            futures = [executor.submit(replay, row) for row in cases]
            reconstructed = {}
            for future in as_completed(futures):
                position, value = future.result()
                reconstructed[tuple(position)] = value
                state['reconstructed'] += 1
                atomic_json(status_path, state)
        for row in cases:
            replayed = reconstructed[tuple(row['position'])]
            row['initial_evidence_audit'] = {key: replayed[key] for key in
                ('visibility', 'compatible_with_saved_early_answer', 'initial_node_ids', 'evidence_context_sha256')}
    finally:
        neo4j.close()
        close_api(embedding)
    atomic_json(output, result)

    if judge_repeats < 1 or judge_repeats % 2 == 0:
        raise ValueError('Use a positive odd number of Judge repetitions')
    judge_prompt_hash = hashlib.sha256(ACCURACY_PROMPT.encode()).hexdigest()
    unique = {}
    for row in cases:
        for side in ('reference', 'candidate'):
            answer = row[side]
            payload = [answer['question'], answer['expected_answer'], answer['answer']]
            digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()
            unique[digest] = payload
            row.setdefault('judge_answer_ids', {})[side] = digest
    client = LLMClient(config)
    state.update(stage='repeat_judge_on_fixed_answers', unique_answers=len(unique),
                 judge_trials_total=len(unique) * judge_repeats, judge_trials_completed=0)
    atomic_json(status_path, state)

    def judge(task):
        digest, repeat = task
        path = work / 'judge_repeats' / digest / f'repeat_{repeat}.json'
        if path.exists():
            old = json.loads(path.read_text())
            assert old['judge_prompt_sha256'] == judge_prompt_hash and old['model'] == 'gpt-4o-mini'
            return digest, repeat, old['evaluation']
        question, gold, answer = unique[digest]
        evaluation = evaluate_answer_with_llm_judge(question, gold, answer, client,
            model='gpt-4o-mini', raise_on_error=True)
        atomic_json(path, {'answer_sha256': digest, 'repeat': repeat, 'model': 'gpt-4o-mini',
            'judge_prompt_sha256': judge_prompt_hash, 'evaluation': evaluation})
        return digest, repeat, evaluation

    scores = defaultdict(dict)
    try:
        tasks = [(digest, repeat) for repeat in range(judge_repeats) for digest in sorted(unique)]
        with ThreadPoolExecutor(max_workers=parallel) as executor:
            futures = [executor.submit(judge, task) for task in tasks]
            for future in as_completed(futures):
                digest, repeat, evaluation = future.result()
                scores[digest][repeat] = evaluation['score']
                state['judge_trials_completed'] += 1
                atomic_json(status_path, state)
    finally:
        close_api(client)
    reviewed = Counter()
    unstable = set()
    for row in cases:
        review = {}
        for side in ('reference', 'candidate'):
            digest = row['judge_answer_ids'][side]
            values = [scores[digest][repeat] for repeat in range(judge_repeats)]
            majority = int(sum(values) > judge_repeats / 2)
            review[side] = {'scores': values, 'majority': majority,
                           'raw_score': row[side]['evaluation']['score']}
            if len(set(values)) > 1:
                unstable.add(digest)
        a, b = review['reference']['majority'], review['candidate']['majority']
        group = 'original_only_correct' if a and not b else 'fused_only_correct' if b and not a else 'both_correct' if a else 'both_wrong'
        reviewed[group] += 1
        row['repeated_judge'] = review
        row['review_group'] = group
    result['judge_review'] = {'repeats': judge_repeats, 'questions': len(cases), 'unique_answers': len(unique),
        'judge_trials': len(unique) * judge_repeats, 'unstable_unique_answers': len(unstable),
        'majority_groups': dict(reviewed), 'scope': 'Originally discordant questions only; diagnostic, not revised 1540-question scores'}
    result['audit_usage'] = config.usage_ledger.snapshot()
    result['status'] = 'complete'
    result['completed_at'] = datetime.now().isoformat()
    verify_qa_source(root / 'locomo_source_graph_snapshot.json')
    result['source_graphs_unchanged'] = True
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == hashes[name]
               for name, path in [('reference', reference), ('candidate', candidate)])
    atomic_json(output, result)
    state.update(status='complete', stage='complete', completed_at=result['completed_at'])
    atomic_json(status_path, state)
    from experiment.run_strategy_sweep import refresh_markdown_reports
    refresh_markdown_reports()
    return result


def cross_benchmark_summary(data):
    """Pair exact QA configurations across datasets, leaving untested cells empty."""
    pairs = [
        ('window_only', '仅原文重选＋选窗', 'window_only', 'window_only'),
        ('combined_window', '组合QA＋选窗', 'control', 'combined_window'),
        ('coverage', '组合QA＋选窗＋证据覆盖提示', 'coverage', 'coverage'),
        ('all', '全策略组合', 'all', 'best_all'),
    ]
    cases = []
    for name, label, loco_name, lme_name in pairs:
        loco = data.get('locomo_full', {}).get('locomo_full_' + loco_name)
        lme = data.get('longmemeval', {}).get('lme_' + lme_name + '_judge')
        case = {'configuration': name, 'label': label, 'locomo': None, 'longmemeval': None}
        if loco:
            q = loco['qa']
            assert q['scored'] == q['questions'] == 1540
            case['locomo'] = {k: q[k] for k in ('correct', 'scored', 'accuracy', 'category_stats')}
            if name == 'window_only':
                expected = data.get('cross_best_plan', {}).get('locomo_window_only')
            else:
                expected = data.get('full_all_plan', {}).get('arms', {}).get(loco_name)
            case['qa_options'] = expected
        if lme:
            assert lme['scored'] == lme['total'] == 430
            case['longmemeval'] = {k: lme[k] for k in ('correct', 'scored', 'summary', 'temporal_acceptance')}
            case['longmemeval']['accuracy'] = lme['correct'] / lme['total']
            case['longmemeval']['original_four_correct'] = lme['correct'] - lme['summary']['single-session-assistant']['correct']
            actual = lme['settings'].get('qa_options', {})
            if loco and case.get('qa_options') is not None:
                assert case['qa_options'] == actual, f'QA configuration mismatch for {name}'
            case['qa_options'] = actual
        case['complete'] = bool(loco and lme)
        cases.append(case)
    best, ties = {}, {}
    for dataset in ('locomo', 'longmemeval'):
        available = [case for case in cases if case[dataset]]
        best[dataset] = max(available, key=lambda case: case[dataset]['correct'])['configuration'] if available else None
        top = max((case[dataset]['correct'] for case in available), default=None)
        ties[dataset] = [case['configuration'] for case in available if case[dataset]['correct'] == top]
    return {'metric': 'raw saved judge scores, exact same QA flags in each paired row',
            'cases': cases, 'best': best, 'best_ties': ties,
            'complete': all(case['complete'] for case in cases)}


def qa_usage(data):
    usage = empty_usage()
    if data.get('all_conversations'):
        for conversation in data['conversation_results']:
            add_usage(usage, conversation['result'].get('usage_stats', {}))
    else:
        add_usage(usage, data.get('usage_stats', {}))
    return usage


def request_stats(data):
    totals = defaultdict(lambda: {'calls': 0, 'retries': 0, 'failures': 0})
    results = ([conversation['result'] for conversation in data['conversation_results']]
               if data.get('all_conversations') else [data])
    for result in results:
        for client, row in result.get('request_stats', {}).items():
            for field in ('calls', 'retries', 'failures'):
                totals[client][field] += row.get(field, 0)
    return dict(totals)


def summarize_qa(path):
    with open(path, encoding='utf-8') as handle:
        data = json.load(handle)
    rows = flatten_qa(data)
    scored = [row for row in rows if row.get('evaluation')]
    categories = defaultdict(lambda: [0, 0])
    for row in scored:
        category = str(row['category'])
        categories[category][1] += 1
        categories[category][0] += row['evaluation']['score']
    latencies = [row['elapsed_time'] for row in rows if 'elapsed_time' in row]
    usage = qa_usage(data)
    if data.get('all_conversations'):
        usage_available = any('usage_stats' in conversation['result']
                              for conversation in data['conversation_results'])
        views = [conversation['result'].get('ablation_view', {})
                 for conversation in data['conversation_results']]
    else:
        usage_available = 'usage_stats' in data
        views = [data.get('ablation_view', {})]
    usage_scope_path = Path(path).parent / 'usage_scope.json'
    usage_scope = json.loads(usage_scope_path.read_text()) if usage_scope_path.exists() else {'complete': True}
    usage_available = usage_available and usage_scope.get('complete', True)
    ablation_view = {
        'removed_nodes': sum(view.get('removed_nodes', 0) for view in views),
        'removed_edges': sum(view.get('removed_edges', 0) for view in views),
    }
    online_calls = sum(row[0] for operation, row in usage['operations'].items()
                       if operation not in ('judge', 'embedding'))
    embedding_calls = usage['operations'].get('embedding', [0, 0, 0, 0])[0]
    return {
        'path': str(path), 'questions': len(rows), 'scored': len(scored),
        'correct': sum(row['evaluation']['score'] for row in scored),
        'accuracy': (sum(row['evaluation']['score'] for row in scored) / len(scored)
                     if scored else None),
        'category_stats': {key: {'correct': row[0], 'total': row[1],
                                 'accuracy': row[0] / row[1]}
                           for key, row in sorted(categories.items())},
        'latency_seconds': {'p50': percentile(latencies, 50), 'p95': percentile(latencies, 95),
                            'mean': float(np.mean(latencies)) if latencies else None,
                            'max': max(latencies, default=None)},
        'parallel': data.get('parallel'),
        'request_stats': request_stats(data),
        'ablation_view': ablation_view,
        'usage_available': usage_available,
        'usage_scope': usage_scope,
        'usage': serializable_usage(usage),
        'online_llm_calls': online_calls if usage_available else None,
        'embedding_calls': embedding_calls if usage_available else None,
        'online_cost_usd': usage_cost(usage, exclude_judge=True, allow_unpriced=True) if usage_available else None,
        'unpriced_models': sorted(model for model in usage['models'] if model not in PRICES),
        'judge_cost_usd': ((model_cost('gpt-4o-mini', *usage['operations']['judge'][1:3])
                            if 'judge' in usage['operations'] else 0.0) if usage_available else None),
        'errors': len(rows) - len(scored),
    }


def analyze_fragment_hub(root):
    """Offline comparisons using dataset positions, preserving duplicate questions.

    Cat1/4 runs renumber their indices, so their indices cannot be joined directly
    to full runs. Recover each index through the exact dataset filtering order.
    """
    root = Path(root)
    dataset = json.loads((PROJECT_ROOT / 'locomo/data/locomo10.json').read_text())
    scopes = {
        'event_grounded_current': None,
        'baseline_no_fragment_hub_full': None,
        'baseline_no_support_full': None,
        'baseline_combined_full': None,
        'baseline_no_fragment_hub': {1, 4},
        'baseline_combined_no_fragment_hub': {1, 4},
        'baseline_complete_answers': {1, 4},
        'baseline_decision_gate': {1, 4},
    }
    new_full_variants = []
    for name in ('baseline_complete_answers_no_fragment_hub', 'baseline_decision_gate_no_fragment_hub',
                 'baseline_combined_window', 'baseline_combined_rank_window'):
        for variant, directory, categories, expected in (
            (name, 'qa_cat1_cat4', {1, 4}, 1123),
            (name + '_full', 'qa_full', None, 1540),
        ):
            path = root / variant / directory / 'results.json'
            if path.exists():
                data = json.loads(path.read_text())
                summary = data.get('overall_summary', {})
                if (data.get('status') == 'complete' and summary.get('total_evaluated') == expected
                        and summary.get('errors', 0) == 0):
                    scopes[variant] = categories
                    if categories is None:
                        new_full_variants.append(variant)
    rows_by_variant, summaries, namespaces = {}, {}, {}
    for name, categories in scopes.items():
        path = root / name / ('qa_cat1_cat4' if categories else 'qa_full') / 'results.json'
        data = json.loads(path.read_text())
        assert data['status'] == 'complete', name
        assert data['model'] == 'gpt-4.1-mini', name
        rows, ns = {}, {}
        for conversation in data['conversation_results']:
            conv = conversation['conversation_idx']
            assert conv not in ns, (name, conv)
            result = conversation['result']
            ns[conv] = result['namespace']
            canonical = [(i, qa) for i, qa in enumerate(
                [q for q in dataset[conv]['qa'] if q['category'] != 5], 1)
                if categories is None or qa['category'] in categories]
            assert len(result['results']) == len(canonical), (name, conv)
            seen_indices = set()
            for row in result['results']:
                index = row['index']
                assert 1 <= index <= len(canonical) and index not in seen_indices
                seen_indices.add(index)
                original_index, qa = canonical[index - 1]
                assert row['question'] == qa['question'] and row['category'] == qa['category']
                # test_qa normalizes numeric/list gold values with str().
                gold = '' if qa.get('answer') is None else str(qa['answer'])
                assert row['expected_answer'] == gold, (name, conv, index)
                evaluation = row['evaluation']
                assert evaluation['label'] in ('CORRECT', 'WRONG')
                assert evaluation['score'] == int(evaluation['label'] == 'CORRECT')
                rows[(conv, original_index)] = row
        assert set(ns) == set(range(10)), name
        summaries[name] = summarize_qa(path)
        assert summaries[name]['scored'] == len(rows) == (1123 if categories else 1540)
        assert summaries[name]['errors'] == 0
        assert all(s['failures'] == 0 for s in summaries[name]['request_stats'].values())
        summaries[name]['mean_expanded_nodes'] = float(np.mean(
            [r['stats'].get('expanded_nodes', 0) for r in rows.values()]))
        rows_by_variant[name], namespaces[name] = rows, ns
    assert all(ns == namespaces['event_grounded_current'] for ns in namespaces.values())

    def compare(reference, candidate):
        before, after = rows_by_variant[reference], rows_by_variant[candidate]
        assert set(after) <= set(before)
        groups = {}
        for category in ('all', '1', '2', '3', '4'):
            keys = [k for k in after if category == 'all' or str(after[k]['category']) == category]
            if not keys:
                continue
            rescued = [list(k) for k in keys if not before[k]['evaluation']['score'] and after[k]['evaluation']['score']]
            regressed = [list(k) for k in keys if before[k]['evaluation']['score'] and not after[k]['evaluation']['score']]
            groups[category] = {
                'total': len(keys),
                'reference_correct': sum(before[k]['evaluation']['score'] for k in keys),
                'candidate_correct': sum(after[k]['evaluation']['score'] for k in keys),
                'rescued': len(rescued), 'regressed': len(regressed),
                'rescued_positions': rescued, 'regressed_positions': regressed,
                'reference_mean_expanded': float(np.mean([before[k]['stats'].get('expanded_nodes', 0) for k in keys])),
                'candidate_mean_expanded': float(np.mean([after[k]['stats'].get('expanded_nodes', 0) for k in keys])),
            }
        return {'reference': reference, 'candidate': candidate, 'groups': groups}

    comparisons = {
        'hub_full_vs_baseline': compare('event_grounded_current', 'baseline_no_fragment_hub_full'),
        'hub_subset_vs_baseline': compare('event_grounded_current', 'baseline_no_fragment_hub'),
        'combined_hub_subset_vs_combined': compare('baseline_combined_full', 'baseline_combined_no_fragment_hub'),
        'combined_vs_hub_full': compare('baseline_no_fragment_hub_full', 'baseline_combined_full'),
        'combined_vs_no_support': compare('baseline_no_support_full', 'baseline_combined_full'),
    }
    for candidate, reference in (
        ('baseline_complete_answers_no_fragment_hub', 'baseline_complete_answers'),
        ('baseline_decision_gate_no_fragment_hub', 'baseline_decision_gate'),
    ):
        if candidate in rows_by_variant:
            comparisons[candidate + '_vs_component'] = compare(reference, candidate)
    for candidate in new_full_variants:
        comparisons[candidate + '_vs_combined'] = compare('baseline_combined_full', candidate)
    factorial = []
    for name, gate, complete, hub in (
        ('event_grounded_current', False, False, False),
        ('baseline_decision_gate', True, False, False),
        ('baseline_complete_answers', False, True, False),
        ('baseline_combined_full', True, True, False),
        ('baseline_no_fragment_hub', False, False, True),
        ('baseline_decision_gate_no_fragment_hub', True, False, True),
        ('baseline_complete_answers_no_fragment_hub', False, True, True),
        ('baseline_combined_no_fragment_hub', True, True, True),
    ):
        rows = rows_by_variant.get(name, {})
        selected = [r for r in rows.values() if r['category'] in (1, 4)]
        factorial.append({'variant': name, 'gate': gate, 'complete': complete, 'hub': hub,
                          'scored': len(selected),
                          'correct': sum(r['evaluation']['score'] for r in selected) if selected else None,
                          'categories': {str(c): sum(r['evaluation']['score'] for r in selected if r['category'] == c)
                                         for c in (1, 4)} if selected else {}})
    examples = []
    for conv, index in comparisons['combined_hub_subset_vs_combined']['groups']['all']['regressed_positions'][:6]:
        before = rows_by_variant['baseline_combined_full'][(conv, index)]
        after = rows_by_variant['baseline_combined_no_fragment_hub'][(conv, index)]
        examples.append({'conversation': conv, 'full_index': index,
                         'question': before['question'], 'expected_answer': before['expected_answer'],
                         'combined_answer': before['answer'], 'combined_hub_answer': after['answer'],
                         'combined_stats': before['stats'], 'combined_hub_stats': after['stats']})
    return {'status': 'validated', 'matching': 'conversation + canonical full-run dataset position; question/gold/category verified',
            'same_namespaces': True, 'summaries': summaries, 'comparisons': comparisons,
            'factorial': factorial, 'new_full_variants': new_full_variants,
            'combined_hub_regression_examples': examples,
            'combined_hub_full_available': (root / 'baseline_combined_no_fragment_hub_full/qa_full/results.json').exists()}


def summarize_build(directory):
    usage = empty_usage()
    requests = defaultdict(lambda: {'calls': 0, 'retries': 0, 'failures': 0})
    conversations = []
    for path in sorted(Path(directory).glob('conv_*.json')):
        with open(path, encoding='utf-8') as handle:
            data = json.load(handle)
        if data.get('status') != 'complete':
            continue
        add_usage(usage, data['usage_stats'])
        for client, request in data.get('request_stats', {}).items():
            for field in ('calls', 'retries', 'failures'):
                requests[client][field] += request.get(field, 0)
        conversations.append({
            'conversation_idx': data['conversation_idx'],
            'build_parallel': data.get('build_parallel', 1),
            'wall_time_seconds': data['wall_time_seconds'],
            'fragments': data['build_result']['total_fragments'],
            'entities': data['build_result']['total_entities'],
            'events': data['build_result']['total_events'],
            'clusters': data['build_result']['total_clusters'],
            'integration_updates': len(data.get('integration_decisions', [])),
            'event_merges': len(data.get('event_merge_decisions', [])),
        })
    fragments = sum(row['fragments'] for row in conversations)
    llm_calls = sum(row[0] for operation, row in usage['operations'].items()
                    if operation != 'embedding')
    embedding_calls = usage['operations'].get('embedding', [0, 0, 0, 0])[0]
    cost = usage_cost(usage)
    return {
        'conversations': conversations, 'completed_conversations': len(conversations),
        'event_merge_updates': sum(row['event_merges'] for row in conversations),
        'request_stats': dict(requests),
        'wall_time_seconds_total': sum(row['wall_time_seconds'] for row in conversations),
        'wall_time_seconds_mean_per_conversation': (sum(row['wall_time_seconds'] for row in conversations)
                                                     / len(conversations) if conversations else None),
        'wall_time_seconds_max_parallel_batch': max((row['wall_time_seconds'] for row in conversations), default=None),
        'usage': serializable_usage(usage), 'llm_calls': llm_calls,
        'embedding_calls': embedding_calls, 'cost_usd': cost,
        'update_cost': {
            'fragments': fragments,
            'seconds_per_fragment': (sum(row['wall_time_seconds'] for row in conversations) / fragments
                                     if fragments else None),
            'llm_calls_per_fragment': llm_calls / fragments if fragments else None,
            'embedding_calls_per_fragment': embedding_calls / fragments if fragments else None,
            'usd_per_fragment': cost / fragments if fragments else None,
        },
    }


def summarize(root):
    variants = {}
    for variant_dir in sorted(root.iterdir()):
        if not variant_dir.is_dir():
            continue
        entry = {}
        build_dir = variant_dir / 'build'
        qa_path = variant_dir / 'qa_full/results.json'
        if build_dir.exists():
            entry['build'] = summarize_build(build_dir)
        if qa_path.exists():
            entry['qa'] = summarize_qa(qa_path)
        benchmarks = {}
        benchmark_dir = variant_dir / 'benchmark'
        for path in sorted(benchmark_dir.glob('p*/results.json')):
            benchmarks[path.parent.name] = summarize_qa(path)
        if benchmarks:
            entry['benchmark'] = benchmarks
        if entry:
            variants[variant_dir.name] = entry

    amortization = {}
    build_sources = {
        'fragment': 'fragment',
        'no_integration': 'no_integration',
        'fragment_no_support': 'fragment',
        'no_integration_single_layer': 'no_integration',
        'event_grounded_current': 'event_grounded_current',
        'event_merge': 'event_merge',
    }
    for variant, build_variant in build_sources.items():
        if (build_variant not in variants or 'build' not in variants[build_variant] or
                variant not in variants or 'qa' not in variants[variant]):
            continue
        build = variants[build_variant]['build']
        qa = variants[variant]['qa']
        if build['completed_conversations'] != 10 or qa['questions'] != 1540:
            continue
        build_per_conversation = build['cost_usd'] / 10
        query_cost = qa['online_cost_usd'] / qa['questions']
        amortization[variant] = {
            'build_cost_per_conversation_usd': build_per_conversation,
            'online_cost_per_query_usd': query_cost,
            'rows': [{'queries': count,
                      'total_cost_per_conversation_usd': build_per_conversation + count * query_cost,
                      'amortized_cost_per_query_usd': build_per_conversation / count + query_cost}
                     for count in QUERY_COUNTS],
        }
    return {'variants': variants, 'amortization_per_conversation': amortization,
            'prices_per_million_tokens_usd': PRICES,
            'cost_note': 'Standard list-price estimates; actual relay billing may differ. Judge is excluded from online cost.'}


def load_cache(namespace):
    config = Config()
    from core.infrastructure import EmbeddingManager
    return UnifiedCache(config.cache_dir, namespace, EmbeddingManager(config))


def event_pairs(cache, namespace, threshold=0.85, cap=50):
    events = [node for node in cache.cache['nodes'].values() if node.get('type') == 'event']
    event_fragments = defaultdict(set)
    for edge in cache.cache['edges'].values():
        if edge.get('target', '').startswith('event_') and edge.get('source', '').startswith('fragment_'):
            event_fragments[edge['target']].add(edge['source'])
    pairs = []
    for i, left in enumerate(events):
        left_idx = left.get('embedding_idx', -1)
        if left_idx < 0:
            continue
        for right in events[i + 1:]:
            right_idx = right.get('embedding_idx', -1)
            if right_idx < 0 or event_fragments[left['id']] & event_fragments[right['id']]:
                continue
            similarity = float(np.dot(cache.embeddings[left_idx], cache.embeddings[right_idx]) /
                               (np.linalg.norm(cache.embeddings[left_idx]) * np.linalg.norm(cache.embeddings[right_idx]) + 1e-12))
            if similarity >= threshold:
                pairs.append((similarity, left, right))
    pairs.sort(key=lambda row: row[0], reverse=True)
    return pairs[:cap], len(pairs)


def duplicate_judgment_statistics(event_count, pairs):
    """Count distinct events by (namespace, node ID), preserving saved judgments."""
    counts = defaultdict(int)
    involved = set()
    for row in pairs:
        judgment = row['judgment'].get('label', 'UNCERTAIN')
        counts[judgment] += 1
        if judgment == 'DUPLICATE':
            involved.add((row['namespace'], row['left_id']))
            involved.add((row['namespace'], row['right_id']))
    return {'judgment_counts': dict(counts),
            'duplicate_events_in_audited_pairs': len(involved),
            'duplicate_event_fraction': len(involved) / event_count if event_count else 0,
            'duplicate_pair_fraction_audited': counts.get('DUPLICATE', 0) / len(pairs) if pairs else 0}


def audit_duplicates(client, label, namespaces, output):
    result = {'event_count': 0, 'exact_duplicate_pairs': 0, 'exact_duplicate_events': 0,
              'candidate_pairs': 0, 'audited_pairs': 0, 'pairs': []}
    jobs = []
    for namespace in namespaces:
        cache = load_cache(namespace)
        events = [node for node in cache.cache['nodes'].values() if node.get('type') == 'event']
        normalized = defaultdict(list)
        for event in events:
            normalized[' '.join(event.get('content', '').lower().split())].append(event['id'])
        duplicate_groups = [ids for ids in normalized.values() if len(ids) > 1]
        result['exact_duplicate_pairs'] += sum(len(ids) * (len(ids) - 1) // 2 for ids in duplicate_groups)
        result['exact_duplicate_events'] += sum(len(ids) for ids in duplicate_groups)
        pairs, total_candidates = event_pairs(cache, namespace)
        result['event_count'] += len(events)
        result['candidate_pairs'] += total_candidates
        result['audited_pairs'] += len(pairs)
        for similarity, left, right in pairs:
            jobs.append((namespace, similarity, left, right))

    def judge(job):
        namespace, similarity, left, right = job
        prompt = f"""Decide whether two memory EVENTS are redundant descriptions of the same specific occurrence.
Recurring activities on different dates, different plans, or merely related topics are DISTINCT.
Return JSON only: {{"label":"DUPLICATE"|"DISTINCT"|"UNCERTAIN", "reason":"short reason"}}

EVENT A (time: {left.get('absolute_time') or left.get('conversation_time')}): {left.get('content')}
EVENT B (time: {right.get('absolute_time') or right.get('conversation_time')}): {right.get('content')}"""
        response = client.call_llm(prompt, model='gpt-4.1-mini', call_type='audit_duplicate')
        parsed = parse_llm_json(response, expected_keys=['label'], default={'label': 'UNCERTAIN', 'reason': response})
        return {'namespace': namespace, 'similarity': similarity,
                'left_id': left['id'], 'right_id': right['id'],
                'left': left.get('content'), 'right': right.get('content'),
                'judgment': parsed}

    with ThreadPoolExecutor(max_workers=20) as executor:
        for row in executor.map(judge, jobs):
            result['pairs'].append(row)
            atomic_json(output, result)
    result.update(duplicate_judgment_statistics(result['event_count'], result['pairs']))
    atomic_json(output, result)
    return result


def audit_merges(client, build_dir, output):
    decisions = []
    for path in sorted(Path(build_dir).glob('conv_*.json')):
        with open(path, encoding='utf-8') as handle:
            data = json.load(handle)
        for decision in data.get('integration_decisions', []):
            decisions.append({**decision, '_cache_namespace': data['namespace']})
    caches = {namespace: load_cache(namespace) for namespace in
              {decision['_cache_namespace'] for decision in decisions}}

    def judge(decision):
        cache = caches[decision['_cache_namespace']]
        fragment = cache.cache['nodes'].get(decision['fragment_id'], {})
        existing = cache.cache['nodes'].get(decision['existing_entity_id'], {})
        changed = decision['previous_content'].strip() != decision['updated_content'].strip()
        if not changed:
            return {**decision, 'content_changed': False,
                    'judgment': {'label': 'SAME_ENTITY', 'reason': 'Content was unchanged; no new information was merged.'}}
        prompt = f"""Audit one entity supplement decision. A conversation between two people is NOT evidence of a wrong merge by itself.
Classify WRONG_MERGE only when information newly added in the updated description clearly belongs to a different real-world entity than the existing entity, or explicitly contradicts its identity.
Related facts, mentions of the other speaker, and compatible additions are SAME_ENTITY. Judge the added information, not whether the whole fragment is exclusively about one entity.
Return JSON only: {{"label":"SAME_ENTITY"|"WRONG_MERGE"|"UNCERTAIN", "reason":"short reason"}}

Existing entity name: {existing.get('name', decision['entity_name'])}
Extracted entity name: {decision['entity_name']}
Existing entity previous description: {decision['previous_content']}
Updated description: {decision['updated_content']}
Source fragment: {fragment.get('content', '[missing]')}"""
        response = client.call_llm(prompt, model='gpt-4.1-mini', call_type='audit_merge')
        parsed = parse_llm_json(response, expected_keys=['label'], default={'label': 'UNCERTAIN', 'reason': response})
        return {**decision, 'content_changed': True, 'judgment': parsed}

    with ThreadPoolExecutor(max_workers=20) as executor:
        rows = list(executor.map(judge, decisions))
    counts = defaultdict(int)
    changed_decidable = 0
    for row in rows:
        label = row['judgment'].get('label', 'UNCERTAIN')
        counts[label] += 1
        if row['content_changed'] and label in ('SAME_ENTITY', 'WRONG_MERGE'):
            changed_decidable += 1
    decidable = counts['SAME_ENTITY'] + counts['WRONG_MERGE']
    result = {'update_existing_decisions': len(decisions), 'judgment_counts': dict(counts),
              'unchanged_content_updates': sum(not row['content_changed'] for row in rows),
              'wrong_merge_rate_decidable': counts['WRONG_MERGE'] / decidable if decidable else None,
              'wrong_merge_rate_changed_decidable': (counts['WRONG_MERGE'] / changed_decidable
                                                      if changed_decidable else None),
              'decisions': rows}
    atomic_json(output, result)
    return result


def audit_event_merges(client, build_dir, output):
    decisions = []
    for path in sorted(Path(build_dir).glob('conv_*.json')):
        with open(path, encoding='utf-8') as handle:
            data = json.load(handle)
        for decision in data.get('event_merge_decisions', []):
            decisions.append({**decision, '_cache_namespace': data['namespace']})
    caches = {namespace: load_cache(namespace) for namespace in
              {decision['_cache_namespace'] for decision in decisions}}

    def judge(decision):
        cache = caches[decision['_cache_namespace']]
        fragment = cache.cache['nodes'].get(decision['fragment_id'], {})
        changed = decision['previous_content'].strip() != decision['updated_content'].strip()
        if not changed:
            return {**decision, 'content_changed': False,
                    'judgment': {'label': 'SAME_OCCURRENCE', 'reason': 'Content was unchanged; no new information was merged.'}}
        prompt = f"""Audit an EVENT update/merge. Decide whether the old and updated descriptions refer to the same event or ongoing plan/activity.
New progress, details, or an outcome for that same event/plan is a compatible SAME_OCCURRENCE supplement.
WRONG_MERGE means the new information describes a separate occurrence, different date/time, different participants, or an incompatible action. Merely related or recurring one-time activities must not be merged.
Two people appearing in one dialogue is not itself a wrong merge.
Return JSON only: {{"label":"SAME_OCCURRENCE"|"WRONG_MERGE"|"UNCERTAIN", "reason":"short reason"}}

Previous event: {decision['previous_content']}
Previous absolute/session time: {decision.get('previous_absolute_time')} / {decision.get('previous_conversation_time')}
Updated event: {decision['updated_content']}
Updated absolute/session time: {decision.get('absolute_time')} / {decision.get('conversation_time')}
Previous participants: {decision.get('previous_participants')}
Updated participants: {decision.get('participants')}
Source fragment: {fragment.get('content', '[missing]')}"""
        response = client.call_llm(prompt, model='gpt-4.1-mini', call_type='audit_event_merge')
        parsed = parse_llm_json(response, expected_keys=['label'], default={'label': 'UNCERTAIN', 'reason': response})
        return {**decision, 'content_changed': True, 'judgment': parsed}

    with ThreadPoolExecutor(max_workers=20) as executor:
        rows = list(executor.map(judge, decisions))
    counts = defaultdict(int)
    changed_decidable = 0
    for row in rows:
        label = row['judgment'].get('label', 'UNCERTAIN')
        counts[label] += 1
        if row['content_changed'] and label in ('SAME_OCCURRENCE', 'WRONG_MERGE'):
            changed_decidable += 1
    decidable = counts['SAME_OCCURRENCE'] + counts['WRONG_MERGE']
    result = {'event_update_decisions': len(decisions), 'judgment_counts': dict(counts),
              'unchanged_content_updates': sum(not row['content_changed'] for row in rows),
              'wrong_merge_rate_decidable': counts['WRONG_MERGE'] / decidable if decidable else None,
              'wrong_merge_rate_changed_decidable': (counts['WRONG_MERGE'] / changed_decidable
                                                      if changed_decidable else None),
              'decisions': rows}
    atomic_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['summarize', 'audit', 'audit_event_merge', 'fused-errors', 'expansion-effects', 'event-graph-impact', 'initial-budget-effects'])
    parser.add_argument('--root', type=Path,
                        default=PROJECT_ROOT / 'experiment/results/locomo_ablations')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--parallel', type=int, default=50)
    parser.add_argument('--judge-repeats', type=int, default=3)
    args = parser.parse_args()
    if args.command == 'initial-budget-effects':
        result = analyze_initial_budget_effects(args.root)
        print(json.dumps({'groups': result['groups'], 'initial_candidate_pools': result['initial_candidate_pools']}, ensure_ascii=False))
        return
    if args.command == 'event-graph-impact':
        result = analyze_event_graph_impact(args.root)
        print(json.dumps({'operation_audit': result['operation_audit'], 'groups': result['groups']}, ensure_ascii=False))
        return
    if args.command == 'expansion-effects':
        result = analyze_expansion_effects(args.root)
        print(json.dumps({key: result['groups'][key] for key in ['1', '2', '3', '4',
                         'all_expanded', 'all_not_expanded']}, ensure_ascii=False))
        return
    if args.command == 'fused-errors':
        analyze_fused_errors(args.root, judge_repeats=args.judge_repeats, parallel=args.parallel)
        print(args.root / 'fused_error_analysis.json')
        return
    if args.command == 'summarize':
        output = args.root / 'summary.json'
        atomic_json(output, summarize(args.root))
        print(output)
        return

    audit_dir = args.root / 'audit'
    audit_dir.mkdir(parents=True, exist_ok=True)
    config = Config()
    config.usage_ledger = UsageLedger()
    config.strict_api_errors = True
    config.max_retries = 10
    client = LLMClient(config)
    indices = [0] if args.smoke else list(range(10))
    if args.command == 'audit_event_merge':
        results = {'duplicate_audit': {}, 'event_merge_audit': {}}
        for label, prefix in (('event_grounded_current', 'locomo_ab_event_current'),
                              ('event_merge', 'locomo_ab_event_merge')):
            results['duplicate_audit'][label] = audit_duplicates(
                client, label, [f'{prefix}_{index}' for index in indices],
                audit_dir / f'duplicates_{label}.json')
        results['event_merge_audit']['event_merge'] = audit_event_merges(
            client, args.root / 'event_merge/build', audit_dir / 'event_merge_decisions.json')
        results['usage_stats'] = config.usage_ledger.snapshot()
        output = audit_dir / ('event_merge_summary_smoke.json' if args.smoke else 'event_merge_summary.json')
        atomic_json(output, results)
        print(output)
        return

    namespaces = {
        'fragment_integrated': 'locomo_ab_fragment',
        'no_integration': 'locomo_ab_nointegration',
    }
    results = {'duplicate_audit': {}, 'merge_audit': {}}
    for label, prefix in namespaces.items():
        results['duplicate_audit'][label] = audit_duplicates(
            client, label, [f'{prefix}_{index}' for index in indices],
            audit_dir / f'duplicates_{label}.json')
    results['merge_audit']['fragment_integrated'] = audit_merges(
        client, args.root / 'fragment/build', audit_dir / 'merges_fragment_integrated.json')
    results['usage_stats'] = config.usage_ledger.snapshot()
    output = audit_dir / ('summary_smoke.json' if args.smoke else 'summary.json')
    atomic_json(output, results)
    print(output)


if __name__ == '__main__':
    main()
