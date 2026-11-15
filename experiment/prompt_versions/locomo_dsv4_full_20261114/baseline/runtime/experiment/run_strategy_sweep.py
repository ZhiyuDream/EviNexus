"""Persisted, sequential QA-only strategy sweep on LOCOMO and LongMemEval.

Each child owns its environment. Valid scores are resumed, never selected by
gold at query time. QA/Judge are separate LME phases, each capped at 50 workers.
"""
import os
os.environ.setdefault('TMPDIR', '/data/users/zzy/.tmp')
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import fcntl
from datetime import datetime

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
from experiment.run_longmemeval import atomic_json, QA_OPTION_DEFAULTS

ROOT = PROJECT / 'experiment/results/strategy_sweep_20261105'
LOCO = PROJECT / 'experiment/results/locomo_ablations'
PYTHON = sys.executable
TYPES = ['temporal-reasoning', 'multi-session', 'knowledge-update', 'single-session-preference', 'single-session-assistant']


def read(path):
    return json.loads(Path(path).read_text())


def lme_jobs(name, flags):
    output = ROOT / 'longmemeval' / (name + '.json')
    recovery = read(ROOT / 'lme_recovery.json') if (ROOT / 'lme_recovery.json').exists() else {}
    source = ROOT / ('lme_baseline_restored.json' if recovery else 'lme_baseline_430.json')
    command = [PYTHON, '-u', str(PROJECT / 'experiment/run_longmemeval.py'), '--types', *TYPES,
               '--model', 'gpt-4.1-mini', '--qa-model', 'gpt-4.1-mini', '--judge-model', 'gpt-4o-mini',
               '--skip-build', '--qa-parallel', '50', '--judge-parallel', '50', '--api-attempts', '10',
               '--api-timeout', '120', '--reuse-completed-from', str(source), '--out', str(output)]
    return [dict(id='lme_' + name + '_qa', command=command + ['--skip-judge'], env={**recovery, **flags},
                 output=str(output), expected=430, schema='lme_qa'),
            dict(id='lme_' + name + '_judge', command=command, env={**recovery, **flags},
                 output=str(output), expected=430, schema='lme')]


def loco_job(name, full=False, capture=False, qa_model=None):
    variant = 'sweep_capture' if capture else 'sweep_' + name
    output_root = ROOT / ('locomo_full' if full else 'locomo_pilot')
    if qa_model:
        assert full and not capture, 'Model comparisons require fresh full QA'
        output_root = ROOT / 'locomo_models' / qa_model
    command = [PYTHON, '-u', str(PROJECT / 'experiment/run_locomo_ablation.py'), 'qa',
               '--variant', variant, '--output-root', str(output_root), '--qa-parallel', '50']
    if qa_model:
        command += ['--qa-model', qa_model]
    if not full:
        command += ['--dataset', str(ROOT / 'locomo_dataset_200.json')]
        if not capture:
            command += ['--replay-initial', str(ROOT / 'locomo_pilot/sweep_capture/qa_full/results.json')]
    job = dict(id='locomo_' + ('full_' if full else 'pilot_') + ('capture' if capture else name),
                command=command, env={}, output=str(output_root / variant / 'qa_full/results.json'),
                expected=1540 if full else 200, schema='locomo', wait_for=str(ROOT / 'features_ready.json'))
    if qa_model:
        job.update(id='locomo_model_' + qa_model.replace('-', '_').replace('.', '_'),
                   schema='locomo_model', qa_model=qa_model)
    return job


def internal(mode):
    return dict(id=mode, command=[PYTHON, '-u', str(Path(__file__).resolve()), mode], env={}, schema='command')


def structural_evidence_audit(data, arm):
    rows = [r for c in data['conversation_results'] for r in c['result']['results']]
    layers = set()
    fragment_count = expansion_calls = expanded_nodes = 0
    for row in rows:
        stats = row['stats']
        layers.update(int(layer) for layer in stats['evidence_nodes_by_layer'])
        fragment_count += stats['fragment_context_count']
        expansion_calls += stats['expansion_calls']
        expanded_nodes += stats['expanded_nodes']
        if arm == 'without_abstraction' and any(int(layer) > 2 for layer in stats['evidence_nodes_by_layer']):
            raise ValueError('Layer3+ evidence leaked into the abstraction ablation')
        if arm == 'without_fragment' and (stats['evidence_nodes_by_layer'].get('0', 0) or stats['fragment_context_count']):
            raise ValueError('Raw fragments leaked into the Fragment ablation')
        if arm == 'without_expansion' and (stats['expansion_calls'] or stats['expanded_nodes']):
            raise ValueError('Graph expansion ran in the initial-recall-only ablation')
    return {'questions_checked': len(rows), 'answer_evidence_layers': sorted(layers),
            'fragment_context_count': fragment_count, 'expansion_calls': expansion_calls,
            'expanded_nodes': expanded_nodes, 'mask_checks_passed': True}


def fused_qa_audit(data):
    from collections import Counter
    rows = ([r for c in data['conversation_results'] for r in c['result']['results']]
            if 'conversation_results' in data else data['results'])
    distribution = Counter()
    invalid_plans = reused = expansion_calls = 0
    for row in rows:
        stats = row['stats']
        calls = stats['fused_llm_calls']
        repair_calls = stats.get('retrieval_plan_repair_calls', 0)
        if (not 0 <= repair_calls <= 1 or not 1 <= calls <= 3 + repair_calls or stats['decision_llm_calls'] != 0
                or stats['total_llm_calls'] != calls or stats['answer_llm_calls'] != calls
                or not 0 <= stats['expansion_calls'] <= 2 or len(stats['retrieval_trace']) != calls):
            raise ValueError('Fused QA violated the call/expansion budget or used a separate decision')
        distribution[calls] += 1
        expansion_calls += stats['expansion_calls']
        reused += bool(stats.get('reused_final_answer'))
        invalid_plans += sum(not plan['valid'] for plan in stats['retrieval_trace'])
    total = sum(calls * count for calls, count in distribution.items())
    return {'questions_checked': len(rows), 'separate_decision_calls': 0,
            'fused_call_distribution': dict(sorted(distribution.items())), 'qa_calls': total,
            'mean_qa_calls': total / len(rows) if rows else None,
            'expansion_calls': expansion_calls, 'reused_final_answers': reused,
            'malformed_or_rejected_plans': invalid_plans, 'call_checks_passed': True}


def query_index_audit(data):
    counts = []
    for conversation in data['conversation_results']:
        row = conversation['result']['query_index_stats']
        if row['initial_memory_vectors'] != row['final_memory_vectors']:
            raise ValueError('QA queries changed the memory FAISS index')
        counts.append({'conversation': conversation['conversation_idx'], **row})
    return {'namespaces_checked': len(counts), 'memory_index_unchanged': True, 'counts': counts}


def lme_fused_audit(data):
    from collections import Counter
    expected = {'temporal-reasoning': 133, 'multi-session': 133, 'knowledge-update': 78,
                'single-session-preference': 30, 'single-session-assistant': 56}
    if Counter(r['question_type'] for r in data['results']) != expected:
        raise ValueError('LongMemEval category counts differ from the requested 430 questions')
    audit = fused_qa_audit(data)
    for row in data['results']:
        index = row['query_index_stats']
        if (not row.get('qa_ok') or not row.get('judge_ok') or not row.get('skipped_build')
                or index['initial_memory_vectors'] != index['final_memory_vectors']):
            raise ValueError('LME fused evaluation is incomplete or changed the source index')
    return {**audit, 'index_namespaces_checked': len(data['results']), 'memory_index_unchanged': True,
            'all_builds_reused': True, 'category_counts': expected}


def lme_fused_full():
    from experiment.run_locomo_ablation import VARIANTS
    flags = VARIANTS['fused_full']['qa']
    # The standard runner already has independent QA/Judge pools. A single fresh
    # job streams QA completions directly into Judge instead of waiting for QA.
    job = lme_jobs('fused_full', flags)[1]
    job.update(id='lme_fused_full_judge', audit_fused=True)
    final = internal('report'); final['id'] = 'report_lme_fused_full'
    recovery = read(ROOT / 'lme_recovery.json')
    manifest_hashes = read(ROOT / 'lme_manifest_hashes.json')
    assert len(manifest_hashes) == 430
    assert all(hashlib.sha256((PROJECT / path).read_bytes()).hexdigest() == sha for path, sha in manifest_hashes.items())
    files = ['core/search/qa_system.py', 'core/search/answer.py', 'core/infrastructure/cache.py',
             'core/infrastructure/neo4j_hybrid_search.py', 'experiment/run_longmemeval.py']
    metadata = {'created_at': datetime.now().isoformat(), 'job': job, 'questions': 430,
        'models': {'qa': 'gpt-4.1-mini', 'judge': 'gpt-4o-mini'}, 'qa_parallel': 50, 'judge_parallel': 50,
        'qa_options': flags, 'recovery': recovery, 'reuse_builds_only': True,
        'source_manifests': manifest_hashes,
        'code_sha256': {path: hashlib.sha256((PROJECT / path).read_bytes()).hexdigest() for path in files},
        'historical_references': ['longmemeval/best_all.json', 'longmemeval/window_only.json', 'longmemeval/coverage.json'],
        'comparison_scope': 'Historical LME references precede query-index isolation; this run measures the complete current fused policy, not an isolated causal effect of fusion.'}
    with (ROOT / 'plan.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = read(ROOT / 'plan.json'); existing = {j['id'] for j in plan['jobs']}
        plan['jobs'].extend(j for j in (job, final) if j['id'] not in existing)
        plan['sealed'] = True
        if not (ROOT / 'lme_fused_full_plan.json').exists():
            atomic_json(ROOT / 'lme_fused_full_plan.json', metadata)
        atomic_json(ROOT / 'plan.json', plan)
    refresh_markdown_reports()


def lme_adapter_audit(data):
    from experiment.longmemeval_adapter import PROFILE, MemoryQuestion
    policy = data['settings']['evidence_policy']
    if data['settings']['adapter_profile'] != PROFILE or data.get('source_graphs_unchanged') is not True:
        raise ValueError('LME adapter profile/source validation failed')
    rounds = max_tokens = 0
    consolidated_traces = None
    archived_traces = {}
    for row in data['results']:
        adapter = row['adapter']
        if 'evidence_trace_key' in adapter:
            if consolidated_traces is None:
                consolidated_traces = {}
                with Path(adapter['evidence_trace_path']).open(encoding='utf-8') as handle:
                    for line in handle:
                        candidate = json.loads(line)
                        consolidated_traces[candidate['question_id']] = candidate
            trace = consolidated_traces.get(adapter['evidence_trace_key'])
            if trace is None:
                raise ValueError('Missing consolidated LME evidence trace')
        else:
            trace_path = Path(adapter['evidence_trace_path'])
            if trace_path.exists():
                trace = read(trace_path)
            else:
                bundle = trace_path.parent.parent / (trace_path.parent.name + '.jsonl')
                if bundle not in archived_traces:
                    archived_traces[bundle] = {}
                    with bundle.open(encoding='utf-8') as handle:
                        for line in handle:
                            record = json.loads(line)
                            archived_traces[bundle][record['source_path']] = record['data']
                trace = archived_traces[bundle].get(trace_path.parent.name + '/' + trace_path.name)
                if trace is None:
                    raise ValueError('Missing archived LME evidence trace')
        request = MemoryQuestion.from_sample(row)
        if (adapter['profile'] != PROFILE or trace['profile'] != PROFILE
                or trace['question'] != row['question']
                or trace['question_timestamp'] != row['question_date']
                or adapter['reference_date'] != request.reference_date
                or adapter['prompt_sha256'] != data['settings']['prompt_sha256']
                or adapter['answer_rounds'] != row['stats']['fused_llm_calls']
                or len(trace['rounds']) != adapter['answer_rounds']):
            raise ValueError('Adapted question/date/prompt/round count mismatch')
        for answer_round in trace['rounds']:
            selection = answer_round['selection']
            if (answer_round['reference_date'] != request.reference_date
                    or answer_round['question_timestamp'] != row['question_date']
                    or hashlib.sha256(answer_round['prompt'].encode()).hexdigest() != answer_round['prompt_sha256']
                    or ('QUESTION REFERENCE DATE: ' + request.reference_date) not in answer_round['prompt']
                    or row['question'] not in answer_round['prompt']
                    or selection['policy'] != policy or selection['selected_tokens'] > policy['token_budget']
                    or selection['selected_fragments'] > policy['max_fragments']
                    or selection['selected_blocks'] > policy['max_blocks']
                    or selection['selected_fragments'] != len(answer_round['views'])
                    or selection['selected_blocks'] != sum(len(v['blocks']) for v in answer_round['views'])):
                raise ValueError('Adapted evidence selection exceeded the fixed budget')
            rounds += 1
            max_tokens = max(max_tokens, selection['selected_tokens'])
    return {'questions_checked': len(data['results']), 'answer_rounds_checked': rounds,
            'question_date_in_every_round': True, 'actual_prompt_hashes_verified': True,
            'max_selected_original_tokens': max_tokens,
            'evidence_policy': policy, 'single_prompt_all_categories': True}


def lme_adapted_full():
    from experiment.longmemeval_adapter import PROFILE, DEFAULT_EVIDENCE_POLICY
    from experiment.run_longmemeval_adapted import code_identity
    from experiment.run_locomo_ablation import VARIANTS
    flags = VARIANTS['fused_full']['qa']
    recovery = read(ROOT / 'lme_recovery.json')
    job = dict(id='lme_adapted_fused_full_20261107_judge', schema='lme', expected=430,
        audit_fused=True, adapter_profile=PROFILE,
        adapter_code_sha256=code_identity(),
        outcome_file='lme_adapted_full_outcome_20261107.json', env={**recovery, **flags},
        output=str(ROOT / 'longmemeval/adapted_fused_full_20261107.json'),
        command=[PYTHON, '-u', str(PROJECT / 'experiment/run_longmemeval_adapted.py'),
                 '--qa-parallel', '50', '--judge-parallel', '50', '--api-attempts', '10', '--api-timeout', '120'])
    final = internal('report'); final['id'] = 'report_lme_adapted_full_20261107'
    metadata = {'created_at': datetime.now().isoformat(), 'job': job, 'questions': 430,
        'models': {'qa': 'gpt-4.1-mini', 'judge': 'gpt-4o-mini'}, 'qa_parallel': 50, 'judge_parallel': 50,
        'qa_options': flags, 'recovery': recovery, 'reuse_builds_only': True,
        'adapter_profile': PROFILE, 'evidence_policy': DEFAULT_EVIDENCE_POLICY,
        'code_sha256': code_identity(),
        'qa_inputs': ['question', 'question_date'],
        'label_policy': 'One prompt and evidence policy for every category; no category/gold/answer-session IDs in QA. Gold is used only by the unchanged Judge.',
        'historical_references': ['longmemeval/fused_full.json', 'longmemeval/window_only.json'],
        'comparison_scope': 'Full adaptation bundle versus the previous fused run; date, original-text budget/selection and dataset prompt change together, so this is not a single-component causal ablation.'}
    with (ROOT / 'plan.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = read(ROOT / 'plan.json'); existing = {j['id'] for j in plan['jobs']}
        if job['id'] not in existing:
            for name in ('plan.json', 'status.json', 'summary.json'):
                shutil.copy2(ROOT / name, ROOT / (Path(name).stem + '.before_lme_adapter_20261107.json'))
        registered = next((j for j in plan['jobs'] if j['id'] == job['id']), None)
        if registered and registered != job:
            if Path(job['output']).exists():
                raise ValueError('Adapted experiment has started; choose a new profile/output for code changes')
            plan['jobs'] = [job if j['id'] == job['id'] else j for j in plan['jobs']]
        plan['jobs'].extend(j for j in (job, final) if j['id'] not in existing)
        plan['sealed'] = True
        if not Path(job['output']).exists():
            atomic_json(ROOT / 'lme_adapted_full_plan_20261107.json', metadata)
        atomic_json(ROOT / 'plan.json', plan)
    refresh_markdown_reports()


def locomo_adapted_full():
    from experiment import run_locomo_adapted as adapted
    from experiment.run_locomo_ablation import verify_qa_source, VARIANTS
    verify_qa_source(ROOT / 'locomo_source_graph_snapshot.json')
    script = str(PROJECT / 'experiment/run_locomo_adapted.py')
    env = {'NEO4J_URI': 'neo4j://localhost:7687', 'FRAGMENT_MAX_LENGTH': '6000'}
    jobs = [dict(id='locomo_adapted_prepare_20261107', schema='locomo_adapted_prepare', env=env,
        command=[PYTHON, '-u', script, 'prepare'], expected=10,
        output=str(adapted.OUTPUT / 'build_validation.json'))]
    for variant in ('adapted_rebuilt_short', 'adapted_rebuilt_blocks'):
        jobs.append(dict(id='locomo_' + variant + '_20261107', schema='locomo_adapted',
            variant=variant, env=env, expected=1540, output=str(adapted.qa_path(variant)),
            command=[PYTHON, '-u', script, 'qa', '--variant', variant]))
    jobs.append(dict(id='report_locomo_adapted_20261107', schema='command', env=env,
        command=[PYTHON, '-u', script, 'report']))
    metadata = {'created_at': datetime.now().isoformat(), 'profile': adapted.PROFILE, 'jobs': jobs,
        'models': {'build': 'gpt-4.1-mini', 'qa': 'gpt-4.1-mini', 'judge': 'gpt-4o-mini'},
        'questions_per_arm': 1540, 'qa_parallel': 50, 'build_parallel': 10,
        'historical_reference': str(adapted.REFERENCE), 'historical_correct': 1320,
        'build_settings': {'fragment_max_length': 6000, 'abstraction_threshold': 60,
            'min_cluster_size': 7, 'abstraction_source': 'event', 'memory_integration': True,
            'event_update_merge': False, 'session_order': 'numeric', 'speaker_names': 'preserved',
            'session_boundary_llm': False, 'content_filter_attempts': 3},
        'qa_options': {v: VARIANTS[v]['qa'] for v in adapted.VARIANTS},
        'qa_adaptation': 'Complete original blocks; names from participant metadata; equal human-speaker priority; no category/gold routing. Existing fused call/expansion budget retained.',
        'preservation': 'Historical graphs/caches/results retained; rebuilt graphs use a new namespace prefix and dedicated cache directory.',
        'code_sha256': adapted.code_identity(), 'dataset_sha256': hashlib.sha256(adapted.DATASET.read_bytes()).hexdigest()}
    with (ROOT / 'plan.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = read(ROOT / 'plan.json'); existing = {j['id'] for j in plan['jobs']}
        if jobs[0]['id'] not in existing:
            for name in ('plan.json', 'status.json', 'summary.json'):
                shutil.copy2(ROOT / name, ROOT / (Path(name).stem + '.before_locomo_adapter_20261107.json'))
            atomic_json(ROOT / 'locomo_adapted_plan_20261107.json', metadata)
        plan['jobs'].extend(j for j in jobs if j['id'] not in existing)
        plan['sealed'] = True
        atomic_json(ROOT / 'plan.json', plan)
    refresh_markdown_reports()


def locomo_repaired_ablations():
    from experiment.run_locomo_repaired_ablations import register
    register()


def query_isolation_retest():
    from experiment.run_locomo_ablation import VARIANTS, verify_qa_source
    verify_qa_source(ROOT / 'locomo_source_graph_snapshot.json')
    output_root = ROOT / 'locomo_query_isolation_20261106'
    jobs = []
    for arm, variant in [('full', 'structural_full'), ('fused', 'fused_full')]:
        jobs.append(dict(id='locomo_query_isolation_' + arm, schema='locomo_query_isolation',
            arm=arm, qa_model='gpt-4.1-mini', qa_options=VARIANTS[variant]['qa'], env={}, expected=1540,
            command=[PYTHON, '-u', str(PROJECT / 'experiment/run_locomo_ablation.py'), 'qa',
                     '--variant', variant, '--output-root', str(output_root), '--qa-parallel', '50',
                     '--qa-model', 'gpt-4.1-mini'],
            output=str(output_root / variant / 'qa_full/results.json')))
    final = internal('report'); final['id'] = 'report_query_isolation'
    jobs.append(final)
    files = ['core/infrastructure/cache.py', 'core/infrastructure/neo4j_hybrid_search.py',
             'core/search/recall.py', 'core/search/qa_system.py', 'core/search/answer.py', 'experiment/test_qa.py']
    metadata = {'created_at': datetime.now().isoformat(), 'jobs': jobs,
        'reason': 'Fresh paired repeat after query embeddings were separated from memory FAISS. Historical runs remain unchanged.',
        'models': {'qa': 'gpt-4.1-mini', 'judge': 'gpt-4o-mini'}, 'questions_per_arm': 1540,
        'qa_parallel': 50, 'code_sha256': {f: hashlib.sha256((PROJECT / f).read_bytes()).hexdigest() for f in files}}
    with (ROOT / 'plan.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = read(ROOT / 'plan.json'); existing = {j['id'] for j in plan['jobs']}
        plan['jobs'].extend(j for j in jobs if j['id'] not in existing)
        plan['sealed'] = True
        if not (ROOT / 'query_isolation_plan.json').exists():
            atomic_json(ROOT / 'query_isolation_plan.json', metadata)
        atomic_json(ROOT / 'plan.json', plan)
    refresh_markdown_reports()


def fused_full():
    from experiment.run_locomo_ablation import VARIANTS, verify_qa_source
    verify_qa_source(ROOT / 'locomo_source_graph_snapshot.json')
    variant = 'fused_full'
    output_root = ROOT / 'locomo_fused_20261106'
    reference = ROOT / 'locomo_structural_20261106/structural_full/qa_full/results.json'
    assert read(reference)['overall_summary']['total_evaluated'] == 1540
    job = dict(id='locomo_fused_full', schema='locomo_fused', expected=1540, env={},
        qa_model='gpt-4.1-mini', qa_options=VARIANTS[variant]['qa'], reference=str(reference),
        command=[PYTHON, '-u', str(PROJECT / 'experiment/run_locomo_ablation.py'), 'qa',
                 '--variant', variant, '--output-root', str(output_root), '--qa-parallel', '50',
                 '--qa-model', 'gpt-4.1-mini'],
        output=str(output_root / variant / 'qa_full/results.json'))
    final_report = internal('report'); final_report['id'] = 'report_fused_full'
    files = ['core/search/qa_system.py', 'core/search/answer.py', 'experiment/test_qa.py',
             'experiment/run_locomo_ablation.py', 'experiment/run_longmemeval.py']
    metadata = {'created_at': datetime.now().isoformat(), 'qa': 'gpt-4.1-mini', 'judge': 'gpt-4o-mini',
        'questions': 1540, 'qa_parallel': 50, 'qa_options': job['qa_options'],
        'reference': str(reference), 'reference_sha256': hashlib.sha256(reference.read_bytes()).hexdigest(),
        'code_sha256': {f: hashlib.sha256((PROJECT / f).read_bytes()).hexdigest() for f in files},
        'definition': 'Initial and subsequent answer, coverage and retrieval seeds share one response; no separate decision calls. Same initial recall and two-expansion budget; all answer modules are available in that response. No repeated answer call on unchanged evidence.',
        'call_budget': {'qa_min': 1, 'qa_max': 3, 'graph_expansions_max': 2},
        'output': job['output'], 'jobs': [job['id'], final_report['id']]}
    with (ROOT / 'plan.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = read(ROOT / 'plan.json')
        existing = {j['id'] for j in plan['jobs']}
        plan['jobs'].extend(j for j in (job, final_report) if j['id'] not in existing)
        plan['sealed'] = True
        if not (ROOT / 'fused_full_plan.json').exists():
            atomic_json(ROOT / 'fused_full_plan.json', metadata)
        atomic_json(ROOT / 'plan.json', plan)
    refresh_markdown_reports()


def structural_retests():
    """Rerun the three historical removals with the current Full QA policy."""
    from experiment.run_locomo_ablation import STRUCTURAL_ABLATIONS, VARIANTS, verify_qa_source
    verify_qa_source(ROOT / 'locomo_source_graph_snapshot.json')
    output_root = ROOT / 'locomo_structural_20261106'
    jobs = []
    for arm in STRUCTURAL_ABLATIONS:
        variant = 'structural_' + arm
        jobs.append(dict(id='locomo_structural_' + arm, schema='locomo_structural', arm=arm,
            qa_model='gpt-4.1-mini', expected=1540, env={},
            command=[PYTHON, '-u', str(PROJECT / 'experiment/run_locomo_ablation.py'), 'qa',
                     '--variant', variant, '--output-root', str(output_root), '--qa-parallel', '50',
                     '--qa-model', 'gpt-4.1-mini'],
            output=str(output_root / variant / 'qa_full/results.json'),
            qa_options=VARIANTS[variant]['qa']))
    final_report = internal('report')
    final_report['id'] = 'report_structural_retests'
    jobs.append(final_report)
    metadata = {'created_at': datetime.now().isoformat(), 'arms': STRUCTURAL_ABLATIONS,
        'qa': 'gpt-4.1-mini', 'judge': 'gpt-4o-mini', 'questions_per_arm': 1540,
        'source_prefix': 'locomo_ab_event_current', 'qa_parallel': 50,
        'definitions': {'full': 'Current all-strategy QA; contemporaneous fresh control',
            'without_abstraction': 'Mask Layer3+ in recall, candidates, every expansion path and answer context; keep Layer0/1/2',
            'without_fragment': 'Mask Layer0 and all incident edges, disable raw source lookup, seed injection and Fragment-mediated paths; keep Layer1+',
            'without_expansion': 'Initial vector recall only; no graph or semantic candidate side channel, no expansion/gap fallback; retain direct raw sources of initial nodes'},
        'scope': 'QA-only structural removals on unchanged source graphs; no memory reconstruction',
        'jobs': [job['id'] for job in jobs]}
    with (ROOT / 'plan.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = read(ROOT / 'plan.json')
        existing = {job['id'] for job in plan['jobs']}
        plan['jobs'].extend(job for job in jobs if job['id'] not in existing)
        plan['sealed'] = True
        atomic_json(ROOT / 'structural_retest_plan.json', metadata)
        atomic_json(ROOT / 'plan.json', plan)
    refresh_markdown_reports()


def refresh_markdown_reports():
    from experiment.render_all_locomo_results import main as render_all
    from experiment.render_locomo_ablation_report import main as render_ablation
    render_all()
    render_ablation()


def full_all():
    """Append every full LOCOMO arm after the user's explicit scope expansion."""
    from experiment.run_locomo_ablation import SWEEP_BASE, SWEEP_CHANGES, verify_qa_source
    verify_qa_source(ROOT / 'locomo_source_graph_snapshot.json')
    with (ROOT / 'plan.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = read(ROOT / 'plan.json')
        existing = {job['id'] for job in plan['jobs']}
        additions = [loco_job(name, full=True) for name in SWEEP_CHANGES]
        followup = internal('transfer'); followup['id'] = 'transfer_full_all'
        additions.append(followup)
        additions = [job for job in additions if job['id'] not in existing]
        if additions:
            for filename in ('summary.json', 'status.json'):
                source = ROOT / filename
                snapshot = source.with_name(source.stem + '.before_full_all.json')
                if source.exists() and not snapshot.exists():
                    shutil.copy2(source, snapshot)
            atomic_json(ROOT / 'full_all_plan.json', {
                'created_at': datetime.now().isoformat(),
                'authorization': 'User explicitly requested full LOCOMO runs regardless of pilot promotion',
                'arms': {name: {**SWEEP_BASE, **flags} for name, flags in SWEEP_CHANGES.items()},
                'questions_per_arm': 1540, 'qa_parallel': 50,
                'models': {'qa': 'gpt-4.1-mini', 'judge': 'gpt-4o-mini'},
                'scope': 'QA only, fresh full retrieval, same source graph; one arm at a time; no category or gold routing',
                'lme_transfer': 'Best non-control arm must exceed both historical 1297 and contemporary control raw correct count; transfer one fixed configuration only',
            })
            plan['jobs'] += additions
            plan['sealed'] = False
            plan['policy'] += '; user expanded scope: run all ten LOCOMO arms on 1540 questions regardless of pilot eligibility'
            atomic_json(ROOT / 'plan.json', plan)
        state = read(ROOT / 'status.json')
        pending = [job for job in plan['jobs'] if job['id'] not in state['completed']]
        pid = state.get('pid')
        proc = Path('/proc') / str(pid) / 'stat'
        active = (state.get('status') == 'running' and proc.exists()
                  and proc.read_text().split(')')[-1].split()[0] != 'Z')
        if pending and not active:
            state.update(status='queued', active=None)
            state.pop('child_pid', None)
            state.pop('completed_at', None)
            atomic_json(ROOT / 'status.json', state)
    if pending and not active:
        with (ROOT / 'dispatcher.log').open('a', buffering=1) as log:
            child = subprocess.Popen([PYTHON, '-u', str(Path(__file__).resolve()), 'dispatch'], cwd=PROJECT,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print(f'Full LOCOMO sweep dispatched: {len(pending)} jobs pending; dispatcher PID {child.pid}')
    else:
        print(f'Full LOCOMO sweep already scheduled; {len(pending)} jobs pending')


def attach_lme_jobs():
    with (ROOT / 'plan.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = read(ROOT / 'plan.json')
        additions = lme_jobs('baseline_restored', {}) + lme_jobs('window_only', {'QA_FRAGMENT_VIEW': 'rank_window'})
        additions += lme_jobs('combined_window', {'QA_FRAGMENT_VIEW': 'rank_window', 'QA_DECISION_GATE': 'true', 'QA_COMPLETE_ANSWER': 'true'})
        existing = {j['id'] for j in plan['jobs']}
        plan['jobs'] = [j for j in additions if j['id'] not in existing] + plan['jobs']
        state = read(ROOT / 'status.json')
        if 'report' in state.get('completed', []):
            job = internal('report'); job['id'] = 'report_after_lme_restore'
            if job['id'] not in existing:
                plan['jobs'].append(job)
        atomic_json(ROOT / 'plan.json', plan)
    if state.get('status') != 'running':
        with (ROOT / 'dispatcher.log').open('a', buffering=1) as log:
            subprocess.Popen([PYTHON, '-u', str(Path(__file__).resolve()), 'dispatch'], cwd=PROJECT,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def initialize():
    ROOT.mkdir(parents=True, exist_ok=True)
    assert not (ROOT / 'plan.json').exists(), 'Sweep already initialized'
    a = read(PROJECT / 'experiment/results/lme_formal_20261013/all_results.json')
    b = read(PROJECT / 'experiment/results/lme_single_session_assistant_gpt41_20261014/results.json')
    assert a['status'] == b['status'] == 'complete'
    baseline = {**a, 'types': TYPES, 'total': 430, 'scored': 430, 'correct': a['correct'] + b['correct'],
                'results': a['results'] + b['results']}
    assert len({r['question_id'] for r in baseline['results']}) == 430
    atomic_json(ROOT / 'lme_baseline_430.json', baseline)
    snapshot, missing = {}, []
    for row in baseline['results']:
        path = PROJECT / 'cache' / ('lme_' + row['question_id']) / 'lme_complete.json'
        if path.exists():
            snapshot[str(path.relative_to(PROJECT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        else:
            missing.append(row['question_id'])
    atomic_json(ROOT / 'lme_manifest_hashes.json', snapshot)
    atomic_json(ROOT / 'data_availability.json', {'lme_ready': not missing, 'missing_lme_manifests': missing,
        'note': 'Old scores are preserved. No implicit reconstruction when the source cache/graph is absent.'})
    source = LOCO / 'context_evidence_20261105'
    shutil.copy2(source / 'dataset_200.json', ROOT / 'locomo_dataset_200.json')
    shutil.copy2(source / 'positions.json', ROOT / 'locomo_positions.json')
    shutil.copy2(source / 'source_graph_snapshot.json', ROOT / 'locomo_source_graph_snapshot.json')
    jobs = [] if missing else lme_jobs('window_only', {'QA_FRAGMENT_VIEW': 'rank_window'})
    if not missing:
        jobs += lme_jobs('combined_window', {'QA_FRAGMENT_VIEW': 'rank_window', 'QA_DECISION_GATE': 'true', 'QA_COMPLETE_ANSWER': 'true'})
    from experiment.run_locomo_ablation import SWEEP_CHANGES
    jobs += [loco_job('capture', capture=True)] + [loco_job(name) for name in SWEEP_CHANGES]
    jobs += [internal('select')]
    atomic_json(ROOT / 'plan.json', {'sealed': False, 'created_at': datetime.now().isoformat(), 'jobs': jobs,
        'policy': 'QA only; gpt-4.1-mini / gpt-4o-mini; one experiment at a time, 50 workers; fixed initial recall in LOCOMO pilot; top two eligible pilots receive fresh full QA; best improving full strategy transfers to LME',
        'promotion': 'development gain >=max(2, abs(capture development correct-control development correct)+1), validation does not regress, temporal pilot correct count >= control-1; rank by development then fewer enabled switches; no category routing'})


def valid(job):
    if job['schema'] == 'command':
        return True
    if job['schema'] == 'locomo_repaired_ablation':
        from experiment.run_locomo_repaired_ablations import valid as valid_repaired
        return valid_repaired(job['arm'])
    if job['schema'] in ('locomo_adapted_prepare', 'locomo_adapted'):
        from experiment.run_locomo_adapted import valid_build, valid_qa
        if job['schema'] == 'locomo_adapted_prepare':
            return (all(valid_build(i) for i in range(10)) and valid_qa('adapted_existing_blocks'))
        return valid_qa(job['variant'])
    if not Path(job['output']).exists():
        return False
    d = read(job['output'])
    n = job['expected']
    if job['schema'] in ('locomo', 'locomo_model', 'locomo_structural', 'locomo_fused', 'locomo_query_isolation'):
        s = d.get('overall_summary', {})
        complete = (d.get('status') == 'complete' and s.get('total_evaluated') == n and s.get('errors', 0) == 0
                    and (job['schema'] == 'locomo' or d.get('model') == job['qa_model']))
        if complete and job['schema'] in ('locomo_structural', 'locomo_fused', 'locomo_query_isolation'):
            try:
                if job['schema'] == 'locomo_query_isolation':
                    query_index_audit(d)
                    audit = (fused_qa_audit(d) if job['arm'] == 'fused' else structural_evidence_audit(d, 'full'))
                else:
                    audit = fused_qa_audit(d) if job['schema'] == 'locomo_fused' else structural_evidence_audit(d, job['arm'])
                complete = (audit['questions_checked'] == n
                    and d.get('judge_model') == 'gpt-4o-mini'
                    and all(c['result'].get('qa_options') == job['qa_options'] for c in d['conversation_results']))
            except (KeyError, ValueError, TypeError):
                return False
        return complete
    if job['schema'] == 'lme_qa':
        return sum(bool(r.get('qa_ok')) for r in d['results']) == n
    if job.get('audit_fused'):
        try:
            if job.get('adapter_profile'):
                if (d['settings'].get('adapter_profile') != job['adapter_profile']
                        or d.get('code_sha256') != job['adapter_code_sha256']
                        or lme_adapter_audit(d)['questions_checked'] != n):
                    return False
            return (d.get('status') == 'complete' and d.get('scored') == n
                and d.get('qa_model') == 'gpt-4.1-mini' and d.get('judge_model') == 'gpt-4o-mini'
                and d['settings'].get('qa_options') == {k: v for k, v in job['env'].items() if k in QA_OPTION_DEFAULTS}
                and lme_fused_audit(d)['questions_checked'] == n)
        except (KeyError, ValueError, TypeError):
            return False
    return d.get('status') == 'complete' and d.get('scored') == n


def dispatch():
    from dotenv import dotenv_values
    state_path = ROOT / 'status.json'
    dispatcher_lock = (ROOT / 'dispatch.lock').open('a')
    fcntl.flock(dispatcher_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = read(state_path) if state_path.exists() else {'completed': [], 'attempts': {}}
    adopted = next((j for j in read(ROOT / 'plan.json')['jobs']
                    if j['id'] == state.get('active') and j['id'] not in state['completed']), None)
    state.update(status='running', pid=os.getpid())
    state.pop('error', None)
    state.pop('completed_at', None)
    atomic_json(state_path, state)
    try:
        if adopted and state.get('child_pid'):
            child_pid = state['child_pid']
            command_path = Path('/proc') / str(child_pid) / 'cmdline'
            stat_path = command_path.parent / 'stat'
            if command_path.exists() and stat_path.exists() and stat_path.read_text().split(')')[-1].split()[0] != 'Z':
                running = [s.decode() for s in command_path.read_bytes().split(b'\0') if s]
                assert running == adopted['command'], 'Active PID does not match persisted command'
                while True:
                    stat = Path('/proc') / str(child_pid) / 'stat'
                    if not stat.exists() or stat.read_text().split(')')[-1].split()[0] == 'Z':
                        break
                    time.sleep(5)
            if valid(adopted):
                state['completed'].append(adopted['id'])
                atomic_json(state_path, state)
        while True:
            plan = read(ROOT / 'plan.json')
            pending = [j for j in plan['jobs'] if j['id'] not in state['completed']]
            if not pending:
                if plan['sealed']:
                    break
                time.sleep(5)
                continue
            job = pending[0]
            if job.get('wait_for') and not Path(job['wait_for']).exists():
                time.sleep(5)
                continue
            success = False
            previous_attempts = state['attempts'].get(job['id'], 0)
            for attempt in range(3):
                attempt_number = previous_attempts + attempt + 1
                env = os.environ.copy()
                env.update({k: v for k, v in dotenv_values(PROJECT / '.env').items() if v is not None})
                for key in list(QA_OPTION_DEFAULTS) + ['QA_CAPTURE_CONTEXT', 'QA_CAPTURE_INITIAL', 'QA_REPLAY_INITIAL_FILE', 'LOCOMO_QA_CATEGORIES']:
                    env.pop(key, None)
                env.update(TMPDIR='/data/users/zzy/.tmp', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                           FRAGMENT_MAX_LENGTH='25000', MAX_RETRIES='10', BASE_DELAY='2', API_TIMEOUT='120')
                env.update(job['env'])
                if job.get('output') and Path(job['output']).exists():
                    path = Path(job['output'])
                    shutil.copy2(path, path.with_name(path.stem + f'.{job["id"]}.before_resume_{attempt_number - 1}.json'))
                (ROOT / 'logs').mkdir(exist_ok=True)
                with (ROOT / 'logs' / (job['id'] + '.log')).open('a', buffering=1) as log:
                    child = subprocess.Popen(job['command'], cwd=PROJECT, env=env, stdout=log,
                                             stderr=subprocess.STDOUT, start_new_session=True)
                state.update(active=job['id'], child_pid=child.pid)
                state['attempts'][job['id']] = attempt_number
                atomic_json(state_path, state)
                code = child.wait()
                if code == 0 and valid(job):
                    success = True
                    break
            if not success:
                raise RuntimeError(f'Job failed after recovery: {job["id"]}')
            state['completed'].append(job['id'])
            atomic_json(state_path, state)
            if job['schema'] in ('locomo_structural', 'locomo_fused', 'locomo_query_isolation', 'locomo_adapted_prepare', 'locomo_adapted', 'locomo_repaired_ablation'):
                refresh_markdown_reports()
        state.update(status='complete' if read(ROOT / 'data_availability.json')['lme_ready'] else 'locomo_complete_lme_data_missing',
                     active=None, completed_at=datetime.now().isoformat())
        atomic_json(state_path, state)
        # The report job renders while its controller is still marked running.
        # Refresh after committing the terminal state so Markdown shows completion.
        refresh_markdown_reports()
    except BaseException as error:
        state.update(status='failed', error=str(error))
        atomic_json(state_path, state)
        raise
    finally:
        dispatcher_lock.close()


def pilot_rows(path):
    data = read(path)
    return {(c['conversation_idx'], r['index']): r for c in data['conversation_results'] for r in c['result']['results']}


def select():
    from experiment.run_locomo_ablation import SWEEP_CHANGES
    control = pilot_rows(ROOT / 'locomo_pilot/sweep_control/qa_full/results.json')
    results = {}
    for name in SWEEP_CHANGES:
        rows = pilot_rows(ROOT / f'locomo_pilot/sweep_{name}/qa_full/results.json')
        assert rows.keys() == control.keys() and len(rows) == 200
        d = {}
        for split, keys in [('development', [k for k in rows if k[0] < 7]), ('validation', [k for k in rows if k[0] >= 7]), ('all', list(rows))]:
            d[split] = {'total': len(keys), 'correct': sum(rows[k]['evaluation']['score'] for k in keys),
                        'rescued': sum(not control[k]['evaluation']['score'] and rows[k]['evaluation']['score'] for k in keys),
                        'regressed': sum(control[k]['evaluation']['score'] and not rows[k]['evaluation']['score'] for k in keys)}
        d['temporal_correct'] = sum(r['evaluation']['score'] for r in rows.values() if r['category'] == 2)
        results[name] = d
    base = results['control']
    captured = pilot_rows(ROOT / 'locomo_pilot/sweep_capture/qa_full/results.json')
    captured_dev = sum(r['evaluation']['score'] for k, r in captured.items() if k[0] < 7)
    threshold = max(2, abs(captured_dev - base['development']['correct']) + 1)
    eligible = [n for n in results if n != 'control' and results[n]['development']['correct'] >= base['development']['correct'] + 2
                and results[n]['validation']['correct'] >= base['validation']['correct']
                and results[n]['temporal_correct'] >= base['temporal_correct'] - 1]
    eligible.sort(key=lambda n: (-results[n]['development']['correct'], len(SWEEP_CHANGES[n]), n))
    eligible = [n for n in eligible if results[n]['development']['correct'] >= base['development']['correct'] + threshold]
    selected = eligible[:2]
    atomic_json(ROOT / 'pilot_summary.json', {'results': results, 'selected': selected, 'minimum_development_gain': threshold,
        'capture_development_correct': captured_dev, 'scope': '200-question pilot with frozen initial recall and first decision; development/validation are exploratory, not pristine held-out data'})
    with (ROOT / 'plan.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = read(ROOT / 'plan.json')
        plan['jobs'] += [loco_job(name, full=True) for name in selected] + [internal('transfer')]
        atomic_json(ROOT / 'plan.json', plan)


def transfer():
    from experiment.run_locomo_ablation import SWEEP_BASE, SWEEP_CHANGES
    full_plan = read(ROOT / 'plan.json')
    scored, reference = [], 1297
    for job in full_plan['jobs']:
        if job['schema'] != 'locomo' or job['expected'] != 1540:
            continue
        assert valid(job), f'Cannot select an incomplete full run: {job["id"]}'
        name = job['id'].removeprefix('locomo_full_')
        if name not in SWEEP_CHANGES:
            continue  # Exact cross-benchmark controls are outside the original sweep selection.
        correct = read(job['output'])['overall_summary']['total_correct']
        if name == 'control':
            reference = max(reference, correct)
        else:
            scored.append((correct, name))
    scored.sort(key=lambda item: (-item[0], len(SWEEP_CHANGES[item[1]]), item[1]))
    with (ROOT / 'plan.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = read(ROOT / 'plan.json')
        best = scored[0] if scored else (0, None)
        additions = []
        if best[0] > reference and read(ROOT / 'data_availability.json')['lme_ready']:
            additions += lme_jobs('best_' + best[1], {**SWEEP_BASE, **SWEEP_CHANGES[best[1]]})
        report_job = internal('report')
        if (ROOT / 'full_all_plan.json').exists():
            report_job['id'] = 'report_full_all'
        additions.append(report_job)
        existing = {job['id'] for job in plan['jobs']}
        plan['jobs'] += [job for job in additions if job['id'] not in existing]
        plan['sealed'] = True
        atomic_json(ROOT / 'plan.json', plan)
        atomic_json(ROOT / 'transfer_decision.json', {'reference_correct': reference, 'ranked_full_candidates': scored,
            'selected': best[1] if additions[:-1] else None,
            'policy': 'Fixed complete configuration; highest raw full correct count, ties favor fewer switches, then name; must exceed historical and contemporary control; no oracle routing'})


def report():
    from experiment.run_locomo_ablation import verify_qa_source
    from experiment.analyze_locomo_ablation import summarize_qa, compare_with_shared_judge, cross_benchmark_summary
    verify_qa_source(ROOT / 'locomo_source_graph_snapshot.json')
    hashes = read(ROOT / 'lme_manifest_hashes.json')
    assert all(hashlib.sha256((PROJECT / p).read_bytes()).hexdigest() == h for p, h in hashes.items())
    plan = read(ROOT / 'plan.json')
    summary = {'status': 'complete', 'pilot': read(ROOT / 'pilot_summary.json'), 'locomo_full': {}, 'longmemeval': {}, 'locomo_models': {}, 'structural_retests': {}, 'fused_qa': {}, 'query_isolation_retests': {},
               'source_graphs_unchanged': True, 'data_availability': read(ROOT / 'data_availability.json'),
               'models': {'qa': 'gpt-4.1-mini', 'judge': 'gpt-4o-mini'}}
    if (ROOT / 'full_all_plan.json').exists():
        summary['full_all_plan'] = read(ROOT / 'full_all_plan.json')
    if (ROOT / 'cross_best_plan.json').exists():
        summary['cross_best_plan'] = read(ROOT / 'cross_best_plan.json')
    if (ROOT / 'model_comparison_plan.json').exists():
        summary['model_comparison_plan'] = read(ROOT / 'model_comparison_plan.json')
    if (ROOT / 'structural_retest_plan.json').exists():
        summary['structural_retest_plan'] = read(ROOT / 'structural_retest_plan.json')
    if (ROOT / 'fused_full_plan.json').exists():
        summary['fused_full_plan'] = read(ROOT / 'fused_full_plan.json')
    if (ROOT / 'query_isolation_plan.json').exists():
        summary['query_isolation_plan'] = read(ROOT / 'query_isolation_plan.json')
    if (ROOT / 'lme_fused_full_plan.json').exists():
        summary['lme_fused_full_plan'] = read(ROOT / 'lme_fused_full_plan.json')
    if (ROOT / 'lme_adapted_full_plan_20261107.json').exists():
        summary['lme_adapted_full_plan'] = read(ROOT / 'lme_adapted_full_plan_20261107.json')
    if (ROOT / 'locomo_adapted_outcome_20261107.json').exists():
        summary['locomo_adaptation'] = read(ROOT / 'locomo_adapted_outcome_20261107.json')
    if (ROOT / 'locomo_repaired_ablation_outcome_20261107.json').exists():
        summary['locomo_repaired_ablations'] = read(ROOT / 'locomo_repaired_ablation_outcome_20261107.json')
    if summary['data_availability']['lme_ready']:
        from neo4j import GraphDatabase
        recovery = read(ROOT / 'lme_recovery.json') if (ROOT / 'lme_recovery.json').exists() else {}
        if recovery:
            driver = GraphDatabase.driver(recovery['NEO4J_URI'], auth=None)
            try:
                with driver.session() as session:
                    actual = session.run("MATCH(n) WHERE n.namespace STARTS WITH 'lme_' RETURN n.namespace AS ns,count(n) AS nodes,sum(CASE WHEN n.layer=0 THEN 1 ELSE 0 END) AS fragments").data()
                expected = {Path(p).parent.name: read(PROJECT / p)['graph_counts'] for p in hashes}
                assert {r['ns']: {'nodes': r['nodes'], 'fragments': r['fragments']} for r in actual} == expected
            finally:
                driver.close()
    for job in plan['jobs']:
        if job['schema'] == 'lme':
            d = read(job['output'])
            assert d['scored'] == 430
            summary['longmemeval'][job['id']] = {k: d.get(k) for k in ['total', 'scored', 'correct', 'summary', 'temporal_acceptance', 'settings']}
            if job.get('audit_fused'):
                assert valid(job), 'Fused LME output failed completion/call/index checks'
                summary['longmemeval'][job['id']]['call_index_audit'] = lme_fused_audit(d)
                from experiment.analyze_locomo_ablation import empty_usage, add_usage, usage_cost
                qa_usage, judge_usage = empty_usage(), empty_usage()
                for row in d['results']:
                    add_usage(qa_usage, row['usage_stats'])
                    add_usage(judge_usage, row['judge_usage_stats'])
                metrics = {'qa_cost_usd': usage_cost(qa_usage), 'judge_cost_usd': usage_cost(judge_usage),
                    'qa_calls': sum(row['stats']['fused_llm_calls'] for row in d['results']),
                    'mean_qa_seconds': sum(row['qa_time'] for row in d['results']) / 430,
                    'mean_judge_seconds': sum(row['judge_time'] for row in d['results']) / 430}
                summary['longmemeval'][job['id']]['metrics'] = metrics
                extra = {}
                if job.get('adapter_profile'):
                    extra['adapter_audit'] = lme_adapter_audit(d)
                    extra['previous_fused_shared_judge'] = compare_with_shared_judge(
                        ROOT / 'longmemeval/fused_full.json', job['output'], expected_count=430)
                    extra['historical_window_shared_judge'] = compare_with_shared_judge(
                        ROOT / 'longmemeval/window_only.json', job['output'], expected_count=430)
                    summary['longmemeval'][job['id']].update(extra)
                outcome_path = ROOT / job.get('outcome_file', 'lme_fused_full_outcome.json')
                atomic_json(outcome_path, {**(read(outcome_path) if outcome_path.exists() else {}),
                    **extra, 'status': 'complete',
                    'recorded_at': datetime.now().isoformat(), 'summary': d['summary'],
                    'total': d['total'], 'correct': d['correct'], 'scored': d['scored'],
                    'temporal_acceptance': d['temporal_acceptance'], 'metrics': metrics,
                    'call_index_audit': lme_fused_audit(d), 'source_graphs_unchanged': True,
                    'result_sha256': hashlib.sha256(Path(job['output']).read_bytes()).hexdigest()})
        elif job['schema'] in ('locomo', 'locomo_model', 'locomo_structural', 'locomo_fused', 'locomo_query_isolation') and job['expected'] == 1540:
            output_path = Path(job['output'])
            if list(output_path.parent.glob(output_path.stem + '.*before_resume_*.json')):
                atomic_json(output_path.parent / 'usage_scope.json', {'complete': False,
                    'reason': 'Resumed run; earlier attempt usage snapshots are preserved separately, final ledger alone is incomplete'})
            q = summarize_qa(job['output'])
            if job['schema'] == 'locomo_query_isolation':
                assert valid(job), f'Invalid query-isolation repeat: {job["id"]}'
                reference = ROOT / 'locomo_query_isolation_20261106/structural_full/qa_full/results.json'
                summary['query_isolation_retests'][job['arm']] = {'qa': q,
                    'index_audit': query_index_audit(read(job['output'])),
                    'shared_judge': compare_with_shared_judge(reference, job['output'])}
                continue
            if job['schema'] == 'locomo_fused':
                assert valid(job), f'Invalid fused QA output: {job["id"]}'
                reference = Path(job['reference'])
                metadata = summary['fused_full_plan']
                assert hashlib.sha256(reference.read_bytes()).hexdigest() == metadata['reference_sha256']
                summary['fused_qa'] = {'qa': q, 'reference_qa': summarize_qa(reference),
                    'qa_options': job['qa_options'], 'call_audit': fused_qa_audit(read(job['output'])),
                    'shared_judge': compare_with_shared_judge(reference, job['output'])}
                validation_path = ROOT / 'fused_full_validation.json'
                validation = read(validation_path) if validation_path.exists() else {}
                validation.update(current_status='complete', checked_at=datetime.now().isoformat(),
                    checked_runtime_rows=1540, source_unchanged_after_run=True,
                    reference_unchanged=True, final_call_audit=summary['fused_qa']['call_audit'])
                for key in ('separate_decision_calls', 'fused_call_distribution', 'mean_qa_calls',
                            'malformed_or_rejected_plans'):
                    validation[key] = summary['fused_qa']['call_audit'][key]
                atomic_json(validation_path, validation)
                continue
            if job['schema'] == 'locomo_structural':
                assert valid(job), f'Invalid structural ablation output: {job["id"]}'
                reference = ROOT / 'locomo_structural_20261106/structural_full/qa_full/results.json'
                summary['structural_retests'][job['arm']] = {'qa': q, 'qa_options': job['qa_options'],
                    'evidence_audit': structural_evidence_audit(read(job['output']), job['arm']),
                    'shared_judge': compare_with_shared_judge(reference, job['output'])}
                continue
            if job['schema'] == 'locomo_model':
                assert valid(job), f'Invalid model comparison output: {job["id"]}'
                reference = ROOT / 'locomo_full/sweep_all/qa_full/results.json'
                summary['locomo_models'][job['qa_model']] = {'qa': q, 'model': job['qa_model'],
                    'shared_judge': compare_with_shared_judge(reference, job['output'])}
                continue
            summary['locomo_full'][job['id']] = {'qa': q, 'shared_judge': compare_with_shared_judge(LOCO / 'baseline_combined_rank_window_full/qa_full/results.json', job['output'])}
            control = ROOT / 'locomo_full/sweep_control/qa_full/results.json'
            if control.exists():
                summary['locomo_full'][job['id']]['contemporary_shared_judge'] = compare_with_shared_judge(control, job['output'])
    reference = ROOT / 'longmemeval/baseline_restored.json'
    if reference.exists() and read(reference).get('scored') == 430:
        for name in summary['longmemeval']:
            if name != 'lme_baseline_restored_judge':
                candidate = next(j['output'] for j in plan['jobs'] if j['id'] == name)
                summary['longmemeval'][name]['shared_judge'] = compare_with_shared_judge(reference, candidate, expected_count=430)
    if 'cross_best_plan' in summary:
        paired = cross_benchmark_summary(summary)
        assert paired['complete'], 'Exact cross-benchmark comparison is incomplete'
        atomic_json(ROOT / 'cross_benchmark_summary.json', paired)
    atomic_json(ROOT / 'summary.json', summary)
    refresh_markdown_reports()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['init', 'dispatch', 'select', 'transfer', 'report', 'full-all', 'structural-retests', 'fused-full', 'query-isolation-retest', 'lme-fused-full', 'lme-adapted-full', 'locomo-adapted-full', 'locomo-repaired-ablations'])
    args = parser.parse_args()
    {'init': initialize, 'dispatch': dispatch, 'select': select, 'transfer': transfer, 'report': report, 'full-all': full_all,
     'structural-retests': structural_retests, 'fused-full': fused_full,
     'query-isolation-retest': query_isolation_retest, 'lme-fused-full': lme_fused_full,
     'lme-adapted-full': lme_adapted_full, 'locomo-adapted-full': locomo_adapted_full,
     'locomo-repaired-ablations': locomo_repaired_ablations}[args.mode]()
