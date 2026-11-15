"""Fresh repeat and QA-view ablations on immutable repaired LOCOMO graphs."""
import os
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
os.environ.setdefault('TMPDIR', '/data/users/zzy/.tmp')

import argparse
import ast
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
ROOT = PROJECT / 'experiment/results/strategy_sweep_20261105'
OUTPUT = ROOT / 'locomo_repaired_ablations_20261107'
SOURCE = ROOT / 'locomo_adaptation_20261107'
PLAN = ROOT / 'locomo_repaired_ablation_plan_20261107.json'
AUDIT = ROOT / 'locomo_leak_audit_20261107.json'
OUTCOME = ROOT / 'locomo_repaired_ablation_outcome_20261107.json'
PROFILE = 'locomo_repaired_repeat_qa_ablation_v1_20261107'
ARMS = {'full_repeat': {}, 'without_fragment': {'QA_DISABLE_FRAGMENTS': 'true'},
        'without_abstraction': {'QA_MAX_LAYER': '2'},
        'without_expansion': {'QA_DISABLE_EXPANSION': 'true'}}
PREVIOUS = SOURCE / 'adapted_rebuilt_blocks/qa_full/results.json'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    from experiment.run_longmemeval import atomic_json
    atomic_json(path, value)


def code_identity():
    from experiment.run_locomo_adapted import code_identity as source_identity
    return {**source_identity(), **{p: hashlib.sha256((PROJECT / p).read_bytes()).hexdigest()
        for p in ['experiment/run_locomo_repaired_ablations.py', 'experiment/test_locomo_leak_ablation.py']}}


def flags(arm):
    from experiment.run_locomo_ablation import VARIANTS
    return {**VARIANTS['adapted_rebuilt_blocks']['qa'], **ARMS[arm]}


def variant(arm):
    return 'repaired_qa_' + arm


def qa_path(arm):
    return OUTPUT / variant(arm) / 'qa_full/results.json'


def verify_source():
    from experiment.run_locomo_adapted import assert_frozen, verify_original, valid_build
    assert_frozen()
    verify_original()
    if not all(valid_build(i) for i in range(10)):
        raise RuntimeError('Repaired source graph/cache failed its original manifest checks')


def assert_frozen():
    plan = read(PLAN)
    if plan['code_sha256'] != code_identity() or plan['leak_audit_sha256'] != hashlib.sha256(AUDIT.read_bytes()).hexdigest():
        raise RuntimeError('Frozen code/audit changed; do not mix experiments')
    return plan


def leak_audit():
    verify_source()
    functions = [('core/search/qa_system.py', 'answer_question'),
                 ('core/search/answer.py', '_build_answer_prompt'), ('core/memory.py', 'build_memory')]
    checked = []
    for path, name in functions:
        tree = ast.parse((PROJECT / path).read_text())
        method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
        identifiers = {n.id for n in ast.walk(method) if isinstance(n, ast.Name)}
        forbidden = identifiers.intersection({'gold', 'gold_answer', 'expected_answer', 'qa_pair', 'question_type'})
        if forbidden:
            raise RuntimeError(f'Supervision identifier in inference method: {path} {forbidden}')
        checked.append({'file': path, 'method': name, 'forbidden_supervision_identifiers': []})
    tree = ast.parse((PROJECT / 'experiment/test_qa.py').read_text())
    caller = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'process_single_qa')
    call = next(n for n in ast.walk(caller) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute) and n.func.attr == 'answer_question')
    if len(call.args) != 1 or not isinstance(call.args[0], ast.Name) or call.args[0].id != 'question':
        raise RuntimeError('QA invocation no longer passes only question text')
    test_log = ROOT / 'locomo_leak_ablation_tests_20261107.log'
    env = os.environ.copy(); env['TMPDIR'] = '/data/users/zzy/.tmp'
    with test_log.open('w') as log:
        subprocess.run([sys.executable, '-m', 'unittest', 'experiment.test_locomo_leak_ablation', '-v'],
            cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    write(AUDIT, {'status': 'complete', 'recorded_at': datetime.now().isoformat(),
        'scope': 'Direct label leakage into memory construction and query-time inference.',
        'source_graphs_verified': 10, 'static_methods_checked': checked,
        'memory_input': ['conversation messages', 'speaker names', 'session dates'],
        'qa_call_input': ['question text'],
        'gold_uses': ['Judge scoring', 'checkpoint identity validation', 'offline evaluation'],
        'category_uses': ['benchmark scope: categories 1-4', 'offline category reporting'],
        'answer_evidence_annotation_used_for_qa': False, 'initial_replay_disabled': True,
        'canary_tests': {'gold_category_evidence_mutations_leave_qa_prompt_identical': True,
            'memory_conversion_ignores_qa_gold_evidence_and_supplied_summaries': True,
            'judge_receives_gold_only_after_qa': True, 'log': str(test_log)},
        'development_scope': 'Previous strategy selection and error analysis used benchmark outcomes/gold. This is not a claim of a never-inspected held-out benchmark.',
        'paid_llm_calls_for_audit': 0, 'code_sha256': code_identity()})


def audit_data(data, arm, expected_options=None, expected_removed_nodes=None):
    from experiment.run_strategy_sweep import structural_evidence_audit, fused_qa_audit, query_index_audit
    structural = structural_evidence_audit(data, 'full' if arm == 'full_repeat' else arm)
    calls = fused_qa_audit(data); indices = query_index_audit(data)
    selection_rounds = max_tokens = removed_nodes = 0
    for conversation in data['conversation_results']:
        result = conversation['result']
        if result['qa_options'] != (flags(arm) if expected_options is None else expected_options):
            raise ValueError('QA configuration differs from the fixed arm')
        removed_nodes += result['ablation_view']['removed_nodes']
        for row in result['results']:
            stats = row['stats']
            if arm == 'without_expansion' and stats['fused_llm_calls'] != 1:
                raise ValueError('Initial-only QA made more than one model call')
            traces = stats['evidence_selection_trace']
            if len(traces) != stats['fused_llm_calls']:
                raise ValueError('Evidence trace/model call counts differ')
            for trace in traces:
                selected = trace['selection']
                matched = selected.get('selection_mode') == 'query_matched_blocks_unbounded'
                if selected['policy']['user_role_bonus'] != 0:
                    raise ValueError('Original-evidence policy changed')
                if not matched and (selected['selected_tokens'] > 8000
                        or selected['selected_fragments'] > 12 or selected['selected_blocks'] > 64):
                    raise ValueError('Original-evidence policy changed')
                if matched and (selected['selected_fragments'] > selected['available_fragments']
                        or selected['selected_blocks'] > selected['available_blocks']):
                    raise ValueError('Matched-evidence selection exceeds the retrieved pool')
                if arm == 'without_fragment' and (selected['available_fragments'] or selected['selected_tokens']):
                    raise ValueError('Raw evidence leaked into the Fragment ablation')
                max_tokens = max(max_tokens, selected['selected_tokens']); selection_rounds += 1
    expected_removed = ({'full_repeat': 0, 'without_fragment': 272,
                        'without_abstraction': 640, 'without_expansion': 0}[arm]
                        if expected_removed_nodes is None else expected_removed_nodes)
    if removed_nodes != expected_removed:
        raise ValueError(f'Unexpected graph mask: {removed_nodes} != {expected_removed}')
    return {'structural': structural, 'calls': calls, 'indices': indices,
            'selection_rounds': selection_rounds, 'max_original_tokens': max_tokens,
            'masked_nodes': removed_nodes}


def valid(arm):
    try:
        data = read(qa_path(arm))
        if (data['status'] != 'complete' or data['overall_summary']['total_evaluated'] != 1540
                or data['overall_summary']['errors'] or data['ablation_profile'] != PROFILE
                or data['code_sha256'] != read(PLAN)['code_sha256']
                or data['model'] != 'gpt-4.1-mini' or data['judge_model'] != 'gpt-4o-mini'):
            return False
        return audit_data(data, arm)['calls']['questions_checked'] == 1540
    except (OSError, KeyError, ValueError, TypeError):
        return False


def qa(arm):
    assert_frozen(); verify_source()
    directory = qa_path(arm).parent; directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'qa.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if valid(arm):
            print(f'REUSE_SCORED {arm}', flush=True)
            return
        from experiment.run_locomo_ablation import qa as existing_qa, VARIANTS
        from experiment.run_longmemeval import QA_OPTION_DEFAULTS
        for key in list(QA_OPTION_DEFAULTS) + ['QA_REPLAY_INITIAL_FILE', 'QA_CAPTURE_INITIAL',
                                             'QA_CAPTURE_CONTEXT', 'LOCOMO_QA_CATEGORIES']:
            os.environ.pop(key, None)
        VARIANTS[variant(arm)] = {'prefix': 'locomo_adapt_fixed_20261107', 'qa': flags(arm)}
        if qa_path(arm).exists():
            prior = qa_path(arm)
            shutil.copy2(prior, prior.with_name(f'results.before_resume_{int(datetime.now().timestamp())}.json'))
        args = argparse.Namespace(variant=variant(arm), output_root=OUTPUT, qa_model='gpt-4.1-mini',
            qa_parallel=50, fresh=False, dataset=None, replay_initial=None)
        existing_qa(args)
        data = read(qa_path(arm)); data.update(ablation_profile=PROFILE, arm=arm,
            code_sha256=assert_frozen()['code_sha256'], leakage_audit=str(AUDIT),
            initial_replay_disabled=True, reused_previous_experiment_answers=False)
        write(qa_path(arm), data)
        if not valid(arm):
            raise RuntimeError(f'Completed output failed the layer/call audit: {arm}')
        verify_source()


def register():
    if not AUDIT.exists() or read(AUDIT).get('code_sha256') != code_identity():
        leak_audit()
    jobs = []
    script = str(Path(__file__).resolve())
    for arm in ARMS:
        jobs.append({'id': f'locomo_repaired_{arm}_20261107', 'schema': 'locomo_repaired_ablation',
            'arm': arm, 'expected': 1540, 'output': str(qa_path(arm)),
            'command': [sys.executable, '-u', script, 'qa', '--arm', arm],
            'env': {'CACHE_DIR': str(SOURCE / 'cache'), 'NEO4J_URI': 'neo4j://localhost:7687'}})
    jobs.append({'id': 'report_locomo_repaired_ablations_20261107', 'schema': 'command',
        'command': [sys.executable, '-u', script, 'report'],
        'env': {'NEO4J_URI': 'neo4j://localhost:7687'}})
    metadata = {'created_at': datetime.now().isoformat(), 'profile': PROFILE, 'jobs': jobs,
        'questions_per_arm': 1540, 'models': {'qa': 'gpt-4.1-mini', 'judge': 'gpt-4o-mini'},
        'qa_parallel': 50, 'builds': 0, 'source_cache': str(SOURCE / 'cache'),
        'previous_full': str(PREVIOUS), 'qa_options': {arm: flags(arm) for arm in ARMS},
        'code_sha256': code_identity(), 'leak_audit_sha256': hashlib.sha256(AUDIT.read_bytes()).hexdigest(),
        'source_manifests_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((SOURCE / 'build_manifests').glob('conv_*.json'))},
        'scope': 'Fresh full repeat is the control for three single-switch QA-view ablations; remove Layer0/raw originals, remove Layer3+, or answer initial recall once without expansion. Offline graph construction is retained.',
        'resume_policy': 'Fresh independent outputs; reuse scored CORRECT and WRONG only within the same arm/signature. No category routing or per-category strategy splicing.'}
    with (ROOT / 'plan.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = read(ROOT / 'plan.json'); existing = {j['id'] for j in plan['jobs']}
        if PLAN.exists() and read(PLAN)['code_sha256'] != metadata['code_sha256']:
            raise RuntimeError('Registered experiment changed; use a new output/profile')
        if jobs[0]['id'] not in existing:
            for name in ('plan.json', 'status.json', 'summary.json'):
                shutil.copy2(ROOT / name, ROOT / (Path(name).stem + '.before_repaired_ablations_20261107.json'))
            write(PLAN, metadata)
        plan['jobs'].extend(job for job in jobs if job['id'] not in existing); plan['sealed'] = True
        write(ROOT / 'plan.json', plan)
    from experiment.run_strategy_sweep import refresh_markdown_reports
    refresh_markdown_reports()


def report():
    assert_frozen(); verify_source()
    if not all(valid(arm) for arm in ARMS):
        raise RuntimeError('Repaired repeat/ablation results are incomplete')
    from experiment.analyze_locomo_ablation import summarize_qa, compare_with_shared_judge
    from experiment.run_strategy_sweep import refresh_markdown_reports
    results = {}
    for arm in ARMS:
        if list(qa_path(arm).parent.glob('results.before_resume_*.json')):
            write(qa_path(arm).parent / 'usage_scope.json', {'complete': False,
                'reason': 'Earlier attempt snapshots preserved; final ledger excludes prior attempts'})
        results[arm] = {'qa': summarize_qa(qa_path(arm)), 'audit': audit_data(read(qa_path(arm)), arm),
            'result_sha256': hashlib.sha256(qa_path(arm).read_bytes()).hexdigest()}
        if arm != 'full_repeat':
            results[arm]['vs_full_repeat'] = compare_with_shared_judge(qa_path('full_repeat'), qa_path(arm))
    outcome = {'status': 'complete', 'profile': PROFILE, 'recorded_at': datetime.now().isoformat(),
        'previous_full': summarize_qa(PREVIOUS), 'results': results,
        'repeat_vs_previous': compare_with_shared_judge(PREVIOUS, qa_path('full_repeat')),
        'source_graphs_unchanged': True, 'leakage_audit': read(AUDIT), 'code_unchanged': True}
    write(OUTCOME, outcome)
    summary = read(ROOT / 'summary.json'); summary['locomo_repaired_ablations'] = outcome
    write(ROOT / 'summary.json', summary)
    refresh_markdown_reports()
    print(json.dumps({arm: value['qa']['correct'] for arm, value in results.items()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['audit', 'register', 'qa', 'report'])
    parser.add_argument('--arm', choices=ARMS)
    args = parser.parse_args()
    if args.mode == 'qa' and not args.arm:
        parser.error('--arm is required')
    os.environ.update(CACHE_DIR=str(SOURCE / 'cache'), NEO4J_URI='neo4j://localhost:7687',
        MAX_RETRIES='10', API_TIMEOUT='120', BASE_DELAY='2', FRAGMENT_MAX_LENGTH='6000')
    if args.mode == 'qa':
        qa(args.arm)
    else:
        {'audit': leak_audit, 'register': register, 'report': report}[args.mode]()


if __name__ == '__main__':
    main()
