"""Fresh Full QA with model-authorized expansion on immutable repaired graphs."""
import os
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
os.environ.setdefault('TMPDIR', '/data/users/zzy/.tmp')

import argparse
from collections import Counter
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
ROOT = PROJECT / 'experiment/results/strategy_sweep_20261105'
SOURCE = ROOT / 'locomo_adaptation_20261107'
OUTPUT = ROOT / 'locomo_explicit_expansion_20261107'
PLAN = OUTPUT / 'plan.json'
RESULT = OUTPUT / 'explicit_full/qa_full/results.json'
OUTCOME = ROOT / 'locomo_explicit_expansion_outcome_20261107.json'
PROFILE = 'locomo_fused_explicit_requests_v1_20261107'
PREFIX = 'locomo_adapt_fixed_20261107'
BASELINES = {arm: ROOT / 'locomo_repaired_ablations_20261107' / ('repaired_qa_' + arm) /
             'qa_full/results.json' for arm in ('full_repeat', 'without_expansion')}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    from experiment.run_longmemeval import atomic_json
    atomic_json(path, value)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_identity():
    from experiment.run_locomo_adapted import code_identity as existing_identity
    return {**existing_identity(), **{p: sha(PROJECT / p) for p in (
        'experiment/run_locomo_explicit_expansion.py', 'experiment/test_longmemeval_parallel.py',
        'experiment/run_locomo_repaired_ablations.py', 'experiment/test_locomo_leak_ablation.py')}}


def flags():
    from experiment.run_locomo_ablation import VARIANTS
    return dict(VARIANTS['adapted_rebuilt_blocks']['qa'])


def source_snapshot():
    """Verify historical build artifacts without requiring the historical QA code."""
    from config import Config
    from experiment.run_longmemeval import CACHE_FILES, connect_neo4j, graph_counts
    from experiment.run_locomo_adapted import raw_audit, verify_original
    verify_original()
    client = connect_neo4j(Config())
    manifests, counts, audits = {}, {}, []
    try:
        for index in range(10):
            path = SOURCE / 'build_manifests' / f'conv_{index}.json'
            manifest = read(path)
            namespace = f'{PREFIX}_{index}'
            for name in CACHE_FILES:
                if sha(SOURCE / 'cache' / namespace / name) != manifest['files'][name]:
                    raise RuntimeError(f'Historical source cache changed: {namespace}/{name}')
            counts[namespace] = graph_counts(client, namespace)
            if counts[namespace] != manifest['graph_counts']:
                raise RuntimeError(f'Historical source graph count changed: {namespace}')
            audits.append(raw_audit(index))
            manifests[str(path)] = sha(path)
        relationships = client.execute_read(
            'MATCH (a)-[r]->(b) WHERE a.namespace IN $namespaces '
            'RETURN a.namespace AS namespace, type(r) AS relationship, count(r) AS count '
            'ORDER BY namespace, relationship', {'namespaces': sorted(counts)})
    finally:
        client.close()
    return {'source_manifests_sha256': manifests, 'graph_counts': counts,
            'relationships': relationships, 'raw_audits': audits,
            'dataset_sha256': sha(PROJECT / 'locomo/data/locomo10.json')}


def frozen():
    plan = read(PLAN)
    if plan['code_sha256'] != code_identity() or plan['qa_options'] != flags():
        raise RuntimeError('Registered QA code/options changed; do not mix outputs')
    if plan['source'] != source_snapshot():
        raise RuntimeError('Registered source graphs/cache changed')
    return plan


def audit(data):
    from experiment.run_locomo_repaired_ablations import audit_data
    existing = audit_data(data, 'full_repeat')
    reasons, expanded_questions = Counter(), 0
    for conversation in data['conversation_results']:
        for row in conversation['result']['results']:
            stats = row['stats']
            if stats.get('expansion_policy') != 'explicit_model_request':
                raise ValueError('Output used an earlier expansion policy')
            executed = 0
            for plan in stats['retrieval_trace']:
                seeds = plan['executed_seeds']
                if seeds:
                    if (plan['need_more_evidence'] is not True or
                            not set(seeds).issubset(plan['expansion_seeds'])):
                        raise ValueError('Graph expansion lacked explicit model authorization')
                    executed += 1
            if executed != stats['expansion_calls']:
                raise ValueError('An unrecorded or automatic fallback graph call ran')
            expanded_questions += bool(executed)
            reasons[stats['stop_reason']] += 1
    return {**existing, 'explicit_requests_only': True, 'invented_expansion_seeds': 0,
            'unrequested_expansion_calls': 0, 'automatic_gap_retries': 0,
            'expanded_questions': expanded_questions, 'stop_reasons': dict(reasons)}


def valid():
    try:
        data = read(RESULT)
        if (data['status'] != 'complete' or data['overall_summary']['total_evaluated'] != 1540
                or data['overall_summary']['errors'] or data['expansion_profile'] != PROFILE
                or data['code_sha256'] != read(PLAN)['code_sha256']
                or data['model'] != 'gpt-4.1-mini' or data['judge_model'] != 'gpt-4o-mini'):
            return False
        return audit(data)['calls']['questions_checked'] == 1540
    except (OSError, KeyError, ValueError, TypeError):
        return False


def prepare():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if PLAN.exists():
        frozen()
        return
    test_log = ROOT / 'explicit_expansion_tests_20261107.log'
    if '\nOK\n' not in test_log.read_text():
        raise RuntimeError('Required offline regression checks have not passed')
    write(PLAN, {'profile': PROFILE, 'created_at': datetime.now().isoformat(),
        'code_sha256': code_identity(), 'qa_options': flags(), 'source': source_snapshot(),
        'expected': 1540, 'qa_model': 'gpt-4.1-mini', 'judge_model': 'gpt-4o-mini',
        'qa_parallel': 50, 'builds': 0, 'regression_test_log': str(test_log),
        'regression_test_log_sha256': sha(test_log),
        'baselines_sha256': {arm: sha(path) for arm, path in BASELINES.items()},
        'changes': ['Only explicit need_more_evidence=true with allowed seeds authorizes expansion',
            'Coverage checks do not override the model retrieval decision',
            'No invented top-10 entity seeds; missing/malformed decisions do not authorize expansion',
            'No automatic relaxed-path retry after an expansion yields no new evidence'],
        'controlled': 'Same repaired graphs, retrieval parameters, navigation previews, prompts, models and evidence windows. Fresh independent answers; no gold/category routing. Legacy nonfused QA unchanged.',
        'source_validation': 'Historical manifest/cache hashes, graph counts, raw text audits and initial/final relationship counts; historical QA code hash is not a build dependency.',
        'resume_policy': 'Keep CORRECT and WRONG only within this new profile, never import earlier answers.'})


def qa():
    plan = frozen()
    if valid():
        return
    from experiment.run_longmemeval import QA_OPTION_DEFAULTS
    from experiment.run_locomo_ablation import VARIANTS, qa as existing_qa
    for key in list(QA_OPTION_DEFAULTS) + ['QA_REPLAY_INITIAL_FILE', 'QA_CAPTURE_INITIAL',
                                         'QA_CAPTURE_CONTEXT', 'LOCOMO_QA_CATEGORIES']:
        os.environ.pop(key, None)
    VARIANTS['explicit_full'] = {'prefix': PREFIX, 'qa': flags()}
    if RESULT.exists():
        shutil.copy2(RESULT, RESULT.with_name(f'results.before_resume_{int(datetime.now().timestamp())}.json'))
    existing_qa(argparse.Namespace(variant='explicit_full', output_root=OUTPUT,
        qa_model='gpt-4.1-mini', qa_parallel=50, fresh=False, dataset=None, replay_initial=None))
    data = read(RESULT)
    data.update(expansion_profile=PROFILE, code_sha256=plan['code_sha256'],
                reused_previous_experiment_answers=False, initial_replay_disabled=True)
    write(RESULT, data)
    if not valid():
        raise RuntimeError('Full output failed the explicit-request audit')
    frozen()


def report():
    frozen()
    if not valid():
        raise RuntimeError('Full results are incomplete')
    from experiment.analyze_locomo_ablation import summarize_qa, compare_with_shared_judge
    from experiment.run_strategy_sweep import refresh_markdown_reports
    outcome = {'status': 'complete', 'profile': PROFILE, 'recorded_at': datetime.now().isoformat(),
        'qa': summarize_qa(RESULT), 'audit': audit(read(RESULT)), 'result_sha256': sha(RESULT),
        'source_unchanged': True, 'comparisons': {arm: {
            'qa': summarize_qa(path), 'paired': compare_with_shared_judge(path, RESULT, include_rows=True)}
            for arm, path in BASELINES.items()}}
    if list(RESULT.parent.glob('results.before_resume_*.json')):
        write(RESULT.parent / 'usage_scope.json', {'complete': False,
            'reason': 'Final ledger excludes earlier attempts; snapshots retained'})
        outcome['qa'] = summarize_qa(RESULT)
    write(OUTCOME, outcome)
    summary = read(ROOT / 'summary.json'); summary['locomo_explicit_expansion'] = outcome
    write(ROOT / 'summary.json', summary)
    refresh_markdown_reports()
    print(json.dumps({'correct': outcome['qa']['correct'], 'audit': outcome['audit']['calls']}), flush=True)


def run():
    prepare()
    with (OUTPUT / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = {'status': 'running', 'pid': os.getpid(), 'started_at': datetime.now().isoformat()}
        try:
            for attempt in range(1, 4):
                if valid():
                    break
                status['attempt'] = attempt; write(OUTPUT / 'status.json', status)
                with (OUTPUT / 'qa.log').open('a', buffering=1) as log:
                    child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), 'qa'],
                        cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
                    status['qa_pid'] = child.pid; write(OUTPUT / 'status.json', status)
                    code = child.wait()
                if code == 0 and valid():
                    break
            if not valid():
                raise RuntimeError('QA did not complete after three recovery attempts')
            report()
            status.update(status='complete', completed_at=datetime.now().isoformat())
        except BaseException as exc:
            status.update(status='failed', error=str(exc)); raise
        finally:
            write(OUTPUT / 'status.json', status)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'qa', 'report', 'run'])
    args = parser.parse_args()
    os.environ.update(CACHE_DIR=str(SOURCE / 'cache'), NEO4J_URI='neo4j://localhost:7687',
        MAX_RETRIES='10', API_TIMEOUT='120', BASE_DELAY='2', FRAGMENT_MAX_LENGTH='6000')
    {'prepare': prepare, 'qa': qa, 'report': report, 'run': run}[args.mode]()
