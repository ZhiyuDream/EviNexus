"""Isolated LOCOMO repair experiment: numeric session order, names, full blocks."""
import os
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
os.environ.setdefault('TMPDIR', '/data/users/zzy/.tmp')

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from datetime import datetime

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
ROOT = PROJECT / 'experiment/results/strategy_sweep_20261105'
OUTPUT = ROOT / 'locomo_adaptation_20261107'
CACHE = OUTPUT / 'cache'
PROFILE = 'locomo_chronological_named_blocks_v1_20261107'
PREFIX = 'locomo_adapt_fixed_20261107'
VARIANTS = ('adapted_existing_blocks', 'adapted_rebuilt_short', 'adapted_rebuilt_blocks')
DATASET = PROJECT / 'locomo/data/locomo10.json'
REFERENCE = ROOT / 'locomo_query_isolation_20261106/fused_full/qa_full/results.json'
PLAN = ROOT / 'locomo_adapted_plan_20261107.json'
THRESHOLD_BUILD = None
PENDING_POOL_BUILD = False
RECURSIVE_PATTERN_BUILD = False


def configure_threshold_build(threshold, pending_pool=False, recursive_patterns=False):
    global OUTPUT, CACHE, PROFILE, PREFIX, PLAN, THRESHOLD_BUILD, PENDING_POOL_BUILD, RECURSIVE_PATTERN_BUILD
    THRESHOLD_BUILD = threshold
    PENDING_POOL_BUILD = pending_pool or recursive_patterns
    RECURSIVE_PATTERN_BUILD = recursive_patterns
    OUTPUT = ROOT / (f'locomo_pending_threshold{threshold}_20261109' if PENDING_POOL_BUILD else f'locomo_threshold{threshold}_20261109')
    CACHE = OUTPUT / 'cache'
    PREFIX = f'locomo_pending_t{threshold}_20261109' if PENDING_POOL_BUILD else f'locomo_t{threshold}_20261109'
    PROFILE = f'locomo_retained_pending_threshold{threshold}_v1_20261109' if PENDING_POOL_BUILD else f'locomo_shared_abstraction_threshold{threshold}_v1_20261109'
    if RECURSIVE_PATTERN_BUILD:
        OUTPUT=ROOT/f'locomo_recursive_patterns_threshold{threshold}_20261109'
        CACHE=OUTPUT/'cache'
        PREFIX=f'locomo_recursive_patterns_t{threshold}_20261109'
        PROFILE=f'locomo_recursive_patterns_threshold{threshold}_v1_20261109'
    PLAN = OUTPUT / 'plan.json'


def prepare_threshold_build():
    if PLAN.exists():
        assert_frozen(); return
    log=ROOT/('recursive_patterns_tests_20261109.log' if RECURSIVE_PATTERN_BUILD else
              'abstraction_pending_tests_20261109.log' if PENDING_POOL_BUILD else 'threshold30_tests_20261109.log')
    if '\nOK\n' not in log.read_text():
        raise RuntimeError('Threshold regression checks have not passed')
    from experiment.run_locomo_explicit_expansion import source_snapshot
    old=read(ROOT/'locomo_adapted_plan_20261107.json')
    write(PLAN,{'profile':PROFILE,'created_at':datetime.now().isoformat(),'code_sha256':code_identity(),
        'build_settings':{**old['build_settings'],'abstraction_threshold':THRESHOLD_BUILD,
            'layer2_to3_threshold':THRESHOLD_BUILD,'higher_layer_threshold':THRESHOLD_BUILD,
            'similarity_threshold':0.7,'retained_pending_pool':True,
            'recursive_output_schema':'shared_pattern_extraction_v2',
            'recursive_output_budget':'fewer_than_shown_inputs'},'source':source_snapshot(),
        'dataset_sha256':hashlib.sha256(DATASET.read_bytes()).hexdigest(),
        'models':{'build':'gpt-4.1-mini','embedding':'text-embedding-3-small'},
        'build_parallel':10,'expected_conversations':10,'namespace_prefix':PREFIX,
        'tests':{'path':str(log),'sha256':hashlib.sha256(log.read_bytes()).hexdigest()},
        'scope':f'Fresh raw-conversation build; shared trigger{THRESHOLD_BUILD}, lower cosine0.6/higher cosine0.7 and min_cluster7. Retained pending pools and shared multi-output pattern extraction; separate graph/cache from historical builds. No QA in this stage.',
        'cost_scope':'Persist every attempt usage ledger, request stats and wall/CPU/RSS, including failed attempts; successful build includes per-stage timing and token counts.'})


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    from experiment.run_longmemeval import atomic_json
    atomic_json(path, data)


def code_identity():
    files = ['experiment/run_locomo_adapted.py', 'experiment/run_locomo_ablation.py',
        'experiment/test_memory_building.py', 'experiment/test_qa.py', 'config.py',
        'core/fragment/buffer_manager.py', 'core/fragment/fragment_processor.py', 'core/memory.py',
        'core/search/answer.py', 'core/search/evidence.py', 'core/search/qa_system.py',
        'core/infrastructure/cache.py', 'core/infrastructure/neo4j_hybrid_search.py']
    if THRESHOLD_BUILD:
        files += ['core/layer3/recursive_processor.py','core/layer3/processor.py',
            'core/layer3/pending.py','core/layer3/fragment_processor.py',
            'core/layer3/clustering.py','core/layer3/higher_extractor.py','core/layer3/neo4j_storage.py',
            'core/layer3/extractor.py','core/layer3/prompt/abstraction_prompt.py',
            'core/layer3/prompt/extraction_prompt.py','core/infrastructure/llm.py',
            'core/infrastructure/usage_ledger.py','core/infrastructure/embedding.py']
    return {p: hashlib.sha256((PROJECT / p).read_bytes()).hexdigest() for p in files}


def assert_frozen():
    plan = read(PLAN)
    if plan['code_sha256'] != code_identity():
        raise RuntimeError('Experiment code differs from registered plan; choose a new output/profile')
    return plan


def manifest_path(index):
    return OUTPUT / 'build_manifests' / f'conv_{index}.json'


def build_signature(index):
    plan = assert_frozen()
    identity = {'profile': PROFILE, 'conversation': read(DATASET)[index]['conversation'],
                'build_settings': plan['build_settings'], 'code_sha256': plan['code_sha256']}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def raw_audit(index):
    from experiment.test_memory_building import convert_conversation_to_hamem_format
    from core.fragment.buffer_manager import BufferManager
    item = read(DATASET)[index]
    converted = convert_conversation_to_hamem_format(item)
    expected = defaultdict(list)
    for message in converted['messages']:
        expected[message['timestamp']].append(message)
    cache = read(CACHE / f'{PREFIX}_{index}/cache.json')
    fragments = sorted((n for n in cache['nodes'].values() if n.get('layer') == 0),
                       key=lambda n: int(n['id'].rsplit('_', 1)[1]))
    actual = defaultdict(list)
    dates = []
    for fragment in fragments:
        date = fragment['conversation_time']
        actual[date].append(fragment['content'])
        if not dates or dates[-1] != date:
            dates.append(date)
    expected_dates = list(expected)
    if dates != expected_dates or set(actual) != set(expected):
        raise ValueError(f'Conversation {index}: session order/coverage failed')
    buffer = BufferManager()
    if any('\n'.join(actual[date]) != buffer._format_fragment_content(messages)
           for date, messages in expected.items()):
        raise ValueError(f'Conversation {index}: raw speaker/text/date preservation failed')
    return {'conversation': index, 'sessions': len(expected), 'fragments': len(fragments),
            'turns': len(converted['messages']), 'numeric_session_order': True,
            'all_raw_turns_and_speaker_names_preserved': True, 'session_dates': dates}


def valid_build(index, client=None):
    from experiment.run_longmemeval import CACHE_FILES, connect_neo4j, graph_counts
    from config import Config
    owns_client = client is None
    try:
        manifest = read(manifest_path(index))
        if manifest['signature'] != build_signature(index):
            return False
        directory = CACHE / f'{PREFIX}_{index}'
        if any(hashlib.sha256((directory / name).read_bytes()).hexdigest() != manifest['files'][name]
               for name in CACHE_FILES):
            return False
        client = client or connect_neo4j(Config())
        if graph_counts(client, f'{PREFIX}_{index}') != manifest['graph_counts']:
            return False
        raw_audit(index)
        return True
    except (OSError, KeyError, ValueError):
        return False
    finally:
        if owns_client and client:
            client.close()


def build_one(index):
    from experiment.run_locomo_ablation import build_one as existing_build_one
    from experiment.run_longmemeval import CACHE_FILES, connect_neo4j, graph_counts
    from config import Config
    directory = CACHE / f'{PREFIX}_{index}'
    if THRESHOLD_BUILD:
        os.environ['LOCOMO_BUILD_ACCOUNTING_FILE']=str(OUTPUT/'build_accounting'/f'conv_{index}_{int(datetime.now().timestamp())}.json')
    directory.parent.mkdir(parents=True, exist_ok=True)
    with directory.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if valid_build(index):
            print(f'BUILD_REUSED {index}', flush=True)
            return
        if directory.exists():
            assert directory.resolve().parent == CACHE.resolve()
            shutil.rmtree(directory)
        # Only this dedicated prefix is passed to the existing namespace clear.
        args = argparse.Namespace(conversation=index, variant='adapted_rebuilt_short', output_root=OUTPUT)
        existing_build_one(args)
        audit = raw_audit(index)
        client = connect_neo4j(Config())
        try:
            counts = graph_counts(client, f'{PREFIX}_{index}')
        finally:
            client.close()
        write(manifest_path(index), {'signature': build_signature(index), 'raw_audit': audit,
            'graph_counts': counts, 'files': {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                                           for name in CACHE_FILES}})
        print(f'BUILD_VALIDATED {index}: {counts}', flush=True)


def verify_original():
    from experiment.run_locomo_ablation import verify_qa_source
    verify_qa_source(ROOT / 'locomo_source_graph_snapshot.json')
    if THRESHOLD_BUILD:
        from experiment.run_locomo_explicit_expansion import source_snapshot
        if read(PLAN)['source']!=source_snapshot():
            raise RuntimeError('Protected repaired 60-threshold graphs/cache changed')


def build():
    assert_frozen()
    verify_original()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / 'build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def worker(index):
            if valid_build(index):
                return index
            log_path = OUTPUT / 'build_logs' / f'conv_{index}.log'
            log_path.parent.mkdir(parents=True, exist_ok=True)
            for attempt in range(1,4 if THRESHOLD_BUILD else 2):
                command=[sys.executable, '-u', __file__, 'build-one', '--conversation', str(index)]
                if THRESHOLD_BUILD:command+=['--abstraction-threshold',str(THRESHOLD_BUILD)]
                if PENDING_POOL_BUILD:command+=['--pending-pool']
                if RECURSIVE_PATTERN_BUILD:command+=['--recursive-patterns']
                with log_path.open('a', buffering=1) as log:
                    log.write(f'\nBUILD_ATTEMPT {attempt} {datetime.now().isoformat()}\n')
                    child = subprocess.Popen(command,cwd=PROJECT, env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT)
                    code=child.wait()
                if code==0 and valid_build(index):break
            else:
                raise RuntimeError(f'Build failed for conversation {index}; see {log_path}')
            return index
        completed = []
        started=datetime.now().isoformat()
        write(OUTPUT / 'build_status.json', {'status': 'running', 'pid': os.getpid(), 'started_at':started,'completed': completed})
        with ThreadPoolExecutor(max_workers=10) as pool:
            futures = [pool.submit(worker, i) for i in range(10)]
            for future in as_completed(futures):
                completed.append(future.result())
                write(OUTPUT / 'build_status.json', {'status': 'running', 'pid': os.getpid(),'started_at':started, 'completed': sorted(completed)})
        if not all(valid_build(index) for index in range(10)):
            raise RuntimeError('New graph validation failed')
        verify_original()
        write(OUTPUT / 'build_validation.json', {'status': 'complete', 'profile': PROFILE,
            'all_original_sources_unchanged': True, 'manifests': [read(manifest_path(i)) for i in range(10)]})
        write(OUTPUT / 'build_status.json', {'status': 'complete','started_at':started,'completed_at':datetime.now().isoformat(), 'completed': list(range(10))})


def qa_path(variant):
    return OUTPUT / variant / 'qa_full/results.json'


def valid_qa(variant):
    from experiment.run_locomo_ablation import VARIANTS as variants
    from experiment.run_strategy_sweep import fused_qa_audit, query_index_audit
    try:
        data = read(qa_path(variant))
        if (data['status'] != 'complete' or data['overall_summary']['total_evaluated'] != 1540
                or data['overall_summary']['errors'] or data['adapter_profile'] != PROFILE
                or data['code_sha256'] != read(ROOT / 'locomo_adapted_plan_20261107.json')['code_sha256']
                or any(c['result']['qa_options'] != variants[variant]['qa'] for c in data['conversation_results'])):
            return False
        fused_qa_audit(data); query_index_audit(data)
        if variant.endswith('blocks'):
            for conversation in data['conversation_results']:
                for row in conversation['result']['results']:
                    traces = row['stats']['evidence_selection_trace']
                    if len(traces) != row['stats']['fused_llm_calls']:
                        return False
                    for trace in traces:
                        selection = trace['selection']
                        if selection['selected_tokens'] > 8000 or selection['policy']['user_role_bonus'] != 0:
                            return False
        return True
    except (OSError, KeyError, ValueError, TypeError):
        return False


def qa(variant):
    directory = qa_path(variant).parent
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'qa.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _qa_locked(variant)


def _qa_locked(variant):
    assert_frozen()
    verify_original()
    if valid_qa(variant):
        print(f'QA_REUSED {variant}', flush=True)
        return
    if variant != 'adapted_existing_blocks' and not all(valid_build(i) for i in range(10)):
        raise RuntimeError('New graphs are incomplete')
    from experiment.run_locomo_ablation import qa as existing_qa
    if qa_path(variant).exists():
        prior = qa_path(variant)
        shutil.copy2(prior, prior.with_name(f'results.before_resume_{int(datetime.now().timestamp())}.json'))
    args = argparse.Namespace(variant=variant, output_root=OUTPUT, qa_model='gpt-4.1-mini',
        qa_parallel=50, fresh=False, dataset=None, replay_initial=None)
    existing_qa(args)
    data = read(qa_path(variant))
    data.update(adapter_profile=PROFILE, code_sha256=assert_frozen()['code_sha256'])
    write(qa_path(variant), data)
    if not valid_qa(variant):
        raise RuntimeError(f'QA audit failed: {variant}')
    verify_original()
    if variant != 'adapted_existing_blocks' and not all(valid_build(i) for i in range(10)):
        raise RuntimeError('New source cache/graph changed during QA')


def prepare():
    assert_frozen()
    children = []
    OUTPUT.mkdir(parents=True, exist_ok=True)
    def interrupt(signum, frame):
        for child in children:
            if child.poll() is None:
                os.killpg(child.pid, signum)
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, interrupt); signal.signal(signal.SIGINT, interrupt)
    for mode, extra in [('build', []), ('qa', ['--variant', 'adapted_existing_blocks'])]:
        env = os.environ.copy()
        env['CACHE_DIR'] = str(CACHE if mode == 'build' else PROJECT / 'cache')
        with (OUTPUT / f'prepare_{mode}.log').open('a', buffering=1) as log:
            children.append(subprocess.Popen([sys.executable, '-u', __file__, mode, *extra],
                cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
    codes = [child.wait() for child in children]
    if any(codes):
        raise RuntimeError(f'Build/old-graph QA preparation failed: {codes}')


def report():
    assert_frozen()
    verify_original()
    if not all(valid_build(i) for i in range(10)) or not all(valid_qa(v) for v in VARIANTS):
        raise RuntimeError('Repair experiment is incomplete')
    from experiment.analyze_locomo_ablation import summarize_qa, compare_with_shared_judge
    from experiment.run_strategy_sweep import fused_qa_audit, query_index_audit, refresh_markdown_reports
    results = {'historical': {'qa': summarize_qa(REFERENCE)}}
    for variant in VARIANTS:
        data = read(qa_path(variant))
        if list(qa_path(variant).parent.glob('results.before_resume_*.json')):
            write(qa_path(variant).parent / 'usage_scope.json', {'complete': False,
                'reason': 'Earlier attempt snapshots retained; final ledger alone excludes prior attempts'})
        results[variant] = {'qa': summarize_qa(qa_path(variant)),
            'call_audit': fused_qa_audit(data), 'index_audit': query_index_audit(data),
            'vs_historical': compare_with_shared_judge(REFERENCE, qa_path(variant)),
            'raw_result_sha256': hashlib.sha256(qa_path(variant).read_bytes()).hexdigest()}
    results['adapted_rebuilt_blocks']['vs_same_graph_short'] = compare_with_shared_judge(
        qa_path('adapted_rebuilt_short'), qa_path('adapted_rebuilt_blocks'))
    results['adapted_rebuilt_blocks']['vs_old_graph_blocks'] = compare_with_shared_judge(
        qa_path('adapted_existing_blocks'), qa_path('adapted_rebuilt_blocks'))
    outcome = {'status': 'complete', 'profile': PROFILE, 'recorded_at': datetime.now().isoformat(),
        'results': results, 'build_validation': str(OUTPUT / 'build_validation.json'),
        'source_graphs_and_caches_unchanged': True, 'code_unchanged': True,
        'scope': 'QA adaptation combines complete blocks, equal human-speaker priority, explicit speaker names. New-build bundle fixes numeric session order and speaker labels. The rebuild is stochastic, not a paired same-graph causal estimate of order alone.'}
    write(ROOT / 'locomo_adapted_outcome_20261107.json', outcome)
    summary = read(ROOT / 'summary.json'); summary['locomo_adaptation'] = outcome
    write(ROOT / 'summary.json', summary)
    refresh_markdown_reports()
    print(json.dumps({k: v['qa']['correct'] for k, v in results.items()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'build', 'build-one', 'qa', 'report'])
    parser.add_argument('--conversation', type=int, choices=range(10))
    parser.add_argument('--variant', choices=VARIANTS)
    parser.add_argument('--abstraction-threshold',type=int,default=60)
    parser.add_argument('--pending-pool', action='store_true', help='Use a separate output/namespace for the retained-pending fix')
    parser.add_argument('--recursive-patterns',action='store_true',help='Isolate the shared multi-output recursive extraction build')
    args = parser.parse_args()
    if args.abstraction_threshold!=60 or args.pending_pool or args.recursive_patterns:
        if args.abstraction_threshold not in (30,60) or args.mode not in ('build','build-one'):
            parser.error('Isolated threshold/pending builds support30/60 with build/build-one only')
        configure_threshold_build(args.abstraction_threshold, pending_pool=args.pending_pool,
                                  recursive_patterns=args.recursive_patterns)
        from dotenv import dotenv_values
        os.environ.update({k:v for k,v in dotenv_values('/data/users/zzy/RUC/.env').items() if v is not None})
        os.environ['NEO4J_URI']='neo4j://localhost:7687'
    if args.mode == 'build-one' and args.conversation is None:
        parser.error('--conversation is required')
    if args.mode == 'qa' and not args.variant:
        parser.error('--variant is required')
    os.environ['CACHE_DIR'] = str(PROJECT / 'cache' if args.variant == 'adapted_existing_blocks' else CACHE)
    os.environ.update(FRAGMENT_MAX_LENGTH='6000', STRICT_API_ERRORS='true', MAX_RETRIES='10',
        API_TIMEOUT='120', BASE_DELAY='2', ABSTRACTION_THRESHOLD=str(args.abstraction_threshold), ABSTRACTION_MIN_CLUSTER_SIZE='7')
    if THRESHOLD_BUILD:
        os.environ['SIMILARITY_THRESHOLD']='0.7'
        os.environ['LOCOMO_BUILD_PARALLEL']='10'
        from experiment.run_locomo_ablation import VARIANTS as variants
        variants['adapted_rebuilt_short']['prefix']=PREFIX
        variants['adapted_rebuilt_blocks']['prefix']=PREFIX
        prepare_threshold_build()
    if args.mode == 'build-one':
        build_one(args.conversation)
    elif args.mode == 'qa':
        qa(args.variant)
    else:
        {'prepare': prepare, 'build': build, 'report': report}[args.mode]()


if __name__ == '__main__':
    main()
