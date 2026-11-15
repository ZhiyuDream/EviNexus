"""Reproducible LOCOMO build/QA ablations with persisted usage metrics."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiment.run_longmemeval import atomic_json
from experiment.test_memory_building import test_memory_building
from experiment.test_qa import test_qa
from clear import clear_neo4j


VARIANTS = {
    'fragment': {
        'prefix': 'locomo_ab_fragment',
        'build': {'ABSTRACTION_SOURCE': 'fragment', 'MEMORY_INTEGRATION_ENABLED': 'true'},
        'qa': {},
    },
    'no_integration': {
        'prefix': 'locomo_ab_nointegration',
        'build': {'ABSTRACTION_SOURCE': 'event', 'MEMORY_INTEGRATION_ENABLED': 'false'},
        'qa': {},
    },
    'fragment_no_support': {
        'prefix': 'locomo_ab_fragment',
        'qa': {'QA_DISABLE_ABSTRACTION_SUPPORT_EDGES': 'true'},
    },
    'no_integration_single_layer': {
        'prefix': 'locomo_ab_nointegration',
        'qa': {'QA_MAX_LAYER': '3'},
    },
    'event_grounded_current': {
        'prefix': 'locomo_ab_event_current',
        'build': {'ABSTRACTION_SOURCE': 'event', 'MEMORY_INTEGRATION_ENABLED': 'true',
                  'EVENT_UPDATE_MERGE_ENABLED': 'false'},
        'qa': {},
    },
    'event_merge': {
        'prefix': 'locomo_ab_event_merge',
        'build': {'ABSTRACTION_SOURCE': 'event', 'MEMORY_INTEGRATION_ENABLED': 'true',
                  'EVENT_UPDATE_MERGE_ENABLED': 'true'},
        'qa': {},
    },
    'baseline_decision_gate': {
        'prefix': 'locomo_ab_event_current',
        'qa': {'QA_DECISION_GATE': 'true', 'LOCOMO_QA_CATEGORIES': '1,4'},
    },
    'baseline_complete_answers': {
        'prefix': 'locomo_ab_event_current',
        'qa': {'QA_COMPLETE_ANSWER': 'true', 'LOCOMO_QA_CATEGORIES': '1,4'},
    },
    'baseline_combined': {
        'prefix': 'locomo_ab_event_current',
        'qa': {'QA_DECISION_GATE': 'true', 'QA_COMPLETE_ANSWER': 'true',
               'LOCOMO_QA_CATEGORIES': '1,4'},
    },
    'baseline_combined_full': {
        'prefix': 'locomo_ab_event_current',
        'qa': {'QA_DECISION_GATE': 'true', 'QA_COMPLETE_ANSWER': 'true'},
    },
    'context_capture_combined': {
        'prefix': 'locomo_ab_event_current',
        'qa': {'QA_DECISION_GATE': 'true', 'QA_COMPLETE_ANSWER': 'true', 'QA_CAPTURE_CONTEXT': 'true'},
    },
    'baseline_combined_window_full': {
        'prefix': 'locomo_ab_event_current',
        'qa': {'QA_DECISION_GATE': 'true', 'QA_COMPLETE_ANSWER': 'true', 'QA_FRAGMENT_VIEW': 'window'},
    },
    'baseline_combined_rank_window_full': {
        'prefix': 'locomo_ab_event_current',
        'qa': {'QA_DECISION_GATE': 'true', 'QA_COMPLETE_ANSWER': 'true', 'QA_FRAGMENT_VIEW': 'rank_window'},
    },
    'baseline_combined_broad': {
        'prefix': 'locomo_ab_event_current',
        'qa': {'QA_DECISION_GATE': 'true', 'QA_COMPLETE_ANSWER': 'true',
               'QA_LAYER0_TOP_K': '4', 'QA_LAYER2_TOP_K': '40', 'LOCOMO_QA_CATEGORIES': '1,4'},
    },
    'baseline_combined_broad_full': {
        'prefix': 'locomo_ab_event_current',
        'qa': {'QA_DECISION_GATE': 'true', 'QA_COMPLETE_ANSWER': 'true',
               'QA_LAYER0_TOP_K': '4', 'QA_LAYER2_TOP_K': '40'},
    },
    'baseline_rerank_cap20': {
        'prefix': 'locomo_ab_event_current',
        'qa': {'QA_RERANK_EXPANDED': 'true', 'QA_EXPANDED_LIMIT': '20',
               'LOCOMO_QA_CATEGORIES': '1,4'},
    },
    'baseline_no_semantic': {
        'prefix': 'locomo_ab_event_current',
        'qa': {'QA_DISABLE_SEMANTIC_CANDIDATES': 'true', 'LOCOMO_QA_CATEGORIES': '1,4'},
    },
    'baseline_no_support_current': {
        'prefix': 'locomo_ab_event_current',
        'qa': {'QA_DISABLE_ABSTRACTION_SUPPORT_EDGES': 'true', 'LOCOMO_QA_CATEGORIES': '1,4'},
    },
    'baseline_no_support_full': {
        'prefix': 'locomo_ab_event_current',
        'qa': {'QA_DISABLE_ABSTRACTION_SUPPORT_EDGES': 'true'},
    },
    'baseline_combined_no_support': {
        'prefix': 'locomo_ab_event_current',
        'qa': {'QA_DECISION_GATE': 'true', 'QA_COMPLETE_ANSWER': 'true',
               'QA_DISABLE_ABSTRACTION_SUPPORT_EDGES': 'true'},
    },
    'baseline_adaptive_support': {
        'prefix': 'locomo_ab_event_current',
        'qa': {'QA_DECISION_GATE': 'true', 'QA_COMPLETE_ANSWER': 'true',
               'QA_ADAPTIVE_SUPPORT_EDGES': 'true'},
    },
    'baseline_no_fragment_hub': {
        'prefix': 'locomo_ab_event_current',
        'qa': {'QA_BLOCK_FRAGMENT_INTERMEDIATE': 'true', 'LOCOMO_QA_CATEGORIES': '1,4'},
    },
    'baseline_combined_no_fragment_hub': {
        'prefix': 'locomo_ab_event_current',
        'qa': {'QA_DECISION_GATE': 'true', 'QA_COMPLETE_ANSWER': 'true',
               'QA_BLOCK_FRAGMENT_INTERMEDIATE': 'true', 'LOCOMO_QA_CATEGORIES': '1,4'},
    },
    'baseline_complete_answers_no_fragment_hub': {
        'prefix': 'locomo_ab_event_current',
        'qa': {'QA_COMPLETE_ANSWER': 'true', 'QA_BLOCK_FRAGMENT_INTERMEDIATE': 'true',
               'LOCOMO_QA_CATEGORIES': '1,4'},
    },
    'baseline_decision_gate_no_fragment_hub': {
        'prefix': 'locomo_ab_event_current',
        'qa': {'QA_DECISION_GATE': 'true', 'QA_BLOCK_FRAGMENT_INTERMEDIATE': 'true',
               'LOCOMO_QA_CATEGORIES': '1,4'},
    },
    'baseline_complete_answers_no_fragment_hub_full': {
        'prefix': 'locomo_ab_event_current',
        'qa': {'QA_COMPLETE_ANSWER': 'true', 'QA_BLOCK_FRAGMENT_INTERMEDIATE': 'true'},
    },
    'baseline_decision_gate_no_fragment_hub_full': {
        'prefix': 'locomo_ab_event_current',
        'qa': {'QA_DECISION_GATE': 'true', 'QA_BLOCK_FRAGMENT_INTERMEDIATE': 'true'},
    },
    'baseline_no_fragment_hub_full': {
        'prefix': 'locomo_ab_event_current',
        'qa': {'QA_BLOCK_FRAGMENT_INTERMEDIATE': 'true'},
    },
    'baseline_combined_no_fragment_hub_full': {
        'prefix': 'locomo_ab_event_current',
        'qa': {'QA_DECISION_GATE': 'true', 'QA_COMPLETE_ANSWER': 'true',
               'QA_BLOCK_FRAGMENT_INTERMEDIATE': 'true'},
    },
    'baseline_precision_full': {
        'prefix': 'locomo_ab_event_current',
        'qa': {'QA_RERANK_EXPANDED': 'true', 'QA_EXPANDED_LIMIT': '20'},
    },
}

SWEEP_BASE = {'QA_DECISION_GATE': 'true', 'QA_COMPLETE_ANSWER': 'true', 'QA_FRAGMENT_VIEW': 'rank_window',
              'QA_AUTO_SOURCE_FRAGMENTS': 'false', 'QA_EXPANDED_FRAGMENT_TOP_K': '0',
              'QA_REPAIR_RETRIEVAL_PLAN': 'true'}
SWEEP_CHANGES = {
    'control': {},
    'time': {'QA_TIME_GROUNDING': 'true', 'QA_FRAGMENT_SOURCE_TIME': 'true'},
    'short': {'QA_SHORT_ANSWER_OK': 'true'},
    'seed_sources': {'QA_INCLUDE_SEED_FRAGMENTS': 'true'},
    'coverage': {'QA_EVIDENCE_COVERAGE': 'true'},
    'coverage_stop': {'QA_EVIDENCE_COVERAGE': 'true', 'QA_EVIDENCE_STOP': 'true'},
    'gap_fallback': {'QA_EVIDENCE_COVERAGE': 'true', 'QA_EVIDENCE_STOP': 'true', 'QA_GAP_FRAGMENT_FALLBACK': 'true'},
    'time_short': {'QA_TIME_GROUNDING': 'true', 'QA_FRAGMENT_SOURCE_TIME': 'true', 'QA_SHORT_ANSWER_OK': 'true'},
    'time_coverage': {'QA_TIME_GROUNDING': 'true', 'QA_FRAGMENT_SOURCE_TIME': 'true', 'QA_EVIDENCE_COVERAGE': 'true', 'QA_EVIDENCE_STOP': 'true'},
    'all': {'QA_TIME_GROUNDING': 'true', 'QA_FRAGMENT_SOURCE_TIME': 'true', 'QA_SHORT_ANSWER_OK': 'true',
            'QA_EVIDENCE_COVERAGE': 'true', 'QA_EVIDENCE_STOP': 'true', 'QA_GAP_FRAGMENT_FALLBACK': 'true',
            'QA_INCLUDE_SEED_FRAGMENTS': 'true'},
}
for _name, _changes in SWEEP_CHANGES.items():
    VARIANTS['sweep_' + _name] = {'prefix': 'locomo_ab_event_current', 'qa': {**SWEEP_BASE, **_changes}}
VARIANTS['sweep_capture'] = {'prefix': 'locomo_ab_event_current', 'qa': {**SWEEP_BASE, 'QA_CAPTURE_INITIAL': 'true'}}
VARIANTS['sweep_window_only'] = {
    'prefix': 'locomo_ab_event_current', 'qa': {'QA_FRAGMENT_VIEW': 'rank_window'},
}
STRUCTURAL_ABLATIONS = {
    'full': {},
    'without_abstraction': {'QA_MAX_LAYER': '2'},
    'without_fragment': {'QA_DISABLE_FRAGMENTS': 'true'},
    'without_expansion': {'QA_DISABLE_EXPANSION': 'true'},
}
for _name, _mask in STRUCTURAL_ABLATIONS.items():
    VARIANTS['structural_' + _name] = {
        'prefix': 'locomo_ab_event_current',
        'qa': {**SWEEP_BASE, **SWEEP_CHANGES['all'], **_mask},
    }
VARIANTS['fused_full'] = {'prefix': 'locomo_ab_event_current',
    'qa': {**SWEEP_BASE, **SWEEP_CHANGES['all'], 'QA_FUSED_ANSWER_DECISION': 'true'}}
VARIANTS['adapted_existing_blocks'] = {'prefix': 'locomo_ab_event_current',
    'qa': {**VARIANTS['fused_full']['qa'], 'QA_FRAGMENT_VIEW': 'blocks'}}
VARIANTS['adapted_rebuilt_short'] = {'prefix': 'locomo_adapt_fixed_20261107',
    'build': {'ABSTRACTION_SOURCE': 'event', 'MEMORY_INTEGRATION_ENABLED': 'true',
              'EVENT_UPDATE_MERGE_ENABLED': 'false'},
    'qa': dict(VARIANTS['fused_full']['qa'])}
VARIANTS['adapted_rebuilt_blocks'] = {'prefix': 'locomo_adapt_fixed_20261107',
    'qa': {**VARIANTS['fused_full']['qa'], 'QA_FRAGMENT_VIEW': 'blocks'}}


def set_variant_environment(variant):
    for key in ('ABSTRACTION_SOURCE', 'MEMORY_INTEGRATION_ENABLED', 'EVENT_UPDATE_MERGE_ENABLED',
                'QA_DISABLE_ABSTRACTION_SUPPORT_EDGES', 'QA_MAX_LAYER',
                'QA_DISABLE_FRAGMENTS', 'QA_DISABLE_EXPANSION',
                'QA_FUSED_ANSWER_DECISION', 'QA_AUTO_SOURCE_FRAGMENTS', 'QA_EXPANDED_FRAGMENT_TOP_K',
                'QA_REPAIR_RETRIEVAL_PLAN', 'QA_FRAGMENT_MAX_FRAGMENTS', 'QA_FRAGMENT_RANKER',
                'QA_DECISION_GATE', 'QA_COMPLETE_ANSWER', 'LOCOMO_QA_CATEGORIES',
                'QA_LAYER0_TOP_K', 'QA_LAYER2_TOP_K', 'QA_INITIAL_RECALL_SCALE', 'QA_RERANK_EXPANDED',
                'QA_EXPANDED_LIMIT', 'QA_DISABLE_SEMANTIC_CANDIDATES',
                'QA_ADAPTIVE_SUPPORT_EDGES', 'QA_BLOCK_FRAGMENT_INTERMEDIATE',
                'QA_CAPTURE_CONTEXT', 'QA_FRAGMENT_VIEW', 'QA_EVIDENCE_COVERAGE'):
        os.environ.pop(key, None)
    os.environ.update(VARIANTS[variant].get('build', {}))
    os.environ.update(VARIANTS[variant].get('qa', {}))
    os.environ['LOCOMO_NAMESPACE_PREFIX'] = VARIANTS[variant]['prefix']
    for key in ('QA_SHORT_ANSWER_OK', 'QA_EVIDENCE_STOP', 'QA_GAP_FRAGMENT_FALLBACK',
                'QA_TIME_GROUNDING', 'QA_FRAGMENT_SOURCE_TIME', 'QA_SOURCE_IDS',
                'QA_CAPTURE_INITIAL', 'QA_REPLAY_INITIAL_FILE', 'QA_INCLUDE_SEED_FRAGMENTS'):
        os.environ.pop(key, None)
    os.environ.update(VARIANTS[variant].get('qa', {}))


def verify_qa_source(snapshot_path):
    import hashlib
    from config import Config
    from experiment.run_longmemeval import connect_neo4j
    snapshot = json.loads(Path(snapshot_path).read_text())
    assert all(hashlib.sha256((PROJECT_ROOT / path).read_bytes()).hexdigest() == expected
               for path, expected in snapshot['cache_sha256'].items()), 'Source cache changed'
    client = connect_neo4j(Config())
    try:
        counts = client.execute_read(
            'MATCH (n) WHERE n.namespace IN $namespaces RETURN n.namespace AS namespace, n.layer AS layer, '
            'count(n) AS nodes ORDER BY namespace, layer',
            {'namespaces': sorted({row['namespace'] for row in snapshot['neo4j_counts']})})
    finally:
        client.close()
    assert counts == snapshot['neo4j_counts'], 'Source graph counts changed'


def build_one(args):
    os.environ['LOCOMO_CONVERSATION_IDX'] = str(args.conversation)
    set_variant_environment(args.variant)
    namespace = f"{VARIANTS[args.variant]['prefix']}_{args.conversation}"
    output = args.output_root / args.variant / 'build' / f'conv_{args.conversation}.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    if not clear_neo4j(namespace):
        raise RuntimeError(f'Cannot clear {namespace}')
    started = time.time()
    result = test_memory_building(
        conversation_idx=args.conversation,
        dataset_path=str(PROJECT_ROOT / 'locomo/data/locomo10.json'),
        model='gpt-4.1-mini',
    )
    if not result:
        raise RuntimeError(f'Build failed for {namespace}')
    build_result = result.pop('result')
    result.update({
        'status': 'complete',
        'conversation_idx': args.conversation,
        'model': 'gpt-4.1-mini',
        'build_parallel': int(os.getenv('LOCOMO_BUILD_PARALLEL', '1')),
        'wall_time_seconds': time.time() - started,
        'build_result': build_result.to_dict(),
    })
    atomic_json(output, result)
    print(f'BUILD_OK {namespace}', flush=True)


def build_all(args):
    variant_dir = args.output_root / args.variant
    (variant_dir / 'build').mkdir(parents=True, exist_ok=True)

    def run(index):
        output = variant_dir / 'build' / f'conv_{index}.json'
        if output.exists() and not args.fresh:
            with open(output, encoding='utf-8') as handle:
                if json.load(handle).get('status') == 'complete':
                    return index, 'reused'
        log_path = variant_dir / 'build' / f'conv_{index}.log'
        env = os.environ.copy()
        env['LOCOMO_CONVERSATION_IDX'] = str(index)
        env['LOCOMO_BUILD_PARALLEL'] = str(args.build_parallel)
        with open(log_path, 'w', encoding='utf-8') as log:
            process = subprocess.Popen([
                sys.executable, '-u', str(PROJECT_ROOT / 'experiment/run_locomo_ablation.py'),
                'build-one', '--variant', args.variant, '--conversation', str(index),
                '--output-root', str(args.output_root),
            ], cwd=PROJECT_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
               start_new_session=True)
            code = process.wait()
        if code != 0:
            raise RuntimeError(f'{args.variant} conv{index} failed; see {log_path}')
        return index, 'built'

    with ThreadPoolExecutor(max_workers=args.build_parallel) as executor:
        futures = {executor.submit(run, index): index for index in args.indices}
        for future in as_completed(futures):
            index, status = future.result()
            print(f'{args.variant} conv{index}: {status}', flush=True)


def qa(args):
    set_variant_environment(args.variant)
    if getattr(args, 'replay_initial', None):
        os.environ['QA_REPLAY_INITIAL_FILE'] = str(args.replay_initial)
    categories = os.getenv('LOCOMO_QA_CATEGORIES')
    output_dir = 'qa_cat1_cat4' if categories else 'qa_full'
    output = args.output_root / args.variant / output_dir / 'results.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    dataset_path = getattr(args, 'dataset', None) or PROJECT_ROOT / 'locomo/data/locomo10.json'
    with open(dataset_path, encoding='utf-8') as handle:
        dataset = json.load(handle)
    selected = {value.strip() for value in (categories or '').split(',') if value.strip()}
    expected = sum(1 for conversation in dataset for qa_pair in conversation['qa']
                   if qa_pair.get('category') != 5 and
                   (not selected or str(qa_pair.get('category')) in selected))
    result = test_qa(
        dataset_path=str(dataset_path),
        model=getattr(args, 'qa_model', 'gpt-4.1-mini'),
        parallel=args.qa_parallel,
        all_conversations=True,
        strict_api_errors=True,
        output_file=str(output),
        resume=output.exists() and not args.fresh,
    )
    if not result or result['overall_summary']['total_evaluated'] != expected:
        raise RuntimeError(f'Incomplete QA for {args.variant}: {output}')
    print(f'QA_OK {args.variant} {result["overall_summary"]["overall_accuracy"]:.6f}', flush=True)


def benchmark_dataset(path):
    with open(PROJECT_ROOT / 'locomo/data/locomo10.json', encoding='utf-8') as handle:
        data = json.load(handle)
    selected = []
    for conversation in data:
        item = dict(conversation)
        questions = [qa for qa in conversation['qa'] if qa.get('category') != 5]
        indices = [round(i * (len(questions) - 1) / 5) for i in range(6)]
        sampled = []
        for index in indices:
            qa = dict(questions[index])
            qa['answer'] = ''
            sampled.append(qa)
        item['qa'] = sampled
        selected.append(item)
    atomic_json(path, selected)


def benchmark(args):
    set_variant_environment(args.variant)
    benchmark_dir = args.output_root / args.variant / 'benchmark'
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    dataset = benchmark_dir / 'dataset_60_no_gold.json'
    benchmark_dataset(dataset)
    for parallel in args.concurrency:
        output = benchmark_dir / f'p{parallel}' / 'results.json'
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists() and not args.fresh:
            with open(output, encoding='utf-8') as handle:
                previous = json.load(handle)
            completed = sum(len(row['result'].get('results', []))
                            for row in previous.get('conversation_results', []))
            if completed == 60:
                print(f'BENCHMARK_REUSE p{parallel}', flush=True)
                continue
        result = test_qa(
            dataset_path=str(dataset), model='gpt-4.1-mini', parallel=parallel,
            all_conversations=True, strict_api_errors=True,
            output_file=str(output), resume=output.exists() and not args.fresh,
        )
        count = sum(len(row['result']['results']) for row in result['conversation_results'])
        if count != 60:
            raise RuntimeError(f'Incomplete benchmark p{parallel}: {count}/60')
        print(f'BENCHMARK_OK p{parallel}', flush=True)


def wait_for_builds(args, variants=('fragment', 'no_integration')):
    deadline = time.time() + 4 * 3600
    for variant in variants:
        expected = [args.output_root / variant / 'build' / f'conv_{index}.json'
                    for index in range(10)]
        while True:
            completed = 0
            for path in expected:
                if path.exists():
                    with open(path, encoding='utf-8') as handle:
                        completed += json.load(handle).get('status') == 'complete'
            if completed == 10:
                print(f'BUILD_COMPLETE {variant}', flush=True)
                break
            if time.time() > deadline:
                raise TimeoutError(f'{variant}: only {completed}/10 builds complete')
            print(f'WAIT_BUILD {variant} {completed}/10', flush=True)
            time.sleep(30)


def finish(args):
    wait_for_builds(args)
    for variant in ('fragment', 'fragment_no_support', 'no_integration', 'no_integration_single_layer'):
        args.variant = variant
        qa(args)
    args.variant = 'fragment'
    benchmark(args)
    subprocess.run([
        sys.executable, '-u', str(PROJECT_ROOT / 'experiment/analyze_locomo_ablation.py'),
        'audit', '--root', str(args.output_root),
    ], cwd=PROJECT_ROOT, check=True)
    subprocess.run([
        sys.executable, '-u', str(PROJECT_ROOT / 'experiment/analyze_locomo_ablation.py'),
        'summarize', '--root', str(args.output_root),
    ], cwd=PROJECT_ROOT, check=True)
    with open(args.output_root / 'summary.json', encoding='utf-8') as handle:
        summary = json.load(handle)
    required = ('fragment', 'fragment_no_support', 'no_integration', 'no_integration_single_layer')
    for variant in required:
        qa_summary = summary['variants'][variant]['qa']
        if qa_summary['scored'] != 1540 or qa_summary['errors'] != 0:
            raise RuntimeError(f'Invalid QA coverage for {variant}: {qa_summary}')
        for request in qa_summary['request_stats'].values():
            if request['failures'] != 0:
                raise RuntimeError(f'API failures in {variant}: {qa_summary["request_stats"]}')
    for variant in ('fragment', 'no_integration'):
        build = summary['variants'][variant]['build']
        if build['completed_conversations'] != 10:
            raise RuntimeError(f'Incomplete build for {variant}')
        for request in build['request_stats'].values():
            if request['failures'] != 0:
                raise RuntimeError(f'Build API failures in {variant}')
    subprocess.run([
        sys.executable, '-u', str(PROJECT_ROOT / 'experiment/render_locomo_ablation_report.py'),
    ], cwd=PROJECT_ROOT, check=True)
    print('PIPELINE_OK', flush=True)


def finish_event_merge(args):
    wait_for_builds(args, ('event_grounded_current', 'event_merge'))
    for variant in ('event_grounded_current', 'event_merge'):
        args.variant = variant
        qa(args)
    subprocess.run([
        sys.executable, '-u', str(PROJECT_ROOT / 'experiment/analyze_locomo_ablation.py'),
        'audit_event_merge', '--root', str(args.output_root),
    ], cwd=PROJECT_ROOT, check=True)
    subprocess.run([
        sys.executable, '-u', str(PROJECT_ROOT / 'experiment/analyze_locomo_ablation.py'),
        'summarize', '--root', str(args.output_root),
    ], cwd=PROJECT_ROOT, check=True)
    subprocess.run([
        sys.executable, '-u', str(PROJECT_ROOT / 'experiment/render_event_merge_report.py'),
    ], cwd=PROJECT_ROOT, check=True)
    print('EVENT_MERGE_PIPELINE_OK', flush=True)


def finish_hub_factorial(args):
    """Finish the two QA-only cells, validate the source graph, and report.

    Existing controllers are discovered through their persisted metadata. Only
    incomplete runs are resumed; a promising cell receives one full evaluation.
    """
    import hashlib
    from datetime import datetime
    from config import Config
    from experiment.run_longmemeval import connect_neo4j
    from experiment.analyze_locomo_ablation import analyze_fragment_hub
    root = args.output_root
    state_dir = root / 'hub_factorial_20261105'
    state_path = state_dir / 'status.json'
    state = {'status': 'running', 'phase': 'subset', 'supervisor_pid': os.getpid()}
    atomic_json(state_path, state)

    def alive(pid):
        path = Path('/proc') / str(pid) / 'stat'
        return path.exists() and path.read_text().split(')')[-1].split()[0] != 'Z'

    def finish_variants(names, scope, expected):
        pending = set(names)
        while pending:
            for name in list(pending):
                meta_path = root / name / 'run_metadata.json'
                meta = json.loads(meta_path.read_text())
                if alive(meta['pid']):
                    continue
                result_path = root / name / scope / 'results.json'
                data = json.loads(result_path.read_text()) if result_path.exists() else {}
                summary = data.get('overall_summary', {})
                if (data.get('status') == 'complete' and summary.get('total_evaluated') == expected
                        and summary.get('errors', 0) == 0):
                    meta.update(status='complete', completed_at=datetime.now().isoformat(), summary=summary)
                    atomic_json(meta_path, meta)
                    pending.remove(name)
                    print('COMPLETE', name, summary['total_correct'], '/', expected, flush=True)
                elif meta.get('resume_attempts', 0) < 2 and data.get('status') != 'interrupted':
                    with open(meta['log'], 'a', buffering=1) as log:
                        child = subprocess.Popen(meta['command'], cwd=PROJECT_ROOT, stdout=log,
                                                 stderr=subprocess.STDOUT, start_new_session=True)
                    meta.update(pid=child.pid, resume_attempts=meta.get('resume_attempts', 0) + 1)
                    atomic_json(meta_path, meta)
                else:
                    raise RuntimeError(f'Incomplete {name}: {summary}')
            if pending:
                time.sleep(15)

    try:
        names = ['baseline_complete_answers_no_fragment_hub', 'baseline_decision_gate_no_fragment_hub']
        finish_variants(names, 'qa_cat1_cat4', 1123)
        analysis = analyze_fragment_hub(root)
        # Compare against each cell's own component baseline, rather than only
        # judging whether it beats the already stronger combined strategy.
        promising = [name for name in names if analysis['comparisons'][name + '_vs_component']['groups']['all']['candidate_correct']
                     > analysis['comparisons'][name + '_vs_component']['groups']['all']['reference_correct']]
        if promising:
            best = max(promising, key=lambda name: analysis['summaries'][name]['correct'])
            full = best + '_full'
            directory = root / full
            directory.mkdir(exist_ok=True)
            command = [sys.executable, '-u', str(PROJECT_ROOT / 'experiment/run_locomo_ablation.py'),
                       'qa', '--variant', full, '--qa-parallel', str(args.qa_parallel), '--output-root', str(root)]
            log_path = PROJECT_ROOT / 'logs/locomo_ablations' / (full + '.log')
            with log_path.open('a', buffering=1) as log:
                child = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
            atomic_json(directory / 'run_metadata.json', {
                'status': 'running', 'pid': child.pid, 'command': command, 'log': str(log_path),
                'started_at': datetime.now().isoformat(), 'expected_questions': 1540,
                'qa_parallel': args.qa_parallel, 'build': False,
                'selection': 'highest subset correct count among cells improving their own component baseline'})
            state.update(phase='full', selected_variant=full)
            atomic_json(state_path, state)
            finish_variants([full], 'qa_full', 1540)
        snapshot = json.loads((state_dir / 'source_graph_snapshot.json').read_text())
        assert all(hashlib.sha256((PROJECT_ROOT / path).read_bytes()).hexdigest() == expected
                   for path, expected in snapshot['cache_sha256'].items()), 'Source cache changed'
        client = connect_neo4j(Config())
        try:
            counts = client.execute_read(
                'MATCH (n) WHERE n.namespace IN $namespaces RETURN n.namespace AS namespace, n.layer AS layer, '
                'count(n) AS nodes ORDER BY namespace, layer',
                {'namespaces': [f'locomo_ab_event_current_{i}' for i in range(10)]})
        finally:
            client.close()
        assert counts == snapshot['neo4j_counts'], 'Source graph counts changed'
        from experiment.render_all_locomo_results import main as render_all
        from experiment.render_locomo_ablation_report import main as render_ablation
        render_all()
        render_ablation()
        state.update(status='complete', phase='reported', source_cache_sha256_unchanged=True,
                     source_graph_counts_unchanged=True, completed_at=datetime.now().isoformat())
        atomic_json(state_path, state)
    except BaseException as error:
        state.update(status='failed', error=str(error))
        atomic_json(state_path, state)
        raise


def finish_context_replay(args):
    """Apply the recorded pilot promotion rule, then refresh both reports."""
    root = args.output_root / 'context_evidence_20261105'
    state_path = root / 'pipeline_status.json'
    state = {'status': 'running', 'phase': 'replay', 'pid': os.getpid()}
    atomic_json(state_path, state)
    try:
        for attempt in range(3):
            while True:
                replay = json.loads((root / 'replay_status.json').read_text())
                if replay['status'] in ('complete', 'failed'):
                    break
                time.sleep(15)
            if replay['status'] == 'complete':
                break
            if attempt == 2:
                raise RuntimeError(f'Replay failed: {replay}')
            command = [sys.executable, '-u', str(PROJECT_ROOT / 'experiment/run_locomo_context_replay.py'),
                       '--root', str(root), '--parallel', str(args.qa_parallel)]
            with (root / 'replay.log').open('a', buffering=1) as log:
                child = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
            child.wait()
        result = json.loads((root / 'replay_summary.json').read_text())
        groups = result['summaries']
        selected = max(('window', 'rank_window'), key=lambda mode: groups[mode]['development']['correct'])
        gain = groups[selected]['development']['correct'] - groups['prefix']['development']['correct']
        noise = abs(groups['prefix_repeat']['development']['correct'] - groups['prefix']['development']['correct'])
        validation_gain = groups[selected]['validation']['correct'] - groups['prefix']['validation']['correct']
        decision = {'selected_by_development': selected, 'development_gain': gain,
                    'minimum_development_gain': max(3, noise + 1), 'validation_gain': validation_gain,
                    'eligible': gain >= max(3, noise + 1) and validation_gain >= 0}
        if decision['eligible']:
            variant = 'baseline_combined_' + selected + '_full'
            state.update(phase='full_qa', selected_variant=variant)
            atomic_json(state_path, state)
            command = [sys.executable, '-u', str(PROJECT_ROOT / 'experiment/run_locomo_ablation.py'),
                       'qa', '--variant', variant, '--qa-parallel', str(args.qa_parallel),
                       '--output-root', str(args.output_root)]
            for attempt in range(3):
                with (root / 'full_qa.log').open('a', buffering=1) as log:
                    process = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=log,
                                               stderr=subprocess.STDOUT, start_new_session=True)
                state['qa_pid'] = process.pid
                atomic_json(state_path, state)
                if process.wait() == 0:
                    break
                if attempt == 2:
                    raise RuntimeError('Full QA failed after recovery')
            from experiment.analyze_locomo_ablation import summarize_qa
            full = summarize_qa(args.output_root / variant / 'qa_full/results.json')
            assert full['scored'] == 1540 and full['errors'] == 0
            assert all(v['failures'] == 0 for v in full['request_stats'].values())
            result['full_qa'] = {'variant': variant, **full}
        verify_qa_source(root / 'source_graph_snapshot.json')
        result['promotion'] = decision
        atomic_json(root / 'replay_summary.json', result)
        from experiment.render_all_locomo_results import main as render_all
        from experiment.render_locomo_ablation_report import main as render_ablation
        render_all()
        render_ablation()
        state.update(status='complete', phase='reported', promotion=decision,
                     source_cache_and_graph_unchanged=True)
        atomic_json(state_path, state)
    except BaseException as error:
        state.update(status='failed', error=str(error))
        atomic_json(state_path, state)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['build-one', 'build', 'qa', 'benchmark', 'finish', 'finish_event_merge', 'finish_hub_factorial', 'finish_context_replay'])
    parser.add_argument('--variant', required=True, choices=sorted(VARIANTS))
    parser.add_argument('--conversation', type=int)
    parser.add_argument('--dataset', type=Path, help='QA-only dataset override for fixed pilot subsets')
    parser.add_argument('--replay-initial', type=Path, help='Freeze initial recall and first decision from a completed QA capture')
    parser.add_argument('--indices', type=int, nargs='+', default=list(range(10)))
    parser.add_argument('--output-root', type=Path,
                        default=PROJECT_ROOT / 'experiment/results/locomo_ablations')
    parser.add_argument('--build-parallel', type=int, default=10)
    parser.add_argument('--qa-parallel', type=int, default=50)
    parser.add_argument('--qa-model', default='gpt-4.1-mini', help='QA model only; build model remains gpt-4.1-mini')
    parser.add_argument('--concurrency', type=int, nargs='+', default=[1, 10, 30, 50])
    parser.add_argument('--fresh', action='store_true')
    args = parser.parse_args()
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    os.environ.setdefault('STRICT_API_ERRORS', 'true')
    os.environ.setdefault('TMPDIR', '/data/users/zzy/.tmp')
    if args.command == 'build-one':
        if args.conversation is None:
            parser.error('build-one requires --conversation')
        build_one(args)
    elif args.command == 'build':
        build_all(args)
    elif args.command == 'qa':
        qa(args)
    elif args.command == 'benchmark':
        benchmark(args)
    elif args.command == 'finish_event_merge':
        finish_event_merge(args)
    elif args.command == 'finish_hub_factorial':
        finish_hub_factorial(args)
    elif args.command == 'finish_context_replay':
        finish_context_replay(args)
    else:
        finish(args)


if __name__ == '__main__':
    main()
