"""QA/Judge only on validated LongMemEval graphs, with a dataset input adapter.

Question type is used only to select/report benchmark scope. The QA request
contains question text and the question timestamp; gold is confined to Judge.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
import subprocess
import threading
from datetime import datetime
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import run_longmemeval as runner

from experiment.longmemeval_adapter import (
    DEFAULT_EVIDENCE_POLICY, PROFILE, PROMPT_PATH, LongMemEvalQASystem, MemoryQuestion)

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / 'experiment/results/strategy_sweep_20261105'
TYPES = runner.DEFAULT_TYPES + ['single-session-assistant']
ABLATIONS = {'full': {}, 'without_expansion': {'QA_DISABLE_EXPANSION': 'true'},
    'without_fragment': {'QA_DISABLE_FRAGMENTS': 'true'},
    'without_abstraction': {'QA_MAX_LAYER': '2'}, 'layer3_only': {'QA_MAX_LAYER': '3'},
    'without_support_edges': {'QA_DISABLE_ABSTRACTION_SUPPORT_EDGES': 'true'}}

_evidence_lock = threading.Lock()


def set_ablation_environment(arm):
    from experiment.run_locomo_ablation import VARIANTS, set_variant_environment
    for key in list(runner.QA_OPTION_DEFAULTS) + ['QA_CAPTURE_INITIAL', 'QA_CAPTURE_CONTEXT', 'QA_REPLAY_INITIAL_FILE']:
        os.environ.pop(key, None)
    set_variant_environment('fused_full')
    os.environ.update(ABLATIONS[arm])
    return {**VARIANTS['fused_full']['qa'], **ABLATIONS[arm]}


def fresh_build_row(sample, manifest):
    """Import completed construction metadata only, never an old QA answer."""
    return {**{key: value for key, value in manifest['result'].items() if key.startswith('build_')},
        'question_id': sample['question_id'], 'question_type': sample['question_type'],
        'question': sample['question'], 'question_date': sample['question_date'],
        'expected_answer': sample.get('answer'), 'skipped_build': True, 'build_ok': True}


def code_identity():
    paths = ['experiment/run_longmemeval_adapted.py', 'experiment/longmemeval_adapter.py',
             'experiment/run_longmemeval.py', 'core/search/prompt/longmemeval_fused.txt',
             'core/search/answer.py', 'core/search/evidence.py', 'core/search/qa_system.py', 'core/search/expansion.py',
             'core/infrastructure/cache.py', 'core/infrastructure/neo4j_hybrid_search.py',
             'core/infrastructure/neo4j_vector_search.py', 'core/search/neo4j_hybrid_recall.py',
             'experiment/run_locomo_ablation.py', 'experiment/llm_judge.py']
    return {path: hashlib.sha256((PROJECT / path).read_bytes()).hexdigest() for path in paths}


def graph_snapshot(client, samples):
    rows = client.execute_read(
        'MATCH(n) WHERE n.namespace IN $namespaces RETURN n.namespace AS ns, count(n) AS nodes, '
        'sum(CASE WHEN n.layer=0 THEN 1 ELSE 0 END) AS fragments',
        {'namespaces': [runner.namespace_for(sample) for sample in samples]})
    return {row['ns']: {key: row[key] for key in ('nodes', 'fragments')} for row in rows}


def suite_source_snapshot(args):
    """Fingerprint source files and read-only graph structure for all arms."""
    recovery = json.loads(Path(args.recovery).read_text())
    source = json.loads(Path(args.source).read_text())
    samples = [s for s in json.loads(Path(args.dataset).read_text()) if s['question_type'] in args.types]
    settings = {**source['settings'], 'cache_dir': recovery['CACHE_DIR'], 'neo4j_uri': recovery['NEO4J_URI']}
    config = runner.make_config(source['model'], settings)
    client = runner.connect_neo4j(config)
    try:
        counts = graph_snapshot(client, samples)
        if len(counts) != len(samples) or any(not runner.completed_build(s, config, client, counts) for s in samples):
            raise RuntimeError('A source graph/cache has no validated completion manifest; no rebuilding is allowed')
        layers = client.execute_read('MATCH(n) WHERE n.namespace IN $namespaces '
            'RETURN n.namespace AS namespace, n.layer AS layer, count(n) AS count ORDER BY namespace, layer',
            {'namespaces': sorted(counts)})
        relationships = client.execute_read('MATCH(a)-[r]->(b) WHERE a.namespace IN $namespaces '
            'RETURN a.namespace AS namespace, type(r) AS relationship, count(r) AS count ORDER BY namespace, relationship',
            {'namespaces': sorted(counts)})
    finally:
        client.close()
    files = {}
    for sample in samples:
        directory = Path(recovery['CACHE_DIR']) / runner.namespace_for(sample)
        for name in (*runner.CACHE_FILES, 'lme_complete.json'):
            path = directory / name; stat = path.stat()
            entry = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
            if name in ('cache.json', 'lme_complete.json'):
                entry['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            files[str(path)] = entry
    return {'dataset_sha256': hashlib.sha256(Path(args.dataset).read_bytes()).hexdigest(),
        'source_result_sha256': hashlib.sha256(Path(args.source).read_bytes()).hexdigest(),
        'recovery': recovery, 'files': files, 'graph_counts': counts, 'layers': layers,
        'relationships': relationships, 'types': dict(Counter(s['question_type'] for s in samples))}


def suite_frozen(args, plan):
    if plan['code_sha256'] != code_identity() or plan['source'] != suite_source_snapshot(args):
        raise RuntimeError('Frozen QA code or source files/graphs changed')


def run_ablation_suite(args):
    """Sequential arms reuse this runner's independent 50-QA/50-Judge pools."""
    directory = Path(args.out_dir).resolve(); directory.mkdir(parents=True, exist_ok=True)
    plan_path = directory / 'plan.json'; status_path = directory / 'status.json'
    with (directory / 'suite.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        test_log = ROOT / 'lme_structural_tests_20261107.log'
        if '\nOK\n' not in test_log.read_text():
            raise RuntimeError('Required offline ablation tests have not passed')
        if plan_path.exists():
            plan = json.loads(plan_path.read_text()); suite_frozen(args, plan)
        else:
            plan = {'profile': 'lme_current_full_structural_views_v1_20261107',
                'created_at': datetime.now().isoformat(), 'code_sha256': code_identity(),
                'arms': {arm: set_ablation_environment(arm) for arm in ABLATIONS},
                'source': suite_source_snapshot(args), 'models': {'qa': args.qa_model, 'judge': args.judge_model},
                'parallel': {'qa': args.qa_parallel, 'judge': args.judge_parallel},
                'tests': {'path': str(test_log), 'sha256': hashlib.sha256(test_log.read_bytes()).hexdigest()},
                'scope': 'QA-visible graph-layer ablations on immutable completed builds; current Full uses original seed budgets and no automatic source-Fragment lookup. Fresh answers in every arm; no category/gold routing.'}
            runner.atomic_json(plan_path, plan)
        state = {'status': 'running', 'pid': os.getpid(), 'started_at': datetime.now().isoformat(), 'completed': []}
        runner.atomic_json(status_path, state)
        try:
            for arm in ABLATIONS:
                output = directory / (arm + '.json')
                command = [sys.executable, '-u', str(Path(__file__).resolve()), '--ablation', arm,
                    '--out', str(output), '--source', args.source, '--recovery', args.recovery,
                    '--dataset', args.dataset, '--qa-model', args.qa_model, '--judge-model', args.judge_model,
                    '--qa-parallel', str(args.qa_parallel), '--judge-parallel', str(args.judge_parallel),
                    '--api-attempts', str(args.api_attempts), '--api-timeout', str(args.api_timeout),
                    '--types', *args.types]
                for attempt in range(1, 4):
                    state.update(active=arm, attempt=attempt); runner.atomic_json(status_path, state)
                    with (directory / (arm + '.log')).open('a') as log:
                        child = subprocess.Popen(command, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
                        state['child_pid'] = child.pid; runner.atomic_json(status_path, state)
                        code = child.wait()
                    if code == 0:
                        break
                if code:
                    raise RuntimeError(f'Ablation arm failed after recovery: {arm}')
                suite_frozen(args, plan)
                state['completed'].append(arm); runner.atomic_json(status_path, state)
            from experiment.analyze_locomo_ablation import summarize_lme_structural
            outcome = summarize_lme_structural(directory)
            runner.atomic_json(ROOT / 'lme_structural_outcome_20261107.json', outcome)
            summary = json.loads((ROOT / 'summary.json').read_text()); summary['lme_structural'] = outcome
            runner.atomic_json(ROOT / 'summary.json', summary)
            from experiment.run_strategy_sweep import refresh_markdown_reports
            refresh_markdown_reports()
            state.update(status='complete', active=None, completed_at=datetime.now().isoformat())
        except BaseException as error:
            state.update(status='failed', error=str(error)); raise
        finally:
            runner.atomic_json(status_path, state)


def adapted_qa_one(sample, model, settings):
    request = MemoryQuestion.from_sample(sample)
    instances = []

    def factory(**kwargs):
        qa = LongMemEvalQASystem(request=request, evidence_policy=settings['evidence_policy'], **kwargs)
        instances.append(qa)
        return qa

    out = runner.qa_one(sample, model, settings, qa_factory=factory)
    trace_path = Path(settings['evidence_journal'])
    rounds = instances[0].answer_generator.evidence_trace if instances else []
    trace = {'profile': PROFILE, 'question_id': sample['question_id'],
        'question': request.question, 'question_timestamp': request.question_timestamp,
        'reference_date': request.reference_date, 'rounds': rounds}
    with _evidence_lock:
        with trace_path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(trace, ensure_ascii=False, separators=(',', ':')) + '\n')
    out['adapter'] = {'profile': PROFILE, 'question_timestamp': request.question_timestamp,
        'reference_date': request.reference_date, 'prompt_sha256': settings['prompt_sha256'],
        'evidence_trace_path': str(trace_path), 'evidence_trace_key': sample['question_id'],
        'answer_rounds': len(rounds), 'selection': [row['selection'] for row in rounds]}
    return out


class Checkpoint:
    """Journal each stage in one JSONL; aggregate periodically. Scored WRONG is resumable."""
    def __init__(self, output, signature, results, metadata):
        self.output, self.signature, self.results = Path(output), signature, results
        self.metadata = metadata
        self.journal = self.output.parent / (self.output.stem + '_journal.jsonl')
        self.journal_lock = threading.Lock()
        self.previous_elapsed, self.started, self.last_write = 0, time.monotonic(), 0
        if self.output.exists():
            old = json.loads(self.output.read_text())
            if old.get('run_signature') != signature:
                raise ValueError('Checkpoint signature differs: use a fresh --out')
            self.previous_elapsed = old.get('elapsed_seconds', 0)
            for row in old['results']:
                self.results[row['question_id']].update(row)
        entries = []
        legacy = self.output.parent / (self.output.stem + '_journal')
        if legacy.is_dir():
            entries.extend(json.loads(path.read_text()) for path in legacy.glob('lme_*.json'))
        if self.journal.exists():
            with self.journal.open(encoding='utf-8') as handle:
                entries.extend(map(json.loads, handle))
        for entry in entries:
            if entry['run_signature'] != signature:
                raise ValueError('Journal signature differs: use a fresh --out')
            row = entry['row']
            self.results[row['question_id']].update(row)
        self.markers = {qid: self.marker(row) for qid, row in self.results.items()}

    @staticmethod
    def marker(row):
        return tuple(row.get(key) for key in ('qa_ok', 'judge_ok', 'qa_error', 'judge_error', 'answer')) + (
            row.get('evaluation', {}).get('label'),)

    def __call__(self, status='running', force=False, **extra):
        for qid, row in self.results.items():
            marker = self.marker(row)
            if marker != self.markers[qid]:
                entry = {'run_signature': self.signature, 'row': row}
                with self.journal_lock:
                    with self.journal.open('a', encoding='utf-8') as handle:
                        handle.write(json.dumps(entry, ensure_ascii=False, separators=(',', ':')) + '\n')
                self.markers[qid] = marker
        if not force and status == 'running' and time.monotonic() - self.last_write < 5:
            return
        summary = runner.summarize(self.results)
        temporal = summary.get('temporal-reasoning')
        runner.atomic_json(self.output, {**self.metadata, 'run_signature': self.signature,
            'status': status, 'summary': summary, 'total': len(self.results),
            'scored': sum(c['scored'] for c in summary.values()),
            'correct': sum(c['correct'] for c in summary.values()),
            'temporal_acceptance': (temporal['total'] == temporal['scored'] == 133
                and temporal['accuracy'] >= 0.601) if temporal else None,
            'elapsed_seconds': round(self.previous_elapsed + time.monotonic() - self.started, 1),
            'results': list(self.results.values()), **extra})
        self.last_write = time.monotonic()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default=runner.DEFAULT_DATASET)
    parser.add_argument('--types', nargs='+', default=TYPES, choices=TYPES)
    parser.add_argument('--source', default=str(ROOT / 'longmemeval/fused_full.json'))
    parser.add_argument('--recovery', default=str(ROOT / 'lme_recovery.json'))
    parser.add_argument('--out', default=str(ROOT / 'longmemeval/adapted_fused_full_20261107.json'))
    parser.add_argument('--qa-model', default='gpt-4.1-mini')
    parser.add_argument('--judge-model', default='gpt-4o-mini')
    parser.add_argument('--qa-parallel', type=runner.positive_int, default=50)
    parser.add_argument('--judge-parallel', type=runner.positive_int, default=50)
    parser.add_argument('--api-attempts', type=runner.positive_int, default=10)
    parser.add_argument('--api-timeout', type=float, default=120)
    parser.add_argument('--ablation', choices=list(ABLATIONS), default='full')
    parser.add_argument('--ablation-suite', action='store_true')
    parser.add_argument('--out-dir', default=str(ROOT / 'lme_structural_20261107'))
    args = parser.parse_args()
    if args.api_timeout <= 0:
        parser.error('--api-timeout must be positive')
    if args.ablation_suite:
        run_ablation_suite(args)
        return
    args.model, args.skip_judge = 'gpt-4.1-mini', False
    output = Path(args.out).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(output.suffix + '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source = json.loads(Path(args.source).read_text())
        recovery = json.loads(Path(args.recovery).read_text())
        options = set_ablation_environment(args.ablation)
        settings = {**source['settings'], 'api_attempts': args.api_attempts,
            'api_timeout': args.api_timeout, 'qa_model': args.qa_model, 'judge_model': args.judge_model,
            'build_model': source['model'], 'cache_dir': recovery['CACHE_DIR'],
            'neo4j_uri': recovery['NEO4J_URI'], 'qa_options': options, 'ablation': args.ablation,
            'adapter_profile': PROFILE, 'prompt_sha256': hashlib.sha256(PROMPT_PATH.read_bytes()).hexdigest(),
            'evidence_policy': dict(DEFAULT_EVIDENCE_POLICY),
            'evidence_journal': str(output.parent / (output.stem + '_evidence.jsonl'))}
        data = json.loads(Path(args.dataset).read_text())
        samples = [sample for sample in data if sample['question_type'] in args.types]
        if not samples or len({s['question_id'] for s in samples}) != len(samples):
            parser.error('Empty scope or duplicate question IDs')
        for sample in samples:
            MemoryQuestion.from_sample(sample)
        config = runner.make_config(source['model'], settings)
        client = runner.connect_neo4j(config)
        try:
            counts = graph_snapshot(client, samples)
            manifests = {sample['question_id']: runner.completed_build(sample, config, client, counts)
                         for sample in samples}
        finally:
            client.close()
        if any(manifest is None for manifest in manifests.values()):
            raise RuntimeError('Some source graphs/caches failed completion checks; this adapter never rebuilds')
        settings['graph_count_snapshot'] = counts
        files = code_identity()
        identity = {'code_sha256': files, 'dataset_sha256': hashlib.sha256(Path(args.dataset).read_bytes()).hexdigest(),
            'settings': settings, 'question_ids': [s['question_id'] for s in samples],
            'models': {'qa': args.qa_model, 'judge': args.judge_model, 'build': source['model']}}
        signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        results = {s['question_id']: fresh_build_row(s, manifests[s['question_id']]) for s in samples}
        metadata = {'model': source['model'], 'qa_model': args.qa_model, 'judge_model': args.judge_model,
            'types': args.types, 'parallel': {'build': 0, 'qa': args.qa_parallel, 'judge': args.judge_parallel},
            'settings': settings, 'code_sha256': files, 'dataset_sha256': identity['dataset_sha256'],
            'source_graphs_unchanged': None}
        checkpoint = Checkpoint(output, signature, results, metadata)
        checkpoint(force=True)

        def interrupted(signum, frame):
            checkpoint('interrupted', force=True)
            os._exit(128 + signum)

        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        print(f'Validated {len(samples)} completed builds; QA={args.qa_parallel}, Judge={args.judge_parallel}', flush=True)
        try:
            runner.run_qa_judge(samples, results, args, settings, checkpoint, qa_worker=adapted_qa_one)
            client = runner.connect_neo4j(config)
            try:
                unchanged = graph_snapshot(client, samples) == counts
            finally:
                client.close()
            if not unchanged:
                raise RuntimeError('Source graph counts changed during QA')
            complete = all(r.get('qa_ok') and r.get('judge_ok') for r in results.values())
            checkpoint('complete' if complete else 'incomplete', force=True, source_graphs_unchanged=True)
            if not complete:
                raise SystemExit(1)
        except Exception:
            checkpoint('failed', force=True)
            raise


if __name__ == '__main__':
    main()
