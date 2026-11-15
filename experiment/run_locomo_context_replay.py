"""Compare answer rendering on frozen, previously captured QA contexts.

No graph construction, retrieval, category routing, or gold-dependent selection.
Identical prompts share answers; identical question/gold/answers share grading.
An independent prefix_repeat arm measures generation variation on the control.
"""

import os
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '1'
os.environ.setdefault('TMPDIR', '/data/users/zzy/.tmp')

import argparse
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from config import Config
from core.infrastructure import LLMClient, UsageLedger
from core.search.answer import AnswerGenerator
from experiment.llm_judge import ACCURACY_PROMPT, evaluate_answer_with_llm_judge
from experiment.run_longmemeval import atomic_json, connect_neo4j, close_api


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class SharedCalls:
    def __init__(self):
        self.lock = threading.Lock()
        self.pending = {}

    def seed(self, key, value):
        with self.lock:
            if key in self.pending:
                assert self.pending[key].result() == value, 'Conflicting persisted cache value'
            else:
                future = self.pending[key] = Future()
                future.set_result(value)

    def get(self, key, call):
        with self.lock:
            future = self.pending.get(key)
            owner = future is None
            if owner:
                future = self.pending[key] = Future()
        if owner:
            try:
                future.set_result(call())
            except BaseException as error:
                future.set_exception(error)
                with self.lock:
                    self.pending.pop(key, None)
                raise
        return future.result(), not owner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=PROJECT_ROOT / 'experiment/results/locomo_ablations/context_evidence_20261105')
    parser.add_argument('--parallel', type=int, default=50)
    parser.add_argument('--modes', nargs='+', default=['prefix', 'window', 'rank_window', 'prefix_repeat'])
    args = parser.parse_args()
    root = args.root.resolve()
    state = {'status': 'waiting_for_context', 'pid': os.getpid(), 'parallel': args.parallel, 'modes': args.modes}
    state_path = root / 'replay_status.json'
    atomic_json(state_path, state)
    try:
        meta_path = root / 'capture_metadata.json'
        while True:
            meta = json.loads(meta_path.read_text())
            stat = Path('/proc') / str(meta['pid']) / 'stat'
            if not stat.exists() or stat.read_text().split(')')[-1].split()[0] == 'Z':
                capture_path = root / 'context_capture_combined/qa_full/results.json'
                data = json.loads(capture_path.read_text())
                if data.get('status') == 'complete' and data['overall_summary']['total_evaluated'] == 200:
                    break
                if meta.get('resume_attempts', 0) >= 2:
                    raise RuntimeError('Context capture incomplete after recovery')
                with (root / 'capture.log').open('a', buffering=1) as log:
                    child = subprocess.Popen(meta['command'], cwd=PROJECT_ROOT, stdout=log,
                                             stderr=subprocess.STDOUT, start_new_session=True)
                meta.update(pid=child.pid, resume_attempts=meta.get('resume_attempts', 0) + 1)
                atomic_json(meta_path, meta)
            time.sleep(10)
        capture_path = root / 'context_capture_combined/qa_full/results.json'
        data = json.loads(capture_path.read_text())
        if data.get('status') != 'complete' or data['overall_summary']['total_evaluated'] != 200:
            raise RuntimeError('Context capture incomplete; resume capture before replay')
        meta.update(status='complete', summary=data['overall_summary'])
        atomic_json(meta_path, meta)
        examples = [(c['conversation_idx'], r) for c in data['conversation_results'] for r in c['result']['results']]
        assert len(examples) == 200 and all('replay_context' in r for _, r in examples)
        positions = {(p['conversation'], p['pilot_index']): p for p in json.loads((root / 'positions.json').read_text())}
        os.environ['QA_COMPLETE_ANSWER'] = 'true'
        os.environ['QA_CAPTURE_CONTEXT'] = 'false'
        config = Config()
        config.set_llm_model('gpt-4.1-mini')
        config.strict_api_errors = True
        config.content_filter_retries = 3
        config.max_retries = 10
        config.api_timeout = 120
        config.usage_ledger = UsageLedger()
        client = LLMClient(config)
        answers, judges = SharedCalls(), SharedCalls()
        renderer_version = hashlib.sha256((PROJECT_ROOT / 'core/search/answer.py').read_bytes()).hexdigest()
        for path in (root / 'replay').glob('*/conv_*_q_*.json'):
            old = json.loads(path.read_text())
            if old.get('evaluation'):
                answer_key = digest([config.llm_model, old['prompt_sha256'],
                                     'prefix_repeat' if old['mode'] == 'prefix_repeat' else 'shared'])
                answers.seed(answer_key, {'answer': old['answer'], 'reason': old['reason']})
                judge_key = digest(['gpt-4o-mini', ACCURACY_PROMPT, old['question'], old['expected_answer'], old['answer']])
                judges.seed(judge_key, old['evaluation'])
        trials = []
        state.update(status='running', frozen_contexts=200)
        atomic_json(state_path, state)

        def run(example):
            conv, row = example
            captured = row['replay_context']
            context, modules = captured['context'], captured['selected_modules']
            question, gold = row['question'], row['expected_answer']
            key = (conv, row['index'])
            signature = digest([question, gold, context, modules, captured['prompt'], renderer_version])
            control = AnswerGenerator(client, fragment_view='prefix')
            assert control._build_answer_prompt(question, context, modules) == captured['prompt'], key
            offset = int(signature[:8], 16) % len(args.modes)
            modes = args.modes[offset:] + args.modes[:offset]
            completed = []
            for mode in modes:
                output = root / 'replay' / mode / f'conv_{conv}_q_{row["index"]}.json'
                if output.exists():
                    old = json.loads(output.read_text())
                    assert old['context_signature'] == signature
                    if old.get('evaluation'):
                        completed.append(old)
                        continue
                generator = AnswerGenerator(client, fragment_view='prefix' if mode == 'prefix_repeat' else mode)
                prompt = generator._build_answer_prompt(question, context, modules)
                started = time.monotonic()
                answer_key = digest([config.llm_model, digest(prompt), mode if mode == 'prefix_repeat' else 'shared'])
                def generate():
                    value = generator.generate(question, context, modules)
                    return {'answer': value['answer'], 'reason': value['reason']}
                result, answer_hit = answers.get(answer_key, generate)
                generation_seconds = time.monotonic() - started
                judge_key = digest(['gpt-4o-mini', ACCURACY_PROMPT, question, gold, result['answer']])
                evaluation, judge_hit = judges.get(judge_key, lambda: evaluate_answer_with_llm_judge(
                    question, gold, result['answer'], client, model='gpt-4o-mini', raise_on_error=True))
                views = generator.fragment_views(question, context.get('fragments', []))
                original_budget = sum(min(300, len(f.get('content', ''))) for f in context.get('fragments', [])[:3])
                assert sum(len(v['content']) for v in views) <= original_budget
                trial = {'conversation': conv, 'pilot_index': row['index'], **positions[key],
                         'category': row['category'], 'question': question, 'expected_answer': gold,
                         'mode': mode, 'context_signature': signature, 'prompt_sha256': digest(prompt),
                         'answer': result['answer'], 'reason': result['reason'], 'evaluation': evaluation,
                         'fragment_views': views, 'original_fragment_char_budget': original_budget,
                         'generation_seconds': generation_seconds, 'answer_cache_hit': answer_hit,
                         'judge_cache_hit': judge_hit}
                atomic_json(output, trial)
                completed.append(trial)
            return completed

        try:
            with ThreadPoolExecutor(max_workers=args.parallel) as pool:
                futures = [pool.submit(run, example) for example in examples]
                for future in as_completed(futures):
                    trials.extend(future.result())
                    state['completed_trials'] = len(trials)
                    atomic_json(state_path, state)
                    print('REPLAY', len(trials), '/', len(examples) * len(args.modes), flush=True)
        finally:
            close_api(client)
        by_mode = {mode: {(r['conversation'], r['pilot_index']): r for r in trials if r['mode'] == mode} for mode in args.modes}
        summaries = {}
        reference = by_mode['prefix']
        for mode, rows in by_mode.items():
            assert rows.keys() == reference.keys() and len(rows) == 200
            summaries[mode] = {}
            for split in ['all', 'development', 'validation']:
                keys = [k for k, r in rows.items() if split == 'all' or r['split'] == split]
                summaries[mode][split] = {
                    'total': len(keys), 'correct': sum(rows[k]['evaluation']['score'] for k in keys),
                    'rescued': sum(not reference[k]['evaluation']['score'] and rows[k]['evaluation']['score'] for k in keys),
                    'regressed': sum(reference[k]['evaluation']['score'] and not rows[k]['evaluation']['score'] for k in keys),
                    'changed_prompts': sum(rows[k]['prompt_sha256'] != reference[k]['prompt_sha256'] for k in keys),
                }
        snapshot = json.loads((root / 'source_graph_snapshot.json').read_text())
        assert all(hashlib.sha256((PROJECT_ROOT / p).read_bytes()).hexdigest() == h for p, h in snapshot['cache_sha256'].items())
        neo4j = connect_neo4j(config)
        try:
            counts = neo4j.execute_read('MATCH (n) WHERE n.namespace IN $namespaces RETURN n.namespace AS namespace, n.layer AS layer, count(n) AS nodes ORDER BY namespace, layer',
                                       {'namespaces': [f'locomo_ab_event_current_{i}' for i in range(10)]})
        finally:
            neo4j.close()
        assert counts == snapshot['neo4j_counts']
        report = {'status': 'complete', 'frozen_contexts': 200, 'summaries': summaries,
                  'usage': config.usage_ledger.snapshot(), 'request_stats': client.request_stats.snapshot(),
                  'source_cache_and_graph_unchanged': True,
                  'scope': 'frozen final answer contexts; not an end-to-end 1540-question accuracy'}
        atomic_json(root / 'replay_summary.json', report)
        from experiment.render_all_locomo_results import main as render_all
        from experiment.render_locomo_ablation_report import main as render_ablation
        render_all()
        render_ablation()
        state.update(status='complete', summaries=summaries)
        atomic_json(state_path, state)
        print(json.dumps(summaries, ensure_ascii=False), flush=True)
    except BaseException as error:
        state.update(status='failed', error=str(error))
        atomic_json(state_path, state)
        raise


if __name__ == '__main__':
    main()
