"""Posthoc LOCOMO diagnostic: concrete-detail grounding and explicit event dates.

Reuse the production QA driver, graph expansion, Judge, accounting and comparison.
Only the appended answer/decision instructions differ; source graphs stay frozen.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ.setdefault('TMPDIR', '/data/users/zzy/.tmp')

import argparse
import copy
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from dotenv import dotenv_values
os.environ.update({k: v for k, v in dotenv_values('/data/users/zzy/RUC/.env').items() if v is not None})
os.environ.update(CACHE_DIR=str(PROJECT / 'experiment/results/strategy_sweep_20261105/locomo_recursive_patterns_threshold30_20261109/cache'),
    NEO4J_URI='neo4j://localhost:7687', MAX_RETRIES='10', API_TIMEOUT='120', BASE_DELAY='2', FRAGMENT_MAX_LENGTH='6000')

from core.search.answer import AnswerGenerator
from experiment import run_locomo_fragment_access as runner
from experiment.analyze_locomo_ablation import compare_with_shared_judge, summarize_qa
from experiment.run_locomo_ablation import VARIANTS, qa
from experiment.run_longmemeval import QA_OPTION_DEFAULTS, atomic_json


DETAIL_RULE = """

CONCRETE FACT GROUNDING AND DOWNWARD LOOKUP:
- Identify the exact participant roles, action/object, event occurrence and period requested by the question. Similar topics, general habits, and other events are not substitutes for a missing requested fact.
- Summaries, patterns and preferences can guide retrieval. They support an answer only when they actually state the requested fact. A broad statement about an activity does not establish its specific start date, a particular recommendation, a particular project's participants, or a complete item list.
- Before marking coverage supported, check each requested field against visible answer evidence for that same event/person/object. A genuine quotation about a related topic is not sufficient support.
- When a concrete detail is missing, mark that field in coverage.missing_fields. If graph-query budget remains, set retrieval.need_more_evidence=true and select exact allowed seeds whose support neighborhood can reveal the underlying events, states, entities or original fragments. Follow a relevant abstraction's support to lower-level details when useful. Request this explicitly in the combined JSON; do not merely say that more detail would help.
- If the requested details are already explicit and consistent in visible evidence, answer directly. For inference questions, combine relevant facts without requiring an impossible verbatim answer. When budget is exhausted, give supported information and state the specific remaining limitation instead of replacing it with a broad category or another event.
"""

TIME_RULE = """

EVENT DATE VERSUS SESSION DATE:
- The table below repeats date metadata from visible EVENT nodes only. event_date is the build-time resolved date of that event; session_date is when the person spoke; relative_expression is the original wording. These are different fields.
- Match the requested event and participant first. Use its explicit event_date when consistent with the source/session. Do not apply relative_expression again to an already resolved event_date.
- If a relative expression needs resolution, use that same event's session_date once and verify the calendar arithmetic. Do not subtract a day twice. If the date fields genuinely conflict, seek the underlying evidence while query budget remains; never silently combine different events or sessions.
VISIBLE EVENT DATE METADATA:
"""


def enhanced_prompt(base, context, mode):
    """Gold/category-free instructions; metadata already visible to the QA model."""
    if mode in ('detail', 'detail_time'):
        base += DETAIL_RULE
    if mode in ('time', 'detail_time'):
        dates = [{key: value for key, value in {
            'source_id': node['id'], 'event_date': node.get('absolute_time'),
            'session_date': node.get('conversation_time'),
            'relative_expression': node.get('relative_time')}.items() if value}
            for node in context.get('layer2', []) if node.get('type') == 'event'
            and (node.get('absolute_time') or node.get('relative_time'))]
        base += TIME_RULE + json.dumps(dates, ensure_ascii=False)
    return base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=PROJECT / 'experiment/results/strategy_sweep_20261105/locomo_detail_grounding_20261109')
    parser.add_argument('--modes', nargs='+', choices=('control', 'detail', 'time', 'detail_time'), default=['control', 'detail', 'time', 'detail_time'])
    args = parser.parse_args()
    assert args.modes[0] == 'control' and len(set(args.modes)) == len(args.modes)
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    assert not (output / 'plan.json').exists(), 'Use a new output directory for an independent diagnostic'
    root = output.parent
    os.environ.update(NEO4J_URI='neo4j://localhost:7687', MAX_RETRIES='10', API_TIMEOUT='120', BASE_DELAY='2', FRAGMENT_MAX_LENGTH='6000')
    runner.configure_recursive_layer_qa()
    os.environ['CACHE_DIR'] = str(runner.CACHE_ROOT)
    from config import Config
    assert Path(Config().cache_dir).resolve() == runner.CACHE_ROOT.resolve()
    assert Config().neo4j_uri == 'neo4j://localhost:7687'
    original_plan = runner.frozen()
    pairs = runner.read(runner.OUTPUT / 'layer3_only_2_vs_full_2_paired_rows.json')
    positions = [p['position'] for p in pairs if p['reference_score'] != p['candidate_score']]
    assert len(positions) == 51
    dataset = runner.read(PROJECT / 'locomo/data/locomo10.json'); subset = copy.deepcopy(dataset); mapping = {}
    for index, conversation in enumerate(subset):
        source = [q for q in dataset[index]['qa'] if q.get('category') != 5]
        selected = sorted(p[1] for p in positions if p[0] == index)
        conversation['qa'] = [source[q - 1] for q in selected]; mapping[str(index)] = selected
        for original_index, question in zip(selected, conversation['qa']):
            reference = next(p['reference'] for p in pairs if p['position'] == [index, original_index])
            assert question['question'] == reference['question']
            assert str(question.get('answer', '')) == reference['expected_answer']
            assert question['category'] == reference['category']
    atomic_json(output / 'subset.json', subset)
    protected = {str(runner.qa_path(arm)): runner.sha(runner.qa_path(arm)) for arm in runner.ARMS}
    repeat = root / 'locomo_recursive_full_repeat_20261109/full_2/qa_full/results.json'
    protected[str(repeat)] = runner.sha(repeat)
    plan = {'created_at': datetime.now().isoformat(), 'positions': positions, 'source_indices_by_conversation': mapping,
        'selection': 'All 51 normalized original Full versus Layer<=3 disagreements, before new outcomes. Posthoc diagnostic, not benchmark accuracy.',
        'modes': args.modes, 'expected_per_mode': 51, 'parallel': 50, 'models': {'qa': 'gpt-4.1-mini', 'judge': 'gpt-4o-mini'},
        'source': original_plan['source'], 'qa_options': original_plan['qa_options']['full_2'],
        'original_plan_sha256': runner.sha(runner.PLAN), 'runtime_code_sha256': runner.code_identity(),
        'diagnostic_script_sha256': runner.sha(Path(__file__)), 'detail_rule': DETAIL_RULE, 'time_rule': TIME_RULE,
        'protected_results_sha256': protected, 'subset_sha256': runner.sha(output / 'subset.json'),
        'position_convention': 'Original and subset result indices are1-based; source list lookup subtracts1. Every question/gold/category matched to original result before API calls.',
        'scope': 'Fresh QA and Judge, real graph expansion, same Full budgets. No implicit source-fragment retrieval, graph rebuild, category routing or gold in prompts. No change to production runtime code or default strategy.'}
    atomic_json(output / 'plan.json', plan)
    state = {'status': 'running', 'pid': os.getpid(), 'started_at': datetime.now().isoformat(), 'completed': []}
    atomic_json(output / 'status.json', state)
    original_build = AnswerGenerator._build_answer_prompt
    results = {}
    try:
        for mode in args.modes:
            state['active'] = mode; atomic_json(output / 'status.json', state)
            for key in QA_OPTION_DEFAULTS:
                os.environ.pop(key, None)
            options = {**original_plan['qa_options']['full_2'], 'QA_CAPTURE_CONTEXT': 'true'}
            VARIANTS[mode] = {'prefix': 'locomo_recursive_patterns_t30_20261109', 'qa': options}
            def build(instance, question, context, modules):
                return enhanced_prompt(original_build(instance, question, context, modules), context, mode)
            started = time.perf_counter()
            with patch.object(AnswerGenerator, '_build_answer_prompt', build):
                qa(argparse.Namespace(variant=mode, output_root=output, qa_model='gpt-4.1-mini', qa_parallel=50,
                    fresh=True, dataset=output / 'subset.json', replay_initial=None))
            path = output / mode / 'qa_full/results.json'
            result = summarize_qa(path)
            assert result['questions'] == result['scored'] == 51 and result['errors'] == 0
            results[mode] = {'qa': result, 'wall_seconds': time.perf_counter() - started, 'result_sha256': runner.sha(path)}
            state['completed'].append(mode); atomic_json(output / 'status.json', state)
            atomic_json(output / 'outcome.json', {'status': 'running', 'results': results})
        comparisons = {}
        for mode in args.modes[1:]:
            comparison = compare_with_shared_judge(output / 'control/qa_full/results.json', output / mode / 'qa_full/results.json', expected_count=51, include_rows=True)
            rows = comparison.pop('paired_rows')
            comparisons[mode] = comparison; atomic_json(output / f'{mode}_vs_control_rows.json', rows)
        runner.frozen()
        assert all(runner.sha(Path(path)) == sha for path, sha in protected.items())
        atomic_json(output / 'outcome.json', {'status': 'complete', 'results': results, 'comparisons': comparisons,
            'source_unchanged': True, 'previous_results_unchanged': True, 'scope': plan['selection']})
        state.update(status='complete', active=None, completed_at=datetime.now().isoformat())
    except BaseException as error:
        state.update(status='failed', error=str(error)); raise
    finally:
        atomic_json(output / 'status.json', state)


if __name__ == '__main__':
    main()
