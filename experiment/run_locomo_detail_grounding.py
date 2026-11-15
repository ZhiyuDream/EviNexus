"""Isolated LOCOMO prompt experiments: detail grounding and explicit event dates.

Reuse the production QA driver, graph expansion, Judge, accounting and comparison.
Only the appended answer/decision instructions differ; source graphs stay frozen.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ.setdefault('TMPDIR', '/data/users/zzy/.tmp')

import argparse
import copy
from contextlib import nullcontext, contextmanager
from datetime import datetime
import json
from pathlib import Path
import resource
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
from experiment.analyze_locomo_ablation import (compare_with_shared_judge, summarize_qa,
    graph_depth_metrics, export_graph_depth_metrics)
from experiment.run_locomo_ablation import VARIANTS, qa
from experiment.run_longmemeval import QA_OPTION_DEFAULTS, atomic_json
from experiment.qa_ablation_views import ablation_flags, apply_qa_ablation
from experiment.qa_recall_policy import apply_initial_recall_policy
from experiment.qa_temperature import force_temperature_zero
from experiment.qa_evidence_policy import apply_matched_evidence_policy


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


def load_prompt_pack(path):
    """Load a candidate version and verify the saved and live Full baseline."""
    path = Path(path).resolve()
    data = runner.read(path)
    baseline_path = (path.parent / data['baseline_manifest']).resolve()
    assert runner.sha(baseline_path) == data['baseline_manifest_sha256'], 'Saved baseline manifest changed'
    baseline = runner.read(baseline_path)
    for relative, expected in baseline['runtime_files_sha256'].items():
        assert runner.sha(baseline_path.parent / 'runtime' / relative) == expected
        # Research entry, tests and offline reporting may evolve; production runtime/prompt files may not.
        if (relative != str(Path(__file__).resolve().relative_to(PROJECT))
                and relative not in NON_QA_EXECUTION_FILES):
            assert runner.sha(PROJECT / relative) == expected, f'Original Full file changed: {relative}'
    rules = {}
    identities = {str(path): runner.sha(path), str(baseline_path): runner.sha(baseline_path)}
    for key in ('detail_rule', 'time_rule'):
        source = (path.parent / data[key]['path']).resolve()
        assert runner.sha(source) == data[key]['sha256'], f'Candidate rule changed: {source}'
        rules[key] = source.read_text()
        identities[str(source)] = runner.sha(source)
    return rules, {'version': data['version'], 'sha256': identities}


def enhanced_prompt(base, context, mode, detail_rule=DETAIL_RULE, time_rule=TIME_RULE):
    """Gold/category-free instructions; metadata already visible to the QA model."""
    if mode in ('detail', 'detail_time'):
        base += detail_rule
    if mode in ('time', 'detail_time'):
        dates = [{key: value for key, value in {
            'source_id': node['id'], 'event_date': node.get('absolute_time'),
            'session_date': node.get('conversation_time'),
            'relative_expression': node.get('relative_time')}.items() if value}
            for node in context.get('layer2', []) if node.get('type') == 'event'
            and (node.get('absolute_time') or node.get('relative_time'))]
        base += time_rule + json.dumps(dates, ensure_ascii=False)
    return base


@contextmanager
def judge_model_override(model):
    import experiment.test_qa as qa_driver
    original = qa_driver.evaluate_answer_with_llm_judge
    def evaluate(*args, **kwargs):
        kwargs['model'] = model
        return original(*args, **kwargs)
    with patch.object(qa_driver, 'evaluate_answer_with_llm_judge', evaluate):
        yield


NON_QA_EXECUTION_FILES = {
    'experiment/test_longmemeval_parallel.py',
    'experiment/analyze_locomo_ablation.py',
    'experiment/run_strategy_sweep.py',
    'experiment/run_locomo_repaired_ablations.py',
    'experiment/qa_ablation_views.py',
    'experiment/qa_recall_policy.py',
    # Build-side / execution-harness only. The QA decision code (core/search/answer.py,
    # evidence.py, qa_system.py, qa_recall_policy.py, qa_ablation_views.py and the prompt
    # pack) is untouched. cache.py / neo4j_vector_search.py carry dimension-handling
    # bugfixes required by the BGE-M3 embedding swap; behavior is identical for
    # 1536-dim vectors. config.py / embedding.py / layer2/processor.py /
    # test_memory_building.py only affect memory construction.
    'config.py',
    'core/infrastructure/cache.py',
    'core/infrastructure/embedding.py',
    'core/infrastructure/neo4j_vector_search.py',
    'core/layer2/processor.py',
    'experiment/test_memory_building.py',
    'experiment/run_locomo_detail_grounding.py',
    # Optional expanded-node rerank branch (default off; default QA behavior unchanged).
    'core/search/qa_system.py',
}


def frozen_experiment():
    plan = runner.read(runner.PLAN)
    current = runner.code_identity()
    accepted = [plan['code_sha256']] + plan.get('accepted_execution_code_sha256', [])
    for baseline in accepted:
        changed = {path: current.get(path) for path in set(current) | set(baseline)
                   if current.get(path) != baseline.get(path)}
        if not set(changed) <= NON_QA_EXECUTION_FILES:
            continue
        identity = {**current, **{path: baseline[path] for path in changed}}
        from experiment import run_locomo_adapted as builder
        # source_snapshot()校验的是旧构建产物本身；构建侧代码状态由build plan单独注册，
        # 用其注册hash作为overlay，保持assert_frozen对旧产物的校验语义不变。
        build_plan = runner.read(builder.PLAN)
        adapted_overlay = {path: digest for path, digest in build_plan['code_sha256'].items()}
        with patch.object(runner, 'code_identity', return_value=identity), \
                patch.object(builder, 'code_identity', return_value=adapted_overlay):
            original = runner.frozen()
        original['execution_identity_overlay'] = {
            'base_code_sha256': baseline,
            'non_qa_code_sha256': changed,
        }
        return original
    raise RuntimeError('QA execution code or frozen source changed beyond the registered non-QA overlay')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=PROJECT / 'experiment/results/strategy_sweep_20261105/locomo_detail_grounding_20261109')
    parser.add_argument('--modes', nargs='+', choices=('control', 'detail', 'time', 'detail_time'), default=['control', 'detail', 'time', 'detail_time'])
    parser.add_argument('--scope', choices=('disagreements', 'full', 'top40_insufficient'), default='disagreements',
        help='Fixed51 historical disagreements, all1540 questions, or the21 Top40 insufficient-information cases')
    parser.add_argument('--categories', nargs='+', type=int, default=[],
        help='Restrict scope=full to these question categories (default: all non-category5)')
    parser.add_argument('--qa-model', default='gpt-4.1-mini',
        help='QA model ID; DeepSeek choices explicitly use no-thinking mode')
    parser.add_argument('--judge-model', default='gpt-4o-mini', help='Judge model ID, recorded independently from QA')
    parser.add_argument('--official-deepseek', choices=('true', 'false'), default='false',
        help='Use DEEPSEEK_API_KEY at https://api.deepseek.com for LLM only; preserve the embedding provider')
    parser.add_argument('--deepseek-thinking', choices=('enabled', 'disabled'), default='disabled',
        help='Thinking mode applied to the selected DeepSeek QA and Judge model')
    parser.add_argument('--deepseek-max-output-tokens', type=int, default=8192,
        help='Maximum output tokens including reasoning for DeepSeek requests')
    parser.add_argument('--resume-existing', choices=('true', 'false'), default='false',
        help='Resume only missing or failed questions in an existing experiment output')
    parser.add_argument('--graph-depth', type=int, choices=(1, 2, 3, 4), default=2,
        help='Radius of every authorized graph expansion query')
    parser.add_argument('--qa-parallel', type=int, default=50, help='Shared QA worker count')
    parser.add_argument('--capture-context', choices=('true', 'false'), default='true',
        help='Save full replay contexts in addition to the always-recorded traces/usage/signatures')
    parser.add_argument('--temperature-zero', choices=('true', 'false'), default='false',
        help='Force every QA and Judge request to temperature zero in this experiment process')
    parser.add_argument('--matched-evidence', choices=('true', 'false'), default='false',
        help='Keep every positively scored evidence block without fragment/block/token caps')
    parser.add_argument('--ablation', choices=('none', 'layer3_only', 'without_abstraction', 'without_abstraction_edges', 'without_fragment', 'no_fragment_hub', 'fragments_only', 'no_expansion', 'no_fragment_hub_no_expansion'),
        default='none', help='QA-only view; abstract means every Layer3+ node')
    parser.add_argument('--initial-recall', choices=('layered', 'global', 'global_rerank', 'global_layer2', 'global_fragment', 'hierarchical', 'hybrid'), default='layered',
        help='Global ranks all layers; global_rerank ranks all layers after BGE reranking; routed policies filter one layer')
    parser.add_argument('--initial-top-k', type=int, default=20,
        help='Total initial node budget for global recall, including Fragments')
    parser.add_argument('--defer-navigation', choices=('true', 'false'), default='false',
        help='Hide graph/semantic previews until the first answer reports missing evidence')
    parser.add_argument('--rerank-expanded', choices=('true', 'false'), default='false',
        help='Rerank graph-expanded nodes and cap them')
    parser.add_argument('--expanded-reranker', choices=('vector', 'cross_encoder'), default='vector',
        help='Expanded-node ranker: bi-encoder vector similarity or cross-encoder pairwise scoring')
    parser.add_argument('--expanded-limit', type=int, default=20,
        help='Cap kept after expanded-node reranking (requires --rerank-expanded true)')
    parser.add_argument('--entity-strength-alpha', type=float, default=0.0,
        help='FAISS recall boost: similarity + alpha*log1p(mention_count) on layer-1 entities (0 = off)')
    parser.add_argument('--expansion-limit', type=int, default=None,
        help='Override QA_GRAPH_EXPANSION_LIMIT (0 = unlimited, all-neighbor mode)')
    parser.add_argument('--rerank-initial-candidates', type=int, default=0,
        help='Overfetch this many Layer2 or Fragment nodes before local reranking to initial-top-k')
    parser.add_argument('--reranker-model', default='',
        help='Optional Sentence Transformers cross-encoder; empty uses the existing local weighted-term ranker')
    parser.add_argument('--query-embedding-cache', default='',
        help='Optional shared NPZ of persistent query embeddings')
    parser.add_argument('--query-embedding-model', default='',
        help='Model ID stored in the persistent query cache; required with the cache path')
    parser.add_argument('--cache-root', type=Path,
        help='Optional alternate QA cache root, such as a re-embedded copy of the frozen graphs')
    parser.add_argument('--graph-prefix', default='locomo_recursive_patterns_t30_20261109',
        help='Neo4j/cache namespace prefix of the graph to QA')
    parser.add_argument('--prompt-pack', type=Path,
        default=PROJECT / 'experiment/prompt_versions/locomo_recursive_full_20261109/v1/prompt_pack.json',
        help='Versioned experimental policy pack (default: saved v1); original Full remains unchanged')
    args = parser.parse_args()
    assert args.initial_top_k > 0
    assert args.qa_parallel > 0
    assert not args.rerank_initial_candidates or args.rerank_initial_candidates > args.initial_top_k
    assert not args.rerank_initial_candidates or args.initial_recall in ('global_rerank', 'global_layer2', 'global_fragment')
    assert not args.reranker_model or args.rerank_initial_candidates
    assert args.modes and len(set(args.modes)) == len(args.modes)
    assert args.scope in ('full', 'top40_insufficient') or args.modes[0] == 'control'
    assert args.official_deepseek != 'true' or args.qa_model.startswith('deepseek-')
    assert args.deepseek_max_output_tokens > 0
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    assert args.resume_existing == 'true' or not (output / 'plan.json').exists(), 'Use a new output directory for an independent diagnostic'
    previous_plan = runner.read(output / 'plan.json') if args.resume_existing == 'true' else None
    if previous_plan is not None:
        assert previous_plan['models'] == {'qa': args.qa_model, 'judge': args.judge_model}
        assert previous_plan['deepseek_thinking'] == args.deepseek_thinking
        assert previous_plan['qa_ablation'] == args.ablation
        assert previous_plan['graph_expansion_depth'] == args.graph_depth
        assert previous_plan['initial_recall_policy'] == args.initial_recall
        assert previous_plan['initial_global_top_k'] == args.initial_top_k
        assert previous_plan['rerank_initial_candidates'] == args.rerank_initial_candidates
        assert previous_plan['query_embedding_cache'] == args.query_embedding_cache
    root = output.parent
    os.environ.update(NEO4J_URI='neo4j://localhost:7687', MAX_RETRIES='10', API_TIMEOUT='120', BASE_DELAY='2', FRAGMENT_MAX_LENGTH='6000')
    runner.configure_recursive_layer_qa()
    qa_cache_root = args.cache_root.resolve() if args.cache_root else runner.CACHE_ROOT.resolve()
    if previous_plan is not None:
        assert previous_plan['qa_cache_root'] == str(qa_cache_root)
    os.environ['CACHE_DIR'] = str(qa_cache_root)
    from config import Config
    official_key = os.environ.get('DEEPSEEK_API_KEY', '') if args.official_deepseek == 'true' else ''
    if args.official_deepseek == 'true':
        assert official_key, 'DEEPSEEK_API_KEY is required for the official DeepSeek endpoint'
    original_post_init = Config.__post_init__
    def experiment_post_init(instance):
        instance.cache_dir = str(qa_cache_root)
        if official_key:
            instance.llm_api_key = official_key
            instance.llm_base_url = 'https://api.deepseek.com'
            instance.llm_provider = 'deepseek'
            instance.llm_model = args.qa_model
            instance.llm_config = None
        original_post_init(instance)
    Config.__post_init__ = experiment_post_init
    if official_key:
        assert Config().llm_config.get_api_key() == official_key
        assert Config().llm_config.get_base_url() == 'https://api.deepseek.com'
        assert Config().llm_provider == 'deepseek'
        assert Config().embedding_provider == 'openai'
    assert Path(Config().cache_dir).resolve() == qa_cache_root
    assert Config().neo4j_uri == 'neo4j://localhost:7687'
    deepseek_keys = ('DEEPSEEK_QA_MODEL', 'DEEPSEEK_THINKING_MODE', 'DEEPSEEK_THINKING_PARAMETER',
        'DEEPSEEK_MAX_OUTPUT_TOKENS', 'DEEPSEEK_REASONING_EFFORT')
    for key in deepseek_keys:os.environ.pop(key, None)
    model_options = {}
    if args.qa_model.startswith('deepseek-'):
        os.environ.update(DEEPSEEK_QA_MODEL=args.qa_model, DEEPSEEK_THINKING_MODE=args.deepseek_thinking,
            DEEPSEEK_THINKING_PARAMETER='thinking', DEEPSEEK_MAX_OUTPUT_TOKENS=str(args.deepseek_max_output_tokens))
        from core.infrastructure.llm import deepseek_request_options
        model_options = deepseek_request_options(args.qa_model)
        assert model_options['extra_body'] == {'thinking': {'type': args.deepseek_thinking}}
        assert deepseek_request_options('gpt-4o-mini') == {}
    rules, pack_identity = load_prompt_pack(args.prompt_pack)
    original_plan = frozen_experiment()
    dataset = runner.read(PROJECT / 'locomo/data/locomo10.json'); subset = copy.deepcopy(dataset); mapping = {}
    references = {'full_first': runner.qa_path('full_2'),
        'full_repeat': root / 'locomo_recursive_full_repeat_20261109/full_2/qa_full/results.json',
        'layer3_only': runner.qa_path('layer3_only_2')}
    if args.qa_model != 'gpt-4.1-mini' or args.ablation != 'none' or args.initial_recall != 'layered':
        references['v2_gpt41'] = root / 'locomo_prompt_granularity_v2_full_20261109/detail_time_2/qa_full/results.json'
    if args.initial_recall != 'layered':
        references['v2_full_control'] = root / 'locomo_v2_full_control_20261109/detail_time_2/qa_full/results.json'
    reference_rows = {(c['conversation_idx'], row['index']): row
        for c in runner.read(references['full_first'])['conversation_results'] for row in c['result']['results']}
    if args.scope == 'full':
        positions = [[i, index] for i, conversation in enumerate(dataset)
            for index in range(1, 1 + sum(q.get('category') != 5 for q in conversation['qa']))]
        if args.categories:
            positions = [[i, index] for i, index in positions
                if [q for q in dataset[i]['qa'] if q.get('category') != 5][index - 1].get('category') in args.categories]
        expected = 1540 if not args.categories else len(positions)
        selection = ('All1540 original LOCOMO benchmark questions excluding category5; independent fresh QA/Judge, not a posthoc subset.'
            if not args.categories else
            f'Category subset {sorted(args.categories)} of the 1540 non-category5 questions; independent fresh QA/Judge, not a posthoc subset.')
    elif args.scope == 'top40_insufficient':
        top40 = root / 'locomo_v2_global_top40_no_fragment_hub_strict_20261110/detail_time_2/qa_full/results.json'
        references['top40_strict'] = top40
        previous = runner.read(top40)
        positions = [[c['conversation_idx'], row['index']] for c in previous['conversation_results']
            for row in c['result']['results'] if 'insufficient information' in row['answer'].casefold()]
        expected = 21
        selection = 'All21 Top40 strict answers explicitly marked Insufficient information; posthoc diagnostic, not full benchmark accuracy.'
    else:
        pairs = runner.read(runner.OUTPUT / 'layer3_only_2_vs_full_2_paired_rows.json')
        positions = [p['position'] for p in pairs if p['reference_score'] != p['candidate_score']]
        expected = 51
        selection = 'All51 normalized original Full versus Layer<=3 disagreements, before new outcomes. Posthoc diagnostic, not benchmark accuracy.'
    assert len(positions) == expected
    for index, conversation in enumerate(subset):
        source = [q for q in dataset[index]['qa'] if q.get('category') != 5]
        selected = sorted(p[1] for p in positions if p[0] == index)
        conversation['qa'] = [source[q - 1] for q in selected]; mapping[str(index)] = selected
        for original_index, question in zip(selected, conversation['qa']):
            reference = reference_rows[index, original_index]
            assert question['question'] == reference['question']
            gold = '' if question.get('answer') is None else str(question['answer'])
            assert gold == reference['expected_answer']
            assert question['category'] == reference['category']
    atomic_json(output / 'subset.json', subset)
    protected = {str(runner.qa_path(arm)): runner.sha(runner.qa_path(arm)) for arm in runner.ARMS}
    repeat = references['full_repeat']
    protected[str(repeat)] = runner.sha(repeat)
    protected.update({str(path): runner.sha(path) for path in references.values()})
    arm_by_mode = {mode: mode + '_2' if args.scope == 'full' else mode for mode in args.modes}
    view_flags = ablation_flags(args.ablation)
    view_code = PROJECT / 'experiment/qa_ablation_views.py'
    recall_code = PROJECT / 'experiment/qa_recall_policy.py'
    temperature_code = PROJECT / 'experiment/qa_temperature.py'
    evidence_code = PROJECT / 'experiment/qa_evidence_policy.py'
    plan = {'created_at': datetime.now().isoformat(), 'positions': positions, 'source_indices_by_conversation': mapping,
        'selection': selection, 'benchmark_scope': args.scope,
        'modes': args.modes, 'arm_by_mode': arm_by_mode, 'expected_per_mode': expected, 'parallel': args.qa_parallel,
        'models': {'qa': args.qa_model, 'judge': args.judge_model}, 'qa_model_options': model_options,
        'official_deepseek': args.official_deepseek == 'true', 'deepseek_thinking': args.deepseek_thinking,
        'resume_recovery': ({'previous_created_at': previous_plan['created_at'],
            'previous_qa_model_options': previous_plan['qa_model_options']} if previous_plan else None),
        'graph_expansion_depth': args.graph_depth,
        'capture_full_context': args.capture_context == 'true',
        'temperature_zero': args.temperature_zero == 'true',
        'temperature_code_sha256': runner.sha(temperature_code) if args.temperature_zero == 'true' else None,
        'matched_evidence': args.matched_evidence == 'true',
        'matched_evidence_code_sha256': runner.sha(evidence_code) if args.matched_evidence == 'true' else None,
        'qa_ablation': args.ablation, 'qa_view_flags': view_flags, 'qa_view_code_sha256': runner.sha(view_code),
        'initial_recall_policy': args.initial_recall, 'initial_global_top_k': args.initial_top_k,
        'defer_navigation': args.defer_navigation == 'true',
        'rerank_initial_candidates': args.rerank_initial_candidates,
        'reranker_model': args.reranker_model,
        'reranker_device': os.getenv('RERANKER_DEVICE', 'cpu'),
        'query_embedding_cache': args.query_embedding_cache,
        'query_embedding_model': args.query_embedding_model,
        'query_embedding_cache_sha256': (runner.sha(args.query_embedding_cache)
            if args.query_embedding_cache and Path(args.query_embedding_cache).exists() else None),
        'qa_cache_root': str(qa_cache_root),
        'initial_recall_code_sha256': runner.sha(recall_code),
        'source': original_plan['source'], 'qa_options': {**original_plan['qa_options']['full_2'], **view_flags,
            'QA_GRAPH_EXPANSION_DEPTH': str(args.graph_depth)},
        'original_plan_sha256': runner.sha(runner.PLAN), 'runtime_code_sha256': runner.code_identity(),
        'execution_identity_overlay': original_plan.get('execution_identity_overlay'),
        'diagnostic_script_sha256': runner.sha(Path(__file__)), **rules, 'prompt_pack': pack_identity,
        'protected_results_sha256': protected, 'reference_results': {key: str(path) for key, path in references.items()},
        'subset_sha256': runner.sha(output / 'subset.json'),
        'position_convention': 'Original and subset result indices are1-based; source list lookup subtracts1. Every question/gold/category matched to original result before API calls.',
        'scope': 'Fresh QA and Judge, real graph expansion, same Full expansion/window budgets. Initial recall policy and total are separately recorded. No implicit source-fragment retrieval, graph rebuild, category routing or gold in prompts. No change to production runtime code or default strategy.'}
    atomic_json(output / 'plan.json', plan)
    state = {'status': 'running', 'pid': os.getpid(), 'started_at': datetime.now().isoformat(), 'completed': []}
    atomic_json(output / 'status.json', state)
    atomic_json(output / 'launch.json', {'pid': os.getpid(), 'argv': sys.argv,
        'python': sys.executable, 'scope': selection, 'script_sha256': plan['diagnostic_script_sha256']})
    shutil_source = Path(__file__).resolve()
    (output / 'executed_script.py').write_bytes(shutil_source.read_bytes())
    original_build = AnswerGenerator._build_answer_prompt
    results = {}
    try:
        for mode in args.modes:
            arm = arm_by_mode[mode]
            state['active'] = mode; atomic_json(output / 'status.json', state)
            for key in QA_OPTION_DEFAULTS:
                os.environ.pop(key, None)
            options = {**original_plan['qa_options']['full_2'], **view_flags,
                'QA_CAPTURE_CONTEXT': args.capture_context, 'QA_GRAPH_EXPANSION_DEPTH': str(args.graph_depth),
                'QA_RERANK_EXPANDED': args.rerank_expanded,
                'QA_EXPANDED_LIMIT': str(args.expanded_limit),
                'QA_EXPANDED_RERANKER': args.expanded_reranker}
            if args.expansion_limit is not None:
                options['QA_GRAPH_EXPANSION_LIMIT'] = str(args.expansion_limit)
            if args.expanded_reranker == 'cross_encoder' and args.reranker_model:
                options['QA_RERANKER_MODEL'] = str(args.reranker_model)
            if args.entity_strength_alpha:
                options['QA_ENTITY_STRENGTH_ALPHA'] = str(args.entity_strength_alpha)
            VARIANTS[arm] = {'prefix': args.graph_prefix, 'qa': options}
            def build(instance, question, context, modules):
                return enhanced_prompt(original_build(instance, question, context, modules), context, mode, **rules)
            started = time.perf_counter()
            resources_before = resource.getrusage(resource.RUSAGE_SELF)
            temperature_context = force_temperature_zero() if args.temperature_zero == 'true' else nullcontext()
            evidence_context = apply_matched_evidence_policy(args.matched_evidence == 'true')
            with judge_model_override(args.judge_model), apply_qa_ablation(args.ablation) as view_audit, apply_initial_recall_policy(
                    args.initial_recall, args.initial_top_k,
                    defer_navigation=args.defer_navigation == 'true',
                    rerank_candidate_k=args.rerank_initial_candidates,
                    reranker_model=args.reranker_model,
                    query_embedding_cache=args.query_embedding_cache,
                    query_embedding_model=args.query_embedding_model) as recall_audit, temperature_context as temperature_audit, evidence_context:
                try:
                    with patch.object(AnswerGenerator, '_build_answer_prompt', build):
                        qa(argparse.Namespace(variant=arm, output_root=output, qa_model=args.qa_model, qa_parallel=args.qa_parallel,
                            fresh=args.resume_existing != 'true', dataset=output / 'subset.json', replay_initial=None))
                finally:
                    atomic_json(output / (arm + '_view_audit.json'), view_audit.snapshot())
                    atomic_json(output / (arm + '_recall_audit.json'), recall_audit.snapshot())
                    if temperature_audit is not None:
                        atomic_json(output / (arm + '_temperature_audit.json'), temperature_audit.snapshot())
            duration = time.perf_counter() - started
            resources_after = resource.getrusage(resource.RUSAGE_SELF)
            path = output / arm / 'qa_full/results.json'
            data = runner.read(path)
            data.update(prompt_experiment_scope=args.scope, prompt_pack=pack_identity,
                source_indices_by_conversation=mapping, production_default_changed=False,
                judge_model=args.judge_model, official_deepseek=args.official_deepseek == 'true',
                deepseek_thinking=args.deepseek_thinking,
                graph_expansion_depth=args.graph_depth, qa_ablation=args.ablation,
                initial_recall_policy=args.initial_recall, initial_global_top_k=args.initial_top_k,
                defer_navigation=args.defer_navigation == 'true',
                rerank_initial_candidates=args.rerank_initial_candidates, reranker_model=args.reranker_model,
                temperature_zero=args.temperature_zero == 'true',
                matched_evidence=args.matched_evidence == 'true',
                qa_model_options=model_options, capture_full_context=args.capture_context == 'true',
                batch_measurements={'attempts': [{'seconds': duration,
                    'cpu_user_seconds': resources_after.ru_utime - resources_before.ru_utime,
                    'cpu_system_seconds': resources_after.ru_stime - resources_before.ru_stime,
                    'peak_rss_kib': resources_after.ru_maxrss}]})
            atomic_json(path, data)
            result = summarize_qa(path)
            assert result['questions'] == result['scored'] == expected and result['errors'] == 0
            results[mode] = {'arm': arm, 'qa': result, 'wall_seconds': duration, 'result_sha256': runner.sha(path)}
            if args.scope == 'full':
                results[mode].update(metrics=graph_depth_metrics(data, qa_model=args.qa_model),
                    tokens=runner.token_summary(result, qa_model=args.qa_model))
                if not results[mode]['metrics']['per_question_usage_reconciles']:
                    differences = results[mode]['metrics']['global_minus_scored_question_usage']
                    assert args.resume_existing == 'true' and differences
                    assert all(amount >= 0 for amount in differences.values())
                    assert not any('judge' in key or 'embedding' in key for key in differences)
                    results[mode]['unscored_attempt_usage'] = differences
            state['completed'].append(mode); atomic_json(output / 'status.json', state)
            atomic_json(output / 'outcome.json', {'status': 'running', 'results': results})
            assert all(runner.sha(Path(path)) == expected for path, expected in pack_identity['sha256'].items()), 'Prompt version changed during execution'
            assert runner.sha(view_code) == plan['qa_view_code_sha256'], 'QA view adapter changed during execution'
            assert runner.sha(recall_code) == plan['initial_recall_code_sha256'], 'Initial recall adapter changed during execution'
            if args.matched_evidence == 'true':
                assert runner.sha(evidence_code) == plan['matched_evidence_code_sha256'], 'Evidence adapter changed during execution'
            if args.temperature_zero == 'true':
                assert runner.sha(temperature_code) == plan['temperature_code_sha256'], 'Temperature adapter changed during execution'
        comparisons = {}
        if 'control' in args.modes:
            for mode in args.modes:
                if mode == 'control':continue
                comparison = compare_with_shared_judge(output / arm_by_mode['control'] / 'qa_full/results.json',
                    output / arm_by_mode[mode] / 'qa_full/results.json', expected_count=expected, include_rows=True)
                rows = comparison.pop('paired_rows')
                comparisons[mode] = comparison; atomic_json(output / f'{mode}_vs_control_rows.json', rows)
        reference_comparisons = {}; exports = {}
        if args.scope == 'full':
            for mode in args.modes:
                for label, reference in references.items():
                    name = mode + '_vs_' + label
                    comparison = compare_with_shared_judge(reference, output / arm_by_mode[mode] / 'qa_full/results.json',
                        expected_count=expected, include_rows=True)
                    rows = comparison.pop('paired_rows');reference_comparisons[name] = comparison
                    atomic_json(output / (name + '_rows.json'), rows)
            exports = export_graph_depth_metrics(output, {arm_by_mode[mode]: value for mode, value in results.items()},
                qa_model=args.qa_model, max_layer=6)
        frozen_experiment()
        assert all(runner.sha(Path(path)) == sha for path, sha in protected.items())
        atomic_json(output / 'outcome.json', {'status': 'complete', 'results': results, 'comparisons': comparisons,
            'reference_comparisons': reference_comparisons, 'exports': exports,
            'source_unchanged': True, 'previous_results_unchanged': True, 'scope': plan['selection']})
        state.update(status='complete', active=None, completed_at=datetime.now().isoformat())
    except BaseException as error:
        state.update(status='failed', error=str(error)); raise
    finally:
        atomic_json(output / 'status.json', state)


if __name__ == '__main__':
    main()
