"""Serial per-question latency probe on the DS v4 graph.

Replicates the full QA run contexts (recall policy, GPU rerank, prompt pack,
judge) but executes questions one at a time (parallel=1), repeated --reps times,
to measure contention-free latency for expanded vs non-expanded questions.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
ROOT = PROJECT / 'experiment/results/strategy_sweep_20261105'
RESULTS = ROOT / 'locomo_dsv4_full_depth2_20261114/detail_time_2/qa_full/results.json'
CACHE_ROOT = ROOT / 'locomo_dsv4_build_20261114/cache'
QUERY_NPZ = ROOT / 'locomo_bge_m3_cache_20261112/locomo_questions_bge_m3.npz'
RERANKER = '/data/users/zzy/.tmp/models/BAAI/bge-reranker-v2-m3'
PACK = PROJECT / 'experiment/prompt_versions/locomo_dsv4_full_20261114/v2/prompt_pack.json'
GRAPH_PREFIX = 'locomo_dsv4_t30_20261114'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--conversation', type=int, default=4)
    parser.add_argument('--n-expanded', type=int, default=3)
    parser.add_argument('--n-notexp', type=int, default=3)
    parser.add_argument('--reps', type=int, default=3)
    parser.add_argument('--graph-depth', type=int, default=2)
    parser.add_argument('--source-run', default=str(RESULTS))
    parser.add_argument('--pick', choices=('mixed', 'expanded'), default='mixed')
    parser.add_argument('--expanded-reranker', choices=('vector', 'cross_encoder'), default='vector')
    parser.add_argument('--expanded-limit', type=int, default=20)
    parser.add_argument('--expansion-limit', type=int, default=50)
    args = parser.parse_args()

    os.environ.update({k: v for k, v in __import__('dotenv').dotenv_values('/data/users/zzy/RUC/.env').items() if v is not None})
    os.environ.update(CACHE_DIR=str(CACHE_ROOT), NEO4J_URI='neo4j://localhost:7687',
        MAX_RETRIES='10', API_TIMEOUT='120', BASE_DELAY='2', FRAGMENT_MAX_LENGTH='6000',
        DEEPSEEK_QA_MODEL='deepseek-flash', DEEPSEEK_THINKING_MODE='disabled',
        DEEPSEEK_MAX_OUTPUT_TOKENS='8192', CUDA_VISIBLE_DEVICES='0', RERANKER_DEVICE='cuda:0',
        EMBEDDING_PROVIDER='local', EMBEDDING_MODEL='/data/users/zzy/.tmp/models/BAAI/bge-m3',
        LOCAL_EMBEDDING_DEVICE='cuda:0')

    from config import Config
    official_key = os.environ['DEEPSEEK_API_KEY']
    original_post_init = Config.__post_init__
    def experiment_post_init(instance):
        instance.llm_api_key = official_key
        instance.llm_base_url = 'https://api.deepseek.com'
        instance.llm_provider = 'deepseek'
        instance.llm_model = 'deepseek-flash'
        instance.llm_config = None
        original_post_init(instance)
    Config.__post_init__ = experiment_post_init

    from experiment import run_locomo_fragment_access as runner
    runner.configure_recursive_layer_qa()
    from experiment.run_locomo_detail_grounding import (frozen_experiment, load_prompt_pack,
        judge_model_override, enhanced_prompt, NON_QA_EXECUTION_FILES)
    from experiment.run_locomo_ablation import VARIANTS, set_variant_environment
    from experiment.qa_recall_policy import apply_initial_recall_policy
    from experiment.qa_ablation_views import ablation_flags
    from experiment.test_qa import test_qa
    from core.search.answer import AnswerGenerator
    from unittest.mock import patch

    original_plan = frozen_experiment()
    rules, pack_identity = load_prompt_pack(PACK)
    options = {**original_plan['qa_options']['full_2'], **ablation_flags('none'),
               'QA_CAPTURE_CONTEXT': 'false', 'QA_GRAPH_EXPANSION_DEPTH': str(args.graph_depth),
               'QA_RERANK_EXPANDED': 'true' if args.expanded_reranker == 'cross_encoder' else 'false',
               'QA_EXPANDED_RERANKER': args.expanded_reranker,
               'QA_EXPANDED_LIMIT': str(args.expanded_limit),
               'QA_GRAPH_EXPANSION_LIMIT': str(args.expansion_limit),
               'QA_RERANKER_MODEL': '/data/users/zzy/.tmp/models/BAAI/bge-reranker-v2-m3'}
    VARIANTS['probe_arm'] = {'prefix': GRAPH_PREFIX, 'qa': options}

    # pick questions from the completed run
    run = json.loads(Path(args.source_run).read_text())
    conv = next(c for c in run['conversation_results'] if c['conversation_idx'] == args.conversation)
    expanded, notexp = [], []
    for r in conv['result']['results']:
        st = r.get('stats') or {}
        item = (r['index'], (r.get('timing') or {}).get('qa_seconds'))
        (expanded if st.get('expanded_nodes') else notexp).append(item)
    if args.pick == 'expanded':
        expanded.sort(key=lambda x: -(x[1] or 0))
        chosen = [i for i, _ in expanded[:args.n_expanded]]
        labels = {pos + 1: 'expanded' for pos in range(len(chosen))}
    else:
        notexp.sort(key=lambda x: abs((x[1] or 40) - 40))
        expanded.sort(key=lambda x: abs((x[1] or 44) - 44))
        chosen = [i for i, _ in notexp[:args.n_notexp]] + [i for i, _ in expanded[:args.n_expanded]]
        labels = {pos + 1: 'notexp' for pos in range(len(notexp[:args.n_notexp]))}
        labels.update({len(notexp[:args.n_notexp]) + pos + 1: 'expanded'
                       for pos in range(len(expanded[:args.n_expanded]))})
    print('chosen questions:', [(i, labels[pos + 1]) for pos, i in enumerate(chosen)])

    dataset = json.loads((PROJECT / 'locomo/data/locomo10.json').read_text())
    source = dataset[args.conversation]
    by_index = {}
    source_qa = [q for q in source['qa'] if q.get('category') != 5]
    for pos, q in enumerate(source_qa, start=1):
        by_index[pos] = q
    subset = [dict(source)]
    subset[0]['qa'] = [by_index[i] for i in chosen]
    subset_path = ROOT / 'locomo_dsv4_probe_subset.json'
    subset_path.write_text(json.dumps(subset, ensure_ascii=False))

    original_build = AnswerGenerator._build_answer_prompt
    def build(instance, question, context, modules):
        return enhanced_prompt(original_build(instance, question, context, modules), context, 'detail_time', **rules)

    rows = []
    for rep in range(1, args.reps + 1):
        set_variant_environment('probe_arm')
        out = ROOT / f'locomo_dsv4_probe_rep{rep}.json'
        with judge_model_override('deepseek-flash'), apply_initial_recall_policy(
                'global_layer2', 20, defer_navigation=True, rerank_candidate_k=64,
                reranker_model=RERANKER, query_embedding_cache=str(QUERY_NPZ),
                query_embedding_model='BAAI/bge-m3'), \
                patch.object(AnswerGenerator, '_build_answer_prompt', build):
            result = test_qa(dataset_path=str(subset_path), model='deepseek-flash',
                parallel=1, all_conversations=True, strict_api_errors=False,
                output_file=str(out), resume=False)
        for c in result['conversation_results']:
            for r in c['result']['results']:
                rows.append({'rep': rep, 'index': r['index'], 'group': labels.get(r['index']),
                             'qa_s': (r.get('timing') or {}).get('qa_seconds'),
                             'judge_s': (r.get('timing') or {}).get('judge_seconds'),
                             'calls': (r.get('stats') or {}).get('total_llm_calls')})
    (ROOT / 'locomo_dsv4_probe_results.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    for group in ('notexp', 'expanded'):
        g = [r for r in rows if r['group'] == group]
        qa = sorted(r['qa_s'] for r in g if r['qa_s'])
        if qa:
            print(f"{group}: n={len(qa)} mean={sum(qa)/len(qa):.1f}s min={qa[0]:.1f}s P50={qa[len(qa)//2]:.1f}s max={qa[-1]:.1f}s | calls mean={sum(r['calls'] or 0 for r in g)/len(g):.1f}")


if __name__ == '__main__':
    main()
