"""A/B: does retrieval plan repair help? Runs the 33 two-call non-expanded
questions with QA_REPAIR_RETRIEVAL_PLAN=false and compares scores against the
completed full run (repair enabled)."""

import json
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
ROOT = PROJECT / 'experiment/results/strategy_sweep_20261105'
FULL = ROOT / 'locomo_dsv4_full_depth2_20261114/detail_time_2/qa_full/results.json'
CACHE_ROOT = ROOT / 'locomo_dsv4_build_20261114/cache'
QUERY_NPZ = ROOT / 'locomo_bge_m3_cache_20261112/locomo_questions_bge_m3.npz'
RERANKER = '/data/users/zzy/.tmp/models/BAAI/bge-reranker-v2-m3'
PACK = PROJECT / 'experiment/prompt_versions/locomo_dsv4_full_20261114/v1/prompt_pack.json'
GRAPH_PREFIX = 'locomo_dsv4_t30_20261114'


def main():
    os.environ.update({k: v for k, v in __import__('dotenv').dotenv_values('/data/users/zzy/RUC/.env').items() if v is not None})
    os.environ.update(CACHE_DIR=str(CACHE_ROOT), NEO4J_URI='neo4j://localhost:7687',
        MAX_RETRIES='10', API_TIMEOUT='120', BASE_DELAY='2', FRAGMENT_MAX_LENGTH='6000',
        DEEPSEEK_QA_MODEL='deepseek-flash', DEEPSEEK_THINKING_MODE='disabled',
        DEEPSEEK_MAX_OUTPUT_TOKENS='8192', CUDA_VISIBLE_DEVICES='0', RERANKER_DEVICE='cuda:0',
        EMBEDDING_PROVIDER='local', EMBEDDING_MODEL='/data/users/zzy/.tmp/models/BAAI/bge-m3',
        LOCAL_EMBEDDING_DEVICE='cuda:0', QA_REPAIR_RETRIEVAL_PLAN='false')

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
        judge_model_override, enhanced_prompt)
    from experiment.run_locomo_ablation import VARIANTS, set_variant_environment
    from experiment.qa_recall_policy import apply_initial_recall_policy
    from experiment.qa_ablation_views import ablation_flags
    from experiment.test_qa import test_qa
    from core.search.answer import AnswerGenerator
    from unittest.mock import patch

    # pick the 33 questions (2-call, non-expanded) from the repair-on run
    full = json.loads(FULL.read_text())
    dataset = json.loads((PROJECT / 'locomo/data/locomo10.json').read_text())
    subset = []
    ref = {}
    for c in full['conversation_results']:
        ci = c['conversation_idx']
        picks = []
        source_qa = [q for q in dataset[ci]['qa'] if q.get('category') != 5]
        for q in c['result']['results']:
            st = q.get('stats') or {}
            if st.get('expanded_nodes') or st.get('total_llm_calls') != 2:
                continue
            picks.append(source_qa[q['index'] - 1])
            ref[(ci, q['index'])] = (q.get('evaluation') or {}).get('score') == 1
        if picks:
            conv = dict(dataset[ci])
            conv['qa'] = picks
            subset.append(conv)
    subset_path = ROOT / 'locomo_dsv4_repair_ab_subset.json'
    subset_path.write_text(json.dumps(subset, ensure_ascii=False))
    print('subset conversations:', len(subset), 'questions:', len(ref))

    original_plan = frozen_experiment()
    rules, _ = load_prompt_pack(PACK)
    options = {**original_plan['qa_options']['full_2'], **ablation_flags('none'),
               'QA_CAPTURE_CONTEXT': 'false', 'QA_GRAPH_EXPANSION_DEPTH': '2'}
    VARIANTS['probe_arm'] = {'prefix': GRAPH_PREFIX, 'qa': options}
    set_variant_environment('probe_arm')
    original_build = AnswerGenerator._build_answer_prompt
    def build(instance, question, context, modules):
        return enhanced_prompt(original_build(instance, question, context, modules), context, 'detail_time', **rules)
    out = ROOT / 'locomo_dsv4_repair_off_results.json'
    with judge_model_override('deepseek-flash'), apply_initial_recall_policy(
            'global_layer2', 20, defer_navigation=True, rerank_candidate_k=64,
            reranker_model=RERANKER, query_embedding_cache=str(QUERY_NPZ),
            query_embedding_model='BAAI/bge-m3'), \
            patch.object(AnswerGenerator, '_build_answer_prompt', build):
        result = test_qa(dataset_path=str(subset_path), model='deepseek-flash',
            parallel=1, all_conversations=True, strict_api_errors=False,
            output_file=str(out), resume=False)

    flip = 0
    for c in result['conversation_results']:
        ci = c['conversation_idx']
        for i, q in enumerate(c['result']['results'], start=1):
            # subset keeps original order per conversation; recover original index by question text
            pass
    # match by question text instead
    off = {}
    for c in result['conversation_results']:
        for q in c['result']['results']:
            off[q['question']] = (q.get('evaluation') or {}).get('score') == 1
    matched = 0; on_ok = off_ok = both = 0
    saved = lost = 0
    for (ci, idx), ok_on in ref.items():
        # find question text from dataset
        pass
    # rebuild ref with question text
    refq = {}
    for c in full['conversation_results']:
        for q in c['result']['results']:
            st = q.get('stats') or {}
            if st.get('expanded_nodes') or st.get('total_llm_calls') != 2:
                continue
            refq[q['question']] = (q.get('evaluation') or {}).get('score') == 1
    for question, on in refq.items():
        if question not in off: continue
        matched += 1
        o = off[question]
        on_ok += on; off_ok += o
        if on and not o: saved += 1
        if o and not on: lost += 1
    print(f'matched {matched}: repair-ON correct {on_ok} vs repair-OFF correct {off_ok}')
    print(f'repair救回 {saved} 题, 修翻 {lost} 题, 净 {(saved-lost):+d}')


if __name__ == '__main__':
    main()
