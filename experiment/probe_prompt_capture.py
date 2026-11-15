"""Regenerate the exact QA prompt of the 88.44% run (BGE64->20 + GPT-4.1-mini).

Replays the original launch config for one question and intercepts the first
fused answer call to dump the prompt, then aborts (no API cost).
"""
import json
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
ROOT = PROJECT / 'experiment/results/strategy_sweep_20261105'
CACHE_ROOT = ROOT / 'locomo_recursive_patterns_threshold30_20261109/cache'
RERANKER = '/data/users/zzy/.tmp/models/BAAI/bge-reranker-v2-m3'
PACK = PROJECT / 'experiment/prompt_versions/locomo_recursive_full_20261109/v2/prompt_pack.json'
DUMP = Path('/data/users/zzy/.tmp/prompt_88_sample.txt')


def main():
    dotenv = __import__('dotenv').dotenv_values('/data/users/zzy/RUC/.env')
    os.environ.update({
        'NEO4J_URI': 'neo4j://localhost:7687',
        'MAX_RETRIES': '10', 'API_TIMEOUT': '120', 'BASE_DELAY': '2',
        'FRAGMENT_MAX_LENGTH': '6000',
        'CACHE_DIR': str(CACHE_ROOT),
        'CUDA_VISIBLE_DEVICES': '0', 'RERANKER_DEVICE': 'cuda:0',
    })
    from experiment import run_locomo_fragment_access as runner
    runner.configure_recursive_layer_qa()
    from experiment.run_locomo_detail_grounding import (frozen_experiment, load_prompt_pack,
        enhanced_prompt)
    from experiment.run_locomo_ablation import VARIANTS, set_variant_environment
    from experiment.qa_recall_policy import apply_initial_recall_policy
    from experiment.qa_ablation_views import ablation_flags
    from experiment.test_qa import test_qa
    from core.search.answer import AnswerGenerator
    from unittest.mock import patch
    from core.infrastructure.llm import LLMClient

    original_plan = frozen_experiment()
    rules, _ = load_prompt_pack(PACK)
    options = {**original_plan['qa_options']['full_2'], **ablation_flags('none'),
               'QA_CAPTURE_CONTEXT': 'false', 'QA_GRAPH_EXPANSION_DEPTH': '2'}
    VARIANTS['prompt_probe'] = {'prefix': 'locomo_recursive_patterns_t30_20261109', 'qa': options}

    dataset = json.loads((PROJECT / 'locomo/data/locomo10.json').read_text())
    subset = [dict(dataset[0])]
    source_qa = [q for q in dataset[0]['qa'] if q.get('category') != 5]
    subset[0]['qa'] = source_qa[:1]
    subset_path = ROOT / 'prompt_probe_subset.json'
    subset_path.write_text(json.dumps(subset, ensure_ascii=False))

    original_build = AnswerGenerator._build_answer_prompt
    def build(instance, question, context, modules):
        return enhanced_prompt(original_build(instance, question, context, modules), context, 'detail_time', **rules)

    state = {'captured': False}
    original_call = LLMClient.call_llm
    def spy(self, prompt, model=None, provider=None, return_usage=False, call_type=None):
        if not state['captured']:
            state['captured'] = True
            DUMP.write_text(prompt)
            print(f'PROMPT_DUMPED call_type={call_type} chars={len(prompt)}')
            raise RuntimeError('prompt captured, abort by design')
        return original_call(self, prompt, model=model, provider=provider,
                             return_usage=return_usage, call_type=call_type)

    set_variant_environment('prompt_probe')
    # 必须在导入完毕后再覆盖：run_locomo_detail_grounding导入时会用.env重置os.environ
    os.environ['OPENAI_API_KEY'] = dotenv.get('EMBEDDING_API_KEY') or ''
    os.environ['OPENAI_BASE_URL'] = dotenv.get('EMBEDDING_BASE_URL') or ''
    with apply_initial_recall_policy('global_layer2', 20, defer_navigation=True,
            rerank_candidate_k=64, reranker_model=RERANKER), \
            patch.object(AnswerGenerator, '_build_answer_prompt', build), \
            patch.object(LLMClient, 'call_llm', spy):
        try:
            test_qa(dataset_path=str(subset_path), model='gpt-4.1-mini', parallel=1,
                all_conversations=True, strict_api_errors=False,
                output_file=str(ROOT / 'prompt_probe_out.json'), resume=False)
        except RuntimeError as e:
            print('aborted as designed:', str(e)[:60])
    print('dump exists:', DUMP.exists(), DUMP.stat().st_size if DUMP.exists() else 0)


if __name__ == '__main__':
    main()
