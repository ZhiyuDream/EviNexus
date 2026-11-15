"""
测试QA系统并统计token数量和时延

使用真实的QASystem.answer_question()流程，包括：
1. Initial recall（向量搜索，无LLM）
2. Answer generation（LLM调用，可能包含扩展）

统计内容：
- 问题的token数（tiktoken估算）
- 所有LLM调用的实际token数（从API响应获取）
- 各阶段的时延统计
- LLM Judge评估（使用gpt-4o-mini评估答案正确性）
"""

import sys
import os

# OpenBLAS 多线程与 Python ThreadPoolExecutor 交互有已知 native 崩溃问题
# (segfault / double free)，必须在 numpy 被导入之前限制为单线程
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import time
import tiktoken
import argparse
import re
import threading
from typing import Dict, Any, List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict
from contextlib import nullcontext

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from config import Config
from core.main import HAmem
from core.infrastructure.token_tracker import TokenTracker
from core.infrastructure.llm import LLMClient
from core.infrastructure import UsageLedger
from experiment.llm_judge import ACCURACY_PROMPT, extract_json, evaluate_answer_with_llm_judge

_initial_replays = {}
_initial_replay_lock = threading.Lock()


def initial_replay(namespace, index, question, gold):
    path = os.getenv('QA_REPLAY_INITIAL_FILE')
    if not path:
        return None
    with _initial_replay_lock:
        if path not in _initial_replays:
            with open(path, encoding='utf-8') as handle:
                data = json.load(handle)
            if data.get('status') != 'complete':
                raise ValueError('Initial recall capture is not complete')
            _initial_replays[path] = {(c['result']['namespace'], r['index']): r
                for c in data['conversation_results'] for r in c['result']['results']}
        row = _initial_replays[path][namespace, index]
    if row['question'] != question or row['expected_answer'] != gold:
        raise ValueError('Initial recall replay question/gold mismatch')
    return row['initial_state']

def load_locomo_dataset(file_path: str) -> List[Dict[str, Any]]:
    """加载locomo数据集"""
    print(f"📂 加载数据集: {file_path}")
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"✅ 加载完成，共 {len(data)} 个conversation")
    return data


def count_tokens(text: str, encoding) -> int:
    """使用tiktoken计算token数量"""
    return len(encoding.encode(text))


def resumable_questions(previous, questions, model, namespace):
    """Reuse scored answers only when the model, graph and exact QA match."""
    if not previous:
        return []
    if previous.get('model') != model or previous.get('namespace') != namespace:
        raise ValueError('Resume model or namespace does not match')
    previous_source_policy = previous.get('qa_options', {}).get('QA_AUTO_SOURCE_FRAGMENTS', 'true')
    if previous_source_policy != os.getenv('QA_AUTO_SOURCE_FRAGMENTS', 'false').lower():
        raise ValueError('Resume Fragment access policy changed; use a fresh output')
    previous_fragment_top_k = previous.get('qa_options', {}).get('QA_EXPANDED_FRAGMENT_TOP_K', '2')
    if previous_fragment_top_k != os.getenv('QA_EXPANDED_FRAGMENT_TOP_K', '0').lower():
        raise ValueError('Resume expanded Fragment policy changed; use a fresh output')
    previous_repair_policy = previous.get('qa_options', {}).get('QA_REPAIR_RETRIEVAL_PLAN', 'false')
    if previous_repair_policy != os.getenv('QA_REPAIR_RETRIEVAL_PLAN', 'true').lower():
        raise ValueError('Resume retrieval repair policy changed; use a fresh output')
    previous_recall_scale = previous.get('qa_options', {}).get('QA_INITIAL_RECALL_SCALE', '1')
    if float(previous_recall_scale) != float(os.getenv('QA_INITIAL_RECALL_SCALE', '1')):
        raise ValueError('Resume initial recall budget changed; use a fresh output')
    previous_depth = previous.get('qa_options', {}).get('QA_GRAPH_EXPANSION_DEPTH', '2')
    if int(previous_depth) != int(os.getenv('QA_GRAPH_EXPANSION_DEPTH', '2')):
        raise ValueError('Resume graph query depth changed; use a fresh output')
    for key, default in (('QA_GRAPH_EXPANSION_LIMIT', '50'), ('QA_EXPANDED_NODE_TOKEN_BUDGET', '0'),
                         ('QA_FRAGMENT_MAX_FRAGMENTS', '12')):
        if int(previous.get('qa_options', {}).get(key, default)) != int(os.getenv(key, default)):
            raise ValueError('Resume graph candidate/window policy changed; use a fresh output')
    if previous.get('qa_options', {}).get('QA_FRAGMENT_RANKER', 'weighted_terms') != os.getenv('QA_FRAGMENT_RANKER', 'weighted_terms').lower():
        raise ValueError('Resume Fragment ranker changed; use a fresh output')
    completed = {}
    for row in previous.get('results', []):
        index = row.get('index', 0)
        if not isinstance(index, int) or not 1 <= index <= len(questions):
            raise ValueError('Resume question index does not match')
        qa = questions[index - 1]
        gold = qa.get('answer')
        gold = str(gold) if gold is not None else ''
        if row.get('question') != qa['question'] or row.get('expected_answer') != gold:
            # Failed requests can lack expected_answer; they are rerun anyway.
            if row.get('evaluation'):
                raise ValueError('Resume question or gold answer does not match')
            continue
        evaluation = row.get('evaluation') or {}
        label = evaluation.get('label')
        if (not row.get('error') and label in ('CORRECT', 'WRONG') and
                evaluation.get('score') == int(label == 'CORRECT')):
            completed[index] = row
    return list(completed.values())


class TokenTrackingLLMClient(LLMClient):
    """支持token追踪的LLMClient包装器"""
    
    def __init__(self, config, token_tracker, default_provider="openai"):
        super().__init__(config)
        self.token_tracker = token_tracker
        self.default_provider = default_provider
        self._current_call_type = None
    
    def call_llm(self, prompt: str, model: str = None, provider: str = "openai", return_usage: bool = False, call_type: str = None):
        """
        调用LLM并记录token
        
        Args:
            call_type: 调用类型（用于统计分类）
        """
        # 如果没有指定provider，使用默认值
        if provider == "deepseek" and self.default_provider != "deepseek":
            provider = self.default_provider
        
        # 设置调用类型
        if call_type:
            self._current_call_type = call_type
        
        # 调用父类方法，强制返回usage
        result = super().call_llm(prompt, model, provider, return_usage=True, call_type=call_type)
        
        if isinstance(result, tuple):
            content, usage = result
            
            # 记录token使用情况
            if self.token_tracker and self._current_call_type:
                self.token_tracker.record_llm_call(
                    self._current_call_type,
                    usage,
                    provider=provider
                )
            
            # 如果调用者不需要usage，只返回content
            if not return_usage:
                return content
            else:
                return (content, usage)
        else:
            # 如果父类没有返回usage，返回空usage
            if return_usage:
                return (result, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
            return result


def patch_qa_system_call_types(qa_system):
    """
    为QA系统的LLM调用添加call_type标记
    
    我们需要修改QASystem的方法来传递call_type
    """
    original_try_answer = qa_system.answer_generator.try_answer
    original_generate = qa_system.answer_generator.generate
    
    def try_answer_with_tracking(question, context, selected_modules=None):
        """包装try_answer方法，添加call_type"""
        if hasattr(qa_system.llm_client, '_current_call_type'):
            # 只设置answer_generation的call_type
            if hasattr(qa_system.answer_generator, 'llm_client'):
                qa_system.answer_generator.llm_client._current_call_type = 'qa_answer_generation'
        return original_try_answer(question, context, selected_modules=selected_modules)
    
    def generate_with_tracking(question, context, selected_modules):
        """包装generate方法，添加call_type"""
        if hasattr(qa_system.llm_client, '_current_call_type'):
            qa_system.llm_client._current_call_type = 'qa_answer_generation'
            # 同时设置answer_generator的llm_client
            if hasattr(qa_system.answer_generator, 'llm_client'):
                qa_system.answer_generator.llm_client._current_call_type = 'qa_answer_generation'
        return original_generate(question, context, selected_modules)
    
    # 替换方法
    qa_system.answer_generator.try_answer = try_answer_with_tracking
    qa_system.answer_generator.generate = generate_with_tracking
    
    return qa_system


def process_single_qa(
    qa_pair: Dict[str, Any],
    qa_system,
    tracking_llm_client,
    encoding,
    index: int,
    total: int,
    submitted_at=None
) -> Dict[str, Any]:
    """
    处理单个QA对（用于并行处理）
    """
    question = qa_pair.get("question", "")
    expected_answer = qa_pair.get("answer", "")
    category = qa_pair.get("category", None)
    
    # 确保expected_answer是字符串类型
    if expected_answer is not None:
        if not isinstance(expected_answer, str):
            expected_answer = str(expected_answer)
    else:
        expected_answer = ""
    
    # 计算问题的token数
    question_tokens = count_tokens(question, encoding)
    
    # 记录开始时间
    start_time = time.time()
    service_started = time.perf_counter()
    ledger = getattr(tracking_llm_client.config, 'usage_ledger', None)
    usage_before = ledger.snapshot_for_thread() if ledger is not None else None
    strict = tracking_llm_client.config.strict_api_errors
    thread_id = threading.get_ident()
    clients = [tracking_llm_client, qa_system.cache.embedding_manager] if strict else []
    def failures_in_thread():
        return sum(1 for client in clients if client is not None
                   for detail in client.request_stats.failure_details()
                   if detail.get('thread_id') == thread_id)
    failures_before = failures_in_thread()
    
    try:
        # 调用QA系统
        replay = initial_replay(getattr(qa_system, 'namespace', ''), index, question, expected_answer)
        answer_result = qa_system.answer_question(question, **({'initial_state': replay} if replay else {}))
        if strict and failures_in_thread() > failures_before:
            raise RuntimeError("QA API call failed in this question; no valid score")
        
        # 记录结束时间
        end_time = time.time()
        elapsed_time = end_time - start_time
        qa_seconds = time.perf_counter() - service_started
        
        answer = answer_result.get('answer', 'N/A')
        reason = answer_result.get('reason', 'N/A')
        stats = answer_result.get('stats', {})
        
        # LLM Judge评估（如果有期望答案）
        evaluation_result = None
        judge_started = time.perf_counter()
        if expected_answer:
            evaluation_result = evaluate_answer_with_llm_judge(
                question=question,
                gold_answer=expected_answer,
                generated_answer=answer,
                llm_client=tracking_llm_client,
                model="gpt-4o-mini",
                raise_on_error=strict,
            )
        
        finished = time.perf_counter()
        usage_after = ledger.snapshot_for_thread() if ledger is not None else None
        question_usage = None
        if usage_after is not None:
            question_usage = {'scope': 'Current question worker, including QA/Judge/embedding and returned retry usage'}
            for group in ('by_model', 'by_operation'):
                question_usage[group] = {name: {key: value - usage_before.get(group, {}).get(name, {}).get(key, 0)
                    for key, value in row.items()} for name, row in usage_after[group].items()}
                question_usage[group] = {name: row for name, row in question_usage[group].items() if row['calls']}
            question_usage['total'] = {key: value - usage_before['total'].get(key, 0)
                                      for key, value in usage_after['total'].items()}
        return {
            'index': index,
            'question': question,
            'question_tokens': question_tokens,
            'answer': answer,
            'expected_answer': expected_answer,
            'category': category,
            'reason': reason,
            'elapsed_time': elapsed_time,
            'timing': {'qa_seconds': qa_seconds, 'judge_seconds': finished - judge_started,
                'qa_and_judge_seconds': finished - service_started,
                'queue_wait_seconds': max(0, service_started - submitted_at) if submitted_at is not None else 0,
                'submission_to_scored_seconds': finished - (submitted_at if submitted_at is not None else service_started)},
            'question_usage': question_usage,
            'stats': stats,
            'evaluation': evaluation_result,
            **({'replay_context': answer_result['replay_context']}
               if 'replay_context' in answer_result else {}),
            **({'initial_state': answer_result['initial_state']} if 'initial_state' in answer_result else {}),
            **({'coverage': answer_result['coverage']} if 'coverage' in answer_result else {}),
            **({'retrieval': answer_result['retrieval']} if 'retrieval' in answer_result else {})
        }
        
    except Exception as e:
        import traceback
        error_msg = str(e)
        traceback.print_exc()
        return {
            'index': index,
            'question': question,
            'question_tokens': question_tokens,
            'category': category,
            'error': error_msg,
            'elapsed_time': time.time() - start_time
        }


def test_qa(
    conversation_idx: Optional[int] = None,
    question_idx: Optional[int] = None,
    dataset_path: str = None,
    model: str = None,
    namespace: str = None,
    parallel: int = 50,
    all_conversations: bool = False,
    strict_api_errors: bool = False,
    output_file: str = None,
    resume: bool = False,
    _shared_executor=None,
):
    """
    测试QA系统并统计token和时延
    
    Args:
        conversation_idx: conversation索引（从0开始），如果all_conversations=True则忽略
        question_idx: 问题索引（如果为None，测试所有问题）
        dataset_path: 数据集路径
        model: LLM模型名称，如 gpt-4o-mini, deepseek-chat 等（如果未指定，使用Config中的默认值）
        namespace: 命名空间（如果为None，使用默认值）
        parallel: 并行处理数量
        all_conversations: 是否测试所有conversation（如果为True，会测试所有conversation的QA）
    """
    if dataset_path is None:
        # 默认路径（相对于项目根目录）
        dataset_path = os.path.join(
            project_root,
            "locomo", "data", "locomo10.json"
        )
    
    # 检查文件是否存在
    if not os.path.exists(dataset_path):
        print(f"❌ 错误: 数据集文件不存在: {dataset_path}")
        print(f"   请使用 --dataset 参数指定正确的数据集路径")
        return None
    
    # 加载数据集
    dataset = load_locomo_dataset(dataset_path)
    
    # 如果测试所有conversation
    if all_conversations:
        from core.infrastructure.llm import is_reasoning_model
        print(f"\n🔄 测试所有conversation的QA（共 {len(dataset)} 个conversation）...")
        all_conversation_results = []
        previous_conversations = {}
        if resume and output_file and os.path.exists(output_file):
            with open(output_file, encoding='utf-8') as f:
                previous = json.load(f)
            if previous.get('model') != (model or Config().llm_model):
                raise ValueError('Resume QA model does not match')
            previous_conversations = {
                row['conversation_idx']: row['result']
                for row in previous.get('conversation_results', [])}
        
        def run_conversation(conv_idx, shared_executor):
            print(f"\n{'='*70}")
            print(f"📊 处理 Conversation {conv_idx}/{len(dataset)-1}")
            print(f"{'='*70}")
            
            conversation_output = None
            if output_file:
                from experiment.run_longmemeval import atomic_json
                checkpoint_dir = os.path.splitext(output_file)[0] + '_conversations'
                conversation_output = os.path.join(checkpoint_dir, f'conv_{conv_idx}.json')
                if resume and not os.path.exists(conversation_output) and conv_idx in previous_conversations:
                    atomic_json(conversation_output, previous_conversations[conv_idx])
            # 递归调用test_qa处理单个conversation
            return test_qa(
                conversation_idx=conv_idx,
                question_idx=question_idx,
                dataset_path=dataset_path,
                model=model,
                namespace=None,  # 使用默认namespace
                parallel=parallel,
                all_conversations=False,  # 避免无限递归
                strict_api_errors=strict_api_errors,
                output_file=conversation_output,
                resume=resume,
                _shared_executor=shared_executor,
            )

        # All namespaces share one question pool; slow tails in one graph do
        # not prevent other graphs from filling the same 50 worker slots.
        with ThreadPoolExecutor(max_workers=parallel) as shared_executor, \
                ThreadPoolExecutor(max_workers=min(len(dataset), parallel)) as controllers:
            conversations = {controllers.submit(run_conversation, conv_idx, shared_executor): conv_idx
                             for conv_idx in range(len(dataset))}
            for future in as_completed(conversations):
                conv_idx = conversations[future]
                result = future.result()
                if result:
                    all_conversation_results.append({'conversation_idx': conv_idx, 'result': result})
                    all_conversation_results.sort(key=lambda row: row['conversation_idx'])
                    if output_file:
                        from experiment.run_longmemeval import atomic_json
                        partial_results = [row for conversation in all_conversation_results
                                           for row in conversation['result']['results']]
                        evaluated = [row for row in partial_results if row.get('evaluation')]
                        atomic_json(output_file, {
                            'status': 'running', 'model': model or Config().llm_model,
                            'judge_model': 'gpt-4o-mini', 'parallel': parallel,
                            'completed_conversations': len(all_conversation_results),
                            'total_conversations': len(dataset),
                            'partial_summary': {'questions': len(partial_results), 'scored': len(evaluated),
                                'correct': sum(row['evaluation']['score'] == 1 for row in evaluated)},
                            'conversation_results': all_conversation_results})
        
        # 汇总所有conversation的结果
        print(f"\n{'='*70}")
        print(f"📊 所有Conversation汇总统计")
        print(f"{'='*70}")
        
        total_questions = 0
        total_correct = 0
        total_evaluated = 0
        category_stats_all = defaultdict(lambda: {'total': 0, 'correct': 0})
        
        for conv_result in all_conversation_results:
            conv_idx = conv_result['conversation_idx']
            results = conv_result['result'].get('results', [])
            
            evaluated_results = [r for r in results if r.get('evaluation') is not None]
            correct_count = sum(1 for r in evaluated_results if r['evaluation'].get('score', 0) == 1)
            
            total_questions += len(results)
            total_evaluated += len(evaluated_results)
            total_correct += correct_count
            
            # 按类别统计
            for result in evaluated_results:
                category = result.get('category')
                if category is not None:
                    category_stats_all[category]['total'] += 1
                    if result['evaluation'].get('score', 0) == 1:
                        category_stats_all[category]['correct'] += 1
        
        overall_accuracy = total_correct / total_evaluated if total_evaluated > 0 else 0.0
        
        print(f"  - 总问题数: {total_questions}")
        print(f"  - 评估问题数: {total_evaluated}")
        print(f"  - 正确答案数: {total_correct}")
        print(f"  - 总体准确率: {overall_accuracy:.4f} ({total_correct}/{total_evaluated})")
        
        if category_stats_all:
            print(f"\n📊 所有Conversation按类别统计:")
            print(f"  {'类别':<10} {'正确数':<10} {'总数':<10} {'准确率':<10}")
            print(f"  {'-'*40}")
            for category in sorted(category_stats_all.keys()):
                stats = category_stats_all[category]
                accuracy = stats['correct'] / stats['total'] if stats['total'] > 0 else 0.0
                print(f"  {category:<10} {stats['correct']:<10} {stats['total']:<10} {accuracy:.4f}")
        
        # 准备返回结果
        result_data = {
            'all_conversations': True,
            'status': 'complete' if total_evaluated == total_questions else 'complete_with_errors',
            'model': model or Config().llm_model,
            'judge_model': 'gpt-4o-mini',
            'parallel': parallel,
            'reasoning_effort': (Config().reasoning_effort or 'medium') if is_reasoning_model(model or Config().llm_model) else None,
            'max_completion_tokens': Config().reasoning_max_tokens if is_reasoning_model(model or Config().llm_model) else None,
            'overall_summary': {
                'total_questions': total_questions,
                'total_evaluated': total_evaluated,
                'total_correct': total_correct,
                'overall_accuracy': overall_accuracy,
                'accuracy_all_selected': total_correct / total_questions if total_questions else 0,
                'errors': total_questions - total_evaluated,
                'exceeds_80_percent': total_evaluated == total_questions and overall_accuracy > 0.8,
                'category_stats': dict(category_stats_all)
            },
            'conversation_results': all_conversation_results
        }
        
        # 保存结果到JSON文件
        output_dir = os.path.join(project_root, "experiment", "results")
        os.makedirs(output_dir, exist_ok=True)
        output_file = output_file or os.path.join(output_dir, f"qa_evaluation_all_conversations_{int(time.time())}.json")
        
        try:
            from experiment.run_longmemeval import atomic_json
            atomic_json(output_file, result_data)
            print(f"\n💾 评估结果已保存到: {output_file}")
        except Exception as e:
            print(f"⚠️  保存结果失败: {e}")
        
        return result_data
    
    # 单个conversation的处理逻辑
    if conversation_idx is None:
        print(f"❌ 错误: 必须指定conversation_idx或使用--all-conversations选项")
        return None
    
    if conversation_idx >= len(dataset):
        print(f"❌ 错误: conversation索引 {conversation_idx} 超出范围（共 {len(dataset)} 个conversation）")
        return None
    
    # 获取conversation和QA对
    conversation_data = dataset[conversation_idx]
    qa_pairs = conversation_data.get("qa", [])
    
    if not qa_pairs:
        print(f"❌ 错误: conversation {conversation_idx} 没有QA对")
        return None
    
    # 过滤掉 category=5 的问题
    filtered_qa_pairs = [qa for qa in qa_pairs if qa.get("category") != 5]
    selected_categories = {
        value.strip() for value in os.getenv('LOCOMO_QA_CATEGORIES', '').split(',') if value.strip()
    }
    if selected_categories:
        filtered_qa_pairs = [qa for qa in filtered_qa_pairs
                             if str(qa.get('category')) in selected_categories]
    filtered_count = len(qa_pairs) - len(filtered_qa_pairs)
    if filtered_count > 0:
        print(f"ℹ️  过滤掉 {filtered_count} 个 category=5 的问题")
    
    # 确定要测试的问题
    if question_idx is not None:
        if question_idx >= len(filtered_qa_pairs):
            print(f"❌ 错误: 问题索引 {question_idx} 超出范围（共 {len(filtered_qa_pairs)} 个问题，已过滤category=5）")
            return None
        test_questions = [filtered_qa_pairs[question_idx]]
    else:
        test_questions = filtered_qa_pairs
    
    # 确定namespace（与构建记忆时保持一致）
    if namespace is None:
        namespace_prefix = os.getenv('LOCOMO_NAMESPACE_PREFIX', 'locomo_conv')
        namespace = f"{namespace_prefix}_{conversation_idx}"
    
    print(f"\n📊 QA测试配置:")
    print(f"  - Conversation索引: {conversation_idx}")
    print(f"  - 问题数量: {len(test_questions)}")
    print(f"  - Namespace: {namespace}")
    print(f"  - 数据集路径: {dataset_path}")
    
    # 初始化tiktoken编码器
    encoding = tiktoken.get_encoding("cl100k_base")
    
    # 创建token追踪器
    token_tracker = TokenTracker()
    
    # 初始化Config
    config = Config()
    config.usage_ledger = UsageLedger()
    config.strict_api_errors = strict_api_errors
    if strict_api_errors:
        config.content_filter_retries = 3
    
    # 如果指定了模型，设置模型
    if model:
        config.set_llm_model(model)
        print(f"  - 使用模型: {model}")
    else:
        actual_model = config.llm_model
        print(f"  - 使用模型: {actual_model} (来自配置)")
    
    # 初始化HAmem
    # QA initializes its own components below; no MemoryBuilder is needed.
    
    # 获取QA系统并打补丁
    from core.infrastructure import UnifiedCache, EmbeddingManager
    from core.infrastructure.neo4j_client import Neo4jClient
    
    # 创建必要的组件
    embedding_manager = EmbeddingManager(config)
    cache = UnifiedCache(
        cache_dir=config.cache_dir,
        namespace=namespace,
        embedding_manager=embedding_manager
    )
    ablation_view = cache.configure_qa_ablation(
        disable_support_edges=config.qa_disable_support_edges,
        max_layer=config.qa_max_layer,
        disable_fragments=config.qa_disable_fragments,
    )
    from experiment.run_longmemeval import qa_options
    evaluated_qa_options = qa_options()
    initial_memory_vectors = cache.faiss_index.ntotal if cache.faiss_index is not None else 0
    if strict_api_errors and (cache.faiss_index is None or not cache.embeddings or
                              cache.faiss_index.ntotal != len(cache.embeddings)):
        raise RuntimeError(f"Invalid cache for {namespace}")
    
    # 获取provider（从config中获取）
    llm_provider = config.llm_provider
    
    # 创建支持token追踪的LLMClient
    tracking_llm_client = TokenTrackingLLMClient(config, token_tracker, default_provider=llm_provider)
    
    # 手动创建QA系统（模仿create_qa_system的逻辑）
    from core.search.qa_system import QASystem
    
    use_hybrid_search = config.use_hybrid_search and config.use_neo4j
    neo4j_client = None
    if use_hybrid_search:
        try:
            neo4j_client = Neo4jClient(
                uri=config.neo4j_uri,
                username=config.neo4j_username,
                password=config.neo4j_password,
                database=config.neo4j_database
            )
            if not neo4j_client.connect():
                print("⚠️  Neo4j connection failed, falling back to standard search")
                use_hybrid_search = False
                neo4j_client = None
            else:
                print("✅ Neo4j connected, using hybrid search mode")
        except Exception as e:
            print(f"⚠️  Failed to initialize Neo4j: {e}, falling back to standard search")
            use_hybrid_search = False
            neo4j_client = None
    
    # 创建QA系统（使用支持token追踪的LLMClient）
    qa_system = QASystem(
        cache=cache,
        storage=None,  # QA系统可能不需要storage（使用Neo4j）
        llm_client=tracking_llm_client,
        namespace=namespace,
        max_hops=2,
        use_hybrid_search=use_hybrid_search,
        neo4j_client=neo4j_client,
        default_provider=llm_provider
    )
    if qa_system.answer_generator.fragment_view == 'blocks':
        participants = conversation_data.get('conversation', {})
        qa_system.answer_generator.conversation_speakers = {
            'user': participants.get('speaker_a', 'Person A'),
            'assistant': participants.get('speaker_b', 'Person B')}
    
    # 确保所有子模块都使用支持token追踪的LLMClient
    if hasattr(qa_system, 'router'):
        qa_system.router.llm_client = tracking_llm_client
    if hasattr(qa_system, 'answer_generator'):
        qa_system.answer_generator.llm_client = tracking_llm_client
    
    # 打补丁：添加call_type追踪
    qa_system = patch_qa_system_call_types(qa_system)
    
    print(f"\n🔄 开始QA测试（并行数: {parallel}）...")
    
    all_results = []
    previous_usage = None
    previous_request_stats = {}
    usage_complete = True
    usage_restored = False
    if resume and output_file and os.path.exists(output_file):
        with open(output_file, encoding='utf-8') as f:
            previous = json.load(f)
        all_results = resumable_questions(previous, test_questions, model or config.llm_model, namespace)
        previous_usage = previous.get('usage_stats')
        if previous_usage:
            config.usage_ledger.restore_snapshot(previous_usage)
            tracking_llm_client.restore_response_metadata(previous.get('model_response_metadata', {}))
            previous_request_stats = previous.get('request_stats', {})
            usage_restored = True
        usage_complete = previous.get('usage_complete', bool(previous_usage) or not previous.get('results'))
    completed_indices = {row['index'] for row in all_results}
    print(f"  - 复用已评分答案: {len(all_results)}；待处理: {len(test_questions) - len(all_results)}")
    total_qa_time = sum(row.get('elapsed_time', 0) for row in all_results)
    start_total_time = time.time()
    
    # 并行处理QA对
    with (nullcontext(_shared_executor) if _shared_executor is not None
          else ThreadPoolExecutor(max_workers=parallel)) as executor:
        # 提交所有任务
        future_to_qa = {
            executor.submit(
                process_single_qa,
                qa_pair,
                qa_system,
                tracking_llm_client,
                encoding,
                i + 1,
                len(test_questions),
                submitted_at=time.perf_counter()
            ): (i, qa_pair) for i, qa_pair in enumerate(test_questions) if i + 1 not in completed_indices
        }
        
        # 收集结果
        completed = len(all_results)
        for future in as_completed(future_to_qa):
            completed += 1
            result = future.result()
            all_results.append(result)
            if output_file:
                from experiment.run_longmemeval import atomic_json
                atomic_json(output_file, {
                    'status': 'running', 'conversation_idx': conversation_idx,
                    'namespace': namespace, 'model': model or config.llm_model,
                    'qa_options': evaluated_qa_options,
                    'usage_complete': False,
                    'total_questions': len(test_questions),
                    'results': sorted(all_results, key=lambda row: row['index'])})
            
            # 显示进度
            i = result.get('index', completed)
            question = result.get('question', '')
            elapsed = result.get('elapsed_time', 0)
            total_qa_time += elapsed
            
            print(f"[{completed}/{len(test_questions)}] 问题 {i}: {question[:60]}... (耗时: {elapsed:.2f}s)")
            
            if result.get('evaluation'):
                label = result['evaluation'].get("label", "WRONG")
                score = result['evaluation'].get("score", 0)
                print(f"  → 评估: {label} (得分: {score})")
    
    # 按index排序结果
    all_results.sort(key=lambda x: x.get('index', 0))
    
    total_wall_time = time.time() - start_total_time
    
    # 显示总体统计
    print(f"\n{'='*70}")
    print(f"📊 总体统计")
    print(f"{'='*70}")
    print(f"  - 测试问题数: {len(test_questions)}")
    print(f"  - 总CPU时间: {total_qa_time:.2f} 秒")
    print(f"  - 总墙钟时间: {total_wall_time:.2f} 秒")
    if len(test_questions) > 0:
        print(f"  - 平均CPU时间: {total_qa_time/len(test_questions):.2f} 秒/问题")
        print(f"  - 平均墙钟时间: {total_wall_time/len(test_questions):.2f} 秒/问题")
        print(f"  - 加速比: {total_qa_time/total_wall_time:.2f}x")
    
    # 显示LLM Judge评估统计（总体）
    evaluated_results = [r for r in all_results if r.get('evaluation') is not None]
    if evaluated_results:
        correct_count = sum(1 for r in evaluated_results if r['evaluation'].get('score', 0) == 1)
        total_evaluated = len(evaluated_results)
        conversation_accuracy = correct_count / total_evaluated if total_evaluated > 0 else 0.0
        
        print(f"\n📊 LLM Judge评估统计（总体）:")
        print(f"  - 评估问题数: {total_evaluated}")
        print(f"  - 正确答案数: {correct_count}")
        print(f"  - 准确率: {conversation_accuracy:.4f} ({correct_count}/{total_evaluated})")
    
    # 按类别统计正确率
    category_stats = defaultdict(lambda: {'total': 0, 'correct': 0})
    for result in evaluated_results:
        category = result.get('category')
        if category is not None:
            category_stats[category]['total'] += 1
            if result['evaluation'].get('score', 0) == 1:
                category_stats[category]['correct'] += 1
    
    if category_stats:
        print(f"\n📊 LLM Judge评估统计（按类别）:")
        print(f"  {'类别':<10} {'正确数':<10} {'总数':<10} {'准确率':<10}")
        print(f"  {'-'*40}")
        for category in sorted(category_stats.keys()):
            stats = category_stats[category]
            accuracy = stats['correct'] / stats['total'] if stats['total'] > 0 else 0.0
            print(f"  {category:<10} {stats['correct']:<10} {stats['total']:<10} {accuracy:.4f}")
    
    # 显示详细token统计
    print(f"\n📊 Token统计（实际API调用）:")
    print(f"  {'='*70}")
    
    # 计算问题的总token数
    total_question_tokens = sum(r.get('question_tokens', 0) for r in all_results)
    print(f"  1. 问题内容总计: {total_question_tokens:,} tokens (tiktoken估算)")
    print(f"  {'='*70}")
    
    # 获取token统计
    token_stats = token_tracker.get_stats()
    
    if token_stats:
        total_llm_tokens = 0
        for call_type, stats in token_stats.items():
            if call_type == "by_provider":
                continue
            prompt_tokens = stats.get("prompt_tokens", 0)
            completion_tokens = stats.get("completion_tokens", 0)
            total_tokens = stats.get("total_tokens", 0)
            calls = stats.get("calls", 0)
            total_llm_tokens += total_tokens
            
            print(f"  2. {call_type.replace('_', ' ').title()}:")
            print(f"     - Prompt tokens: {prompt_tokens:,}")
            print(f"     - Completion tokens: {completion_tokens:,}")
            print(f"     - Total tokens: {total_tokens:,}")
            print(f"     - LLM调用次数: {calls}")
            
            # 显示按提供商分类的统计
            by_provider = stats.get("by_provider", {})
            if by_provider:
                for provider, provider_stats in by_provider.items():
                    print(f"       * {provider}: {provider_stats.get('total_tokens', 0):,} tokens ({provider_stats.get('calls', 0)} calls)")
        
        print(f"  {'='*70}")
        print(f"  📊 LLM调用总计: {total_llm_tokens:,} tokens")
        print(f"  📊 总计（问题+LLM）: {total_question_tokens + total_llm_tokens:,} tokens")
        print(f"  {'='*70}")
    else:
        print(f"  ⚠️  未获取到token统计信息")
    
    # 准备返回结果
    result_data = {
        'conversation_idx': conversation_idx,
        'namespace': namespace,
        'model': model or config.llm_model,
        'total_questions': len(test_questions),
        'total_time': total_qa_time,
        'total_wall_time': total_wall_time,
        'parallel': parallel,
        'results': all_results,
        'token_stats': token_stats,
        'usage_stats': config.usage_ledger.snapshot(),
        'usage_complete': usage_complete,
        'usage_restored_from_previous': usage_restored,
        'legacy_token_tracker_scope': 'current_process_only' if usage_restored else 'full_run',
        'model_response_metadata': tracking_llm_client.response_metadata_snapshot(),
        'request_stats': {
            'llm': tracking_llm_client.request_stats.snapshot(),
            'embedding': embedding_manager.request_stats.snapshot(),
        },
        'query_index_stats': {'initial_memory_vectors': initial_memory_vectors,
            'final_memory_vectors': cache.faiss_index.ntotal if cache.faiss_index is not None else 0,
            'memoized_queries': len(cache._query_embedding_cache)},
        'ablation_view': ablation_view,
        'qa_options': evaluated_qa_options,
        'qa_disable_support_edges': config.qa_disable_support_edges,
        'qa_max_layer': config.qa_max_layer,
        'qa_disable_fragments': config.qa_disable_fragments,
        'qa_disable_expansion': config.qa_disable_expansion,
        'evaluation_summary': {
            'total_evaluated': len(evaluated_results),
            'correct_count': correct_count if evaluated_results else 0,
            'accuracy': conversation_accuracy if evaluated_results else 0.0,
            'category_stats': dict(category_stats) if category_stats else {}
        }
    }
    for kind, current in result_data['request_stats'].items():
        prior = previous_request_stats.get(kind, {})
        result_data['request_stats'][kind] = {key: current.get(key, 0) + prior.get(key, 0)
                                            for key in current.keys() | prior.keys()}
    
    # 保存结果到JSON文件
    output_dir = os.path.join(project_root, "experiment", "results")
    os.makedirs(output_dir, exist_ok=True)
    output_file = output_file or os.path.join(output_dir, f"qa_evaluation_conv_{conversation_idx}_{int(time.time())}.json")
    
    try:
        from experiment.run_longmemeval import atomic_json
        atomic_json(output_file, result_data)
        print(f"\n💾 评估结果已保存到: {output_file}")
    except Exception as e:
        print(f"⚠️  保存结果失败: {e}")
    
    return result_data


def main():
    parser = argparse.ArgumentParser(
        description="测试QA系统并统计token数量和时延",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 测试单个conversation的所有问题（使用默认模型）
  python test_qa.py 1
  
  # 测试指定问题，使用指定模型
  python test_qa.py 1 --question-idx 0 --model gpt-4o-mini
  
  # 测试所有conversation的QA
  python test_qa.py --all-conversations --model gpt-4o-mini
  
  # 指定数据集路径和模型
  python test_qa.py 1 --dataset /path/to/locomo10.json --model deepseek-chat
  
  # 指定namespace
  python test_qa.py 1 --namespace custom_namespace
  
  # 测试所有conversation，指定并行数
  python test_qa.py --all-conversations --parallel 30
        """
    )
    
    parser.add_argument(
        "conversation_idx",
        type=int,
        nargs='?',
        default=None,
        help="conversation索引（从0开始），如果使用--all-conversations则不需要指定"
    )
    
    parser.add_argument(
        "--question-idx", "-q",
        type=int,
        default=None,
        help="问题索引（如果未指定，测试所有问题）"
    )
    
    parser.add_argument(
        "--dataset", "-d",
        type=str,
        default=None,
        help="数据集路径（默认: <project_root>/locomo/data/locomo10.json）"
    )
    
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=None,
        help="LLM模型名称，如 gpt-4o-mini, deepseek-chat 等（如果未指定，使用Config中的默认值）"
    )
    
    parser.add_argument(
        "--namespace", "-n",
        type=str,
        default=None,
        help="命名空间（默认: locomo_conv_<conversation_idx>）"
    )
    
    parser.add_argument(
        "--parallel", "-p",
        type=int,
        default=50,
        help="并行处理数量（默认: 50）"
    )
    
    parser.add_argument(
        "--all-conversations", "-a",
        action="store_true",
        help="测试所有conversation的QA（如果指定此选项，不需要指定conversation_idx）"
    )
    parser.add_argument("--strict-api-errors", action="store_true", help="record API failures as errors rather than WRONG scores")
    parser.add_argument("--out", help="final result JSON path")
    parser.add_argument("--resume", action="store_true", help="reuse scored answers and rerun missing or failed requests")
    
    args = parser.parse_args()
    if args.resume and not args.out:
        parser.error('--resume requires --out')
    
    # 验证参数
    if not args.all_conversations and args.conversation_idx is None:
        parser.error("必须指定conversation_idx或使用--all-conversations选项")
    
    if args.all_conversations and args.conversation_idx is not None:
        print("⚠️  警告: 指定了--all-conversations，将忽略conversation_idx参数")
    
    test_qa(
        conversation_idx=args.conversation_idx,
        question_idx=args.question_idx,
        dataset_path=args.dataset,
        model=args.model,
        namespace=args.namespace,
        parallel=args.parallel,
        all_conversations=args.all_conversations,
        strict_api_errors=args.strict_api_errors,
        output_file=args.out,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()

