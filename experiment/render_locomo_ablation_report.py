"""Render the verified LOCOMO ablation summary as a compact Markdown report."""

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiment.run_longmemeval import atomic_json
from experiment.analyze_locomo_ablation import analyze_fragment_hub
from experiment.render_all_locomo_results import fragment_hub_report_lines, context_replay_report_lines, strategy_sweep_report_lines, strategy_outcome_lines


ROOT = Path(__file__).resolve().parent.parent / 'experiment/results/locomo_ablations'
VARIANT_ORDER = [
    'event_grounded_H', 'event_grounded_E', 'fragment', 'no_integration',
    'fragment_no_support', 'no_integration_single_layer',
]
LABELS = {
    'event_grounded_H': 'Event-grounded H（历史）',
    'event_grounded_E': 'Event-grounded E（历史）',
    'fragment': 'Fragment-based abstraction',
    'no_integration': 'No supplement/link integration',
    'fragment_no_support': 'Fragment，去摘要证据边',
    'no_integration_single_layer': 'No integration，仅 Layer≤3',
    'event_grounded_current': 'Event-grounded 当前基线',
    'event_merge': 'EVENT update/merge',
}


def pct(value):
    return 'N/A' if value is None else f'{100 * value:.2f}%'


def num(value, digits=3):
    return 'N/A' if value is None else f'{value:,.{digits}f}'


def integer(value):
    return 'N/A' if value is None else f'{value:,}'


def build_report(summary, audit, hub_analysis=None):
    lines = [
        '# LOCOMO 抽象与整合消融实验',
        '',
        '## 实验口径',
        '',
        '- 数据：LOCOMO 10 个 conversation，过滤 category=5，共 1,540 题。',
        '- 构建与 QA：gpt-4.1-mini；judge：gpt-4o-mini；embedding：text-embedding-3-small。',
        '- Fragment 版保留 Layer1/2 和 Layer3 触发阈值，只将 Layer3 的证据输入改为原始 fragment。',
        '- 去整合版保留事件抽取，但隐藏历史节点并禁止 update/link；当前代码的事件本身从不 update/merge，因此错误合并统计针对实际发生 supplement 的实体。',
        '- 去支持边和单层版本均在同一图的内存视图上运行，不重建、不改写原 cache。证据边仅指摘要到更低层的 CONTAINS，摘要内部组织边保留。',
        '- 在线延迟不含 judge；全量准确率运行与并发延迟基准分开。历史 H/E 直接复用既有结果，未重跑。',
        '',
        '## 准确率与在线延迟',
        '',
        '| 版本 | 总准确率 | Multi-hop (282) | Temporal (321) | Open-domain (96) | Single-hop (841) | P50 / P95 秒 | 并发 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for name in VARIANT_ORDER:
        qa = summary['variants'].get(name, {}).get('qa')
        if not qa:
            continue
        cats = qa['category_stats']
        latency = qa['latency_seconds']
        lines.append(
            f"| {LABELS[name]} | **{pct(qa['accuracy'])}** ({qa['correct']}/{qa['scored']}) | "
            f"{pct(cats.get('1', {}).get('accuracy'))} | {pct(cats.get('2', {}).get('accuracy'))} | "
            f"{pct(cats.get('3', {}).get('accuracy'))} | {pct(cats.get('4', {}).get('accuracy'))} | "
            f"{num(latency['p50'], 2)} / {num(latency['p95'], 2)} | {qa['parallel'] or 'N/A'} |")

    for name in ('fragment_no_support', 'no_integration_single_layer'):
        qa = summary['variants'].get(name, {}).get('qa')
        if qa:
            view = qa['ablation_view']
            lines.extend(['', f"{LABELS[name]}：内存视图实际移除 {view['removed_nodes']} 个节点、{view['removed_edges']} 条边；原图未改写。"])

    lines.extend([
        '',
        '注意：历史 H/E 包含旧版构建代码；新构建包含有界实体列表、重试等后续修复，因此历史对比是参考而非严格同代码 A/B。去支持边和单层实验是同图严格控制。',
        '',
        '## 记忆构建与更新成本',
        '',
        '| 版本 | 完成 | 平均构建分钟/conv | LLM 输入 / 输出 tokens | LLM 调用 | Embedding tokens / 调用 | 标准价成本 | 每 fragment 更新秒数 / 成本 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for name in ('fragment', 'no_integration'):
        build = summary['variants'].get(name, {}).get('build')
        if not build:
            continue
        operations = build['usage']['by_operation']
        llm_rows = [row for operation, row in operations.items() if operation != 'embedding']
        llm_input = sum(row['input_tokens'] for row in llm_rows)
        llm_output = sum(row['output_tokens'] for row in llm_rows)
        embedding = operations.get('embedding', {'input_tokens': 0, 'calls': 0})
        update = build['update_cost']
        lines.append(
            f"| {LABELS[name]} | {build['completed_conversations']}/10 | "
            f"{num(build['wall_time_seconds_mean_per_conversation'] / 60, 2)} | "
            f"{integer(llm_input)} / {integer(llm_output)} | {integer(build['llm_calls'])} | "
            f"{integer(embedding['input_tokens'])} / {integer(embedding['calls'])} | "
            f"${num(build['cost_usd'], 4)} | {num(update['seconds_per_fragment'], 2)}s / ${num(update['usd_per_fragment'], 5)} |")

    lines.extend([
        '',
        '构建耗时是 conversation 平均值；并行构建不能将各 conversation 耗时直接相加作为墙钟时间。每 fragment 更新成本包含该 fragment 的抽取、时间换算、抽象、embedding 和 Neo4j 写入，是增量更新口径。',
        '',
        '历史 H 的构建总 LLM tokens 记录为 1,862,594，但旧脚本未完整记录输入/输出拆分、时间换算调用和 embedding，故不伪造完整成本。历史 E 的 conv0 构建日志也不完整。',
        '',
        '## 单题在线调用与成本（不含 judge）',
        '',
        '| 版本 | LLM 输入 tokens/题 | LLM 输出 tokens/题 | LLM 调用/题 | Embedding 调用/题 | 在线成本/题 |',
        '|---|---:|---:|---:|---:|---:|',
    ])
    for name in VARIANT_ORDER:
        qa = summary['variants'].get(name, {}).get('qa')
        if not qa:
            continue
        if not qa['usage_available']:
            lines.append(f"| {LABELS[name]} | N/A | N/A | N/A | N/A | N/A |")
            continue
        operations = qa['usage']['by_operation']
        llm_rows = [row for operation, row in operations.items()
                    if operation not in ('embedding', 'judge')]
        count = qa['questions']
        llm_input = sum(row['input_tokens'] for row in llm_rows) / count
        llm_output = sum(row['output_tokens'] for row in llm_rows) / count
        embedding_calls = operations.get('embedding', {'calls': 0})['calls'] / count
        lines.append(
            f"| {LABELS[name]} | {num(llm_input, 1)} | {num(llm_output, 1)} | "
            f"{num(qa['online_llm_calls'] / count, 2)} | {num(embedding_calls, 2)} | "
            f"${num(qa['online_cost_usd'] / count, 6)} |")

    lines.extend([
        '',
        '## 不同查询次数下的摊销成本（每 conversation）',
        '',
        '公式：`平均每 conversation 构建成本 + N × 单题在线成本`。在线成本含 decision、回答和查询 embedding，不含离线 judge；美元为公开标准价估算。',
        '',
        '| 版本 | 构建成本/conv | 在线成本/题 | N=1 | N=10 | N=100 | N=1,000 | N=10,000 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for name, row in summary.get('amortization_per_conversation', {}).items():
        values = {item['queries']: item['total_cost_per_conversation_usd'] for item in row['rows']}
        lines.append(
            f"| {LABELS[name]} | ${num(row['build_cost_per_conversation_usd'], 4)} | "
            f"${num(row['online_cost_per_query_usd'], 6)} | " +
            ' | '.join(f'${num(values[count], 4)}' for count in (1, 10, 100, 1000, 10000)) + ' |')

    lines.extend([
        '',
        '## 多并发在线延迟（固定 60 题，无 judge）',
        '',
        '| 版本 | 并发 | 题数 | P50 秒 | P95 秒 | 平均秒 | 在线成本 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ])
    for name, entry in summary['variants'].items():
        for benchmark, row in entry.get('benchmark', {}).items():
            lines.append(
                f"| {LABELS[name]} | {benchmark} | {row['questions']} | {num(row['latency_seconds']['p50'], 2)} | "
                f"{num(row['latency_seconds']['p95'], 2)} | {num(row['latency_seconds']['mean'], 2)} | "
                f"${num(row['online_cost_usd'], 4)} |")
    lines.extend([
        '',
        'P95 的 60 题基准只用于并发趋势；另以上表 1,540 题全量 p50 运行的 P50/P95 为准。并发提高会改变排队与重试分布，不能只用 50 并发平均值代表部署效率。',
        '',
        '## 重复事件与错误合并审核',
        '',
        '| 版本 | 事件数 | 精确重复对 / 涉及事件 | 相似候选对（审核数） | LLM 判重复 | 涉及事件比例 |',
        '|---|---:|---:|---:|---:|---:|',
    ])
    for name, row in audit.get('duplicate_audit', {}).items():
        counts = row['judgment_counts']
        lines.append(
            f"| {name} | {row['event_count']} | {row['exact_duplicate_pairs']} / {row['exact_duplicate_events']} | "
            f"{row['candidate_pairs']} ({row['audited_pairs']}) | {counts.get('DUPLICATE', 0)} | "
            f"{pct(row['duplicate_event_fraction'])} |")
    merge = audit.get('merge_audit', {}).get('fragment_integrated', {})
    if merge:
        lines.extend([
            '',
            f"Integrated 版共有 {merge['update_existing_decisions']} 次实体 supplement，"
            f"其中 {merge['unchanged_content_updates']} 次内容未变化。判为 SAME_ENTITY={merge['judgment_counts'].get('SAME_ENTITY', 0)}、"
            f"WRONG_MERGE={merge['judgment_counts'].get('WRONG_MERGE', 0)}、UNCERTAIN={merge['judgment_counts'].get('UNCERTAIN', 0)}；"
            f"有实际内容变化的可判更新中错误合并率为 {pct(merge['wrong_merge_rate_changed_decidable'])}。",
            '',
            '相似候选阈值 cosine≥0.85，每个 conversation 最多审核相似度最高的 50 对；重复率是该候选审核口径，不是全 pair 穷举真值。双人对话中仅出现另一人不计为错误合并。事件没有 update/merge 机制，因此不报告虚构的事件错误合并率。',
        ])
    lines.extend([
        '',
        '## 成本价格与产物',
        '',
        '- 标准价：gpt-4.1-mini 输入 $0.40/M、输出 $1.60/M；gpt-4o-mini judge 输入 $0.15/M、输出 $0.60/M；embedding $0.02/M。实际中转账单可能不同，所有原始 token 均在 summary.json。',
        '- 价格来源：https://openai.com/index/gpt-4-1/ ，https://openai.com/index/gpt-4o-mini-advancing-cost-efficient-intelligence/ ，https://openai.com/api/pricing/',
        '- 构建/QA 原始 JSON：`experiment/results/locomo_ablations/<version>/`。',
        '- 汇总：`summary.json`；重复与合并审核：`audit/`。',
        '- 任何未评分题、最终 API 失败或缺失 conversation 都不会被当成 WRONG 纳入准确率；完整结果要求 1,540/1,540。',
        '',
    ])
    if hub_analysis is not None:
        index = lines.index('## 成本价格与产物')
        lines[index:index] = fragment_hub_report_lines(hub_analysis) + context_replay_report_lines() + strategy_sweep_report_lines()
    lines[2:2] = strategy_outcome_lines()
    return '\n'.join(lines)


def main():
    with open(ROOT / 'summary.json', encoding='utf-8') as handle:
        summary = json.load(handle)
    audit_path = ROOT / 'audit/summary.json'
    audit = {}
    if audit_path.exists():
        with open(audit_path, encoding='utf-8') as handle:
            audit = json.load(handle)
    required = set(VARIANT_ORDER)
    missing = [name for name in required if summary['variants'].get(name, {}).get('qa', {}).get('scored') != 1540]
    if missing:
        raise RuntimeError(f'Incomplete variants: {missing}')
    hub_analysis = analyze_fragment_hub(ROOT)
    atomic_json(ROOT / 'analysis_fragment_hub_verified.json', hub_analysis)
    report = build_report(summary, audit, hub_analysis)
    output = ROOT / 'ABLATION_RESULTS.md'
    output.write_text(report, encoding='utf-8')
    atomic_json(ROOT / 'report_validation.json', {
        'status': 'complete', 'required_variants': sorted(required),
        'all_1540_scored': True, 'report': str(output),
        'fragment_hub_comparison_validated': True,
        'fragment_hub_full_scored': hub_analysis['summaries']['baseline_no_fragment_hub_full']['scored'],
        'combined_hub_subset_scored': hub_analysis['summaries']['baseline_combined_no_fragment_hub']['scored'],
        'factorial_completed_cells': sum(row['scored'] == 1123 for row in hub_analysis.get('factorial', [])),
        'new_full_qa_scored': {name: hub_analysis['summaries'][name]['scored']
                               for name in hub_analysis.get('new_full_variants', [])},
    })
    print(output)


if __name__ == '__main__':
    main()
