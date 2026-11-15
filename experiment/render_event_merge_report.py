"""Render the current event-grounded baseline and EVENT update/merge comparison."""

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiment.run_longmemeval import atomic_json
from experiment.render_locomo_ablation_report import pct, num, integer


ROOT = PROJECT_ROOT / 'experiment/results/locomo_ablations'
LABELS = {
    'event_grounded_current': 'Event-grounded 当前基线',
    'event_merge': 'EVENT update/merge',
    'fragment': 'Fragment-based（既有结果）',
}


def main():
    with open(ROOT / 'summary.json', encoding='utf-8') as handle:
        summary = json.load(handle)
    with open(ROOT / 'audit/event_merge_summary.json', encoding='utf-8') as handle:
        audit = json.load(handle)
    required = ('event_grounded_current', 'event_merge')
    for name in required:
        assert summary['variants'][name]['qa']['scored'] == 1540
        assert summary['variants'][name]['qa']['errors'] == 0
        assert summary['variants'][name]['build']['completed_conversations'] == 10
        for request in summary['variants'][name]['qa']['request_stats'].values():
            assert request['failures'] == 0
        for request in summary['variants'][name]['build']['request_stats'].values():
            assert request['failures'] == 0

    lines = [
        '# 当前 Event-grounded 基线与 EVENT update/merge 消融',
        '',
        '## 口径',
        '',
        '- 两个版本均重新构建 LOCOMO 10 个 conversation，gpt-4.1-mini 构建和 QA、gpt-4o-mini judge、category=5 过滤，共 1,540 题。',
        '- 当前基线沿用 event/state/context 抽象和实体整合，EVENT 只创建并关联、不更新。Merge 版允许 EVENT 对同一事件或持续计划/活动的进展和细节执行 update_existing；独立活动仍新建，state/context 和其他流程不变。',
        '- 合并保留原事件 ID、更新后 embedding、Neo4j 属性和新 fragment 证据边；审计保存前后内容、参与者、时间与来源 fragment。',
        '- 在线延迟不含 judge。成本为公开标准价估算，中转账单可能不同；原始 token 在 summary.json。',
        '',
        '## 准确率与全量在线延迟（p50 并发）',
        '',
        '| 版本 | 总准确率 | Multi-hop | Temporal | Open-domain | Single-hop | P50 / P95 秒 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for name in ('event_grounded_current', 'event_merge', 'fragment'):
        qa = summary['variants'][name]['qa']
        cats = qa['category_stats']
        lines.append(
            f"| {LABELS[name]} | **{pct(qa['accuracy'])}** ({qa['correct']}/{qa['scored']}) | "
            f"{pct(cats['1']['accuracy'])} | {pct(cats['2']['accuracy'])} | {pct(cats['3']['accuracy'])} | "
            f"{pct(cats['4']['accuracy'])} | {num(qa['latency_seconds']['p50'], 2)} / {num(qa['latency_seconds']['p95'], 2)} |")

    lines.extend([
        '',
        '## 构建与更新成本',
        '',
        '| 版本 | 平均构建分钟/conv | LLM 输入 / 输出 tokens | LLM 调用 | Embedding tokens / 调用 | 总成本 | 每 fragment 更新 | EVENT merge 次数 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for name in required:
        build = summary['variants'][name]['build']
        operations = build['usage']['by_operation']
        llm_rows = [row for operation, row in operations.items() if operation != 'embedding']
        llm_input = sum(row['input_tokens'] for row in llm_rows)
        llm_output = sum(row['output_tokens'] for row in llm_rows)
        embedding = operations['embedding']
        update = build['update_cost']
        lines.append(
            f"| {LABELS[name]} | {num(build['wall_time_seconds_mean_per_conversation'] / 60, 2)} | "
            f"{integer(llm_input)} / {integer(llm_output)} | {build['llm_calls']} | "
            f"{integer(embedding['input_tokens'])} / {embedding['calls']} | ${num(build['cost_usd'], 4)} | "
            f"{num(update['seconds_per_fragment'], 2)}s / ${num(update['usd_per_fragment'], 5)} | "
            f"{build['event_merge_updates']} |")

    lines.extend([
        '',
        '## 在线成本与摊销（每 conversation）',
        '',
        '| 版本 | 在线成本/题 | N=100 | N=1,000 | N=10,000 |',
        '|---|---:|---:|---:|---:|',
    ])
    for name in required:
        row = summary['amortization_per_conversation'][name]
        values = {item['queries']: item['total_cost_per_conversation_usd'] for item in row['rows']}
        lines.append(
            f"| {LABELS[name]} | ${num(row['online_cost_per_query_usd'], 6)} | "
            f"${num(values[100], 4)} | ${num(values[1000], 4)} | ${num(values[10000], 4)} |")

    lines.extend([
        '',
        '公式：平均每 conversation 构建成本 + N × 单题在线成本；不含离线 judge。',
        '',
        '## 重复事件与 EVENT 错误合并',
        '',
        '| 版本 | 事件数 | 精确重复对 / 涉及事件 | 相似候选对（审核数） | 判重对数 | 涉及事件比例 |',
        '|---|---:|---:|---:|---:|---:|',
    ])
    for name in required:
        row = audit['duplicate_audit'][name]
        lines.append(
            f"| {LABELS[name]} | {row['event_count']} | {row['exact_duplicate_pairs']} / {row['exact_duplicate_events']} | "
            f"{row['candidate_pairs']} ({row['audited_pairs']}) | {row['judgment_counts'].get('DUPLICATE', 0)} | "
            f"{pct(row['duplicate_event_fraction'])} |")
    merge = audit['event_merge_audit']['event_merge']
    lines.extend([
        '',
        f"EVENT update 共 {merge['event_update_decisions']} 次，其中 {merge['unchanged_content_updates']} 次内容未变化。"
        f"SAME_OCCURRENCE={merge['judgment_counts'].get('SAME_OCCURRENCE', 0)}、"
        f"WRONG_MERGE={merge['judgment_counts'].get('WRONG_MERGE', 0)}、"
        f"UNCERTAIN={merge['judgment_counts'].get('UNCERTAIN', 0)}；"
        f"有内容变化的可判更新中错误合并率为 {pct(merge['wrong_merge_rate_changed_decidable'])}。",
        '',
        '相似候选阈值 cosine≥0.85，每个 conversation 最多审核相似度最高的 50 对；重复率是候选审核口径。错误合并只包括不同 occurrence、时间、参与者或动作不兼容的合并。',
        '',
        '### 判为错误合并的记录',
        '',
    ])
    wrong = [row for row in merge['decisions'] if row['judgment'].get('label') == 'WRONG_MERGE']
    if not wrong:
        lines.append('未发现明确错误合并。')
    for row in wrong:
        lines.extend([
            f"- `{row['_cache_namespace']} / {row['existing_event_id']}`：{row['judgment'].get('reason', '')}",
            f"  - 旧：{row['previous_content']}",
            f"  - 新：{row['updated_content']}",
        ])
    baseline_qa = summary['variants']['event_grounded_current']['qa']
    merge_qa = summary['variants']['event_merge']['qa']
    category_deltas = {
        category: (merge_qa['category_stats'][category]['correct'] -
                   baseline_qa['category_stats'][category]['correct'])
        for category in ('1', '2', '3', '4')
    }
    lines.extend([
        '',
        '## 结论',
        '',
        f"- 总准确率没有出现负收益：{pct(baseline_qa['accuracy'])} → {pct(merge_qa['accuracy'])}，"
        f"净增 {merge_qa['correct'] - baseline_qa['correct']} 题。但 Multi-hop 增加 {category_deltas['1']} 题、"
        f"Single-hop 增加 {category_deltas['4']} 题，掩盖了 Temporal 减少 {abs(category_deltas['2'])} 题、"
        f"Open-domain 减少 {abs(category_deltas['3'])} 题的局部负收益。",
        f"- EVENT 合并错误率为 {pct(merge['wrong_merge_rate_changed_decidable'])}，"
        '并伴随日期、参与者和事件范围被覆盖。总体准确率不能单独用来评价 merge 的安全性，尤其应看 Temporal。',
        f"- EVENT 节点数下降；候选审核判重事件的涉及比例为"
        f"{pct(audit['duplicate_audit']['event_grounded_current']['duplicate_event_fraction'])} → "
        f"{pct(audit['duplicate_audit']['event_merge']['duplicate_event_fraction'])}。该比例仅覆盖审核候选；构建和在线成本均略增。",
        '- 因此，这个 supplement-or-create 实现不宜直接作为默认方案。若继续使用，需要更严格的同事件约束、时间/参与者冲突拒绝规则，以及分类准确率验收。',
        '',
        '## 产物',
        '',
        '- 原始构建与 QA：`event_grounded_current/`、`event_merge/`。',
        '- 审核：`audit/event_merge_summary.json`、`audit/event_merge_decisions.json`、`audit/duplicates_event_*.json`。',
        '- 全部结果要求 1,540/1,540 有效评分，构建与 QA 最终 API 失败均为 0。',
        '',
    ])
    output = ROOT / 'EVENT_MERGE_RESULTS.md'
    output.write_text('\n'.join(lines), encoding='utf-8')
    atomic_json(ROOT / 'event_merge_report_validation.json', {
        'status': 'complete', 'variants': list(required), 'all_1540_scored': True,
        'report': str(output),
    })
    print(output)


if __name__ == '__main__':
    main()
