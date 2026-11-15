"""Consolidate every completed LOCOMO experiment without rerunning models."""

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiment.analyze_locomo_ablation import summarize_qa, summarize_build, analyze_fragment_hub, compare_with_shared_judge, cross_benchmark_summary
from experiment.run_longmemeval import atomic_json


ROOT = PROJECT_ROOT / 'experiment/results/locomo_ablations'
FULL_VARIANTS = [
    'event_grounded_H', 'event_grounded_E', 'fragment', 'no_integration',
    'fragment_no_support', 'no_integration_single_layer',
    'event_grounded_current', 'event_merge', 'baseline_combined_full',
    'baseline_no_support_full', 'baseline_combined_no_support',
    'baseline_adaptive_support', 'baseline_no_fragment_hub_full',
]
LABELS = {
    'event_grounded_H': 'H（历史 event-grounded）',
    'event_grounded_E': 'E（历史 event-grounded）',
    'fragment': 'Fragment-based abstraction',
    'no_integration': '去 supplement/link 整合',
    'fragment_no_support': 'Fragment 去摘要证据边',
    'no_integration_single_layer': '去整合，仅 Layer≤3',
    'event_grounded_current': '当前 event-grounded 基线',
    'event_merge': 'EVENT update/merge',
    'baseline_combined_full': '决策门控 + 完整性回答',
    'baseline_decision_gate': '仅决策门控（cat1/4）',
    'baseline_complete_answers': '仅完整性回答（cat1/4）',
    'baseline_no_support_full': '原基线 QA，全局去证据边',
    'baseline_combined_no_support': '组合 QA，全局去证据边',
    'baseline_adaptive_support': '组合 QA，LLM 自适应证据边',
    'baseline_no_fragment_hub_full': '原基线 QA，禁止 Fragment 中间跳',
    'baseline_complete_answers_no_fragment_hub_full': '完整性回答 + hub 过滤',
    'baseline_decision_gate_no_fragment_hub_full': '决策门控 + hub 过滤',
    'baseline_combined_window_full': '组合 QA + 相同片段内原文选窗',
    'baseline_combined_rank_window_full': '组合 QA + 已召回原文重选和选窗',
}
BUILD_VARIANTS = ['fragment', 'no_integration', 'event_grounded_current', 'event_merge']
BUILD_SOURCES = {
    'fragment': 'fragment', 'no_integration': 'no_integration',
    'fragment_no_support': 'fragment', 'no_integration_single_layer': 'no_integration',
    'event_grounded_current': 'event_grounded_current', 'event_merge': 'event_merge',
    'baseline_combined_full': 'event_grounded_current',
    'baseline_no_support_full': 'event_grounded_current',
    'baseline_combined_no_support': 'event_grounded_current',
    'baseline_adaptive_support': 'event_grounded_current',
    'baseline_no_fragment_hub_full': 'event_grounded_current',
}
PREFIXES = {
    'fragment': 'locomo_ab_fragment', 'no_integration': 'locomo_ab_nointegration',
    'event_grounded_current': 'locomo_ab_event_current', 'event_merge': 'locomo_ab_event_merge',
}


class CheckpointRecord:
    def __init__(self, data):
        self.data = data

    def read_text(self, *args, **kwargs):
        return json.dumps(self.data, ensure_ascii=False)


def conversation_files(path):
    directory = Path(path)
    if directory.name != 'results_conversations':
        directory = directory / 'results_conversations'
    files = sorted(directory.glob('conv_*.json')) if directory.is_dir() else []
    if files:
        return files
    bundle = directory.parent / 'results_conversations.jsonl'
    if not bundle.exists():
        return []
    with bundle.open(encoding='utf-8') as handle:
        return [CheckpointRecord(record['data']) for record in map(json.loads, handle)]


def pct(value):
    return 'N/A' if value is None else f'{100 * value:.2f}%'


def num(value, digits=2):
    return 'N/A' if value is None else f'{value:,.{digits}f}'


def money(value, digits=4):
    return 'N/A' if value is None else f'${value:,.{digits}f}'


def context_replay_report_lines():
    path = ROOT / 'context_evidence_20261105/replay_summary.json'
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    if data.get('status') != 'complete':
        return []
    labels = {'prefix': '原前缀对照', 'window': '相同3片段内选窗',
              'rank_window': '已召回片段重选+选窗', 'prefix_repeat': '原前缀独立重复'}
    lines = ['## 固定回答上下文的原文展示实验（200题）', '',
             '固定每个conversation按SHA256位置抽20题，共200题，覆盖四类；conv0–6为开发组140题，conv7–9为验证组60题。未按先前对错或gold选择样本。', '',
             '先运行组合QA并保存最终回答上下文及模块，然后在完全相同的节点、关系、原文池和模块上比较展示方式。相同prompt共享答案，相同question/gold/answer共享一次Judge；额外独立重复原前缀回答，估计生成波动。QA为gpt-4.1-mini，Judge为gpt-4o-mini，共享50工作线程。', '',
             '**这是固定最终上下文的回答实验，不是1540题端到端正确率，也没有检验停止条件或扩展回退。** 开发/验证划分仅用于本轮新增方案，既有探索已覆盖LOCOMO，不宣称全新独立测试集。', '',
             '| 展示方式 | 全部正确 / 200 | 开发 / 140 | 验证 / 60 | 相对原前缀救回 / 翻错 | 变化prompt数 |',
             '|---|---:|---:|---:|---:|---:|']
    for mode, groups in data['summaries'].items():
        all_ = groups['all']
        lines.append(f"| {labels[mode]} | {all_['correct']} | {groups['development']['correct']} | "
                     f"{groups['validation']['correct']} | +{all_['rescued']} / -{all_['regressed']} | {all_['changed_prompts']} |")
    if data.get('promotion'):
        p = data['promotion']
        lines.extend(['', f"预先记录的推进判据：开发组增益至少为max(3, 原前缀重复波动绝对值+1)，验证组不退步。"
                      f"开发组选择{p['selected_by_development']}：开发增益{p['development_gain']:+d}，"
                      f"要求至少{p['minimum_development_gain']}，验证增益{p['validation_gain']:+d}；"
                      f"{'进入全量验证' if p['eligible'] else '未达到推进条件，不据此宣称稳定提升'}。", ''])
    if data.get('full_qa'):
        full = data['full_qa']
        lines.extend(['', f"新增端到端全量：{LABELS[full['variant']]}为{full['correct']}/1540（{pct(full['accuracy'])}），"
                      f"有效评分{full['scored']}，错误项{full['errors']}。此全量由试验筛选后执行，包含筛选样本，不是独立留出结果。", ''])
        shared = compare_with_shared_judge(ROOT / 'baseline_combined_full/qa_full/results.json', full['path'])
        atomic_json(ROOT / 'context_evidence_20261105/shared_judge_comparison.json', shared)
        lines.extend([f"统一Judge缓存的派生配对口径：组合QA {shared['reference_snapshot_correct']}/1540，"
                      f"新方案{shared['candidate_snapshot_correct']}/1540；救回{shared['rescued']} / 翻错{shared['regressed']}。"
                      f"新方案有{shared['candidate_answers_reusing_reference_grade']}个相同question/gold/answer复用参考评分。"
                      '参考评分按数据集位置固定取第一次，WRONG同样复用；原始分数保留，冲突逐条记录，不按高分择优。', ''])
        scope_path = Path(full['path']).parent / 'usage_scope.json'
        if scope_path.exists() and not json.loads(scope_path.read_text()).get('complete', True):
            lines.extend(['全量首轮1516题有效评分，末尾24题遇到上游401/403后通过断点恢复补齐；最终错误项0。恢复覆盖了原conversation的usage汇总，因此现存token/调用统计仅覆盖恢复轮，完整在线成本记为N/A，不把它解释为成本下降。延迟只反映成功尝试，不含早先失败尝试。', ''])
    lines.extend(['', 'window只移动原前3个fragment内部的连续原文窗口；rank_window可在已经反查得到的fragment中重选。最多3个窗口、各最多300字符，正文总量不超过原先前3片段的前缀预算；所有摘录都保留原文位置，不增加检索或摘要调用。', '',
                  '若改进幅度接近原前缀独立重复的波动，不能宣称展示策略稳定提升；后续端到端验证须另行固定配置，不能把本表分项拼入旧全量分数。原图40个缓存文件哈希及Neo4j节点数已核对不变。', '',
                  '产物：`context_evidence_20261105/replay_summary.json`；四种模式分别合并为`replay/<mode>.jsonl`，每题记录保留原文件路径、上下文签名、prompt哈希、摘录位置、评分和原文件SHA256。', ''])
    return lines


def longmemeval_category_report_lines(runs):
    """Report each evaluated type and keep the original four-type denominator."""
    if not runs:
        return ['尚无完成全部430题评分的方案。', '']
    labels = {'baseline_restored': '恢复后新基线', 'window_only': '原文重选＋选窗',
              'combined_window': '组合QA＋选窗', 'coverage': '组合QA＋选窗＋证据覆盖提示', 'best_all': '全策略组合',
              'fused_full': '合并Full（索引隔离后）',
              'adapted_fused_full_20261107': '合并Full＋LME适配'}
    named = {}
    for name, value in runs.items():
        name = name.removeprefix('lme_').removesuffix('_judge')
        named[name] = value
    names = [name for name in labels if name in named] + [name for name in named if name not in labels]
    lines = ['| 类别 | ' + ' | '.join(labels.get(name, name) for name in names) + ' |',
             '|---|' + '---:|' * len(names)]
    types = ['temporal-reasoning', 'multi-session', 'knowledge-update',
             'single-session-preference', 'single-session-assistant']
    for kind in types:
        cells = []
        for name in names:
            row = named[name]['summary'][kind]
            cells.append(f"{row['correct']}/{row['total']}（{pct(row['correct'] / row['total'])}）")
        lines.append('| ' + kind + ' | ' + ' | '.join(cells) + ' |')
    for label, original_only in [('原四类合计', True), ('五类合计', False)]:
        cells = []
        for name in names:
            rows = [named[name]['summary'][kind] for kind in types
                    if not original_only or kind != 'single-session-assistant']
            correct, total = sum(row['correct'] for row in rows), sum(row['total'] for row in rows)
            cells.append(f"{correct}/{total}（{pct(correct / total)}）")
        lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
    acceptance = []
    for name in names:
        temporal = named[name]['summary']['temporal-reasoning']
        passed = temporal['scored'] == temporal['total'] == 133 and temporal['correct'] / 133 >= 0.601
        acceptance.append(f"{labels.get(name, name)}{'达到' if passed else '未达到'}Temporal 60.1%验收线")
    lines.extend(['', '；'.join(acceptance) + '。', ''])
    return lines


def strategy_outcome_lines():
    path = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105/summary.json'
    if not path.exists():
        return []
    d = json.loads(path.read_text())
    runs = d.get('locomo_full', {})
    if not all(name in runs for name in ('locomo_full_control', 'locomo_full_all', 'locomo_full_coverage')):
        return []
    best_name, best = max(runs.items(), key=lambda item: item[1]['qa']['correct'])
    control = runs['locomo_full_control']['qa']
    q = best['qa']
    best_label = {'locomo_full_all': '全策略组合', 'locomo_full_coverage': '证据覆盖提示',
                  'locomo_full_window_only': '仅原文重选＋选窗'}.get(best_name, best_name)
    coverage = runs['locomo_full_coverage']['contemporary_shared_judge']
    lines = [f'**最新已汇总全量结果：** LOCOMO {len(runs)}组各1540题均完成，原始评分最高为{best_label}'
             f"{q['correct']}/1540（{pct(q['accuracy'])}）；同期选窗组合对照{control['correct']}/1540（{pct(control['accuracy'])}），"
             f"净增{q['correct'] - control['correct']}题。旧1297题是此前对照运行，本批收益按同期对照计算。", '',
             f"统一相同答案评分后，证据覆盖提示为{coverage['candidate_snapshot_correct']}/1540，"
             f"全策略组合为{runs['locomo_full_all']['contemporary_shared_judge']['candidate_snapshot_correct']}/1540；原始分数保留。"
             '两者差距很小，不能据此认定稳定优胜。', '']
    lme = d['longmemeval']
    if 'lme_best_all_judge' in lme:
        migrated, window = lme['lme_best_all_judge'], lme['lme_window_only_judge']
        lines.extend([f"LongMemEval追加全策略组合已完成{migrated['scored']}/430题，正确{migrated['correct']}/430"
                      f"（{pct(migrated['correct'] / 430)}），未超过仅原文选窗的{window['correct']}/430"
                      f"（{pct(window['correct'] / 430)}）。全部最终错误项0，图谱与缓存保留核验通过；分类明细见后文。", ''])
    return lines


def cross_benchmark_report_lines(data):
    paired = cross_benchmark_summary(data)
    lines = ['## 同一配置在两个数据集上的表现', '',
             '下表按原始评分比较；每行是相同QA开关。仅选窗不包含决策门控和完整性回答，不能用组合选窗的LOCOMO成绩代替。', '',
             '| 固定QA配置 | LOCOMO / 1540 | LongMemEval / 430 | LME Temporal / 133 |',
             '|---|---:|---:|---:|']
    for case in paired['cases']:
        loco, lme = case['locomo'], case['longmemeval']
        lc = f"{loco['correct']}/1540（{pct(loco['accuracy'])}）" if loco else '待补测'
        lm = f"{lme['correct']}/430（{pct(lme['accuracy'])}）" if lme else '待补测'
        temporal = lme['summary']['temporal-reasoning'] if lme else None
        tm = f"{temporal['correct']}/133（{pct(temporal['accuracy'])}）" if temporal else '待补测'
        lines.append(f"| {case['label']} | {lc} | {lm} | {tm} |")
    lines.extend(['', '证据覆盖提示在LOCOMO的原始分数为1316；统一相同答案评分后的派生分数为1318。派生评分与原始评分分别报告，不混在同一排行中。', ''])
    return lines


def model_comparison_report_lines(data):
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    path = root / 'model_comparison_plan.json'
    if not path.exists():
        return []
    plan = json.loads(path.read_text())
    state = json.loads((root / 'status.json').read_text())
    models = data.get('locomo_models', {})
    baseline = data['locomo_full']['locomo_full_all']['qa']
    lines = ['## LOCOMO最佳固定策略：QA模型对照', '',
             '固定原始评分最高的全策略组合，复用locomo_ab_event_current同一批图谱；仅替换查询时的决策与回答模型。Judge固定gpt-4o-mini，embedding保持不变，各1540题，QA并发50。', '',
             f"模型批次状态：{state['status']}；当前阶段：{state.get('active') or '已结束'}。gpt-4.1-mini的1317题作为此前同策略参考结果，不拼接不同模型答案。", '',
             '| QA模型 | 总正确 / 1540 | Multi-hop / 282 | Temporal / 321 | Open-domain / 96 | Single-hop / 841 | 相对4.1-mini |',
             '|---|---:|---:|---:|---:|---:|---:|']
    rows = [('gpt-4.1-mini', baseline)] + [(model, models.get(model, {}).get('qa')) for model in plan['qa_models']]
    for model, q in rows:
        if not q:
            lines.append(f'| {model} | 待完成汇总 | — | — | — | — | — |')
            continue
        categories = ' | '.join(f"{q['category_stats'][str(c)]['correct']}/{q['category_stats'][str(c)]['total']}" for c in range(1, 5))
        lines.append(f"| {model} | {q['correct']}/1540（{pct(q['accuracy'])}） | {categories} | {q['correct'] - baseline['correct']:+d} |")
    lines.extend(['', 'gpt-5-mini使用medium推理强度、8192个完成token预算；gpt-4.1使用temperature=0.1、max_tokens=2000，与非推理参考模型相同。两种模型均经过当前接口真实调用验证。', ''])
    recovery = plan.get('response_schema_recovery')
    if recovery and models.get('gpt-4.1', {}).get('qa', {}).get('scored') == 1540:
        lines.extend(['gpt-4.1部分响应把answer/reason与coverage分成多个JSON对象，json_repair返回列表，曾触发列表被当作字典读取的错误。现仅合并互不冲突的对象字段，冲突仍报错；提示、检索和QA开关不变。补跑仅处理未评分的2题，原1538条已评分记录哈希一致；最终1540题完整评分，错误项0。恢复说明及离线回归见model_response_shape_recovery.json、model_parser_recovery_tests.log。', ''])
    if models:
        lines.extend(['| QA模型 | 统一Judge参考 / 新模型 | 救回 / 翻错 | 在线LLM调用 | 平均逐题秒 | 在线成本估算（不含Judge） |',
                      '|---|---:|---:|---:|---:|---:|'])
        for model in plan['qa_models']:
            if model not in models:
                continue
            q, s = models[model]['qa'], models[model]['shared_judge']
            lines.append(f"| {model} | {s['reference_snapshot_correct']} / {s['candidate_snapshot_correct']} | +{s['rescued']} / -{s['regressed']} | {num(q['online_llm_calls'], 0)} | {num(q['latency_seconds']['mean'])} | {money(q['online_cost_usd'])} |")
        lines.append('')
    lines.extend(['模型及单价来源：[GPT-5 Mini官方文档](https://developers.openai.com/api/docs/models/gpt-5-mini)、[GPT-4.1官方文档](https://developers.openai.com/api/docs/models/gpt-4.1)。成本为预设公开标准价估算，未扣除缓存折扣，不等于中转账单；若断点恢复使全程usage不完整则记N/A。', '',
                  '模型开关与调用参数、检查点、逐题答案、错误及源图保留核验：`experiment/results/strategy_sweep_20261105/model_comparison_plan.json`、`locomo_models/<model>/sweep_all/qa_full/results.json`。', ''])
    return lines


def lme_fused_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    plan_path = root / 'lme_fused_full_plan.json'
    if not plan_path.exists():
        return []
    plan = json.loads(plan_path.read_text()); path = Path(plan['job']['output'])
    raw = json.loads(path.read_text()) if path.exists() else {}
    rows = raw.get('results', [])
    qa_done = sum(bool(r.get('qa_ok')) for r in rows)
    judge_done = sum(bool(r.get('judge_ok')) for r in rows)
    lines = ['## 合并Full迁移LongMemEval：430题（2026-11-06）', '',
        '沿用LOCOMO合并Full的全部QA开关，并隔离query向量与记忆FAISS；GPT-4.1-mini回答、GPT-4o-mini评分。只复用恢复后的430个图谱，不构建记忆。QA和Judge各有独立50线程池，答案完成即提交Judge。', '',
        f"状态：{raw.get('status', 'queued')}；QA {qa_done}/430，Judge {judge_done}/430。", '']
    if raw.get('status') == 'complete' and judge_done == qa_done == 430:
        references = {'fused_full': raw}
        for name in ('best_all', 'window_only'):
            references[name] = json.loads((root / 'longmemeval' / (name + '.json')).read_text())
        lines.extend(longmemeval_category_report_lines(references))
        stats = [r['stats'] for r in rows]
        calls = sum(s['fused_llm_calls'] for s in stats)
        lines.extend([f"合并QA逻辑调用{calls}次，平均{calls / 430:.3f}次/题，独立决策调用"
            f"{sum(s['decision_llm_calls'] for s in stats)}。430个namespace的运行前后记忆索引向量数均相同，"
            '每题1–3次模型调用、最多2次图扩展的预算验收通过；原文证据、检索计划和调用账本已随题保存。', ''])
        outcome_path = root / 'lme_fused_full_outcome.json'
        if outcome_path.exists():
            outcome = json.loads(outcome_path.read_text()); metrics = outcome['metrics']
            lines.extend([f"成功QA账本估算成本${metrics['qa_cost_usd']:.4f}，Judge成本"
                f"${metrics['judge_cost_usd']:.4f}；平均每题QA总时延{metrics['mean_qa_seconds']:.2f}秒，"
                f"Judge {metrics['mean_judge_seconds']:.2f}秒。QA时延包含图谱/缓存加载，与LOCOMO单题计时起点不同。", ''])
            lines.extend(['本次430题为304/430（70.70%），原四类254/374（67.91%）；Temporal 77/133（57.89%）未达到60.1%验收线。相对历史全策略组合少5题（Temporal多1、Multi-session少6、Preference少1、Assistant多1、Knowledge-update相同）；相对历史选窗少15题，其中Multi-session少11、Temporal少4，其余三类相同。本次迁移没有超过LME已有成绩。', ''])
            if outcome.get('locomo_same_policy', {}).get('qa_options_match'):
                lines.extend(['同一合并配置及共享QA核心代码：LOCOMO为1320/1540（85.71%），LongMemEval为304/430（70.70%）。调用次数的下降可保留为效率结果；LOCOMO上的准确率表现没有直接迁移成LME上的领先成绩。', ''])
    else:
        lines.extend(['| 类别 | 总题数 | QA完成 | Judge完成 |', '|---|---:|---:|---:|'])
        for kind, n in [('temporal-reasoning', 133), ('multi-session', 133), ('knowledge-update', 78),
                        ('single-session-preference', 30), ('single-session-assistant', 56)]:
            group = [r for r in rows if r['question_type'] == kind]
            lines.append(f"| {kind} | {n} | {sum(bool(r.get('qa_ok')) for r in group)} | {sum(bool(r.get('judge_ok')) for r in group)} |")
        lines.append('')
    lines.extend(['历史全策略组合309/430、原文选窗319/430作为参考保留；它们运行于query索引隔离修复前，本次不能把差值全部解释为合并调用的因果收益。原四类374题与新增assistant 56题分别保留分母，Temporal验收线为完整133题准确率≥60.1%。', '',
        '配置与源码指纹：`experiment/results/strategy_sweep_20261105/lme_fused_full_plan.json`；结果：`longmemeval/fused_full.json`。', ''])
    return lines


def lme_adapted_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    plan_path = root / 'lme_adapted_full_plan_20261107.json'
    if not plan_path.exists():
        return []
    plan = json.loads(plan_path.read_text())
    path = Path(plan['job']['output'])
    data = json.loads(path.read_text()) if path.exists() else {}
    rows = data.get('results', [])
    lines = ['## LongMemEval独立QA适配：合并Full（2026-11-07）', '',
        '复用430题原图；GPT-4.1-mini回答、GPT-4o-mini评分，独立QA/Judge各50并行。合并回答与检索决策的机制不变：每题1–3次调用、最多2次图扩展，没有新增独立决策调用。', '',
        '修复提问日期未传入QA的问题，每轮都提供question_date；所有题目共用一份LME回答提示词，强调源会话日期、最新事实、去重统计、精确原文与偏好迁移。问题类型、gold、标注的答案会话ID不进入回答流程；类别仅用于范围和汇总，gold仅供原Judge评分。', '',
        '将原3段×300字符展示改为已检索原文中的完整语义块，按问题词、实体及说话人排序，匹配问题的用户陈述加3分，避免冗长助手建议挤掉用户事实；最多8000 tokens、12个Fragment、64个块、每Fragment最多8块。超长块按完整行/句切分，保留表格表头、代码围栏和说话人；装不下的整块跳过，记录预算和省略数。此预算仅指原文摘录，结构化图谱证据和导航预览另计。未增加全库召回或摘要LLM调用。', '',
        f"状态：{data.get('status', 'queued')}；QA {sum(bool(r.get('qa_ok')) for r in rows)}/430，Judge {sum(bool(r.get('judge_ok')) for r in rows)}/430。", '']
    if data.get('status') == 'complete' and data.get('scored') == 430:
        comparisons = {'adapted_fused_full_20261107': data}
        for name in ('fused_full', 'window_only'):
            comparisons[name] = json.loads((root / 'longmemeval' / (name + '.json')).read_text())
        lines.extend(longmemeval_category_report_lines(comparisons))
        outcome_path = root / 'lme_adapted_full_outcome_20261107.json'
        if outcome_path.exists():
            outcome = json.loads(outcome_path.read_text())
            metrics, audit = outcome['metrics'], outcome['call_index_audit']
            lines.extend([f"QA合并调用{metrics['qa_calls']}次，平均{metrics['qa_calls'] / 430:.3f}次/题；独立决策调用0，图扩展{audit['expansion_calls']}次。QA账本估算成本${metrics['qa_cost_usd']:.4f}，Judge ${metrics['judge_cost_usd']:.4f}。430个namespace的记忆索引向量数均未变化；原图节点数、Fragment数和manifest哈希核验通过。", ''])
            for key, label in [('previous_fused_shared_judge', '旧合并版'),
                               ('historical_window_shared_judge', '历史原文选窗')]:
                pair = outcome.get(key)
                if pair:
                    lines.extend([f"对照{label}：按完全相同question/gold/answer复用参考评分后，救回{pair['rescued']}题、翻错{pair['regressed']}题；统一评分口径后的新方案{pair['candidate_snapshot_correct']}/{pair['total']}，与参考冲突的原评分{len(pair['conflicting_raw_grades'])}项。主表始终保留本次原始Judge成绩。", ''])
        lines.extend(['日期输入、原文预算/选取和数据集prompt在本轮一起调整；对照反映整组适配效果，不能单独归因为其中一个组件。历史选窗早于query索引隔离修复。', ''])
    else:
        lines.extend(['| 类别 | 总题数 | QA完成 | Judge完成 |', '|---|---:|---:|---:|'])
        for kind, n in [('temporal-reasoning', 133), ('multi-session', 133), ('knowledge-update', 78),
                        ('single-session-preference', 30), ('single-session-assistant', 56)]:
            group = [r for r in rows if r['question_type'] == kind]
            lines.append(f"| {kind} | {n} | {sum(bool(r.get('qa_ok')) for r in group)} | {sum(bool(r.get('judge_ok')) for r in group)} |")
        lines.append('')
    lines.extend(['脚本：`experiment/run_longmemeval_adapted.py`、`experiment/longmemeval_adapter.py`；统一prompt：`core/search/prompt/longmemeval_fused.txt`。', '',
        '固定配置/代码指纹：`strategy_sweep_20261105/lme_adapted_full_plan_20261107.json`；逐题结果：`longmemeval/adapted_fused_full_20261107.json`；逐题断点与每轮原文展示分别合并为`adapted_fused_full_20261107_journal.jsonl`和`adapted_fused_full_20261107_evidence.jsonl`，每条记录保留原路径和SHA256。断点保留已评分WRONG，仅恢复失败或缺失阶段。', ''])
    return lines


def locomo_adapted_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    plan_path = root / 'locomo_adapted_plan_20261107.json'
    if not plan_path.exists():
        return []
    output = root / 'locomo_adaptation_20261107'
    lines = ['## LOCOMO会话顺序、姓名与完整原文适配（2026-11-07）', '',
        '修复构建端按字符串排序session的错误（1→10→11→2），改为按session数字顺序读取；Fragment和切分提示保留真实说话人姓名。新图谱使用独立namespace与cache目录；原图和1320/1540合并基线保留。', '',
        'QA完整块展示沿用合并检索预算：每题1–3次模型调用、最多2次图扩展。已召回原文按完整段落/表格/代码块展示，最多8000 tokens、12个Fragment/64块、每Fragment最多8块。LOCOMO两位参与者均为真人，角色加分为0；旧图中的空姓名标签仅用数据集参与者元数据补齐，不使用类别、gold或答案证据标注。', '',
        'GPT-4.1-mini构建及回答、GPT-4o-mini评分；10组会话独立构建，QA共用50线程池。原图＋QA适配与新图构建同时运行；随后新图分别运行旧短窗QA和完整块QA。每个新图需验证日期顺序、所有原文轮次和姓名完全保留，QA前后验证原cache/Neo4j和新图cache/Neo4j未变。', '']
    plan = json.loads(plan_path.read_text())
    corrections = plan.get('preflight_corrections', [])
    if corrections:
        failed = sum(row['failed_before_answer_generation'] for row in corrections)
        lines.extend([f"执行核验：83项离线检查通过。首批{failed}条在回答模型调用前因姓名说明的模板格式错误失败（0有效答案、0评分），已独立归档；修复后整组QA从头运行。构建源代码保持不变，固定计划保留修正前后的代码指纹和说明。", ''])
    outcome_path = root / 'locomo_adapted_outcome_20261107.json'
    if not outcome_path.exists():
        build_path = output / 'build_status.json'
        build = json.loads(build_path.read_text()) if build_path.exists() else {}
        lines.extend([f"新图构建：{build.get('status', 'queued')}，完成{len(build.get('completed', []))}/10。", '',
            '| 方案 | QA已记录 | 有效评分 | 完成后正确率 |', '|---|---:|---:|---:|'])
        for name, label in [('adapted_existing_blocks', '原图＋完整块/姓名QA适配'),
                            ('adapted_rebuilt_short', '修复构建＋旧短窗QA'),
                            ('adapted_rebuilt_blocks', '修复构建＋完整块/姓名QA适配')]:
            path = output / name / 'qa_full/results.json'
            d = json.loads(path.read_text()) if path.exists() else {}
            rows = [r for c in d.get('conversation_results', []) for r in c['result']['results']]
            conversation_files = sorted(conversation_files(path.parent))
            if conversation_files:
                rows = [r for partial in conversation_files for r in json.loads(partial.read_text()).get('results', [])]
            scored = [r for r in rows if r.get('evaluation')]
            score = (f"{sum(r['evaluation']['score'] for r in scored)}/1540（{pct(sum(r['evaluation']['score'] for r in scored) / 1540)}）"
                     if d.get('status') == 'complete' and len(scored) == 1540 else '待完成')
            lines.append(f"| {label} | {len(rows)}/1540 | {len(scored)}/1540 | {score} |")
        lines.extend(['', '未完成方案不填最终正确率。', ''])
    else:
        outcome = json.loads(outcome_path.read_text()); results = outcome['results']
        labels = {'historical': '原图＋旧短窗QA（历史合并基线）',
            'adapted_existing_blocks': '原图＋完整块/姓名QA适配',
            'adapted_rebuilt_short': '修复构建＋旧短窗QA',
            'adapted_rebuilt_blocks': '修复构建＋完整块/姓名QA适配'}
        lines.extend(['| 方案 | Multi-hop | Temporal | Open-domain | Single-hop | Overall |',
                      '|---|---:|---:|---:|---:|---:|'])
        for name, label in labels.items():
            qa = results[name]['qa']; cells = []
            for category in ('1', '2', '3', '4'):
                row = qa['category_stats'][category]
                cells.append(f"{row['correct']}/{row['total']}（{pct(row['accuracy'])}）")
            cells.append(f"{qa['correct']}/{qa['scored']}（{pct(qa['accuracy'])}）")
            lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
        lines.append('')
        for name, label in list(labels.items())[1:]:
            result = results[name]; pair = result['vs_historical']; qa = result['qa']; calls = result['call_audit']
            lines.extend([f"{label}：对历史合并基线统一相同question/gold/answer评分后，救回{pair['rescued']}题、翻错{pair['regressed']}题；统一口径新分{pair['candidate_snapshot_correct']}/1540，原评分冲突{len(pair['conflicting_raw_grades'])}项。QA调用{calls['qa_calls']}次、平均{calls['mean_qa_calls']:.3f}次/题，独立决策调用0，失败{qa['errors']}。", ''])
        original = results['historical']['qa']; complete = results['adapted_rebuilt_blocks']['qa']
        same_graph = results['adapted_existing_blocks']['qa']
        pair = results['adapted_rebuilt_blocks']['vs_same_graph_short']
        lines.extend([f"完整修复版为{complete['correct']}/1540（{pct(complete['accuracy'])}），较原合并基线多对{complete['correct'] - original['correct']}题；本轮最高为原图＋QA适配{same_graph['correct']}/1540（{pct(same_graph['accuracy'])}），比完整修复版多{same_graph['correct'] - complete['correct']}题。新图配完整块相对同图短窗救回{pair['rescued']}、翻错{pair['regressed']}、净增{pair['rescued'] - pair['regressed']}题。本轮未证明重建图谱超过同图QA适配。", ''])
        lines.extend(['主表保留各轮原始Judge评分。QA适配包含完整块展示与姓名/人物角色说明；新构建包含顺序与姓名修复，并受LLM构建随机性影响，不能把重建前后差值全部归因为排序。', ''])
    lines.extend(['代码/配置：`strategy_sweep_20261105/locomo_adapted_plan_20261107.json`；结果和构建manifest：`locomo_adaptation_20261107/`；最终核验与逐题对照：`locomo_adapted_outcome_20261107.json`。', ''])
    return lines


def locomo_repaired_ablation_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    plan_path = root / 'locomo_repaired_ablation_plan_20261107.json'
    if not plan_path.exists():
        return []
    plan = json.loads(plan_path.read_text())
    lines = ['## 修复图谱Full独立重复与三组QA消融（2026-11-07）', '',
        '固定上一轮修复后的10个图谱，GPT-4.1-mini回答、GPT-4o-mini评分，每组1540题，QA并行50。四组使用独立新输出，重新召回和回答；只在同一组失败恢复时保留已评分CORRECT/WRONG。本轮独立重复的Full作为三项消融的唯一对照，不挑选两次Full中更高的一次。', '',
        '消融均为同图QA访问消融，离线构建流程保留：①屏蔽Layer0/原文反查，并禁止经Fragment扩展；②屏蔽Layer3及以上的召回、候选、扩展路径与最终证据；③保留初始向量召回及其直接原文证据，一次合并回答，不取邻居/语义扩展候选、不做图扩展。其余完整块、姓名、日期、提示词和检索参数沿用修复版Full。', '',
        '泄漏核验：静态调用链和5项离线标记测试通过；改变gold、category和标注evidence后，真实QA prompt完全相同，金标仅在回答后的Judge调用出现。构建转换只使用会话文本、姓名和日期，忽略QA标注及附带摘要；客户端每次新建消息，不复用Judge上下文。金标另用于断点身份校验和离线指标。历史策略选择及错题分析使用过评测反馈，因此这里确认直接答案泄漏，不宣称该数据集从未用于开发。', '']
    outcome_path = root / 'locomo_repaired_ablation_outcome_20261107.json'
    labels = {'full_repeat': 'Full（本轮独立重复）', 'without_fragment': 'w/o Fragment（Layer0）',
              'without_abstraction': 'w/o Abstraction（Layer3+）', 'without_expansion': 'w/o Expansion（初始召回一次回答）'}
    if not outcome_path.exists():
        lines.extend(['| 方案 | 已记录 | 有效评分 | 完成后正确率 |', '|---|---:|---:|---:|'])
        for arm, label in labels.items():
            path = root / 'locomo_repaired_ablations_20261107' / ('repaired_qa_' + arm) / 'qa_full/results.json'
            data = json.loads(path.read_text()) if path.exists() else {}
            parts = list(conversation_files(path.parent))
            rows = ([r for p in parts for r in json.loads(p.read_text()).get('results', [])] if parts
                    else [r for c in data.get('conversation_results', []) for r in c['result']['results']])
            scored = [r for r in rows if r.get('evaluation')]
            score = (f"{sum(r['evaluation']['score'] for r in scored)}/1540（{pct(sum(r['evaluation']['score'] for r in scored) / 1540)}）"
                     if data.get('status') == 'complete' and len(scored) == 1540 else '待完成')
            lines.append(f"| {label} | {len(rows)}/1540 | {len(scored)}/1540 | {score} |")
        lines.append('')
    else:
        outcome = json.loads(outcome_path.read_text()); results = outcome['results']
        lines.extend(['| 方案 | Multi-hop | Temporal | Open-domain | Single-hop | Overall |',
                      '|---|---:|---:|---:|---:|---:|'])
        ordered = [('previous', '上一轮修复Full（参考）', outcome['previous_full'])] + [
            (arm, label, results[arm]['qa']) for arm, label in labels.items()]
        for arm, label, qa in ordered:
            cells = [f"{qa['category_stats'][cat]['correct']}/{qa['category_stats'][cat]['total']}（{pct(qa['category_stats'][cat]['accuracy'])}）"
                     for cat in ('1', '2', '3', '4')]
            cells.append(f"{qa['correct']}/{qa['scored']}（{pct(qa['accuracy'])}）")
            lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
        pair = outcome['repeat_vs_previous']
        lines.extend(['', f"独立Full重复对上一轮：救回{pair['rescued']}、翻错{pair['regressed']}；统一相同question/gold/answer评分后的本轮{pair['candidate_snapshot_correct']}/1540，原评分冲突{len(pair['conflicting_raw_grades'])}项。", ''])
        for arm, label in labels.items():
            row = results[arm]; audit = row['audit']; calls = audit['calls']
            lines.extend([f"{label}：审计{calls['questions_checked']}题，QA调用{calls['qa_calls']}次、平均{calls['mean_qa_calls']:.3f}次/题，独立决策0次，图扩展{calls['expansion_calls']}次；屏蔽节点{audit['masked_nodes']}个，原文展示最高{audit['max_original_tokens']} tokens，最终失败{row['qa']['errors']}。", ''])
            if arm != 'full_repeat':
                pair = row['vs_full_repeat']
                lines.extend([f"对本轮Full：救回{pair['rescued']}、翻错{pair['regressed']}；统一评分口径后的消融{pair['candidate_snapshot_correct']}/1540，原评分冲突{len(pair['conflicting_raw_grades'])}项。主表保留各轮原始Judge评分。", ''])
        full = results['full_repeat']['qa']; fragment = results['without_fragment']['qa']
        abstraction = results['without_abstraction']['qa']; expansion = results['without_expansion']['qa']
        lines.extend([f"本轮结果：去原文少对{full['correct'] - fragment['correct']}题（{100 * (full['accuracy'] - fragment['accuracy']):.2f}个百分点）；去高层抽象多对{abstraction['correct'] - full['correct']}题；不扩展少对{full['correct'] - expansion['correct']}题。高层与扩展的总体差值很小，本轮不能据此证明它们提升LOCOMO整体准确率。高层的开放域分项仍从{full['category_stats']['3']['correct']}/96降至{abstraction['category_stats']['3']['correct']}/96，各类别变化按主表完整保留。", ''])
        if expansion['online_cost_usd'] is not None and full['online_cost_usd'] is not None:
            lines.extend([f"不扩展：QA调用{expansion['online_llm_calls']} vs Full {full['online_llm_calls']}，减少{100 * (1 - expansion['online_llm_calls'] / full['online_llm_calls']):.2f}%；成功QA账本估算成本${expansion['online_cost_usd']:.4f} vs ${full['online_cost_usd']:.4f}，减少{100 * (1 - expansion['online_cost_usd'] / full['online_cost_usd']):.2f}%（不含Judge）。平均QA时延{expansion['latency_seconds']['mean']:.2f} vs {full['latency_seconds']['mean']:.2f}秒，时间差异仅作为本轮观测。", ''])
    lines.extend(['配置/代码指纹：`locomo_repaired_ablation_plan_20261107.json`；泄漏审计：`locomo_leak_audit_20261107.json`；逐题结果：`locomo_repaired_ablations_20261107/`；汇总：`locomo_repaired_ablation_outcome_20261107.json`。', ''])
    return lines


def locomo_explicit_expansion_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    directory = root / 'locomo_explicit_expansion_20261107'
    if not (directory / 'plan.json').exists():
        return []
    lines = ['## 合并QA显式扩展决策修复与Full重跑（2026-11-07）', '',
        '上一轮Full与无扩展组逐题核验：无扩展组1540题均只有1次QA调用，图扩展、执行种子和新增节点均为0，没有偷偷触发扩展兜底。Full相对无扩展的分类净变化为Multi-hop +2、Temporal −5、Open-domain −1、Single-hop +7；不能把更早一次Full的分类成绩混作本轮对照。', '',
        '旧Full中333题实际扩展，其中276题的首次模型决定却是不需要更多证据；空种子时程序默认取前10个非Fragment召回节点，通常恰好是Layer1实体。Temporal的70道扩展题中60题没有首次模型扩展请求；实际扩展且Full错、无扩展对的5道Temporal题均走过这条自动路径。该统计说明执行器越过了合并决策，不能单独证明所有错题由扩展造成。', '',
        '修复后仅在模型明确返回need_more_evidence=true且提供合法种子时执行扩展；非法种子过滤，缺失/格式错误的决定不推断为扩展请求；不再自动取前10个实体。引用校验保留为诊断，不单独触发扩展；一次扩展没有新证据就停止，不自动放宽Fragment中间跳再查一次。最多2次图扩展、3次合并QA调用。旧的非合并QA流程保留。', '',
        '本次固定同一批10个修复图谱、相同初始检索/导航预览/完整块选窗/提示词，GPT-4.1-mini回答、GPT-4o-mini评分、并行50，独立重跑1540题。没有题型路由或答案复用；92项离线回归通过。该运行用于检验执行策略修复，不改变离线构建。', '']
    outcome_path = root / 'locomo_explicit_expansion_outcome_20261107.json'
    if not outcome_path.exists():
        result_dir = directory / 'explicit_full/qa_full'
        rows = [r for p in conversation_files(result_dir)
                for r in json.loads(p.read_text()).get('results', [])]
        scored = [r for r in rows if r.get('evaluation')]
        state = json.loads((directory / 'status.json').read_text()) if (directory / 'status.json').exists() else {}
        lines.extend([f"本次状态：{state.get('status', 'prepared')}；已记录{len(rows)}/1540，有效评分{len(scored)}/1540。完整成绩尚未确认。", ''])
    else:
        outcome = json.loads(outcome_path.read_text())
        lines.extend(['| 方案 | Multi-hop | Temporal | Open-domain | Single-hop | Overall |',
                      '|---|---:|---:|---:|---:|---:|'])
        entries = [('旧Full（本轮重复对照）', outcome['comparisons']['full_repeat']['qa']),
                   ('无扩展（初始召回一次回答）', outcome['comparisons']['without_expansion']['qa']),
                   ('修复执行器后的Full', outcome['qa'])]
        for label, qa in entries:
            cells = [f"{qa['category_stats'][cat]['correct']}/{qa['category_stats'][cat]['total']}（{pct(qa['category_stats'][cat]['accuracy'])}）"
                     for cat in ('1', '2', '3', '4')]
            cells.append(f"{qa['correct']}/1540（{pct(qa['accuracy'])}）")
            lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
        lines.append('')
        new_qa = outcome['qa']; old_qa = outcome['comparisons']['full_repeat']['qa']
        deltas = '、'.join(f"{label} {new_qa['category_stats'][cat]['correct'] - old_qa['category_stats'][cat]['correct']:+d}"
                          for cat, label in [('1', 'Multi-hop'), ('2', 'Temporal'), ('3', 'Open-domain'), ('4', 'Single-hop')])
        lines.extend([f"相对旧Full的原始净变化：{deltas}；Overall {new_qa['correct'] - old_qa['correct']:+d}题。原始整体准确率持平，不能宣称修复提高了总体正确率。", ''])
        for arm, label in [('full_repeat', '旧Full'), ('without_expansion', '无扩展')]:
            pair = outcome['comparisons'][arm]['paired']
            lines.extend([f"相对{label}：救回{pair['rescued']}、翻错{pair['regressed']}；统一相同question/gold/answer评分后，新Full {pair['candidate_snapshot_correct']}/1540，对照{pair['reference_snapshot_correct']}/1540，原评分冲突{len(pair['conflicting_raw_grades'])}项。主表保留原始评分。", ''])
        audit = outcome['audit']; calls = audit['calls']; qa = outcome['qa']
        lines.extend([f"执行审计：{calls['questions_checked']}题，{calls['qa_calls']}次QA调用，平均{calls['mean_qa_calls']:.3f}次/题，独立决策0次；{audit['expanded_questions']}题扩展，共{calls['expansion_calls']}次图调用；未授权扩展0次、编造种子0次、自动放宽路径重试0次。源图谱/缓存/关系计数和QA记忆索引保持，最终失败{qa['errors']}。", ''])
        if qa['online_cost_usd'] is not None:
            old = outcome['comparisons']['full_repeat']['qa']
            lines.extend([f"QA调用从{old['online_llm_calls']}降至{qa['online_llm_calls']}，减少{100 * (1 - qa['online_llm_calls'] / old['online_llm_calls']):.2f}%；成功QA账本估算成本${qa['online_cost_usd']:.4f}，旧Full ${old['online_cost_usd']:.4f}，减少{100 * (1 - qa['online_cost_usd'] / old['online_cost_usd']):.2f}%（不含Judge）；平均QA时延{qa['latency_seconds']['mean']:.2f}秒，旧Full {old['latency_seconds']['mean']:.2f}秒。不同运行时段的时延仅作观测。", ''])
        analysis_path = root / 'locomo_explicit_expansion_error_analysis_20261107.json'
        if analysis_path.exists():
            analysis = json.loads(analysis_path.read_text())
            lines.extend([f"旧有{analysis['old_temporal_harmed_expanded_cases_total']}道“扩展Full错、无扩展对”的Temporal题，这次救回{analysis['old_temporal_harmed_expanded_cases_recovered']}道：看乌龟的计划日期和收到感谢信日期均在不扩展时答对；IT入职时间、错误归一化日期和原文/金标冲突没有一起消失。另有反例：figurines购买日期旧Full扩展后答对，本次模型回答信息不足却不请求扩展，因此停止后仍错。修复执行器没有解决模型自身漏报证据缺口的问题。", ''])
        lines.extend(['本次新Full用于执行器修复验证；前文三项消融仍与各自同期的旧Full比较，不用新Full分项单独替换旧消融表。', ''])
    lines.extend(['旧扩展错题审计：`locomo_expansion_effect_audit_20261107.json`；新运行计划、状态、日志和逐题输出：`locomo_explicit_expansion_20261107/`；汇总：`locomo_explicit_expansion_outcome_20261107.json`；逐题变化分析：`locomo_explicit_expansion_error_analysis_20261107.json`；最终源图/缓存/代码/调用核验：`locomo_explicit_expansion_final_validation_20261107.json`。', ''])
    return lines


def locomo_fragment_access_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    directory = root / 'locomo_fragment_access_20261107'
    if not (directory / 'plan.json').exists():
        return []
    from experiment.run_locomo_fragment_access import BEFORE, token_summary
    from experiment.analyze_locomo_ablation import summarize_qa, model_cost
    lines = ['## 关闭自动反查原文：Full、无扩展与无高层抽象（2026-11-07）', '',
        '**设计定义更正：历史“无扩展”仍通过get_fragments_by_nodes沿边自动加载来源原文；0次扩展仅表示没有调用主动扩展接口，不等于只使用初始召回。历史成绩、tokens和原始答案均保留，按旧取证流程解释。**', '',
        '当前默认关闭自动来源反查；Fragment原文只从实际检索节点进入回答上下文。初始仍按2/10/20/5召回，Fragment的top2是上限，实际可为0、1或2；显式扩展后，在该次图查询真正到达的Fragment中按已有向量相似度取前2个，再复用完整块选窗。此前扩展分支的全库Fragment top2可能重复初始片段，使图上新片段未进入上下文，此处一起修复。Full前后比较包含这两项取证修正；无扩展不执行后一分支，前后差异对应自动反查的关闭。', '',
        '同一批10个修复图谱，GPT-4.1-mini回答、GPT-4o-mini评分，并行50；不重建、不缩小节点召回、不改提示词和选窗预算、不传gold或题型。三组各1540题，独立新输出；96项离线回归通过。新访问策略写入结果与断点签名，拒绝与旧反查成绩混合恢复。', '',
        '本次Full的修复前对照采用上一轮已移除自动top10种子兜底的1598调用版（1344/1540），与更早2055调用版分开。无Layer3+的旧组仍是更早的执行器，因此其前后tokens变化还包含决策执行修正；高层抽象的组件贡献以修复后同期Full对照为准。', '',
        '去Fragment的遮蔽本身有效：历史1540题的原文均为0；离线真实QA提示词测试确认，遮蔽开启时自动反查开关不改变提示词。但其历史执行器版本与新Full不同，旧成绩只作参考，不拼进新版同期消融表。去Abstraction仍保留实体/事件，历史上仍可反查原文，因此本轮重跑并与新Full配对。', '']
    labels = {'full': 'Full', 'without_expansion': '无扩展', 'without_abstraction': '无Layer3+'}
    outcome_path = root / 'locomo_fragment_access_outcome_20261107.json'
    outcome = json.loads(outcome_path.read_text()) if outcome_path.exists() else None
    before = outcome['before'] if outcome else {}
    if not outcome:
        for arm in labels:
            summary = summarize_qa(BEFORE[arm])
            before[arm] = {'qa': summary, 'tokens': token_summary(summary)}
    finished = outcome['results'] if outcome else {}
    if not outcome:
        for arm in labels:
            path = directory / arm / 'qa_full/results.json'
            data = json.loads(path.read_text()) if path.exists() else {}
            if (data.get('status') == 'complete'
                    and data.get('overall_summary', {}).get('total_evaluated') == 1540
                    and not data.get('overall_summary', {}).get('errors')):
                summary = summarize_qa(path)
                finished[arm] = {'qa': summary, 'tokens': token_summary(summary)}
    lines.extend(['**QA provider用量；不含Judge与embedding。M=1,000,000 tokens；成本沿用实验账本估算价格。**', '',
        '| 方案 | QA调用 | 输入tokens（M） | 输出tokens（M） | 总tokens（M） | 平均tokens/题 | QA估算成本 | 原始正确/1540 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for arm, label in labels.items():
        for stage, value in [('修复前', before[arm]),
                             ('修复后', finished.get(arm))]:
            if value is None:
                lines.append(f'| {label} {stage} | 待完成 | — | — | — | — | — | — |')
                continue
            qa, tokens = value['qa'], value['tokens']
            if tokens['ledger_complete']:
                cells = [str(tokens['calls']), f"{tokens['input_tokens'] / 1e6:.6f}",
                         f"{tokens['output_tokens'] / 1e6:.6f}", f"{tokens['total_tokens'] / 1e6:.6f}",
                         f"{tokens['tokens_per_question']:.1f}",
                         f"${model_cost('gpt-4.1-mini', tokens['input_tokens'], tokens['output_tokens']):.4f}"]
            else:
                cells = ['账本不完整'] + ['—'] * 5
            lines.append('| ' + label + ' ' + stage + ' | ' + ' | '.join(cells) +
                         f" | {qa['correct']}（{pct(qa['accuracy'])}） |")
    lines.append('')
    lines.extend(['Full保留原有邻居/语义候选预览与连接边；无扩展跳过这些导航输入。因此Full与无扩展的tokens差额包含导航提示词开销及后续回答，不能全部解释成追加扩展调用的成本。', ''])
    if outcome:
        results = outcome['results']
        lines.extend(['| 修复后同期方案 | Multi-hop | Temporal | Open-domain | Single-hop | Overall |',
                      '|---|---:|---:|---:|---:|---:|'])
        for arm, label in labels.items():
            qa = results[arm]['qa']
            cells = [f"{qa['category_stats'][cat]['correct']}/{qa['category_stats'][cat]['total']}（{pct(qa['category_stats'][cat]['accuracy'])}）"
                     for cat in ('1', '2', '3', '4')]
            cells.append(f"{qa['correct']}/1540（{pct(qa['accuracy'])}）")
            lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
        lines.append('')
        for arm, label in labels.items():
            old, new = before[arm], results[arm]
            tokens = new['tokens']; audit = new['audit']; calls = audit['calls']
            if tokens['ledger_complete'] and old['tokens']['ledger_complete']:
                delta = tokens['total_tokens'] - old['tokens']['total_tokens']
                lines.extend([f"{label}前后：总QA tokens {delta:+,}（{100 * delta / old['tokens']['total_tokens']:+.2f}%），原始正确数{new['qa']['correct'] - old['qa']['correct']:+d}题。", ''])
            lines.extend([f"{label}审计：{calls['questions_checked']}题，自动反查{audit['source_fragment_lookup_calls']}次；首轮Fragment数量分布{audit['initial_fragment_counts']}；{audit['expanded_questions']}题发生显式扩展，共{calls['expansion_calls']}次，平均QA调用{calls['mean_qa_calls']:.3f}次/题；失败{new['qa']['errors']}。", ''])
            pair = new['vs_before']
            lines.extend([f"对各自旧流程，统一相同question/gold/answer评分：新{pair['candidate_snapshot_correct']}/1540、旧{pair['reference_snapshot_correct']}/1540，救回{pair['rescued']}、翻错{pair['regressed']}，原始评分冲突{len(pair['conflicting_raw_grades'])}项。主表保留原始Judge评分。", ''])
            if arm != 'full':
                pair = new['vs_new_full']
                lines.extend([f"对修复后同期Full：{label}统一评分为{pair['candidate_snapshot_correct']}/1540，Full {pair['reference_snapshot_correct']}/1540；救回{pair['rescued']}、翻错{pair['regressed']}，原评分冲突{len(pair['conflicting_raw_grades'])}项。", ''])
        old_gap = before['full']['qa']['correct'] - before['without_expansion']['qa']['correct']
        new_gap = results['full']['qa']['correct'] - results['without_expansion']['qa']['correct']
        lines.extend([f"Full对无扩展的原始净优势从{old_gap}题变为{new_gap}题；修复后分项净变化为Multi-hop +9、Temporal −6、Open-domain +4、Single-hop +17。该结果支持自动原文补充掩盖了两种QA流程的差距，但Temporal仍未表现出收益；Full额外的导航输入与扩展一起构成这组对照。", '',
            f"去Layer3+本轮{results['without_abstraction']['qa']['correct']}/1540，对照Full {results['full']['qa']['correct']}/1540；总体原始成绩多{results['without_abstraction']['qa']['correct'] - results['full']['qa']['correct']}题，未显示高层抽象的总体准确率增益。差值很小，不能据单次运行断言高层稳定有害。", ''])
        context_path = root / 'locomo_fragment_access_context_audit_20261107.json'
        if context_path.exists():
            context = json.loads(context_path.read_text())['arms']['full']['means']
            old, new = context['reference'], context['candidate']
            lines.extend([f"Full首轮原文展示均值从{old['initial_original_tokens_mean']:.1f}降至{new['initial_original_tokens_mean']:.1f} tokens，块数从{old['initial_original_blocks_mean']:.1f}降至{new['initial_original_blocks_mean']:.1f}；首轮实际Fragment数为0/1/2的题数337/230/973。完整输入还包含结构化节点、说明与导航，故总tokens降幅小于原文部分降幅。", ''])
        lines.extend(['三组源图/cache/manifest/关系计数与记忆索引保持。历史去Fragment 1264/1540（82.08%）的遮蔽有效；该组未作为本轮同期重跑项，不能与新Full直接构成严格单变量分差。', ''])
    else:
        state = json.loads((directory / 'status.json').read_text()) if (directory / 'status.json').exists() else {}
        lines.extend([f"运行状态：{state.get('status', 'prepared')}；当前{state.get('active')}。", '',
                      '| 修复后方案 | 已记录 | 有效评分 |', '|---|---:|---:|'])
        for arm, label in labels.items():
            rows = [r for p in conversation_files(directory / arm / 'qa_full')
                    for r in json.loads(p.read_text()).get('results', [])]
            lines.append(f"| {label} | {len(rows)}/1540 | {sum(bool(r.get('evaluation')) for r in rows)}/1540 |")
        lines.append('')
    lines.extend(['计划、代码/源图签名、状态、日志与逐题结果：`locomo_fragment_access_20261107/`；汇总：`locomo_fragment_access_outcome_20261107.json`；Fragment遮蔽核验：`fragment_access_mask_audit_20261107.json`；上下文审计：`locomo_fragment_access_context_audit_20261107.json`；最终核验：`locomo_fragment_access_final_validation_20261107.json`。', ''])
    return lines


def locomo_fragment_window_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    directory = root / 'locomo_fragment_window_20261107'
    if not (directory / 'plan.json').exists():
        return []
    from experiment.analyze_locomo_ablation import model_cost
    lines = ['## 全部扩展Fragment统一选窗：Full重跑（2026-11-07）', '',
        '取消图扩展后的Fragment向量top2预筛：本轮实际沿图取到的全部新Fragment去重后进入证据候选池，再由既有完整块选窗器分配展示预算。候选池没有top2上限，展示仍限制为8000 tokens、最多12个Fragment/64块、每Fragment最多8块；初始Fragment top2、初始各层召回数、导航预览、提示词、图查询两跳/50节点/最多两次及每题最多3次合并QA调用均保留。自动原文反查继续关闭；没有全库Fragment补召回或额外LLM选片调用。', '',
        '复用同一批修复图谱，GPT-4.1-mini回答、GPT-4o-mini评分、并行50，独立重跑1540题Full。对照为上一轮严格取证但扩展Fragment预筛top2的Full 1315/1540；严格无扩展1291/1540作为已完成参考，其流程不经过本次修改的分支。99项离线回归通过，包含第三片段承载答案、20片段统一选窗/预算限制及历史top2重放检查。', '']
    outcome_path = root / 'locomo_fragment_window_outcome_20261107.json'
    if not outcome_path.exists():
        state = json.loads((directory / 'status.json').read_text()) if (directory / 'status.json').exists() else {}
        rows = [r for p in conversation_files(directory / 'full/qa_full')
                for r in json.loads(p.read_text()).get('results', [])]
        lines.extend([f"状态：{state.get('status', 'prepared')}；已记录{len(rows)}/1540，有效评分{sum(bool(r.get('evaluation')) for r in rows)}/1540。完成前不填最终成绩。", ''])
    else:
        outcome = json.loads(outcome_path.read_text()); new = outcome['results']['full']
        old = outcome['before']['full']; initial = outcome['before']['without_expansion']
        entries = [('扩展Fragment预筛top2（上轮Full）', old),
                   ('全部扩展Fragment统一选窗（本轮Full）', new),
                   ('严格无扩展（参考）', initial)]
        lines.extend(['| 方案 | Multi-hop | Temporal | Open-domain | Single-hop | Overall |',
                      '|---|---:|---:|---:|---:|---:|'])
        for label, value in entries:
            qa = value['qa']
            cells = [f"{qa['category_stats'][cat]['correct']}/{qa['category_stats'][cat]['total']}（{pct(qa['category_stats'][cat]['accuracy'])}）"
                     for cat in ('1', '2', '3', '4')]
            cells.append(f"{qa['correct']}/1540（{pct(qa['accuracy'])}）")
            lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
        lines.extend(['', 'QA provider用量，不含Judge与embedding；成本使用实验已有价格估算。', '',
            '| 方案 | QA调用 | 输入tokens（M） | 输出tokens（M） | 总tokens（M） | QA估算成本 |',
            '|---|---:|---:|---:|---:|---:|'])
        for label, value in entries:
            t = value['tokens']
            if t['ledger_complete']:
                lines.append(f"| {label} | {t['calls']} | {t['input_tokens'] / 1e6:.6f} | {t['output_tokens'] / 1e6:.6f} | {t['total_tokens'] / 1e6:.6f} | ${model_cost('gpt-4.1-mini', t['input_tokens'], t['output_tokens']):.4f} |")
            else:
                lines.append(f'| {label} | 账本不完整 | — | — | — | — |')
        qa = new['qa']; audit = new['audit']; pool = audit['fragment_pool']; calls = audit['calls']
        lines.extend(['', f"对上轮top2 Full，原始正确数{qa['correct'] - old['qa']['correct']:+d}题；对严格无扩展参考多{qa['correct'] - initial['qa']['correct']}题。独立全量重跑包含模型输出及候选遍历的波动，不将所有分差归因于新增片段。", ''])
        if new['tokens']['ledger_complete'] and old['tokens']['ledger_complete']:
            delta = new['tokens']['total_tokens'] - old['tokens']['total_tokens']
            lines.extend([f"总QA tokens相对上轮{delta:+,}（{100 * delta / old['tokens']['total_tokens']:+.2f}%），调用{old['tokens']['calls']}→{new['tokens']['calls']}。", ''])
        lines.extend([f"执行审计：{calls['questions_checked']}题，{audit['expanded_questions']}题发生显式扩展，共{calls['expansion_calls']}次；{pool['rounds_over_two']}次图查询拿到超过2个新Fragment，累计{pool['newly_reached_fragments']}个Fragment候选（按题/轮计次）全部入池，选窗前丢弃{pool['pre_window_fragments_dropped']}个；原文反查{audit['source_fragment_lookup_calls']}次，最大展示原文{audit['max_original_tokens']} tokens，失败{qa['errors']}。源图/cache/manifest/关系计数及记忆索引保持。", ''])
        for label, pair in [('上轮top2 Full', new['vs_before']), ('严格无扩展参考', outcome['vs_initial_only'])]:
            lines.extend([f"统一相同question/gold/answer评分，对{label}：新{pair['candidate_snapshot_correct']}/1540、参考{pair['reference_snapshot_correct']}/1540，救回{pair['rescued']}、翻错{pair['regressed']}，原评分冲突{len(pair['conflicting_raw_grades'])}项。原始主分保留。", ''])
        pair_path = root / 'locomo_fragment_window_pair_audit_20261107.json'
        if pair_path.exists():
            groups = json.loads(pair_path.read_text())['groups']
            expanded = groups['either_expanded']; quiet = groups['neither_expanded']
            over_two = groups.get('new_more_than_two_fragments', {})
            lines.extend([f"描述性配对分析（统一评分口径）：至少一轮扩展的{expanded['questions']}题净变化{expanded['new_correct'] - expanded['old_correct']:+d}，两轮均未扩展的{quiet['questions']}题净变化{quiet['new_correct'] - quiet['old_correct']:+d}；本轮出现超过2个Fragment候选的{over_two.get('questions', 0)}题净变化{over_two.get('new_correct', 0) - over_two.get('old_correct', 0):+d}。两轮首轮prompt哈希均不同，包含导航候选遍历等运行差异；这些子组不构成固定首轮决策的因果实验，不能用整体少4题断定“全部选窗”更差，也未能证明其整体收益。", ''])
        lines.extend(['本轮只新测Full；上节无扩展/无Layer3+消融继续以其同期1315题Full作对照，不将本轮1311题替换进旧消融表。', ''])
    lines.extend(['计划、代码/源图签名、状态、日志及逐题结果：`locomo_fragment_window_20261107/`；汇总：`locomo_fragment_window_outcome_20261107.json`；逐题配对：`locomo_fragment_window_pair_audit_20261107.json`；最终核验：`locomo_fragment_window_final_validation_20261107.json`。', ''])
    return lines


def qa_expansion_execution_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    path = root / 'qa_expansion_execution_audit_20261107.json'
    if not path.exists():
        return []
    audit = json.loads(path.read_text()); c = audit['counts']
    rerun_done = (root / 'locomo_expansion_fixed_outcome_20261107.json').exists()
    lines = ['## 扩展执行链路核查与修复（2026-11-07）', '',
        '核查对象是上一轮全部扩展Fragment选窗的1540题Full（1311/1540）。这里只回放图查询及离线执行，不新增QA或Judge评分；原始成绩不改写。', '',
        f"模型共{c['request_calls']}次返回need_more_evidence=true：{c['executed']}次有合法种子且预算足够，均执行了图查询；{c['budget_exhausted']}次已没有图预算；{c['missing_seeds']}次仍有预算但未给出种子，没有执行。未发现带合法种子且有预算的请求被静默丢弃。", '',
        f"答案为信息不足、但need_more_evidence=false共{c['insufficient_declined_budget_exhausted'] + c['insufficient_declined_with_budget']}次，其中{c['insufficient_declined_budget_exhausted']}次已耗尽图预算，不能算漏扩展；真正还有预算却停止的是{c['insufficient_declined_with_budget']}次（conv9 q8，Dave店铺员工数量）。空种子案例是conv0 q115（向日葵含义）。", '',
        '发现并复现两处执行问题：①Cypher原先按“节点＋路径长度”去重，先LIMIT 50，再由Python过滤已见节点；重复路径和旧节点可占满名额。conv7 q172游戏机问题中，第二次查询返回51条（含种子），只有49个不同节点，全部已见；先按节点取最短跳数、排除已见端点再限额，可取到3个新节点，其中2个Fragment。②原先第二次扩展后直接进入最终生成，未刷新关系候选；离线两跳样例复现新节点e3/e4均已进入上下文、e3→e4关系却缺失。', '']
    fixed = audit.get('after_fix')
    if fixed:
        probe = fixed['real_graph_replay']
        lines.extend([f"已修复并验证：真实Neo4j类回放新增{probe['new_nodes']}节点/{probe['new_fragment_nodes']}个Fragment，返回重复节点{probe['duplicate_return_nodes']}；允许路径经过已见节点，只排除返回端点。融合循环现在在最后一次回答前刷新候选/关系，继续按既有展示上限渲染。{fixed['regression_tests']}项离线回归通过，源图和cache保持。", '',
            '决策校验同时修复：仍有预算时，模型回答信息不足或明确列出缺失事实却拒绝检索，以及请求检索却不给合法种子，都会判为无效决策。由同一个合并回答调用最多纠正一次，让模型给出合法节点；不自动补前10个实体，也不因引用格式无效而擅自扩展。', '',
            f"调用边界：正常最多{fixed['normal_answer_call_cap']}次合并QA，只有决策纠正可额外{fixed['exceptional_repair_cap']}次、异常最多{fixed['exceptional_answer_call_cap']}次；图扩展仍最多{fixed['graph_expansion_cap']}次。预算为0或无扩展消融时不纠正、不追加检索，后者保持1次QA。访问/纠正策略写入断点签名，防止混合旧答案。", '',
            ('后续全量验证已完成，结果见下一节。3个新增节点证明修复了取证遗漏，不证明游戏机问题一定答对；1311/1540保留为修复前成绩。'
             if rerun_done else '修复尚未重新执行全量QA。3个新增节点证明修复了取证遗漏，不证明游戏机问题一定答对；1311/1540仍属于修复前版本。'), ''])
    lines.extend(['核查、真实图回放及修复核验：`qa_expansion_execution_audit_20261107.json`；修复前源码：`qa_expansion_audit_20261107/source_before/`；回归日志：`expansion_execution_tests_20261107.log`。核查共使用2次问题embedding（各19 tokens），没有新增回答/Judge调用。', ''])
    return lines


def locomo_expansion_fixed_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    directory = root / 'locomo_expansion_fixed_20261107'
    if not (directory / 'plan.json').exists():
        return []
    from experiment.analyze_locomo_ablation import model_cost
    lines = ['## 扩展执行修复后的Full重跑（2026-11-07）', '',
        '独立新输出重跑1540题Full，复用同一批修复图谱，GPT-4.1-mini回答、GPT-4o-mini评分、并行50。相对上一轮1311/1540，修正已见节点/重复路径占查询名额、最后回答前的关系刷新，并对矛盾或缺种子的检索决策最多做一次合并纠正。正常1–3次QA，只有纠正可额外1次；图查询仍最多2次、每次50个新邻居、两跳。原文反查关闭，所有实际扩展Fragment统一参加原选窗，初始召回及8000 tokens/12 Fragment/64块预算保留。', '',
        '105项离线回归和真实图只读回放已通过；QA模型、Judge、会话构建与源图不变。没有使用gold或题型路由，没有导入旧答案，失败恢复只保留同一新配置内已评分CORRECT/WRONG。', '']
    path = root / 'locomo_expansion_fixed_outcome_20261107.json'
    if not path.exists():
        state = json.loads((directory / 'status.json').read_text()) if (directory / 'status.json').exists() else {}
        rows = [r for p in conversation_files(directory / 'full/qa_full')
                for r in json.loads(p.read_text()).get('results', [])]
        lines.extend([f"状态：{state.get('status', 'prepared')}；已记录{len(rows)}/1540，有效评分{sum(bool(r.get('evaluation')) for r in rows)}/1540。尚未完成的成绩不填总分。", ''])
    else:
        outcome = json.loads(path.read_text()); new = outcome['results']['full']
        entries = [('修复前Full（全部扩展Fragment选窗）', outcome['before']['full']),
                   ('扩展执行修复Full（本轮）', new),
                   ('严格无扩展（历史参考）', outcome['before']['without_expansion'])]
        lines.extend(['| 方案 | Multi-hop | Temporal | Open-domain | Single-hop | Overall |',
                      '|---|---:|---:|---:|---:|---:|'])
        for label, value in entries:
            q = value['qa']
            cells = [f"{q['category_stats'][cat]['correct']}/{q['category_stats'][cat]['total']}（{pct(q['category_stats'][cat]['accuracy'])}）"
                     for cat in ('1', '2', '3', '4')]
            cells.append(f"{q['correct']}/1540（{pct(q['accuracy'])}）")
            lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
        lines.extend(['', 'QA provider用量，不含Judge与embedding；成本沿用实验价格估算。', '',
                      '| 方案 | QA调用 | 输入tokens（M） | 输出tokens（M） | 总tokens（M） | QA估算成本 |',
                      '|---|---:|---:|---:|---:|---:|'])
        for label, value in entries:
            t = value['tokens']
            if t['ledger_complete']:
                lines.append(f"| {label} | {t['calls']} | {t['input_tokens'] / 1e6:.6f} | {t['output_tokens'] / 1e6:.6f} | {t['total_tokens'] / 1e6:.6f} | ${model_cost('gpt-4.1-mini', t['input_tokens'], t['output_tokens']):.4f} |")
            else:
                lines.append(f'| {label} | 账本不完整 | — | — | — | — |')
        audit = new['audit']; calls = audit['calls']; e = audit['execution']
        lines.extend(['', f"执行核验：{calls['questions_checked']}题，{audit['expanded_questions']}题发生扩展，图查询{calls['expansion_calls']}次；合法且有预算的{e.get('eligible_requests', 0)}次请求均执行。纠正调用{e.get('repair_calls', 0)}次，涉及{e.get('questions_with_repair', 0)}题，{e.get('corrections_accepted', 0)}次纠正输出符合协议，{e.get('corrected_requests_executed', 0)}次纠正后实际扩展；4次QA的题目{e.get('four_call_questions', 0)}题。原文反查{audit['source_fragment_lookup_calls']}次，最终失败{new['qa']['errors']}。", ''])
        old = outcome['before']['full']
        lines.extend([f"原始正确数相对修复前{new['qa']['correct'] - old['qa']['correct']:+d}题；相对严格无扩展参考多{new['qa']['correct'] - outcome['before']['without_expansion']['qa']['correct']}题。该对照同时改变三项执行行为，不能把差值归到单一修复。", ''])
        if new['tokens']['ledger_complete'] and old['tokens']['ledger_complete']:
            delta = new['tokens']['total_tokens'] - old['tokens']['total_tokens']
            lines.extend([f"总QA tokens相对修复前{delta:+,}（{100 * delta / old['tokens']['total_tokens']:+.2f}%）。", ''])
        for label, pair in [('修复前Full', new['vs_before']), ('严格无扩展参考', outcome['vs_initial_only'])]:
            lines.extend([f"统一相同question/gold/answer评分，对{label}：新{pair['candidate_snapshot_correct']}/1540、参考{pair['reference_snapshot_correct']}/1540，救回{pair['rescued']}、翻错{pair['regressed']}，原评分冲突{len(pair['conflicting_raw_grades'])}项。主表保留原始Judge分。", ''])
        pair_path = root / 'locomo_expansion_fixed_pair_audit_20261107.json'
        if pair_path.exists():
            paired = json.loads(pair_path.read_text()); groups = paired['groups']
            expanded = groups['either_expanded']; quiet = groups['neither_expanded']
            repaired = groups.get('with_repair', {})
            lines.extend([f"描述性分组（统一评分）：至少一轮扩展的{expanded['questions']}题净变化{expanded['new_correct'] - expanded['old_correct']:+d}，两轮均未扩展的{quiet['questions']}题净变化{quiet['new_correct'] - quiet['old_correct']:+d}；首轮prompt完全相同的题数{groups['all'].get('same_initial_prompt', 0)}。独立重跑存在导航候选遍历及模型输出差异，不把总体增益全部归到执行修复。", '',
                f"本轮触发纠正的{repaired.get('questions', 0)}题，最终正确{repaired.get('new_correct', 0)}题；纠正解决了协议与执行遗漏，尚未在这3题上救回答案。历史核查中的向日葵、店铺员工数量、游戏机三题本轮均仍错，具体答案与轨迹保存在配对审计，不宣称这些例子已被答对。", ''])
        lines.extend(['源图/cache/manifest/关系计数与QA记忆索引保持。历史消融保留其同期Full对照，本轮Full不单独替换旧消融表。', ''])
    lines.extend(['计划、代码与源图签名、状态、日志和逐题结果：`locomo_expansion_fixed_20261107/`；汇总：`locomo_expansion_fixed_outcome_20261107.json`；逐题配对：`locomo_expansion_fixed_pair_audit_20261107.json`；最终核验：`locomo_expansion_fixed_final_validation_20261107.json`。', ''])
    return lines


def lme_structural_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    directory = root / 'lme_structural_20261107'
    if not (directory / 'plan.json').exists():
        return []
    labels = {'full': '本轮Full', 'without_expansion': '不扩展', 'without_fragment': '去Fragment',
              'without_abstraction': '去Layer3+', 'layer3_only': '保留Layer≤3'}
    lines = ['## LongMemEval当前Full与四项层级/扩展消融（2026-11-07）', '',
        '同一批430个已完成图谱，五类题数为Temporal 133、Multi-session 133、Knowledge-update 78、Preference 30、Assistant 56；复用7688实例和原缓存。每组独立回答430题，GPT-4.1-mini QA、GPT-4o-mini Judge，各50并行，依次运行五组；完整题目集、QA/Judge提示词、提问日期适配及原文选窗策略共用。103项离线回归通过。', '',
        'Full采用当前严格取证流程与原始初始召回预算，关闭节点到来源Fragment的自动反查，实际扩展Fragment全部入池后统一选窗。正常最多3次合并回答，矛盾决策可额外补正1次，图查询最多2次。不扩展组严格一次回答、0图查询、无图/语义导航预览；去Fragment屏蔽Layer0、原文入口及经过Fragment的路径；去高层抽象屏蔽Layer3及以上；保留Layer≤3屏蔽Layer4及以上。', '',
        '**这些是QA可见层消融，离线构建保留。** 层屏蔽同时作用于内存节点/边、向量候选、导航预览、Neo4j路径与回答上下文，记录实际移除节点数；原cache和Neo4j不删除。新输出仅导入构建元数据，不导入旧QA/Judge答案，恢复时保留同一配置内已评分CORRECT/WRONG。题型只用于范围和离线报告，回答端只接收问题及提问日期。', '',
        '历史适配Full 346/430（80.47%）属于更早的取证/执行流程，本表以同期独立重跑的当前Full为对照，不把历史成绩拼入新消融表。全图606996节点：Layer0/1/2/3/4为33526/282420/214163/76785/102；最高Layer4。', '']
    path = root / 'lme_structural_outcome_20261107.json'
    if not path.exists():
        state = json.loads((directory / 'status.json').read_text()) if (directory / 'status.json').exists() else {}
        lines.extend([f"状态：{state.get('status', 'prepared')}；未完成组不填总体准确率。", '',
                      '| 配置 | QA完成 / 430 | 有效评分 / 430 | 完整组成绩 |', '|---|---:|---:|---:|'])
        for arm, label in labels.items():
            p = directory / (arm + '.json'); data = json.loads(p.read_text()) if p.exists() else {}
            rows = data.get('results', []); qa = sum(bool(r.get('qa_ok')) for r in rows)
            scored = sum(bool(r.get('judge_ok')) for r in rows)
            score = f"{data['correct']}/430（{pct(data['correct'] / 430)}）" if scored == 430 else '—'
            lines.append(f'| {label} | {qa} | {scored} | {score} |')
    else:
        outcome = json.loads(path.read_text()); results = outcome['results']
        lines.extend(['| 类别 | ' + ' | '.join(labels.values()) + ' |', '|---|' + '---:|' * len(labels)])
        categories = [('temporal-reasoning', 'Temporal'), ('multi-session', 'Multi-session'),
                      ('knowledge-update', 'Knowledge-update'), ('single-session-preference', 'Preference'),
                      ('single-session-assistant', 'Assistant')]
        for category, label in categories:
            cells = []
            for arm in labels:
                q = results[arm]['summary'][category]
                cells.append(f"{q['correct']}/{q['total']}（{pct(q['accuracy'])}）")
            lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
        for title, four in [('原四类合计', True), ('五类合计', False)]:
            cells = []
            for arm in labels:
                q = results[arm]['original_four'] if four else {'correct': results[arm]['correct'], 'total': 430}
                cells.append(f"{q['correct']}/{q['total']}（{pct(q['correct'] / q['total'])}）")
            lines.append('| ' + title + ' | ' + ' | '.join(cells) + ' |')
        lines.extend(['', '| 配置 | QA调用 | 扩展题数 / 图查询 | 屏蔽节点 | 输入tokens | 输出tokens | 总QA tokens | QA估算成本 |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|'])
        for arm, label in labels.items():
            q = results[arm]; t = q['qa_usage']
            lines.append(f"| {label} | {t['calls']} | {q['expanded_questions']} / {q['calls']['expansion_calls']} | "
                         f"{q['masked_nodes']} | {t['input_tokens']:,} | {t['output_tokens']:,} | {q['qa_total_tokens']:,} | ${q['qa_cost_usd']:.4f} |")
        lines.extend(['', 'tokens与成本仅含QA provider，不含Judge与embedding；价格沿用实验配置。全部组有效评分430、最终失败0，原文自动反查0，记忆索引向量数保持；原cache.json/完成manifest的SHA256、所有缓存文件大小/mtime以及Neo4j节点分层/关系计数在各阶段保持。', '',
                      '| 相对同期Full（相同答案统一评分） | Full正确 | 消融正确 | 救回 / 翻错 | 原评分冲突 |',
                      '|---|---:|---:|---:|---:|'])
        for arm, label in labels.items():
            if arm == 'full':
                continue
            p = outcome['pairs'][arm]
            lines.append(f"| {label} | {p['reference_snapshot_correct']} | {p['candidate_snapshot_correct']} | +{p['rescued']} / -{p['regressed']} | {len(p['conflicting_raw_grades'])} |")
        groups = outcome['pairs']['layer3_only']['groups']
        lines.extend(['', '上述统一评分为派生配对口径，主表保留各轮原始Judge分，旧答案未被修改，也没有新增Judge复核调用。', '',
                      '| 保留Layer≤3的源图分组（统一评分） | 题数 | Full正确 | Layer≤3正确 | 救回 / 翻错 |',
                      '|---|---:|---:|---:|---:|'])
        for key, label in [('with_layer4', '源图存在Layer4'), ('without_layer4', '源图没有Layer4')]:
            g = groups.get(key)
            if g:
                lines.append(f"| {label} | {g['questions']} | {g['full_correct']} | {g['ablation_correct']} | +{g['rescued']} / -{g['regressed']} |")
        lines.extend(['', '仅102个Layer4节点分布于部分题目；没有Layer4的图上没有被删除的高层节点，该组分差不能解释为Layer4贡献。独立作答、候选遍历与评分仍有波动；不扩展还移除了导航预览，因此它比较的是完整初始证据模式与Full流程，不能把差值全部归到扩展API调用本身。', ''])
    lines.extend(['', '计划/源图与代码签名/状态/日志：`lme_structural_20261107/`；各配置主结果为`<arm>.json`，逐题journal和每轮原文/prompt证据分别合并为`<arm>_journal.jsonl`与`<arm>_evidence.jsonl`，每条记录保留原路径和SHA256；汇总与配对：`lme_structural_outcome_20261107.json`；最终核验：`lme_structural_final_validation_20261107.json`。入口：`experiment/run_longmemeval_adapted.py --ablation-suite`。', ''])
    return lines


def lme_support_edge_report_lines():
    path = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105/lme_support_edges_20261110/outcome.json'
    if not path.exists():
        return []
    outcome = json.loads(path.read_text())
    full = outcome['results']['full']
    candidate = outcome['results']['without_support_edges']
    metrics = outcome['candidate_metrics']
    pair = outcome['pair']
    types = ['temporal-reasoning', 'multi-session', 'knowledge-update',
             'single-session-preference', 'single-session-assistant']
    lines = ['## LongMemEval仅去高层支持边（2026-11-10）', '',
        '复用同一批430个完成图，仅在QA视图屏蔽高层节点（Layer≥3）指向更低层节点的CONTAINS支持边；全部节点、抽象文本和其他关系保留，离线构建不变。Full为本轮同期当前代码重跑，两组代码签名、题目、图、prompt、模型、预算和并发一致，唯一QA开关差异为支持边。GPT-4.1-mini QA、GPT-4o-mini Judge，QA/Judge各50并行；主结果、journal和evidence分别集中保存，没有重建图或生成逐题散文件。', '',
        f"实际屏蔽{metrics['masked_support_edges']:,}条支持边、0个节点。主表保留原始Judge成绩；相同答案统一评分仅作派生配对。", '',
        '| 类别 | Full | 去高层支持边 |', '|---|---:|---:|']
    for kind in types:
        a = full['summary'][kind]
        b = candidate['summary'][kind]
        lines.append(f"| {kind} | {a['correct']}/{a['total']} | {b['correct']}/{b['total']} |")
    lines.extend([
        f"| 原四类合计 | {full['correct'] - full['summary']['single-session-assistant']['correct']}/374 | {candidate['original_four']['correct']}/374 |",
        f"| 五类合计 | {full['correct']}/430（{pct(full['correct'] / 430)}） | {candidate['correct']}/430（{pct(candidate['accuracy'])}） |", '',
        f"原始评分Full {full['correct']}→去支持边{candidate['correct']}，净变化{candidate['correct'] - full['correct']:+d}题；统一相同答案评分后为{pair['reference_snapshot_correct']}→{pair['candidate_snapshot_correct']}，救回{pair['rescued']}、翻错{pair['regressed']}，净变化{pair['candidate_snapshot_correct'] - pair['reference_snapshot_correct']:+d}题，相同答案原评分冲突{len(pair['conflicting_raw_grades'])}项。", '',
        f"QA调用{metrics['qa_usage']['calls']}次，输入/输出tokens为{metrics['qa_usage']['input_tokens']:,}/{metrics['qa_usage']['output_tokens']:,}，QA估算成本${metrics['qa_cost_usd']:.4f}；QA均值/P50/P95为{metrics['qa_seconds']['mean']:.2f}/{metrics['qa_seconds']['p50']:.2f}/{metrics['qa_seconds']['p95']:.2f}秒。", '',
        '430题全部有效、错误0；各namespace实际屏蔽数与Neo4j独立计数一致，源图计数、430个源缓存SHA256及记忆索引均保持。本组差值很小，不能据此宣称支持边具有稳定整体收益。', '',
        '产物：`lme_support_edges_20261110/`中的同期`full_current.json`与`without_support_edges.json`、两组合并journal/evidence、`preflight.json`、运行日志与`outcome.json`；早期非同期Full 337的对照仅在outcome中保留为历史参考。', ''])
    return lines


def locomo_abstraction_sources_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    directory = root / 'locomo_abstraction_sources_full_20261107'
    if not (directory / 'plan.json').exists():
        return []
    plan = json.loads((directory / 'plan.json').read_text())
    from experiment.analyze_locomo_ablation import model_cost
    identical = sum(r['identical_fragment_ids_text_dates'] for r in plan['source']['raw_fragment_comparison'])
    lines = ['## Fragment-based与Event-grounded构建图使用当前Full（2026-11-07）', '',
        '补齐抽象取证来源的当前QA对照：Fragment-based指Layer3抽象直接以Fragment为依据，仍保留Layer1/2；Event-grounded以事件为依据。这与QA阶段屏蔽Fragment层的消融不同。复用同批次`locomo_ab_fragment_0..9`与`locomo_ab_event_current_0..9`，两组各1540题独立新回答，GPT-4.1-mini QA、GPT-4o-mini Judge，共享50线程。', '',
        f'Fragment图4118节点、Event图4276节点，各272个Fragment；{identical}/10个会话的Fragment ID、原文与日期完全相同。构建元数据、80个缓存文件SHA256、FAISS维度/向量数及Neo4j逐层节点/关系计数在前后核对。两组QA参数完全一致：原始初始召回预算、关闭自动来源反查、全部实际扩展Fragment统一选窗、当前合并QA与单次矛盾决策补正，图查询最多2次。沿用通过103项离线检查的QA核心；本轮源图/入口另行核验。', '',
        '独立构建仍存在抽取/抽象随机性，Layer1/2结果也可能不同；这是两种完整构建结果在相同QA下的比较。两组保留其同批原始输入格式，当前修复输入图的1326/1540仅为跨构建参考。没有重建、导入旧答案或使用题型/gold路由；本轮不保存大体积最终prompt副本，逐题答案、引用、节点与扩展轨迹保留。', '']
    path = root / 'locomo_abstraction_sources_full_outcome_20261107.json'
    if not path.exists():
        state = json.loads((directory / 'status.json').read_text()) if (directory / 'status.json').exists() else {}
        lines.extend([f"状态：{state.get('status', 'prepared')}；未完成组不填总体准确率。", '',
                      '| 构建来源 | 已记录 | 有效评分 / 1540 |', '|---|---:|---:|'])
        for arm, label in [('fragment_source', 'Fragment-based'), ('event_current', 'Event-grounded')]:
            rows = [r for p in conversation_files(directory / arm / 'qa_full')
                    for r in json.loads(p.read_text()).get('results', [])]
            lines.append(f"| {label} | {len(rows)} | {sum(bool(r.get('evaluation')) for r in rows)} |")
    else:
        outcome = json.loads(path.read_text())
        entries = [('Fragment-based＋旧QA', outcome['before']['fragment_source']),
                   ('Event-grounded＋旧QA', outcome['before']['event_current']),
                   ('Fragment-based＋当前Full', outcome['results']['fragment_source']),
                   ('Event-grounded＋当前Full', outcome['results']['event_current'])]
        lines.extend(['| 构建来源与QA | Multi-hop | Temporal | Open-domain | Single-hop | Overall |',
                      '|---|---:|---:|---:|---:|---:|'])
        for label, value in entries:
            q = value['qa']
            cells = [f"{q['category_stats'][c]['correct']}/{q['category_stats'][c]['total']}（{pct(q['category_stats'][c]['accuracy'])}）"
                     for c in ('1', '2', '3', '4')]
            cells.append(f"{q['correct']}/1540（{pct(q['accuracy'])}）")
            lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
        lines.extend(['', '| 当前Full使用的图 | QA调用 | 扩展题数 / 图查询 | 补正调用 | 输入tokens | 输出tokens | 总QA tokens | QA估算成本 |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|'])
        for arm, label in [('fragment_source', 'Fragment-based'), ('event_current', 'Event-grounded')]:
            value = outcome['results'][arm]; a = value['audit']; t = value['tokens']
            usage = (f"{t['input_tokens']:,} | {t['output_tokens']:,} | {t['total_tokens']:,} | "
                     f"${model_cost('gpt-4.1-mini', t['input_tokens'], t['output_tokens']):.4f}") if t['ledger_complete'] else '账本不完整 | — | — | —'
            lines.append(f"| {label} | {a['calls']['qa_calls']} | {a['expanded_questions']} / {a['calls']['expansion_calls']} | "
                         f"{a['execution'].get('repair_calls', 0)} | {usage} |")
        p = outcome['fragment_vs_event']
        lines.extend(['', 'tokens/成本仅含QA provider，不含Judge和embedding；按实验配置价格估算。', '',
            f"同一当前Full下，相同question/gold/answer统一评分：Fragment-based {p['candidate_snapshot_correct']}/1540，Event-grounded {p['reference_snapshot_correct']}/1540；Fragment救回{p['rescued']}、翻错{p['regressed']}，相同答案原评分冲突{len(p['conflicting_raw_grades'])}项。主表保留原始Judge成绩，不以派生口径覆盖原答案。", ''])
        repeated = outcome['event_repeat_vs_previous']
        lines.extend([f"同图Event上轮1308/1540的重复参考：本轮原始{outcome['results']['event_current']['qa']['correct']}/1540；统一评分后救回{repeated['rescued']}、翻错{repeated['regressed']}。重复差异包含生成与导航遍历波动，不将小分差直接归因于构建来源。", '',
            '两组1540题均完成；原文反查0，显式且有预算的合法扩展请求均执行，实际扩展Fragment全部入池，原文/图/QA调用预算通过核验。源图/cache/构建记录/关系计数与记忆索引保持，历史原始结果不改写。', ''])
    lines.extend(['', '计划/状态/日志/逐题结果：`locomo_abstraction_sources_full_20261107/`；汇总与配对：`locomo_abstraction_sources_full_outcome_20261107.json`；最终核验：`locomo_abstraction_sources_full_final_validation_20261107.json`。入口：`experiment/run_locomo_fragment_access.py run --abstraction-sources`。', ''])
    return lines


def current_full_gpt5_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    directory = root / 'locomo_full_gpt5_mini_20261108'
    if not (directory / 'plan.json').exists():
        return []
    from experiment.analyze_locomo_ablation import model_cost
    lines = ['## 历史Event图上的Full：GPT-5-mini QA（2026-11-08）', '',
        '图谱范围更正：这一组使用历史`locomo_ab_event_current_*`（4276节点），不代表修复后重建的`locomo_adapt_fixed_20261107_*`（4383节点）。按用户指定，最新图上的模型对照另列，结果不混用。', '',
        '复用刚完成抽象来源对照中的Event-grounded图`locomo_ab_event_current_0..9`，只将QA从GPT-4.1-mini换为GPT-5-mini；以同图同Full的1317/1540为参考。Judge仍为GPT-4o-mini，初始召回/导航/严格Fragment访问/原文选窗/扩展和补正预算相同，1540题，并行50。图谱保留原GPT-4.1-mini构建结果，不重建。', '',
        '复用现有GPT-5-mini调用适配，固定reasoning_effort=medium、max_completion_tokens=8192；完成token预算同时覆盖推理与可见输出。接口真实探测已通过（单独1次，记录于model_probe.json，不计1540题主指标）。原始输出和已评分WRONG均保留；没有使用题型/gold路由。', '']
    path = root / 'locomo_full_gpt5_mini_outcome_20261108.json'
    if not path.exists():
        state = json.loads((directory / 'status.json').read_text()) if (directory / 'status.json').exists() else {}
        rows = [r for p in conversation_files(directory / 'event_current/qa_full')
                for r in json.loads(p.read_text()).get('results', [])]
        lines.extend([f"状态：{state.get('status', 'prepared')}，已记录{len(rows)}/1540，有效评分{sum(bool(r.get('evaluation')) for r in rows)}/1540。未完成不填总体准确率。", ''])
    else:
        outcome = json.loads(path.read_text()); old = outcome['before']['event_current']; new = outcome['results']['event_current']
        lines.extend(['| QA模型 | Multi-hop | Temporal | Open-domain | Single-hop | Overall |',
                      '|---|---:|---:|---:|---:|---:|'])
        for label, value in [('GPT-4.1-mini参考', old), ('GPT-5-mini', new)]:
            q = value['qa']
            cells = [f"{q['category_stats'][c]['correct']}/{q['category_stats'][c]['total']}（{pct(q['category_stats'][c]['accuracy'])}）" for c in ('1', '2', '3', '4')]
            cells.append(f"{q['correct']}/1540（{pct(q['accuracy'])}）")
            lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
        lines.extend(['', '| QA模型 | QA调用 | 输入tokens | 输出tokens | 总QA tokens | QA估算成本 |',
                      '|---|---:|---:|---:|---:|---:|'])
        for model, value in [('gpt-4.1-mini', old), ('gpt-5-mini', new)]:
            t = value['tokens']
            if t['ledger_complete']:
                lines.append(f"| {model} | {t['calls']} | {t['input_tokens']:,} | {t['output_tokens']:,} | {t['total_tokens']:,} | ${model_cost(model, t['input_tokens'], t['output_tokens']):.4f} |")
            else:
                lines.append(f'| {model} | 账本不完整 | — | — | — | — |')
        a = new['audit']; p = outcome['gpt5_vs_gpt41']
        lines.extend(['', '仅统计QA provider，不含Judge/embedding，估算沿用实验配置单价。GPT-5-mini输出tokens包含提供方报告的推理消耗，不能全部理解成可见答案变长；不同模型的tokens和费用要分别看。', '',
            f"执行核验：1540题，{a['expanded_questions']}题扩展、图查询{a['calls']['expansion_calls']}次；补正调用{a['execution'].get('repair_calls', 0)}，原文反查{a['source_fragment_lookup_calls']}，最终失败{new['qa']['errors']}。源图/cache/构建记录/关系计数与记忆索引保持。", '',
            f"相同question/gold/answer统一评分：GPT-5-mini {p['candidate_snapshot_correct']}/1540，GPT-4.1-mini {p['reference_snapshot_correct']}/1540；救回{p['rescued']}、翻错{p['regressed']}，相同答案原评分冲突{len(p['conflicting_raw_grades'])}项。主表保留原始Judge分。模型推理策略和输出预算随模型改变，本轮评估其现成适配配置。", ''])
    lines.extend(['计划/状态/日志/逐题结果：`locomo_full_gpt5_mini_20261108/`；汇总：`locomo_full_gpt5_mini_outcome_20261108.json`；最终核验：`locomo_full_gpt5_mini_final_validation_20261108.json`。入口：`experiment/run_locomo_fragment_access.py run --gpt5-full`。', ''])
    return lines


def rebuilt_model_comparison_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    directory = root / 'locomo_rebuilt_model_comparison_20261108'
    if not (directory / 'plan.json').exists():
        return []
    plan = json.loads((directory / 'plan.json').read_text())
    labels = {'deepseek_non_thinking': 'DeepSeek-V3.2 非思考',
              'deepseek_thinking': 'DeepSeek-V3.2 思考', 'gpt5_mini': 'GPT-5-mini medium'}
    lines = ['## 修复后重建图上的Full模型对照（2026-11-08）', '',
        '所有模型统一复用`locomo_adapt_fixed_20261107_0..9`：修复会话数值顺序与真实姓名后重新构建的4383节点图，缓存`locomo_adaptation_20261107/cache/`。只重跑QA，原预算当前Full；原文反查关闭，全部实际扩展Fragment参加选窗，最多2次图扩展及1次合并决策补正。GPT-4.1-mini参考为同图1326/1540。', '',
        'API来自用户指定的`/data/users/zzy/RUC/.env`。DeepSeek-V3.2思考组max_tokens=8192，以实际响应中的推理字段核验；GPT-5-mini沿用medium/8192适配。Judge均为GPT-4o-mini，两组同时运行、各1540题与50个问题线程（最多共100），不重建、无旧答案导入、无题型/gold路由。共享中转资源，时延不能单独归因于模型；调度见parallel_schedule.json。探测调用单独记录，不计入主指标。', '',
        '非思考模式尚未跑分：官方thinking开关、enable_thinking、reasoning_effort=none、reasoning.enabled=false、chat_template开关，以及不带thinking后缀的日期模型均实测仍返回推理内容及正数reasoning_tokens。当前中转没有确认可用的关闭方式，不能把它标作非思考结果。探测细节保留于model_probe*.json。', '',
        '120秒客户端超时的首轮试跑单独保存于`pilots/timeout120/`（75条已评分、58次超时重试），不计正式全量成绩。正式运行等待上限600秒、并行仍为50，全部重新回答，不导入试跑答案。中断试跑的token账本不完整，正式账本也不包含这笔试跑消耗。', '',
        '兼容修订`parser_resume_patch.json`已登记并通过107项离线回归：JSON列表/数字/对象答案转成文本，字符串不变；续跑恢复完整前次会话的usage、请求统计和模型模式元数据。原已评分CORRECT/WRONG均保留，仅补失败/缺失题。提示词、检索策略、图与模型参数不变，原执行指纹保留；部分检查点缺少完整usage时不报告全量token。', '']
    path = root / 'locomo_rebuilt_model_comparison_outcome_20261108.json'
    if not path.exists():
        state = json.loads((directory / 'status.json').read_text()) if (directory / 'status.json').exists() else {}
        lines.extend([f"状态：{state.get('status', 'prepared')}；当前组：{state.get('active', '—')}。", '',
            '| QA组 | 已记录 | 有效评分 |', '|---|---:|---:|'])
        for arm in plan['arms']:
            rows = [r for p in conversation_files(directory / arm / 'qa_full')
                    for r in json.loads(p.read_text()).get('results', [])]
            lines.append(f"| {labels[arm]} | {len(rows)}/1540 | {sum(bool(r.get('evaluation')) for r in rows)}/1540 |")
        lines.extend(['', '未完成时不报告总体准确率。', ''])
        interim = directory / 'gpt5_mini_completed_summary.json'
        if interim.exists():
            completed = json.loads(interim.read_text())
            lines.extend(['GPT-5-mini这一组已完成，先单独记录；DeepSeek仍在运行。', '',
                '| 已完成QA组 | Multi-hop | Temporal | Open-domain | Single-hop | Overall |',
                '|---|---:|---:|---:|---:|---:|'])
            for label, value in [('GPT-4.1-mini同图参考', completed['reference']), ('GPT-5-mini medium', completed['result'])]:
                q = value['qa']
                cells = [f"{q['category_stats'][c]['correct']}/{q['category_stats'][c]['total']}（{pct(q['category_stats'][c]['accuracy'])}）" for c in ('1', '2', '3', '4')]
                cells.append(f"{q['correct']}/1540（{pct(q['accuracy'])}）")
                lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
            t = completed['result']['tokens'];a = completed['result']['audit']
            lines.extend(['', f"GPT-5-mini成功QA调用{t['calls']}次、输入{t['input_tokens']:,}/输出{t['output_tokens']:,}/总{t['total_tokens']:,} tokens（不含Judge/embedding），图查询{a['calls']['expansion_calls']}次。完整账本与四类覆盖、调用预算、模式响应、源图保留核验已通过，最终失败0。", ''])
    else:
        from experiment.analyze_locomo_ablation import model_cost, PRICES
        outcome = json.loads(path.read_text())
        values = [('GPT-4.1-mini同图参考', 'gpt-4.1-mini', outcome['before']['deepseek_thinking'])]
        values.extend((labels[arm], plan['qa_models_by_arm'][arm], outcome['results'][arm]) for arm in plan['arms'])
        lines.extend(['| QA组 | Multi-hop | Temporal | Open-domain | Single-hop | Overall |',
                      '|---|---:|---:|---:|---:|---:|'])
        for label, model, value in values:
            q = value['qa']
            cells = [f"{q['category_stats'][c]['correct']}/{q['category_stats'][c]['total']}（{pct(q['category_stats'][c]['accuracy'])}）" for c in ('1', '2', '3', '4')]
            cells.append(f"{q['correct']}/1540（{pct(q['accuracy'])}）")
            lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
        lines.extend(['', '| QA组 | QA调用 | 输入tokens | 输出tokens | 总QA tokens | QA估算费用 |',
                      '|---|---:|---:|---:|---:|---:|---:|'])
        for label, model, value in values:
            t = value['tokens']
            price = f"${model_cost(model, t['input_tokens'], t['output_tokens']):.4f}" if model in PRICES else '未核价'
            if t['ledger_complete']:
                lines.append(f"| {label} | {t['calls']} | {t['input_tokens']:,} | {t['output_tokens']:,} | {t['total_tokens']:,} | {price} |")
            else:
                lines.append(f'| {label} | 账本不完整 | — | — | — | — |')
        lines.extend(['', '本轮同图对照中GPT-4.1-mini参考最高；DeepSeek思考组少66题（−4.29个百分点），GPT-5-mini少29题（−1.88个百分点）。', '',
            '仅统计成功QA provider回包，不含Judge与embedding；思考输出tokens包含提供方报告的推理消耗。DeepSeek未核价，费用不填0。DeepSeek组1次连接异常重试已恢复，该未回包请求没有usage；主表不等同于全部实验账单。9次探测与中断试跑消耗另列。主表保留原始Judge结果。', ''])
        for arm in plan['arms']:
            value = outcome['results'][arm]; a = value['audit']; p = value['vs_before']
            lines.append(f"{labels[arm]}：扩展{a['expanded_questions']}题，图查询{a['calls']['expansion_calls']}次，补正{a['execution'].get('repair_calls', 0)}次，自动原文反查{a['source_fragment_lookup_calls']}次，最终失败{value['qa']['errors']}。同答案统一评分后{p['candidate_snapshot_correct']}/1540，相对参考救回{p['rescued']}、翻错{p['regressed']}；原始评分冲突{len(p['conflicting_raw_grades'])}项。")
            if value['tokens']['ledger_complete'] and value['tokens']['calls'] > a['calls']['qa_calls']:
                lines.append(f"成功QA API回包{value['tokens']['calls']}次，最终逐题执行轨迹{a['calls']['qa_calls']}次；差额{value['tokens']['calls'] - a['calls']['qa_calls']}次为失败后补题前已发生的成功调用，已计入本轮账本。")
        lines.extend(['', '运行后核验源图、缓存、构建记录、关系计数与记忆索引保持。历史4276节点图的1301/1317分另行保留，不混入此同图对照。', ''])
    lines.extend(['入口：`experiment/run_locomo_fragment_access.py run --rebuilt-models`；计划/模式探测/状态/日志/逐题输出：`locomo_rebuilt_model_comparison_20261108/`；汇总：`locomo_rebuilt_model_comparison_outcome_20261108.json`；最终核验：`locomo_rebuilt_model_comparison_final_validation_20261108.json`。', ''])
    return lines


def v4_model_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    directory = root / 'locomo_v4_models_20261108'
    if not (directory / 'plan.json').exists():
        return []
    plan = json.loads((directory / 'plan.json').read_text())
    labels = {'v4_flash': 'DeepSeek-V4-Flash high', 'v4_pro': 'DeepSeek-V4-Pro high'}
    lines = ['## DeepSeek V4 Flash / Pro：修复图Full（2026-11-08）', '',
        '按用户要求，两种V4各独立回答LOCOMO全部1540题。统一复用`locomo_adapt_fixed_20261107_0..9`的4383节点修复重建图与现成索引；只做QA。Full提示词、原始召回预算、严格Fragment取证、全部扩展Fragment选窗、最多2次图查询及1次决策补正保持。无题型/gold路由，不导入历史答案。', '',
        'API读取`/data/users/zzy/RUC/.env`，精确请求`deepseek-v4-flash`、`deepseek-v4-pro`；两个独立接口探测实际返回同名模型。两组均thinking enabled、reasoning_effort=high、max_tokens=32768、timeout=600秒，Judge固定GPT-4o-mini；同时运行、各50个问题线程（最多共100）。参数依据[DeepSeek思考模式文档](https://api-docs.deepseek.com/guides/thinking_mode/)，具体请求与响应记录于model_probe.json。', '',
        '109项离线回归及每模型1道真实QA→Judge预检通过。2次接口探测与2道预检另存，不计正式1540题成绩和用量；预检分数未用于决定是否运行。后续仅恢复失败/缺失题，保留已评CORRECT与WRONG，并恢复已完成会话的usage及模型响应元数据。', '']
    lines.extend(['8192输出预算的预运行已单独归档于pilots/output8192/：Flash处理491题、Pro处理307题，分别出现9/2次空正文重试，旧客户端未记录这些空回包的usage。正式两组统一改32768并重新回答；旧预运行账本不完整，不计入主表，也不将全部空回包原因推断为长度限制。修复后先记录usage和结束原因再校验正文。', ''])
    path = root / 'locomo_v4_models_outcome_20261108.json'
    if not path.exists():
        state = json.loads((directory / 'status.json').read_text()) if (directory / 'status.json').exists() else {}
        lines.extend([f"状态：{state.get('status', 'prepared')}。", '',
            '| QA模型 | 已记录 | 有效评分 |', '|---|---:|---:|'])
        for arm in plan['arms']:
            rows = [r for p in conversation_files(directory / arm / 'qa_full')
                    for r in json.loads(p.read_text()).get('results', [])]
            lines.append(f"| {labels[arm]} | {len(rows)}/1540 | {sum(bool(r.get('evaluation')) for r in rows)}/1540 |")
        lines.extend(['', '未完成组不填总体准确率。', ''])
        for arm in plan['arms']:
            if state.get('arms', {}).get(arm, {}).get('status') != 'complete':
                continue
            from experiment.analyze_locomo_ablation import summarize_qa
            q = summarize_qa(directory / arm / 'qa_full/results.json')
            cells = [f"{q['category_stats'][c]['correct']}/{q['category_stats'][c]['total']}" for c in ('1','2','3','4')]
            lines.extend([f"{labels[arm]}已完成：{q['correct']}/1540（{pct(q['accuracy'])}），最终失败{q['errors']}；Multi-hop/Temporal/Open-domain/Single-hop依次为{' / '.join(cells)}。另一组完成后再汇总完整对照。", ''])
    else:
        from experiment.analyze_locomo_ablation import PRICES, model_cost
        outcome = json.loads(path.read_text())
        values = [('GPT-4.1-mini同图参考', 'gpt-4.1-mini', outcome['before']['v4_flash'])]
        previous_path = root / 'locomo_rebuilt_model_comparison_outcome_20261108.json'
        if previous_path.exists():
            previous = json.loads(previous_path.read_text())
            values.extend((label, model, previous['results'][arm]) for label, model, arm in (
                ('DeepSeek-V3.2思考参考', 'deepseek-v3.2', 'deepseek_thinking'),
                ('GPT-5-mini medium参考', 'gpt-5-mini', 'gpt5_mini')))
        values.extend((labels[arm], plan['qa_models_by_arm'][arm], outcome['results'][arm]) for arm in plan['arms'])
        lines.extend(['| QA模型 | Multi-hop | Temporal | Open-domain | Single-hop | Overall |',
            '|---|---:|---:|---:|---:|---:|'])
        for label, model, value in values:
            q = value['qa']
            cells = [f"{q['category_stats'][c]['correct']}/{q['category_stats'][c]['total']}（{pct(q['category_stats'][c]['accuracy'])}）" for c in ('1','2','3','4')]
            cells.append(f"{q['correct']}/1540（{pct(q['accuracy'])}）")
            lines.append('| '+label+' | '+' | '.join(cells)+' |')
        lines.extend(['', '参考组来自此前完成的同图Full，没有在本轮重复调用。主表保留原始Judge分；相同question/gold/answer统一评分仅用于离线配对，不改写答案。', '',
            '| QA模型 | 已回包QA调用 | 输入tokens | 输出tokens | 总QA tokens | QA估算费用 |',
            '|---|---:|---:|---:|---:|---:|---:|'])
        for label, model, value in values:
            t = value['tokens']
            price = f"${model_cost(model,t['input_tokens'],t['output_tokens']):.4f}" if model in PRICES else '未核价'
            if t['ledger_complete']:
                lines.append(f"| {label} | {t['calls']} | {t['input_tokens']:,} | {t['output_tokens']:,} | {t['total_tokens']:,} | {price} |")
            else:
                lines.append(f'| {label} | 账本不完整 | — | — | — | — |')
        lines.extend(['', '用量统计QA provider回包，含空正文或截断后重试中已返回的usage，不含Judge/embedding及预检；输出包含提供方报告的推理tokens。V4未配置可核对的中转单价，费用保持未知。两组共享中转资源，不将墙钟时延差单独归因于模型。', ''])
        for arm in plan['arms']:
            value = outcome['results'][arm];a = value['audit'];p = value['vs_before']
            lines.append(f"{labels[arm]}：扩展{a['expanded_questions']}题、图查询{a['calls']['expansion_calls']}次、补正{a['execution'].get('repair_calls',0)}次，自动原文反查{a['source_fragment_lookup_calls']}，最终失败{value['qa']['errors']}。相对GPT-4.1-mini统一评分救回{p['rescued']}、翻错{p['regressed']}，候选{p['candidate_snapshot_correct']}/1540、参考{p['reference_snapshot_correct']}/1540，原评分冲突{len(p['conflicting_raw_grades'])}项。")
            m = [c[plan['qa_models_by_arm'][arm]] for c in value['model_response_metadata'].values()]
            empty = sum(x.get('empty_content_responses',0) for x in m)
            length = sum(x.get('length_finish_responses',0) for x in m)
            lines.append(f'该组空正文回包{empty}次，length结束{length}次，已返回的usage均计入账本；未回包网络失败没有可统计的usage。')
        pair = outcome['pro_vs_flash']
        lines.extend(['', f"Pro对Flash统一评分：救回{pair['rescued']}、翻错{pair['regressed']}；Pro {pair['candidate_snapshot_correct']}/1540，Flash {pair['reference_snapshot_correct']}/1540。", ''])
        validation = directory / 'final_validation.json'
        if validation.exists():
            v = json.loads(validation.read_text())
            lines.extend([f"最终核验：{v['status']}；两组共3080个位置与四类覆盖、原已评分记录保留、调用/扩展预算、响应模型与思考模式、成功回包账本、源图/缓存/索引及注册代码指纹通过。", ''])
    lines.extend(['入口：`python experiment/run_locomo_fragment_access.py run --v4-models`；计划/状态/探测/日志/逐题输出及最终核验：`locomo_v4_models_20261108/`；汇总：`locomo_v4_models_outcome_20261108.json`。', ''])
    return lines


def graph_depth_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    directory = root / 'locomo_expansion_depth_20261108'
    if not (directory / 'plan.json').exists():
        return []
    plan = json.loads((directory / 'plan.json').read_text())
    lines = ['## LOCOMO 每次扩展1/2/3跳对照（2026-11-08）', '',
        '复用最新4383节点修复图`locomo_adapt_fixed_20261107_0..9`，GPT-4.1-mini Full QA、GPT-4o-mini Judge。三组各独立回答1540题；按2→1→3跳依次运行，各50个问题线程，固定PYTHONHASHSEED=0。只改变每次显式图查询的半径；最多2次扩展、每次50个新邻居、初始召回和证据选窗预算保持。1/2/3跳指距离1..k的并集，不改变扩展轮数。', '',
        '邻居按最短允许路径长度、节点ID排序，过滤已见终点后截取50个；seed另外以距离0返回，单独统计。沿用Full的路径规则：首轮Fragment可作终点、不可作中间跳，第二轮按原Full允许路径。seed补入、邻居扩展与原文选窗分别留痕；无自动反查原文，无题型/gold路由。', '',
        f"离线回归见`{Path(plan['tests']['log']).name}`；27次只读实际查询已与同图离线BFS逐一比对，覆盖单/多seed、已见节点过滤、距离和50邻居上限。历史1326/1540仅作参考，机制比较使用本轮新的2跳对照。", '']
    path = root / 'locomo_expansion_depth_outcome_20261108.json'
    if not path.exists():
        state_path = directory / 'status.json'
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        lines.extend([f"状态：{state.get('status', 'prepared')}，当前{state.get('active', '尚未启动')}。", '',
            '| 每次扩展半径 | 已记录 | 已评分 |', '|---|---:|---:|'])
        for arm in plan['arms']:
            rows = [r for p in conversation_files(directory / arm / 'qa_full')
                for r in json.loads(p.read_text()).get('results', [])]
            lines.append(f"| {arm[-1]}跳 | {len(rows)}/1540 | {sum(bool(r.get('evaluation')) for r in rows)}/1540 |")
        lines.extend(['', '三组完整后统一填准确率、时延、tokens与逐题配对；未完成数据不当作总体成绩。', ''])
    else:
        d = json.loads(path.read_text())
        lines.extend([f"状态：三组均1540/1540有效评分，最终失败合计{sum(v['qa']['errors'] for v in d['results'].values())}；原始分数保留。", ''])
        lines.extend(['| 每次扩展半径 | Multi-hop | Temporal | Open-domain | Single-hop | Overall |',
            '|---|---:|---:|---:|---:|---:|'])
        for arm in plan['arms']:
            q = d['results'][arm]['qa']; cats = q['category_stats']
            cells = [f"{cats[c]['correct']}/{cats[c]['total']}（{pct(cats[c]['accuracy'])}）" for c in ('1','2','3','4')]
            lines.append(f"| {arm[-1]}跳{'（同期对照）' if arm == 'depth_2' else ''} | " + ' | '.join(cells) + f" | {q['correct']}/1540（{pct(q['accuracy'])}） |")
        lines.extend(['', '| 半径 | QA调用 | QA输入tokens | QA输出tokens | 总QA tokens | 每题QA均值/P50/P95秒 | Judge均值秒 | 批次分钟 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for arm in plan['arms']:
            v = d['results'][arm]; t = v['tokens']; m = v['metrics']; lat = m['latency']
            q = lat['qa_seconds']
            lines.append(f"| {arm[-1]}跳 | {t['calls']} | {t['input_tokens']:,} | {t['output_tokens']:,} | {t['total_tokens']:,} | "
                f"{q['mean']:.2f}/{q['p50']:.2f}/{q['p95']:.2f} | {lat['judge_seconds']['mean']:.2f} | {m['batch_wall_seconds']/60:.2f} |")
        lines.extend(['', '| 半径 | 扩展题/图查询 | 实际新邻居1/2/3跳 | 新邻居上限命中 | seed补入新证据 | 图查询均值/P95秒 | 补正调用 |',
            '|---|---:|---:|---:|---:|---:|---:|'])
        for arm in plan['arms']:
            m = d['results'][arm]['metrics']; e = m['expansion']; lat = m['latency']['graph_query_seconds']
            hops = '/'.join(str(e['returned_neighbor_hops'].get(str(h), 0)) for h in (1,2,3))
            lines.append(f"| {arm[-1]}跳 | {e['questions_expanded']}/{e['calls']} | {hops} | {e['new_neighbor_cap_hits']}/{e['calls']} | "
                f"{e['hydrated_seeds_new_to_evidence']} | {num(lat['mean'],3)}/{num(lat['p95'],3)} | {m['decisions']['repair_calls']} |")
        lines.extend(['', '| 相对本轮2跳 | 救回/新增错误 | 相同答案评分冲突 | 初始候选/正式证据/预览/首答prompt相同题数 |',
            '|---|---:|---:|---:|'])
        for arm in ('depth_1','depth_3'):
            pair = d['pairs'][arm + '_vs_depth_2']; eq = pair['initial_equality']
            counts = '/'.join(str(eq[key]['equal']) for key in ('candidate_pools','retained_evidence','navigation_previews','first_answer_prompt'))
            lines.append(f"| {arm[-1]}跳 | {pair['rescued']}/{pair['regressed']} | {len(pair['conflicting_raw_grades'])} | {counts} / 1540 |")
        lines.extend(['', '一致性按有序ID与首答prompt哈希检查；少量排序或预览差异如实计为不同。两组答案独立生成，同一初始prompt也可能回答不同，不能把全部总分翻转归因于扩展半径。', ''])
        extra_path = directory / 'supplemental_metrics.json'
        if extra_path.exists():
            extra = json.loads(extra_path.read_text())
            lines.extend(['| 相对2跳（共享Judge配对） | 两边均未扩展：题数/净增正确 | 两边均扩展：题数/净增正确 | 首次seed与已见集相同：查询数/返回相同数 |',
                '|---|---:|---:|---:|'])
            for arm in ('depth_1','depth_3'):
                p = extra['pairs'][arm + '_vs_depth_2']; groups = p['groups']; a = p['initial_and_query_alignment']
                cells = [f"{groups.get(k,{}).get('questions',0)}/{groups.get(k,{}).get('net_candidate_minus_reference',0):+d}"
                    for k in ('neither_expanded','both_expanded')]
                lines.append(f"| {arm[-1]}跳 | {' | '.join(cells)} | {a.get('same_first_query_seeds_and_seen',0)}/{a.get('same_first_query_returns',0)} |")
            lines.extend(['', f"补充审计：{extra['fragment_mask_bfs_queries']}次实际首轮Fragment中间跳限制查询与离线BFS一致，均在正式计时结束后执行。逐题翻转、相同初始prompt子集、未扩展/扩展子集、首次查询对齐、会话簇bootstrap与时延残差保存于`supplemental_metrics.json`；这些子集是描述性比较，未新增模型调用。", ''])
            p = extra['pairs']['depth_3_vs_depth_2']; no = p['groups']['neither_expanded']; both = p['groups']['both_expanded']
            a,b = d['results']['depth_3'],d['results']['depth_2']
            lines.extend([f"本轮观察：3跳原始总分比2跳多{a['qa']['correct']-b['qa']['correct']}题，QA tokens增加{100*(a['tokens']['total_tokens']/b['tokens']['total_tokens']-1):.2f}%。同答案共享Judge后净增{p['candidate_snapshot_correct']-p['reference_snapshot_correct']}题，其中两边均未扩展的{no['questions']}题净增{no['net_candidate_minus_reference']}，两边均扩展的{both['questions']}题净增{both['net_candidate_minus_reference']}。因此本轮最高分属于3跳，但还不能把全部收益归因于多走一跳；配对McNemar探索性p={p['exploratory_statistics']['mcnemar_exact_two_sided_p']:.3f}。", ''])
            one,two,three = (d['results'][k]['metrics']['expansion'] for k in ('depth_1','depth_2','depth_3'))
            lines.extend([f"机制观察：1跳无新增证据的查询{one['zero_new_evidence_queries']}/{one['calls']}，2跳为{two['zero_new_evidence_queries']}/{two['calls']}；1跳在当前初始召回集之外能取得的新邻居更少。3跳实际取得距离3的节点{three['returned_neighbor_hops'].get('3',0)}个，{three['queries_reaching_max_depth']}/{three['calls']}次查询触及3跳；{three['new_neighbor_cap_hits']}/{three['calls']}次达到50个新邻居上限，故配置3跳也不等于每次都有3跳节点进入证据。", ''])
            if extra.get('exports'):
                lines.extend([f"CSV导出：`locomo_expansion_depth_20261108/per_question_metrics.csv`（{extra['exports']['per_question_metrics.csv']['rows']}题，含原答案、原评分、时延、tokens与扩展指标）；`per_category_metrics.csv`（每组4类及Overall，共{extra['exports']['per_category_metrics.csv']['rows']}行）。JSON保留完整节点/窗口轨迹；CSV供作图和统计。4620题逐一核对，图查询返回的新节点数与真正加入证据的节点数一致。", ''])
        lines.extend(['', '用量口径：主表仅QA provider usage，不含Judge/embedding；三者逐题账本、按类别统计和总账对账另存metrics。计入有返回usage的重试；没有返回usage的失败请求成本未知。原始评分与相同答案共享Judge的配对分析分别保留。', '',
            '时延口径：QA不含排队和Judge；队列等待、QA+Judge、提交到评分、召回/预览/图查询阶段、P50/P90/P95/P99、扩展题子集、每分钟吞吐、CPU和峰值RSS均另存。组间顺序运行减少本实验的资源争用，仍是单次API墙钟观测，不把小差异当作稳定提速。', '',
            '还保存：每次seed/已见ID/返回ID及距离和层级、实际新增节点、轮数、停止原因、补正、原文窗口利用率、逐题tokens、模型响应身份/结束原因、失败与重试，以及源图/缓存/FAISS/代码签名核验。', ''])
        if (directory / 'final_validation.json').exists():
            check = json.loads((directory / 'final_validation.json').read_text())
            lines.extend([f"最终核验：{check['status']}；4620个数据位置与分类、逐题/总用量账本、实际半径/查询预算、已评分记录保留及源图/缓存/索引/代码签名均已检查。", ''])
    lines.extend(['入口：`python experiment/run_locomo_fragment_access.py run --graph-depth`；计划/状态/日志/原始逐题记录与最终核验：`locomo_expansion_depth_20261108/`；完整指标与配对：`locomo_expansion_depth_outcome_20261108.json`。', ''])
    return lines


def graph_depth_comparison_table(values, labels):
    lines = ['| 方案 | Multi-hop | Temporal | Open-domain | Single-hop | Overall | QA tokens | QA均值/P95秒 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm, label in labels.items():
        value = values[arm]; q = value['qa']; lat = value['metrics']['latency']['qa_seconds']
        cells = [f"{q['category_stats'][c]['correct']}/{q['category_stats'][c]['total']}" for c in ('1','2','3','4')]
        lines.append(f"| {label} | {' | '.join(cells)} | {q['correct']}/1540（{pct(q['accuracy'])}） | "
            f"{value['tokens']['total_tokens']:,} | {lat['mean']:.2f}/{lat['p95']:.2f} |")
    return lines


def graph_depth_four_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    directory = root / 'locomo_expansion_depth4_20261108'
    if not (directory / 'plan.json').exists():
        return []
    lines = ['## LOCOMO 4跳追加实验（2026-11-08）', '',
        '按用户要求，单独新增4跳Full，仍为最新4383节点修复图、GPT-4.1-mini QA、GPT-4o-mini Judge、50并发。每次查询返回距离1..4的邻居；最多2轮扩展、50个新邻居上限、初始召回、Fragment路径规则和选窗保持。前轮1/2/3跳答案与成绩保持不变，本轮只生成1540条4跳QA。', '',
        '18次实际4跳查询与同图BFS一致，覆盖首轮禁止Fragment中间跳/后轮允许、单/多seed及已见终点过滤；113项离线回归通过。各题保留QA/Judge/embedding账本与时延、实际距离/层级、节点和窗口轨迹。既有2/3跳为此前完成的同图参考，时延仍受API负载影响。', '']
    path = root / 'locomo_expansion_depth4_outcome_20261108.json'
    if not path.exists():
        state = json.loads((directory / 'status.json').read_text()) if (directory / 'status.json').exists() else {}
        rows = [r for p in conversation_files(directory / 'depth_4/qa_full')
            for r in json.loads(p.read_text()).get('results', [])]
        lines.extend([f"状态：{state.get('status','prepared')}；已评分{sum(bool(r.get('evaluation')) for r in rows)}/1540题。", ''])
    else:
        d = json.loads(path.read_text()); old = json.loads((root / 'locomo_expansion_depth_outcome_20261108.json').read_text())
        values = {**old['results'], **d['results']}
        lines.extend(graph_depth_comparison_table(values, {f'depth_{h}': f'{h}跳' for h in (1,2,3,4)}))
        m = d['results']['depth_4']['metrics']; e = m['expansion']; tokens = d['results']['depth_4']['tokens']
        lines.extend(['', f"4跳最终失败{d['results']['depth_4']['qa']['errors']}，QA调用{tokens['calls']}次；扩展{e['questions_expanded']}题、图查询{e['calls']}次。实际返回1/2/3/4跳新邻居依次为" +
            '/'.join(str(e['returned_neighbor_hops'].get(str(h),0)) for h in (1,2,3,4)) +
            f"，达到50新邻居上限{e['new_neighbor_cap_hits']}次，实际触及4跳{e['queries_reaching_max_depth']}次。图查询均值/P95为{m['latency']['graph_query_seconds']['mean']:.3f}/{m['latency']['graph_query_seconds']['p95']:.3f}秒。", '',
            '| 4跳相对参考（共享Judge） | 救回/翻错 | 原始正确数 | 共享评分正确数 | 相同答案评分冲突 | 首答prompt相同 |',
            '|---|---:|---:|---:|---:|---:|'])
        for ref in ('depth_2','depth_3'):
            p = d['pairs']['depth_4_vs_' + ref]
            lines.append(f"| {ref[-1]}跳 | {p['rescued']}/{p['regressed']} | {p['reference_raw_correct']}→{p['candidate_raw_correct']} | "
                f"{p['reference_snapshot_correct']}→{p['candidate_snapshot_correct']} | {len(p['conflicting_raw_grades'])} | {p['initial_equality']['first_answer_prompt']['equal']}/1540 |")
        if d.get('recovery'):
            recovery = d['recovery']
            lines.extend(['', f"额外调用修复：位置{recovery['position']}曾因无关上下文元数据变化重复生成相同prompt，发生5次合并调用。修复为依据证据是否新增复用最后回答，114项回归通过；仅重测此调用次数不合规位置，其余1539条评分保持。该题原评分{recovery['original_grade']['label']}，合规重测为{recovery['valid_recovery_grade']['label']}；原始1540题快照留档，旧运行1327/1540，最终合规结果1326/1540。", '',
                '表中provider用量含该排除尝试的实际消耗；合规评分尝试的单独QA用量见valid_scored_attempt_qa_usage。逐题时延描述合规尝试，旧尝试时延/调用另存excluded_attempts与recovery_duplicate_final_call/，总账完整对账。', ''])
        lines.extend(['', 'QA时延不含Judge和排队，主表tokens不含Judge/embedding；完整拆分、P50/P90/P95/P99、CPU/RSS、吞吐、停止原因与原始评分均保留。达到50上限可能让更远节点无法进入候选；本轮保持此上限，以便把跳数与后续预算选证据实验区分。', ''])
        if (directory / 'final_validation.json').exists():
            lines.extend(['最终核验通过：1540题位置/分类、逐题用量与总账、实际跳数/扩展预算、源图/缓存/索引/注册代码及前轮参考结果签名。', ''])
    lines.extend(['入口：`python experiment/run_locomo_fragment_access.py run --graph-depth-four`；原始记录/计划/状态/日志/CSV与核验：`locomo_expansion_depth4_20261108/`；汇总：`locomo_expansion_depth4_outcome_20261108.json`。', ''])
    return lines


def neighbor_window_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    directory = root / 'locomo_neighbor_windows_20261108'
    if not (directory / 'plan.json').exists():
        return []
    lines = ['## LOCOMO 全邻居候选＋完整节点预算（2026-11-08）', '',
        '回应50新邻居上限可能在选窗前丢掉远端证据的问题：新增3跳、4跳两组全量候选版本，各独立回答1540题、各50并发，依次运行。复用4383节点修复图与GPT-4.1-mini/GPT-4o-mini；每组对照其先前完成的同半径50邻居版本，不导入历史答案。', '',
        '每次显式扩展取回半径内全部允许路径的新邻居，以命名空间总节点数作为完整结果上界，消除50终点截取；首轮Fragment中间跳限制及最多2次图查询保持。所有到达的Fragment继续进入原8000-token选窗。新增实体/事件/摘要复用选窗的本地词项相关性打分，以完整节点为最小单位，在累计8000-token新增结构化证据预算内选择；初始召回全部保留、独立于此新增预算。预算容得下全部候选时全部保留。', '',
        '完整节点保留原ID、层级、日期、参与者与全文；没有新增LLM或embedding调用。候选池持续保留，回答上下文与引用校验只使用实际选中的结构化节点；原文引用仍依照实际展示块校验。关系与导航的原有展示规则保持。初始回答未扩展时不启用节点预算筛选。', '',
        '116项回归及7项补充检查通过；10个源缓存均通过格式化/预算预检。36次实际全邻居查询与同图BFS一致，其中16次超过50邻居，最多469个，验证候选池确已放开。', '']
    path = root / 'locomo_neighbor_windows_outcome_20261108.json'
    if not path.exists():
        state = json.loads((directory / 'status.json').read_text()) if (directory / 'status.json').exists() else {}
        lines.extend([f"状态：{state.get('status','prepared')}，当前{state.get('active','尚未启动')}。", '',
            '| 方案 | 已评分 |', '|---|---:|'])
        for arm in ('window_3','window_4'):
            rows = [r for p in conversation_files(directory / arm / 'qa_full')
                for r in json.loads(p.read_text()).get('results', [])]
            lines.append(f"| {arm[-1]}跳全候选＋预算 | {sum(bool(r.get('evaluation')) for r in rows)}/1540 |")
        lines.extend(['', '未完成组不填总体成绩；保留逐题用量、时延、候选与实际展示轨迹。', ''])
    else:
        d = json.loads(path.read_text())
        old3 = json.loads((root / 'locomo_expansion_depth_outcome_20261108.json').read_text())['results']['depth_3']
        old4 = json.loads((root / 'locomo_expansion_depth4_outcome_20261108.json').read_text())['results']['depth_4']
        values = {'capped_3':old3,'capped_4':old4,**d['results']}
        lines.extend(graph_depth_comparison_table(values, {'capped_3':'3跳，50邻居参考','window_3':'3跳，全候选＋预算',
            'capped_4':'4跳，50邻居参考','window_4':'4跳，全候选＋预算'}))
        lines.extend(['', '| 新方案 | 扩展题/图查询 | 超过50邻居的查询 | 每次返回邻居均值 | 每次选中/遗漏节点均值 | 新增节点tokens均值 | 选择耗时P95秒 |',
            '|---|---:|---:|---:|---:|---:|---:|'])
        for arm in ('window_3','window_4'):
            m = d['results'][arm]['metrics']; e = m['expansion']; w = m['node_windows']
            lines.append(f"| {arm[-1]}跳 | {e['questions_expanded']}/{e['calls']} | {e['queries_above_prior_50_neighbors']} | "
                f"{num(e['returned_new_neighbors_per_query']['mean'])} | {num(w['selected_expanded_ids']['mean'])}/{num(w['omitted_expanded_ids']['mean'])} | "
                f"{num(w['selected_expanded_tokens']['mean'])} | {num(w['selection_seconds']['p95'])} |")
        lines.extend(['', '| 新方案相对同跳数参考 | 原始正确数 | 共享Judge正确数 | 救回/翻错 | 初始prompt相同 | 最终失败 |',
            '|---|---:|---:|---:|---:|---:|'])
        for arm in ('window_3','window_4'):
            p = d['pairs'][arm + '_vs_capped_depth_' + arm[-1]]
            lines.append(f"| {arm[-1]}跳 | {p['reference_raw_correct']}→{p['candidate_raw_correct']} | "
                f"{p['reference_snapshot_correct']}→{p['candidate_snapshot_correct']} | {p['rescued']}/{p['regressed']} | "
                f"{p['initial_equality']['first_answer_prompt']['equal']}/1540 | {d['results'][arm]['qa']['errors']} |")
        extra_path = directory / 'supplemental_metrics.json'
        if extra_path.exists():
            extra = json.loads(extra_path.read_text())
            lines.extend(['', '| 相对同跳数参考（共享Judge） | 净增正确 | 两边均未扩展：题数/净增 | 两边均扩展：题数/净增 |',
                '|---|---:|---:|---:|'])
            for arm in ('window_3','window_4'):
                pair = extra['pairs'][arm + '_vs_capped_' + arm[-1]]; groups = pair['groups']
                no, both = groups['neither_expanded'], groups['both_expanded']
                lines.append(f"| {arm[-1]}跳 | {pair['candidate_snapshot_correct']-pair['reference_snapshot_correct']:+d} | "
                    f"{no['questions']}/{no['net_candidate_minus_reference']:+d} | {both['questions']}/{both['net_candidate_minus_reference']:+d} |")
            lines.extend(['', '本轮结论：全候选3跳原始少13题，全候选4跳原始多2题，均未超过原3跳50邻居的1334/1540（86.62%）。3跳总分下降多数来自双方都未扩展的回答波动；4跳增益较小。候选池扩大已验证，但没有稳定准确率收益，保留为实验开关，默认50邻居策略保持。', '',
                '局部耗时另有实际增长：全候选图查询均值3跳约1.79秒、4跳约5.36秒；节点预算选择P95分别约1.42/3.19秒。总体QA墙钟还受到并发调度、日志和API负载影响，不能把全部组间时间差只归因于选择算法。', ''])
        audit_path = directory / 'evidence_retention_audit.json'
        if audit_path.exists():
            audit = json.loads(audit_path.read_text())
            lines.extend([f"证据保留审计：从不可变源片段重建{audit['checks']['raw_window_reconstructions_verified']}份最终原文选窗，逐份核对已记录的片段数/块数/token数，全部一致。两组各75道至少一边扩展的问题中，3/4跳分别有9/21题的部分对照结构化节点被预算省略，但未观察到对照已通过引用匹配的文字因结构化预算而从全部展示来源中消失。", '',
                '4跳有2题原文引用因块选择而不可见，均不是该组的退步案例；3跳退步案例有1题失去对照引用，属于检索池/seed变化而非结构化预算丢弃。不能将本轮降分归结为节点截断；更大候选集、种子/生成波动及证据干扰仍需区分。逐题来源、丢失节点/引用、原文块交集保存在evidence_retention_audit.json及derived_fragment_views.json。', ''])
        lines.extend(['', '费用/时延口径：主表为QA provider tokens和不含Judge/排队的QA时延。输入/输出、Judge、embedding、P50/P90/P95/P99、局部选择/图查询耗时、CPU/RSS、吞吐和分类开销均在metrics内。4跳旧参考含一次已归档不合规尝试的实际用量，另有valid_scored_attempt_qa_usage供比较。', '',
            '证据审计区分取回池和实际展示：保留全部原始返回ID/距离/层级、每轮已见集与seed、窗口候选/选中/遗漏ID、相关性分数和token计量、初始固定节点、停止原因和完整原文窗口。单轮独立生成存在回答、排序和API负载波动，不将总分差全部归因于候选策略。', ''])
        if (directory / 'final_validation.json').exists():
            lines.extend(['最终核验通过：3080条数据位置/分类、实际候选查询与选择预算、有效扩展执行、逐题/总用量及源图/缓存/索引/注册代码和参考结果签名。', ''])
    lines.extend(['入口：`python experiment/run_locomo_fragment_access.py run --neighbor-windows`；计划/预检/状态/日志/每题轨迹/CSV与核验：`locomo_neighbor_windows_20261108/`；汇总：`locomo_neighbor_windows_outcome_20261108.json`。', ''])
    return lines


def fragment_diversity_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    directory = root / 'locomo_fragment_diversity_20261108'
    if not (directory / 'plan.json').exists():
        return []
    selection = json.loads((directory / 'selection.json').read_text())
    n = selection['total']
    arms = ('limit12_3', 'nolimit_3', 'limit12_4', 'nolimit_4')
    labels = {a: f"{a[-1]}跳，{'最多12片' if a.startswith('limit12') else '不限片段来源数'}" for a in arms}
    lines = ['## LOCOMO 扩展题子集：取消12个Fragment来源限制（2026-11-08）', '',
        f'固定题单为此前全邻居3/4跳实验实际执行过扩展的问题并集，共{n}题；Multi-hop/Temporal/Open-domain/Single-hop分别10/19/23/24题。选题只依据是否执行图查询，不依据答案或正确性。四组使用同一题单，每组50并发，依次运行；不重跑全部1540题。', '',
        '3跳、4跳各有一组新跑的12片对照和一组取消来源数限制的实验组。均保留全邻居检索、8000-token新增完整节点预算、8000-token原文预算、64块总上限、每片8块、最多2次图查询，以及相同模型/图谱/初始召回/提示词。取消12片仅放开不同原文来源的数量，不等于无界输出全文。', '',
        '此前上下文离线重放已逐份核对：3跳167次回答中55次、4跳170次中61次，取消限制会改变实际选块，全部发生在扩展后。新跑中模型也可能直接回答，因此另报实际扩展题数及双方都扩展的配对结果。117项回归检查通过。', '']
    path = root / 'locomo_fragment_diversity_outcome_20261108.json'
    if not path.exists():
        state = json.loads((directory / 'status.json').read_text()) if (directory / 'status.json').exists() else {}
        lines.extend([f"状态：{state.get('status','prepared')}，当前{state.get('active','尚未启动')}。", '',
            '| 方案 | 已评分 |', '|---|---:|'])
        for arm in arms:
            rows = [r for p in conversation_files(directory / arm / 'qa_full')
                for r in json.loads(p.read_text()).get('results', [])]
            lines.append(f"| {labels[arm]} | {sum(bool(r.get('evaluation')) for r in rows)}/{n} |")
    else:
        d = json.loads(path.read_text())
        lines.extend(['| 方案 | 正确/题数 | Multi-hop | Temporal | Open-domain | Single-hop | 实际扩展题数 |',
            '|---|---:|---:|---:|---:|---:|---:|'])
        for arm in arms:
            v = d['results'][arm]; q = v['qa']
            cells = [f"{q['category_stats'][c]['correct']}/{q['category_stats'][c]['total']}" for c in ('1','2','3','4')]
            lines.append(f"| {labels[arm]} | {q['correct']}/{n}（{pct(q['accuracy'])}） | " + ' | '.join(cells) + f" | {v['audit']['expanded_questions']} |")
        lines.extend(['', '| 方案 | QA总tokens | 已扩展：平均tokens / 秒 | 未扩展：平均tokens / 秒 |',
            '|---|---:|---:|---:|'])
        extra_path = directory / 'supplemental_metrics.json'
        extra = json.loads(extra_path.read_text()) if extra_path.exists() else {}
        for arm in arms:
            v = d['results'][arm]; e = v['metrics']['expanded_questions']; u = e['per_question']['gpt-4.1-mini']['total_tokens']
            no = extra.get('arms', {}).get(arm, {}).get('not_expanded', {})
            no_text = f"{num(no['qa_tokens']['mean'])} / {num(no['qa_seconds']['mean'])}" if no else '见逐题CSV'
            lines.append(f"| {labels[arm]} | {v['tokens']['total_tokens']:,} | {num(u['mean'])} / {num(e['latency']['qa_seconds']['mean'])} | {no_text} |")
        lines.extend(['', '| 取消12片，相对同期对照 | 原始正确数 | 共享Judge正确数 | 救回/翻错 | 初始prompt相同 |',
            '|---|---:|---:|---:|---:|'])
        for h in (3, 4):
            p = d['pairs'][f'nolimit_{h}_vs_limit12_{h}']
            lines.append(f"| {h}跳 | {p['reference_raw_correct']}→{p['candidate_raw_correct']} | "
                f"{p['reference_snapshot_correct']}→{p['candidate_snapshot_correct']} | {p['rescued']}/{p['regressed']} | {p['initial_equality']['first_answer_prompt']['equal']}/{n} |")
        if extra:
            lines.extend(['', '| 同期配对 | 双方均扩展：题数/正确数变化 | 同批扩展题：平均QA tokens | 同批扩展题：平均QA秒 | 双方均未扩展：题数/正确数变化 |',
                '|---|---:|---:|---:|---:|'])
            for h in (3, 4):
                g = extra['pairs'][f'nolimit_{h}_vs_limit12_{h}']['groups']
                b, z = g['both_expanded'], g['neither_expanded']
                lines.append(f"| {h}跳 | {b['questions']} / {b['reference_correct']}→{b['candidate_correct']} | "
                    f"{num(b['reference_mean_qa_tokens'])}→{num(b['candidate_mean_qa_tokens'])} | "
                    f"{num(b['reference_mean_qa_seconds'])}→{num(b['candidate_mean_qa_seconds'])} | "
                    f"{z['questions']} / {z['reference_correct']}→{z['candidate_correct']} |")
            lines.extend(['', '实际选择超过12片的题数/最大来源数：' + '；'.join(
                f"{labels[a]} {extra['arms'][a]['questions_selected_over12']} / {extra['arms'][a]['max_selected_fragments']}"
                for a in arms) + '。', ''])
            lines.extend(['结论：取消12片确实增加了原文来源，但本轮收益有限。3跳总体多对3题，双方都扩展的56题仍为25→25；4跳总体多对1题，双方都扩展的51题为25→27。首次图查询的seed、已见集及返回池均相同的子组，3/4跳分别21题11→12、25题14→16，仅作较严格的描述性对照，不能消除后续生成抖动。', '',
                '取消来源上限后3/4跳仍非完全相同：固定76题原始正确数39→40；双方都扩展的52题为25→27。两组同期12片对照均复现旧子集总正确数（36/39），逐题仍各有救回/翻错5/5、4/4，说明小幅总分差需要结合生成波动理解。', '',
                '剩余64块约束频繁生效：四组依次有77/82/72/73次回答上下文达到64块。因此取消12来源会重新分配有限块预算，既可能补进缺失来源，也可能挤掉同一来源的上下文；本轮只验证来源数量上限，不同时取消其他预算。', ''])
        if (directory / 'final_validation.json').exists():
            lines.extend(['四组304条位置、原题索引/类别、调用预算、证据访问、其他窗口预算、模型用量与源图/缓存/代码签名已核验；新增不合规答案不计作完成。', ''])
    lines.extend(['', '这是扩展题富集子集，正确率不能当作1540题总体分数。时延为含检索/模型的整题QA墙钟，不含Judge/排队；token仅计QA provider用量。同期独立生成仍有初始决策、seed、回答和评分抖动，保留原始成绩，并用同一question/gold/answer共享Judge视图辅助配对。默认12片保持。', '',
        '入口：`python experiment/run_locomo_fragment_access.py run --fragment-diversity`；固定题单、旧分数投影、离线重放、计划/日志/逐题轨迹/CSV与核验：`locomo_fragment_diversity_20261108/`；汇总：`locomo_fragment_diversity_outcome_20261108.json`。', ''])
    return lines


def fragment_bm25_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    directory = root / 'locomo_fragment_bm25_20261108'
    if not (directory / 'plan.json').exists():
        return []
    plan = json.loads((directory / 'plan.json').read_text())
    probe = json.loads((directory / 'bm25_probe.json').read_text())['summary']
    lines = ['## LOCOMO Full：普通BM25原文块选窗（2026-11-08）', '',
        '单独新增一组1540题全量Full，50并发，GPT-4.1-mini QA/GPT-4o-mini Judge，复用最新4383节点修复图。默认Full使用2跳半径、最多2轮图查询、每次50个新邻居、原有初始召回与Fragment路径规则。对照为此前完成的同图默认2跳Full（1327/1540），不是本轮重跑的同期对照。', '',
        '唯一机制变更是Fragment原文块打分改用Okapi BM25：k1=1.2、b=0.75，IDF=log(1+(N-df+0.5)/(df+0.5))，参数与正IDF定义参照[Lucene BM25Similarity](https://lucene.apache.org/core/10_3_2/core/org/apache/lucene/search/similarities/BM25Similarity.html)。每个完整原文块为一篇文档，当前实际取回Fragment的全部块构成本次语料；长度按相同预处理后的词项数计算，distinct query terms等权，无名字/数字/角色额外加分。', '',
        '分块、词项预处理/说话人文字、按原文顺序展示、引用校验及预算保持：8000原文tokens、最多12个来源、64块、每来源8块。不增加检索、LLM或embedding调用；新增结构化节点排序函数保持。默认选窗仍用原weighted_terms，此BM25仅为显式实验开关。', '',
        f"119项离线回归通过；从旧2跳结果重放{probe['contexts']}次真实上下文，原选窗统计全部逐份复现，BM25来源均属于实际取回池。其中{probe['changed_contexts']}次可见窗口发生变化，覆盖{probe['changed_questions']}题，因此本轮重跑全量。预检局部计时含缓存效应，不作为正式在线时延。", '']
    path = root / 'locomo_fragment_bm25_outcome_20261108.json'
    if not path.exists():
        state = json.loads((directory / 'status.json').read_text()) if (directory / 'status.json').exists() else {}
        rows = [r for p in conversation_files(directory / 'bm25_2/qa_full')
            for r in json.loads(p.read_text()).get('results', [])]
        lines.extend([f"状态：{state.get('status','prepared')}；已评分{sum(bool(r.get('evaluation')) for r in rows)}/1540。", ''])
    else:
        d = json.loads(path.read_text())
        old = json.loads((root / 'locomo_expansion_depth_outcome_20261108.json').read_text())['results']['depth_2']
        value = d['results']['bm25_2']
        lines.extend(graph_depth_comparison_table({'weighted_terms':old,'bm25':value},
            {'weighted_terms':'原Full：weighted_terms（既有参考）','bm25':'Full：BM25选窗'}))
        p = d['pairs']['bm25_2_vs_weighted_terms_2']
        lines.extend(['', f"共享Judge离线配对：{p['reference_snapshot_correct']}→{p['candidate_snapshot_correct']}正确，救回{p['rescued']}、翻错{p['regressed']}，相同答案的原评分冲突{len(p['conflicting_raw_grades'])}项；保留原始答案/评分，不额外调用Judge。", '',
            f"初始候选顺序一致{p['initial_equality']['candidate_pools']['equal']}/1540，保留证据一致{p['initial_equality']['retained_evidence']['equal']}/1540。BM25改变原文块，首答prompt不同是预期行为，记录为{p['initial_equality']['first_answer_prompt']['equal']}/1540相同；其余排序/模型生成也可能波动。", ''])
        extra_path = directory / 'supplemental_metrics.json'
        if extra_path.exists():
            extra = json.loads(extra_path.read_text()); groups = extra['pairs']['bm25_2_vs_weighted_terms_2']['groups']
            lines.extend(['| 同题配对子组 | 题数 | 原Full→BM25正确数 | 平均QA tokens | 平均QA秒 |',
                '|---|---:|---:|---:|---:|'])
            for key,label in [('neither_expanded','双方均未扩展'),('both_expanded','双方均扩展'),
                ('reference_only_expanded','仅原Full扩展'),('candidate_only_expanded','仅BM25扩展')]:
                g = groups[key]
                lines.append(f"| {label} | {g['questions']} | {g['reference_correct']}→{g['candidate_correct']} | "
                    f"{num(g.get('reference_mean_qa_tokens'))}→{num(g.get('candidate_mean_qa_tokens'))} | "
                    f"{num(g.get('reference_mean_qa_seconds'))}→{num(g.get('candidate_mean_qa_seconds'))} |")
            lines.extend(['', '各组分别的扩展/未扩展题、分类开销、QA/Judge/embedding账本、P50/P90/P95/P99、seed/返回池一致性、答案翻转与局部选窗重建保存在supplemental_metrics.json及evidence_ranker_audit.json。分组由模型实际决策形成，既有参考与本轮时延还受并发/API负载影响，不将时延或小分差完全归因于BM25。', ''])
            content = extra.get('initial_window_content_groups', {})
            if content:
                lines.extend([f"首答可见窗口细分：文本及来源顺序完全相同{content['identical_text_and_order']['questions']}题，仅来源顺序变化{content['same_text_different_source_order']['questions']}题，实际选中文字变化{content['different_selected_text']['questions']}题。窗口完全相同的子组仍有救回/翻错{content['identical_text_and_order']['rescued']}/{content['identical_text_and_order']['regressed']}，说明生成/评分波动确实存在；预检所称可见窗口变化含来源顺序变化，不等同于所有块都被替换。", ''])
            timing = extra['local_warm_block_selection_seconds']
            lines.extend(['| 离线本地选窗（分块已缓存、重新选窗） | weighted_terms均值/P95 ms | BM25均值/P95 ms |',
                '|---|---:|---:|'])
            for key,label in [('initial','初始原文池'),('expanded','扩展后原文池')]:
                a,b = timing[key]['weighted_terms'],timing[key]['bm25']
                lines.append(f"| {label} | {a['mean']*1000:.3f}/{a['p95']*1000:.3f} | {b['mean']*1000:.3f}/{b['p95']*1000:.3f} |")
            lines.extend(['', '以上在BM25实际上下文上交替两种ranker顺序，清空最终视图缓存，保留分块缓存，串行计时；不含模型/图查询/磁盘，也不是正式50并发局部时延。BM25本地打分没有增加秒级开销，不能把跨时段QA均值9.10→11.13秒全部归因于选窗算法。', '',
                '本轮结论：原始总分1327→1326，统一相同答案评分后1327→1327，24救回/24翻错，整体持平。分类原始变化为Multi-hop 0、Temporal −4、Open-domain +3、Single-hop 0；双方均扩展54题为26→23，未显示扩展题收益。QA调用1639→1652，tokens增加158,260（约1.20%），实际扩展题62→75、图查询97→111。保留BM25实验开关，默认weighted_terms保持。', ''])
        m = value['metrics']; e = m['expansion']; t = value['tokens']
        lines.extend([f"本轮QA provider回包{t['calls']}次，输入/输出tokens={t['input_tokens']:,}/{t['output_tokens']:,}；扩展{e['questions_expanded']}题、图查询{e['calls']}次，补正{value['audit']['execution'].get('repair_calls',0)}次，最终失败{value['qa']['errors']}。主表tokens只计QA，时延不含Judge/排队。", ''])
        if (directory / 'final_validation.json').exists():
            lines.extend(['1540题位置/类别、BM25参数与固定预算、显式扩展执行、模型响应及逐题/总用量、源图/缓存/注册代码和旧成绩签名均已核验。', ''])
    lines.extend(['入口：`python experiment/run_locomo_fragment_access.py run --fragment-bm25`；开关：`QA_FRAGMENT_RANKER=bm25`；计划/预检/状态/日志/逐题结果/CSV与核验：`locomo_fragment_bm25_20261108/`；汇总：`locomo_fragment_bm25_outcome_20261108.json`。', ''])
    return lines


def layer_ceiling_report_lines():
    root=PROJECT_ROOT/'experiment/results/strategy_sweep_20261105'
    directory=root/'locomo_layer_ceiling_20261109'
    if not (directory/'plan.json').exists():
        return []
    lines=['## LOCOMO当前Full：保留Layer≤3与历史断边核对（2026-11-09）','',
        '单独新增1540题QA，50并发，GPT-4.1-mini回答/GPT-4o-mini评分，复用4383节点修复图。保留Layer0/1/2/3，QA视图屏蔽Layer4+及所有入/出关联边；不改离线构建或原图/cache。其余采用当前默认Full：2跳、最多2轮图查询、每轮50新邻居、weighted_terms原文选窗、原始初始召回和8000-token/12来源/64块/每片8块预算。自动来源Fragment反查保持关闭。','',
        '当前只有5个Layer4节点，位于会话2/3/4/7/9，屏蔽53条关联边；其他5个会话没有高层节点被删除。120项离线回归和30次实际Neo4j查询对照通过，覆盖首轮Fragment路径限制、已屏蔽seed及层级路径过滤。对照为之前同图默认2跳Full1327/1540，非同期新跑控制。','']
    path=root/'locomo_layer_ceiling_outcome_20261109.json'
    if not path.exists():
        rows=[r for p in conversation_files(directory/'layer3_only_2/qa_full') for r in json.loads(p.read_text()).get('results',[])]
        lines.extend([f"状态：已评分{sum(bool(r.get('evaluation')) for r in rows)}/1540，完整成绩完成后填写。",''])
    else:
        d=json.loads(path.read_text());old=json.loads((root/'locomo_expansion_depth_outcome_20261108.json').read_text())['results']['depth_2'];new=d['results']['layer3_only_2']
        lines.extend(graph_depth_comparison_table({'full':old,'le3':new},{'full':'原同图Full（既有参考）','le3':'当前Full，Layer≤3'}))
        p=d['pairs']['layer3_only_2_vs_full_2']
        lines.extend(['',f"相同答案统一Judge后正确数{p['reference_snapshot_correct']}→{p['candidate_snapshot_correct']}，救回{p['rescued']}、翻错{p['regressed']}，原评分冲突{len(p['conflicting_raw_grades'])}项。保留全部原始答案和评分。",''])
        ep=directory/'supplemental_metrics.json'
        if ep.exists():
            e=json.loads(ep.read_text());groups=e['pairs']['layer3_only_2_vs_full_2']['groups']
            lines.extend(['| 同题配对子组（共享Judge） | 题数 | Full→Layer≤3正确 | 平均QA tokens | 平均QA秒 |',
                '|---|---:|---:|---:|---:|'])
            for k,label in [('source_with_layer4','源图有Layer4'),('source_without_layer4','源图无Layer4'),('reference_retrieved_layer4','原Full实际取回过Layer4'),('both_expanded','双方都扩展'),('neither_expanded','双方均未扩展')]:
                g=groups[k]
                lines.append(f"| {label} | {g['questions']} | {g['reference_correct']}→{g['candidate_correct']} | {num(g.get('reference_mean_qa_tokens'))}→{num(g.get('candidate_mean_qa_tokens'))} | {num(g.get('reference_mean_qa_seconds'))}→{num(g.get('candidate_mean_qa_seconds'))} |")
            lines.extend(['','无Layer4会话图结构没有变化，该组分差反映独立生成/检索遍历/评分波动，不能解释为高层收益；跨时段API负载也影响时延。模型调用、输入输出tokens、QA/Judge/embedding/图查询和排队时延、CPU/RSS、分类与逐题配对保存在JSON/CSV。',''])
            lines.extend(['本轮结果：原始Full1327/1540（86.17%）→Layer≤3为1316/1540（85.45%），差−11题。统一相同答案Judge后1327→1319，救回17/翻错25，5项原评分冲突。源图有L4的878题750→739，无L4的662题577→580。原Full实际取回L4的42题39→38，其余差异不能直接归为删除高层节点的准确贡献，导航变化及生成/评分波动仍存在。','',
                '开销基本一致：QA调用1639→1638，tokens 13,237,009→13,210,123（−0.20%），扩展题62→62、图查询97→97，QA均值9.10→9.70秒。未采用本消融替换默认Full。',''])
        if (directory/'final_validation.json').exists():
            lines.extend(['1540题位置/类别、逐会话5节点/53边屏蔽、候选与实际返回/回答的层级上限、调用预算、逐题/总账及源图/cache/代码/旧成绩签名均核验通过。',''])
    lines.extend(['历史“关联边”口径核对：','',
        '- 去掉Layer3+节点及其全部关联边：已经做过。LOCOMO较早严格取证QA移除640节点/1960边，1318/1540，对应当时Full1315；其扩展仍为Fragment预筛top2，不能当作当前Full消融。LongMemEval本轮去Layer3+移除76,887节点/117,209边，332/430，对应Full337。',
        '- 保留摘要文本，只移除支持边：也做过。例如旧Fragment抽象图保留所有节点，屏蔽256条摘要指向下层的CONTAINS边，1246/1540，对照1245。其余组织/关系边仍保留。',
        '- 保留Layer3+摘要节点，但单独断开它们所有入/出关联边：当前服务器未找到这项独立结果。它与上面两种设置不同；本轮未额外生成这组QA。','',
        '历史成绩、配置和原始文件签名见historical_edge_ablation_audit.json。入口：`python experiment/run_locomo_fragment_access.py run --layer-ceiling`；计划/预检/日志/QA/CSV/核验：`locomo_layer_ceiling_20261109/`；汇总：`locomo_layer_ceiling_outcome_20261109.json`。',''])
    return lines


def threshold30_build_report_lines():
    root=PROJECT_ROOT/'experiment/results/strategy_sweep_20261105'
    directory=root/'locomo_threshold30_20261109'
    if not (directory/'plan.json').exists():return []
    lines=['## LOCOMO统一抽象触发阈值30：独立重建与成本（2026-11-09）','',
        '从原始10个conversation重新构建，GPT-4.1-mini、10个会话并行，独立namespace `locomo_t30_20261109_*`。统一将L2→L3及L3→L4和后续层的新增节点触发阈值从60改成30；原60阈值图/cache保留。相似度沿用原实现：L2→L3为0.6，递归高层为0.7，最小簇7。分段6000字符、数字会话顺序、说话人、实体整合和EVENT禁止update/merge等其余设置保持；本阶段只构建，不生成QA。','',
        '121项离线检查通过。原实现L2→L3的触发60原先写死，现统一读取ABSTRACTION_THRESHOLD，确保30在各层实际生效；未成簇节点的增量已处理计数逻辑保持。独立重建包含LLM抽取波动，不将所有图规模差异都归于阈值。','']
    op=root/'locomo_threshold30_outcome_20261109.json'
    if not op.exists():
        state=json.loads((directory/'build_status.json').read_text()) if (directory/'build_status.json').exists() else {}
        lines.extend([f"构建状态：{state.get('status','preparing')}，完成{len(state.get('completed',[]))}/10。",'',
            '每次尝试保存build_accounting/*.json，含成功/失败、实际各层阈值、provider用量、分阶段token/耗时、请求/模型响应、进程CPU及峰值RSS；资源监控resource_samples.jsonl按10秒采样进程树RSS。完成时按全部尝试和最终成功图两种口径汇总。',''])
    else:
        d=json.loads(op.read_text())
        lines.extend(['| 层级 | 原60阈值 | 新30阈值 |','|---|---:|---:|'])
        for layer in sorted(set(d['baseline_layers'])|set(d['new_layers']),key=int):
            lines.append(f"| Layer{layer} | {d['baseline_layers'].get(layer,0)} | {d['new_layers'].get(layer,0)} |")
        lines.extend(['','本轮L3由635增至1005（+58.27%），L4却由5降至4，最高仍为L4。新L4分布在会话0/5/7，数量1/2/1；降低统一数量门槛没有使高层普遍增多。L1/2的小幅变化也包含独立重新抽取的波动，不将全部差异归因于阈值。',''])
        t=d['costs'];lines.extend(['',f"全部尝试：{t['attempts']}次，其中失败{t['failed_attempts']}次；LLM/embedding调用{t['llm_calls']}/{t['embedding_calls']}，LLM输入/输出tokens {t['llm_input_tokens']:,}/{t['llm_output_tokens']:,}，全部provider tokens {t['all_provider_tokens']:,}。按仓库配置单价估算总费用${t['estimated_cost_usd']:.4f}，并非账号实际扣费。",'',
            f"整批墙钟{d['batch_wall_seconds']:.1f}秒，构建进程CPU合计{t['cpu_seconds']:.1f}秒，缓存/索引文件总大小{d['cache_bytes']:,}字节。峰值RSS、各会话/各操作的调用/输入输出/延迟/重试及资源采样见JSON/CSV。API延迟求和可重叠，CPU/RSS不包含Neo4j或远端服务。",''])
        lines.extend(['| 构建操作 | 调用 | 输入tokens | 输出tokens | provider延迟累计秒 |',
            '|---|---:|---:|---:|---:|'])
        for name,row in t['usage_all_attempts']['by_operation'].items():
            lines.append(f"| {name} | {row['calls']} | {row['input_tokens']:,} | {row['output_tokens']:,} | {row['latency_seconds']:.2f} |")
        old=d['baseline_build_summary_final_successful']
        lines.extend(['',f"原60阈值最终成功构建估算费用${old['cost_usd']:.4f}，本轮${t['estimated_cost_usd']:.4f}，约+3.03%；L3抽象调用49→88，L4抽象调用5→4。仅比较已保存的成功构建口径；本轮全部10次尝试均成功，没有额外失败构建费用。跨时段墙钟不作为阈值的单独因果效应。",''])
        if 'clustering_diagnostic' in d:
            g=d['clustering_diagnostic']
            lines.extend([f"零模型调用诊断：高层触发{g['actual_higher_trigger_checks']}次，合格组{g['actual_higher_candidate_groups']}个，累计进入批次{g['l3_nodes_seen_in_trigger_batches']}个L3；其中{g['l3_nodes_used_as_l4_children']}个成为L4孩子，{g['l3_nodes_processed_without_parent']}个未成组也推进已处理计数。其余未抽象L3在最终缓存中保留。",'',
                f"将未进入L4支持组的全部L3按原向量、同一0.7/7规则离线重新分组，可提出{g['unrepresented_l3_pool_proposals']}个合格组。这些是候选，不是已生成或评估的新L4。说明高层稀疏不仅是触发阈值问题，按批处理后丢失后续聚类机会也值得修复；本轮保持此机制，仅改变统一触发数量。详见clustering_diagnostic.json及offline_clustering_diagnostic.log。",''])
        if (directory/'final_validation.json').exists():lines.extend(['10个图及原文顺序/说话人/日期、实际各层阈值、构建代码与原60阈值源图/cache、每次尝试与成功结果账本/签名均核验通过。',''])
    lines.extend(['成本口径：计入每次provider返回的usage，失败后重跑另存累计；没有返回usage的失败调用token费用未知。成功构建另存每阶段时延和TokenTracker明细，不把embedding、重试或失败尝试从总消耗中省略。','',
        '入口：`python experiment/run_locomo_adapted.py build --abstraction-threshold 30`；计划/日志/状态/新cache/manifest/成本与资源：`locomo_threshold30_20261109/`，汇总：`locomo_threshold30_outcome_20261109.json`。',''])
    return lines


def recursive_pattern_extraction_report_lines():
    root=PROJECT_ROOT/'experiment/results/strategy_sweep_20261105'
    directory=root/'recursive_pattern_extraction_20261109';p=directory/'summary.json'
    if not p.exists():return []
    d=json.loads(p.read_text())
    lines=['## 递归高层复用模式/偏好/规则提取（2026-11-09）','',
        '按用户修正，L3→L4及后续各层复用L2→L3的提炼任务和JSON结构，只将输入改为已有摘要/模式/偏好/规则；prompt不写层号，不要求“层级越高越概括”。原L2→L3 prompt逐字保持。每簇仍只调用一次模型，可以返回摘要、模式、偏好和行为规则，后面三类可为空。','',
        '输出保留类型、人物和类别，缓存/Neo4j同步路径及QA展示均支持这些字段；每个新节点用CONTAINS连接实际展示的输入。未成簇/失败/未展示输入继续留在持久池。为保证递归逐层收缩，代码去掉重复输出，并将每簇保留总数限制为少于实际输入数；类别交错选取，超出数量另记，不在prompt追加层级指令。触发30、相似度0.7及最小簇7保持。','',
        '**本节记录151项离线回归＋3个真实簇的提取小测，不是完整新图或新QA成绩。随后正式重建见“递归多类输出正式重建”一节；1614个L3/39个L4属于单摘要版。**','',
        '固定取上一轮修复图conv0/2/5的首个L4支持组，不看题目/答案/评分；GPT-4.1-mini提取，结果仅保存JSON，没有写新embedding或Neo4j，也没有改写旧图/cache。','',
        '| 会话 | 输入L3 | 摘要 | 模式 | 偏好 | 行为规则 | 保留总数 | 重复/超量未保留 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for c in d['cases']:
        counts=c['output_counts']
        lines.append(f"| {c['conversation']} | {c['source_count']} | {counts.get('abstraction',0)} | {counts.get('pattern',0)} | {counts.get('preference',0)} | {counts.get('behavior_rule',0)} | {sum(counts.values())} | {c['output_nodes_omitted']} |")
    usage=d['usage']['total'];lines.extend(['',f"小测{usage['calls']}次模型调用，输入{usage['input_tokens']:,}＋输出{usage['output_tokens']:,}＝{usage['total_tokens']:,} tokens；仓库单价估算${d['estimated_cost_usd']:.6f}。原始prompt、解析结果、输出/支持边、分项账本、请求重试、耗时/CPU/RSS及旧缓存保护签名均保存。",'',
        '正式新图独立入口：`python experiment/run_locomo_adapted.py build --abstraction-threshold 30 --recursive-patterns`；新目录locomo_recursive_patterns_threshold30_20261109，namespace locomo_recursive_patterns_t30_20261109_*，继承每次构建尝试的全部成本记录，并保存逐Fragment各层候选组/输出类型/数量预算与剩余池统计。旧单摘要版配置拒绝混入新代码结果。','',
        '产物：`recursive_pattern_extraction_20261109/summary.json`、conv_*.json、conv_*_prompt.txt、validation.json；回归日志recursive_patterns_tests_20261109.log。',''])
    return lines


def recursive_layer_qa_report_lines():
    root=PROJECT_ROOT/'experiment/results/strategy_sweep_20261105';directory=root/'locomo_recursive_layer_qa_20261109'
    if not (directory/'plan.json').exists():return []
    labels={'full_2':'Full','layer3_only_2':'只保留Layer≤3','without_abstraction_2':'去全部抽象（Layer≤2）'}
    lines=['## LOCOMO递归新图：Full与两项层级消融QA（2026-11-09）','',
        '同一批5760节点、最高L6的递归多类输出图；10个会话完整保留，三组各1540题独立生成/评分。Full保留全图；Layer≤3在QA视图屏蔽406节点/4644边；Layer≤2屏蔽1981节点/9534边。所有入/出关联边一起屏蔽，向量候选/导航/Neo4j路径/seed水合/回答上下文共用层级限制，源图/cache不保存改动。','',
        'GPT-4.1-mini QA、GPT-4o-mini Judge，每组50工作线程，三组依次运行；共用当前Full：2跳、最多2次显式请求图查询、每轮50个新邻居、原始初始召回预算、weighted_terms原文选窗（12来源/64块/每片8块/8000 tokens）。节点到来源Fragment自动反查关闭，仅使用实际召回或扩展的原文。无题型路由或gold输入，保留本组配置内所有已评分CORRECT/WRONG。','',
        '153项离线回归及80次实际Neo4j查询/层屏蔽BFS与禁止水合seed检查通过。记录每题/每组QA、Judge、embedding输入输出tokens及调用、QA/Judge/排队/图查询时延、扩展次数/距离/层级、停止原因、预算命中、CPU/RSS和吞吐。CSV覆盖Layer0–6。','']
    p=root/'locomo_recursive_layer_qa_outcome_20261109.json'
    if not p.exists():
        state=json.loads((directory/'status.json').read_text()) if (directory/'status.json').exists() else {}
        lines.extend([f"状态：{state.get('status','preparing')}；当前{state.get('active')}；已完成{len(state.get('completed',[]))}/3组。",''])
    else:
        d=json.loads(p.read_text());lines.extend(graph_depth_comparison_table(d['results'],labels))
        lines.extend(['','| 方案 | QA调用 | 实际扩展题/图查询 | Judge调用 | 在线估算USD（含Judge/embedding） |','|---|---:|---:|---:|---:|'])
        for arm,label in labels.items():
            v=d['results'][arm];q=v['qa'];e=v['metrics']['expansion'];judge=q['usage']['by_model'].get('gpt-4o-mini',{})
            total=(q['online_cost_usd']+q['judge_cost_usd'] if q.get('online_cost_usd') is not None and q.get('judge_cost_usd') is not None else None)
            lines.append(f"| {label} | {v['tokens']['calls']} | {e['questions_expanded']}/{e['calls']} | {judge.get('calls',0)} | {money(total)} |")
        lines.extend(['','| 相对同期Full（相同答案统一Judge） | 正确数Full→消融 | 救回/翻错 | 原始评分冲突 |','|---|---:|---:|---:|'])
        for arm in ('layer3_only_2','without_abstraction_2'):
            v=d['pairs'][arm+'_vs_full_2'];lines.append(f"| {labels[arm]} | {v['reference_snapshot_correct']}→{v['candidate_snapshot_correct']} | {v['rescued']}/{v['regressed']} | {len(v['conflicting_raw_grades'])} |")
        lines.extend(['','本轮原始结果：Full1321/1540（85.78%），Layer≤3为1331/1540（86.43%），去抽象1314/1540（85.32%）。Layer≤3比Full多10题，比去抽象多17题；此次结果更支持保留L3，新增L4–L6没有体现总体准确率收益，不能据单次运行判断稳定优势。',''])
        extra=directory/'supplemental_metrics.json'
        if extra.exists():
            e=json.loads(extra.read_text());lines.extend(['| 方案 | 未扩展题数 | 未扩展QA均值秒/tokens | 已扩展题数 | 已扩展QA均值秒/tokens |','|---|---:|---:|---:|---:|'])
            for arm,label in labels.items():
                a=e['groups'][arm]['not_expanded'];b=e['groups'][arm]['expanded']
                lines.append(f"| {label} | {a['questions']} | {a['latency']['qa_seconds']['mean']:.2f}/{a['qa_mean_tokens']:,.0f} | {b['questions']} | {b['latency']['qa_seconds']['mean']:.2f}/{b['qa_mean_tokens']:,.0f} |")
            same=e['pairs']['layer3_only_2'].get('same_first_prompt_neither_expanded',{})
            if same:lines.extend(['',f"Full与Layer≤3在{same['questions']}题首答prompt相同且双方均未扩展，共享评分正确数仍为{same['reference_correct']}→{same['candidate_correct']}，存在独立生成/评分波动。双方均扩展的65题为28→29；分组均值描述实际行为，不等于随机开关扩展的因果效果。",''])
            lines.extend(['','Full最终上下文实际出现L4/L5/L6的题数分别为1311/432/95；高层信息被使用过，节点层数与文本复用并不自动转化为总体QA收益。逐题配对、实际扩展/未扩展、同prompt控制、直接Layer≤3对Layer≤2共享评分和运行时层级审计见supplemental_metrics.json、layer_mask_runtime_audit.json、expansion_group_metrics.csv。',''])
        lines.extend(['','本表以同期新Full为消融参照；旧4383节点图Full1327/1540仅作不同图谱的历史背景，不拼入新消融成绩。层屏蔽包含可见文本/候选及路径变化，生成/评分和跨时段负载仍有波动，逐题时延为QA服务时间，不含Judge/排队。费用为仓库配置价估算，非账号账单；失败未回usage的费用未知。',''])
        if (directory/'final_validation.json').exists():lines.extend(['4620题位置/分类/答案评分、层屏蔽与实际返回/回答、调用/扩展预算、逐题与总账、模型身份、源图/cache/构建manifest和冻结代码核验通过。',''])
    lines.extend(['入口：`python experiment/run_locomo_fragment_access.py run --recursive-layer-qa`；计划/预检/状态/日志/每组答案/CSV与核验locomo_recursive_layer_qa_20261109/；汇总locomo_recursive_layer_qa_outcome_20261109.json。',''])
    return lines


def recursive_full_repeat_report_lines():
    root=PROJECT_ROOT/'experiment/results/strategy_sweep_20261105'
    directory=root/'locomo_recursive_full_repeat_20261109'
    outcome=root/'locomo_recursive_full_repeat_outcome_20261109.json'
    analysis=directory/'high_layer_error_analysis.json'
    if not outcome.exists() or not analysis.exists():return []
    first=json.loads((root/'locomo_recursive_layer_qa_outcome_20261109.json').read_text())
    repeat=json.loads(outcome.read_text());a=json.loads(analysis.read_text())
    groups=[first['results']['full_2'],repeat['results']['full_2'],first['results']['layer3_only_2']]
    lines=['## LOCOMO递归新图Full独立重跑与L4+误差分析（2026-11-09）','',
        '同一批5760节点、最高L6的新图，冻结推理代码/QA选项/源cache与构建manifest均与上一轮一致；独立重新回答和评分1540题，没有复用旧答案。GPT-4.1-mini QA、GPT-4o-mini Judge、50并行。Layer≤3列仍是上一轮同期参照，没有再次重跑。自动node→Fragment反查保持关闭。','',
        '| 类别 | 首轮Full | 本次Full重跑 | 原Layer≤3参照 |',
        '|---|---:|---:|---:|']
    for category,label in [('1','Multi-hop'),('2','Temporal'),('3','Open-domain'),('4','Single-hop')]:
        values=[v['qa']['category_stats'][category] for v in groups]
        cells=[f"{v['correct']}/{v['total']}（{100*v['accuracy']:.2f}%）" for v in values]
        lines.append('| '+label+' | '+' | '.join(cells)+' |')
    values=[v['qa'] for v in groups]
    lines.extend(['| Overall | '+' | '.join(f"{v['correct']}/{v['questions']}（{100*v['accuracy']:.2f}%）" for v in values)+' |','',
        '**Full由1321增至1327，与固定Layer≤3的差距由10题缩至4题。不能将首轮净少10题全归因于L4+。** Full两次原始评分22题救回、16题翻错；统一相同question/gold/answer的评分后为22/15（有1项同答案Judge冲突），原始成绩不改写。1523题首答prompt完全相同，其中双方均未扩展的1433题仍有27题评分翻转，包含生成变化和Judge噪声。','',
        '首轮Full与Layer≤3原始32题救回/22题翻错；统一相同答案评分后为31/20。对这51道不同结论逐题核对：51/51初始Layer0–3保留ID相同，初始原文选窗统计相同；最终引用均没有L4+ ID。因此这些差异没有显示初始低层证据被高层挤掉；新增高层文字/导航及后续决策仍可能影响模型。31道Layer≤3救回中，13道在Full重跑也已答对、18道仍错。','',
        '复原两组51道题共102条实际首答prompt，102/102 SHA256与原记录一致，导航预览也全部一致；内部选窗辅助统计80/102一致，但模型可见prompt全部逐字一致。复原本身没有模型调用。','',
        '| 固定首答诊断（事后挑选的分歧题） | 保留高层 | 仅删高层 |',
        '|---|---:|---:|',
        '| 32道双方均未扩展的题，各重复3次：答对次数 | 43/96 | 44/96 |',
        '| 同上：请求继续检索次数 | 1/96 | 1/96 |',
        '| 5道Full直接停止、Layer≤3扩展后答对，各重复3次：请求检索 | 3/15 | 7/15 |','',
        '固定诊断从原Full上下文仅移除L4+节点、关联边和导航，不回填低层候选；原低层证据/原文、问题、prompt规则保持。每题两种模式各3次，交错执行；相同question/gold/answer共用Judge（包括WRONG），参考答案仅交给Judge。这里只生成一次，不执行后续检索，属于事后选样的机制诊断，不能当作全量准确率或完整检索策略对照。32题的局部影响双向、净差仅1/96；5题显示移除高层后部分停止决策更愿意继续检索，但没有测后续最终收益。','',
        '| 逐题证据 | 观察与归因边界 |',
        '|---|---|',
        '| conv0/q59：陶艺日期 | 图中event_47日期已是24 Aug 2023，Full两轮却把25日的昨天算成23日。固定首答保留高层0/3、删高层3/3；支持局部上下文干扰，源图日期本身正确。 |',
        '| conv0/q69：练习艺术多久 | 两轮Full用“自幼吹单簧管”推为“自幼练习艺术”；Layer≤3扩展后取到since 2016／7年。是范围混淆及过早停止；q133涉及同一事实，不能当独立根因重复计数。 |',
        '| conv6/q69：计划合作开发的app | 两轮Full误答John已经独自完成的冒险游戏，正确为James/John计划的遛狗及宠物照料app。混淆人物角色、计划与已完成事件；实际扩展seed来自L2，高层在场不能单独证明路径被高层误导。 |',
        '| conv8/q115：推荐购入的绘画材料 | Full用一般水彩爱好替代具体推荐，漏掉acrylic paints／brushes／canvas-paper／palette。是一般偏好替代特定事件清单，不能仅凭高层在场断言因果。 |',
        '| conv3/q86：职业Producer | 原两组仅大小写不同却得到相反Judge结果，存在事实等价答案的评分噪声。旧评分保留，诊断统一完全相同答案仍不能消除所有改写噪声。 |','',
        '目前证据支持的解释：主要可见错误是具体事件/人物角色/日期对齐失败，以及概括性信息促成的过早停止；现有coverage校验可核对引用存在，却不足以保证引用回答了所问字段。不能据此宣称所有高层节点有害。可后续验证高层主要用于导航、具体日期/对象必须核对低层证据，以及更一致的Judge；这些建议尚未实施。',''])
    v=repeat['results']['full_2'];q=v['qa'];fixed=json.loads((directory/'fixed_context_diagnostic/attempt_accounting.json').read_text());stopped=json.loads((directory/'stopped_context_diagnostic/attempt_accounting.json').read_text())
    cost=q['online_cost_usd']+q['judge_cost_usd'];known=cost+fixed['estimated_cost_usd']+stopped['estimated_cost_usd']
    lines.extend([f"Full重跑1540题全部完成、错误项0：QA {v['tokens']['calls']}次／{v['tokens']['total_tokens']:,} tokens，Judge1540次，embedding1529次；实际扩展74题／113次图查询。平均QA {v['metrics']['latency']['qa_seconds']['mean']:.2f}秒，QA批次427.02秒（不含外层预检/导出）；所有请求无重试/失败。仓库单价估算含Judge/embedding ${cost:.8f}；两项成功诊断分别${fixed['estimated_cost_usd']:.8f}与${stopped['estimated_cost_usd']:.8f}，本次已知增量合计${known:.8f}，非账号账单。",'',
        '**另有无效诊断尝试：96次QA调用后因脚本错误调用解析实例方法而中止，没有保存有效评分或provider用量。确切tokens/费用无法恢复，已单独标记未知成本，不计入成绩，也未包含在上述已知成本内。** 修复后先做解析预检，逐条先保存原始返回和usage，再解析，并在finally保存账本；不影响已完成Full全量结果。','',
        '产物：`experiment/results/strategy_sweep_20261105/locomo_recursive_full_repeat_20261109/`。plan.json/launch.json记录独立重跑，repeat_comparisons.json与配对rows记录逐题翻转；high_layer_error_analysis.json和prompt_reconstruction.json保留诊断汇总，initial_context_replay/contexts.jsonl合并原诊断输入；两组诊断输出分别合并为fixed_context_diagnostic/trials.jsonl与stopped_context_diagnostic/trials.jsonl，每条记录保留原路径和SHA256；fixed_context_diagnostic_failed_parser_20261109/usage_scope.json保存无效尝试。旧三组答案/评分与源图/cache不改写，最终保护签名和用量核验见final_validation.json。',''])
    return lines


def detail_grounding_report_lines():
    root=PROJECT_ROOT/'experiment/results/strategy_sweep_20261105'
    directory=root/'locomo_detail_grounding_targeted_20261109';path=directory/'pilot_analysis.json'
    if not path.exists():return []
    a=json.loads(path.read_text());labels={'control':'原Full规则','detail':'要求具体事实并向下查','time':'明确事件日期字段','detail_time':'两者组合'}
    lines=['## LOCOMO具体事实向下查与日期字段小测（2026-11-09）','',
        '**事后诊断，非1540题全量准确率。** 固定上一轮Full/Layer≤3结论不同的51题，每组重新QA/Judge，50并行；四组均完成、无失败/重试。原始题号为1起始，逐题问题/参考答案/类别与旧结果核对后生成子集，gold只用于Judge。复用5760节点新图和Full预算，真实执行图查询；关闭自动node→Fragment反查，不重建图、不改生产默认策略。','',
        '仅改回答及检索决策prompt：具体事实组要求核对所问人物角色/事件/对象/时期，泛化描述不能填补缺失字段，有预算时明确请求沿支持关系查低层；时间组从当前已显示EVENT重复列出event_date/session_date/relative_expression，要求区分事件与会话日期，不对已换算日期重复应用相对表达。两者均无题型路由或答案内容。','',
        '| 方案 | 正确数/51 | 实际扩展题/图查询 | QA调用 | QA tokens | 均值QA秒 | 在线估算USD |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for mode,label in labels.items():
        v=a['modes'][mode]
        lines.append(f"| {label} | {v['correct']} | {v['expanded_questions']}/{v['graph_queries']} | {v['qa_calls']} | {v['qa_tokens']:,} | {v['qa_mean_seconds']:.2f} | {v['estimated_cost_usd']:.4f} |")
    lines.extend(['',
        '相同question/gold/answer统一Judge后，具体事实组救回9/翻错10，时间组14/13，组合组13/13，均无完全相同答案评分冲突；不同表述仍可能有Judge噪声。原Full控制组48/51首答prompt与上一轮保存版本一致，并非51条全部相同；各组独立生成，结果不能证明稳定总体提升。','',
        '**陶艺日期记录没有错。** 原始session_14为25 Aug 2023，D14:4说“made it in pottery class yesterday”；event_47.absolute_time已是24 Aug，QA原输入也显示time:24 Aug/session:25 Aug/relative:yesterday。错误23 Aug只出现在模型回答和理由中。原时间模块仍强调conversation_time+relative_time重新换算，且time标签不够明确，可能增加混淆，但无法直接观察模型内部究竟如何算错。无需修图或重建。','',
        '陶艺题本次原规则、仅具体事实规则都答23 Aug；明确日期字段及组合两组都答24 Aug，均无扩展。绘画材料题组合组执行一次扩展后得到acrylic paints/brushes/canvas-paper/palette完整清单；“艺术始于何时”和“合作开发哪种app”在具体事实规则下仍答错且未扩展。仅时间组的绘画清单仍不完整却被Judge判对，原始答案保留供核查。','',
        '**结论：时间字段明确化修复了这个具体日期案例；一句“缺细节就往下查”的prompt仍不足以可靠识别缺失事实。** 它使图查询13→24、QA tokens增加约27.6%，本组正确数25→24。组合策略25/51持平，有局部改善但没有总体增益。本实验尚未实施逐字段结构化支持检查或新的定向下钻查询，不将当前prompt替换为默认Full。','',
        f"目标小测已知估算费用${a['targeted_estimated_cost_usd']:.8f}。编号映射修正前另跑了原目标题各自的下一道题，四组共204条结果（正确数36/36/36/37）；已按实际1起始题号单独归档为相邻题探索样本，不混入目标51题。该批${a['adjacent_cohort']['estimated_cost_usd']:.8f}，本次两批合计${a['all_new_estimated_cost_usd']:.8f}（均含Judge/embedding，仓库配置价，非账单）。另一次初始化因Config默认缓存路径在import时已绑定而在QA调用前失败，外部模型调用0；随后在import前固定环境并检查实际Config。",'',
        '复现入口：`python experiment/run_locomo_detail_grounding.py --output <新结果目录>`。目标产物locomo_detail_grounding_targeted_20261109/（计划、原题映射、四组答案/逐题用量、配对、pilot_analysis.json与核验）；陶艺原文/cache/实际prompt审计pottery_date_audit.json。误选相邻题保留在locomo_detail_grounding_20261109/，cohort_correction.json及原计划/原汇总快照说明映射修正；缓存初始化失败记录locomo_detail_grounding_20261109_failed_cache_preflight/。源图、40缓存文件、旧QA成绩及原执行代码保护签名核验保持。',''])
    return lines


def prompt_granularity_version_report_lines():
    directory=PROJECT_ROOT/'experiment/results/strategy_sweep_20261105/locomo_prompt_granularity_v2_20261109'
    path=directory/'pilot_analysis.json'
    if not path.exists():return []
    a=json.loads(path.read_text());labels={'control':'原Full独立对照','detail':'粒度与范围匹配v2','detail_time':'v2＋明确日期字段'}
    lines=['## 独立提示词版本与问题粒度诊断（2026-11-09）','',
        '按用户要求，原Full已在experiment/prompt_versions/locomo_recursive_full_20261109/baseline/保存89份代码/提示文件副本、实际QA选项、原图计划及缓存/成绩签名。上一轮细节和时间规则逐字保存为v1；v2新增问题范围/证据范围匹配规则，日期规则仍用独立v1文本。规则文件及baseline均由prompt_pack.json注册SHA256，加载前核对备份和实际生产文件；候选规则被改动会拒绝运行，损坏签名的离线反例已验证。只有实验入口自身允许迭代，原Full生产代码和提示文件保持。','',
        '实验入口通过--prompt-pack显式选择候选，仅在本实验进程生成附加提示；不写回core/search/、不覆盖旧答案/评分或图谱。v2允许宽泛偏好/规律由抽象直接回答，具体事件属性须匹配相同人物/对象/时期，范围含糊时查对应上下文。没有修改基准问题，也没有题型标签或gold进入QA。','',
        '**以下仍为固定51道历史分歧题的探索诊断，每组一次独立生成/评分，不是1540题全量成绩。** 新候选来自此前错题分析，存在适配该子集的风险，不能将局部提升视为可泛化收益。','',
        '| 方案 | 正确数/51 | 实际扩展题/图查询 | QA调用 | QA tokens | 平均QA秒 | 在线估算USD |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for mode,label in labels.items():
        v=a['modes'][mode];lines.append(f"| {label} | {v['correct']} | {v['expanded_questions']}/{v['graph_queries']} | {v['qa_calls']} | {v['qa_tokens']:,} | {v['qa_mean_seconds']:.2f} | {v['estimated_cost_usd']:.4f} |")
    lines.extend(['','| 相同答案统一Judge | 对照→候选正确数 | 救回/翻错 | 完全相同答案评分冲突 |','|---|---:|---:|---:|'])
    for mode in ('detail','detail_time'):
        v=a['modes'][mode]['shared_judge_pair'];lines.append(f"| {labels[mode]} | {v['reference_snapshot_correct']}→{v['candidate_snapshot_correct']} | {v['rescued']}/{v['regressed']} | {len(v['conflicting_raw_grades'])} |")
    lines.extend(['',
        '粒度解释分两种：某次事件的日期/某次推荐的清单本来就需要细节，高层概括未必提供新增答案；“艺术”这样的宽泛词也可能导致活动范围歧义。原session_16中先问How long have you been into art，紧接着回答Seven years，并明确painting and pottery；另一次的clarinet since youth属于不同活动，不能直接替代前者。因此宽泛题面可以通过原对话消歧，也不能把陶艺日期算错或明确合作对象答错都归因于题目粒度。尚未统计全量宽泛/细粒度问题的独立高层收益。','',
        '具体案例：v2组合组扩展一次后将“艺术自幼开始”改为Seven years；两种v2规则都将合作app从冒险游戏改为宠物照料app；v2单独规则扩展一次后补全绘画材料清单。但组合组该清单仍只给出宽泛描述却被Judge判对，说明不同表述的评分噪声仍在，不能将31/51全视为已核实的事实改善。','',
        f"三组153题全部完成，位置/问题/参考答案/类别、QA逐题用量、最多2图查询/4次合并调用、自动原文反查为0均已核验；源图/缓存及原Full代码/提示/旧成绩签名保持。所有请求无重试/失败，含Judge/embedding配置价估算${a['total_estimated_cost_usd']:.8f}，不是账号账单。原Full继续保持，候选未替换默认；全量原题集验证及独立重复仍未执行。",'',
        '版本说明：experiment/prompt_versions/locomo_recursive_full_20261109/README.md；入口`python experiment/run_locomo_detail_grounding.py --prompt-pack experiment/prompt_versions/locomo_recursive_full_20261109/v2/prompt_pack.json --modes control detail detail_time --output <新目录>`。产物locomo_prompt_granularity_v2_20261109/保存完整提示、逐题答案/评分/时延/用量、配对、pilot_analysis.json、原文范围审计question_scope_audit.json和最终核验。',''])
    return lines


def prompt_granularity_full_report_lines():
    root=PROJECT_ROOT/'experiment/results/strategy_sweep_20261105'
    directory=root/'locomo_prompt_granularity_v2_full_20261109';path=directory/'outcome.json'
    if not path.exists():return []
    d=json.loads(path.read_text())
    if d.get('status')!='complete':return []
    first=json.loads((root/'locomo_recursive_layer_qa_outcome_20261109.json').read_text())['results']['full_2']
    repeat=json.loads((root/'locomo_recursive_full_repeat_outcome_20261109.json').read_text())['results']['full_2']
    candidate=d['results']['detail_time'];groups=[first,repeat,candidate]
    lines=['## LOCOMO v2粒度规则＋时间说明全量独立验证（2026-11-09）','',
        '在用户确认后，新增一组完整1540题QA/Judge；不是51题子集，也没有从小测导入任何答案/评分。候选只使用已保存的scope_granularity_v2规则及日期元数据说明，与小测文件签名相同。原Full的首轮和独立重跑为既有参照，本次没有重新运行原Full控制组。原默认提示、代码、图谱与成绩均保留，候选未自动替换Full。','',
        '复用5760节点、最高L6的递归新图及原Full配置：GPT-4.1-mini QA、GPT-4o-mini Judge，共用50工作线程；原初始召回、2跳、最多2次图查询、每次50新邻居、weighted_terms原文选窗保持，正常3次合并回答／矛盾决策最多补正1次。自动node→Fragment反查仍关闭。新增时间表只重复当前已显示EVENT的事件日期/会话日期/相对表达，没有额外召回；题型只用于离线分类，gold仅用于Judge。','',
        '| 类别 | 原Full首轮 | 原Full重跑 | v2＋时间说明 |','|---|---:|---:|---:|']
    for category,label in [('1','Multi-hop'),('2','Temporal'),('3','Open-domain'),('4','Single-hop')]:
        cells=[v['qa']['category_stats'][category] for v in groups]
        lines.append('| '+label+' | '+' | '.join(f"{v['correct']}/{v['total']}（{100*v['accuracy']:.2f}%）" for v in cells)+' |')
    lines.extend(['| Overall | '+' | '.join(f"{v['qa']['correct']}/1540（{100*v['qa']['accuracy']:.2f}%）" for v in groups)+' |','',
        f"相对最近原Full重跑，候选净增{candidate['qa']['correct']-repeat['qa']['correct']}题（{100*(candidate['qa']['accuracy']-repeat['qa']['accuracy']):+.2f}个百分点）。原Full两次自身相差6题；本轮净增2题不足以确认稳定总体优势，默认仍保留原Full。Temporal多对6题，Multi-hop和Single-hop各少对2题，Open-domain持平。",'',
        '| 相同答案统一Judge的配对参照 | 参考→候选正确数 | 救回/翻错 | 完全相同答案原评分冲突 |',
        '|---|---:|---:|---:|'])
    for label,key in [('原Full首轮','full_first'),('原Full重跑','full_repeat'),('Layer≤3既有结果','layer3_only')]:
        v=d['reference_comparisons']['detail_time_vs_'+key]
        lines.append(f"| {label} | {v['reference_snapshot_correct']}→{v['candidate_snapshot_correct']} | {v['rescued']}/{v['regressed']} | {len(v['conflicting_raw_grades'])} |")
    lines.extend(['','Layer≤3仍采用原提示词，只作为既有成绩参照；本次提示也发生变化，不能把它与候选的差值解释成L4+本身的因果贡献。','',
        '| 成本/行为 | 原Full重跑 | v2＋时间说明 |','|---|---:|---:|'])
    for label,extract in [
        ('QA调用',lambda v:str(v['tokens']['calls'])),
        ('QA tokens',lambda v:f"{v['tokens']['total_tokens']:,}"),
        ('实际扩展题／图查询',lambda v:f"{v['metrics']['expansion']['questions_expanded']}/{v['metrics']['expansion']['calls']}"),
        ('平均QA秒（不含Judge/排队）',lambda v:f"{v['metrics']['latency']['qa_seconds']['mean']:.2f}"),
        ('QA P95秒',lambda v:f"{v['metrics']['latency']['qa_seconds']['p95']:.2f}"),
        ('QA/Judge批次秒',lambda v:f"{v['metrics']['batch_wall_seconds']:.2f}"),
        ('在线估算USD（含Judge/embedding）',lambda v:f"{v['qa']['online_cost_usd']+v['qa']['judge_cost_usd']:.4f}")]:
        lines.append(f'| {label} | {extract(repeat)} | {extract(candidate)} |')
    extra=directory/'full_analysis.json'
    if extra.exists():
        a=json.loads(extra.read_text());lines.extend(['','| 相对原Full重跑，按此前规则开发范围拆分 | 题数 | 原Full正确 | 候选正确 |','|---|---:|---:|---:|'])
        for key,label in [('prior_disagreements','此前51道分歧题'),('remaining_questions','其余1489题')]:
            v=a['development_scope_split'][key];lines.append(f"| {label} | {v['questions']} | {v['reference_correct']} | {v['candidate_correct']} |")
        lines.extend(['','51题参与此前规则开发；其余题没有用于本次新规则小测，但整套数据集的历史结果已可见，不能称为严格未见测试集。新表以原始Judge成绩为主，相同答案统一评分仅为派生诊断，不改写任何原评分；不同措辞仍可能引入Judge噪声。',''])
    lines.extend(['',
        '逐题及分类准确率、QA/Judge/embedding调用与输入输出tokens、QA/Judge/排队/图查询时延、实际扩展与未扩展分组、seed/返回距离/层级/50邻居预算命中、停止与修正原因、原文窗口预算，以及CPU/峰值RSS与10秒进程树采样均保存。本轮额外保存完整QA上下文，旧Full重跑没有启用同等级上下文记录，检查点序列化存在额外本地开销；跨时段API负载也会影响时延，不能把时延差全部归因于提示词。分组不是随机开关扩展的因果比较；费用为仓库配置估算，不是账号账单。','',
        '独立产物：experiment/results/strategy_sweep_20261105/locomo_prompt_granularity_v2_full_20261109/；冻结版本、源图签名、完整原题映射、执行代码和启动参数见plan.json、preflight.json、executed_script.py与launch.json。每题答案/评分/用量及上下文在detail_time_2/qa_full/；outcome.json、配对rows、per_question_metrics.csv、per_category_metrics.csv、full_analysis.json与final_validation.json记录汇总、逐题得失和保护核验。','',
        '复现：`python experiment/run_locomo_detail_grounding.py --scope full --modes detail_time --prompt-pack experiment/prompt_versions/locomo_recursive_full_20261109/v2/prompt_pack.json --output <新目录>`。',''])
    return lines


def v4_nothinking_v2_report_lines():
    root=PROJECT_ROOT/'experiment/results/strategy_sweep_20261105'
    directory=root/'locomo_v4_nothinking_v2_20261109';path=directory/'outcome.json'
    if not path.exists():return []
    d=json.loads(path.read_text())
    if d.get('status')!='complete':return []
    gpt=json.loads((root/'locomo_prompt_granularity_v2_full_20261109/outcome.json').read_text())['results']['detail_time']
    groups=[gpt,d['results']['flash'],d['results']['pro']]
    lines=['## LOCOMO DeepSeek V4 Flash／Pro关闭思考：v2＋时间说明全量（2026-11-09）','',
        '按用户要求，精确调用deepseek-v4-flash和deepseek-v4-pro，各独立回答/评分1540题。Flash→Pro依次运行，每组QA/Judge共用50工作线程；GPT-4o-mini Judge和text-embedding-3-small保持。复用同一批5760节点、最高L6的递归新图，离线构建仍是GPT-4.1-mini，本轮只换QA模型，不重建图。使用已冻结的v2粒度规则＋独立日期说明，与GPT-4.1-mini候选1329/1540的文件签名相同。','',
        '两种DS模型显式设置thinking.type=disabled，max_tokens=8192，不发送reasoning_effort；该覆盖仅作用于精确QA模型，Judge保持普通请求。先分别用非基准题探针验证模型标识、disabled及reasoning统计，再全量运行；所有正式返回再次核对精确模型标识/请求模式，思考内容和reasoning tokens均为0。参数依据[DeepSeek官方思考模式说明](https://api-docs.deepseek.com/guides/thinking_mode/)；实际请求及返回记录model_probe.json和每模型final_validation.json。','',
        '原始初始召回、2跳/最多2次图查询、每次50新邻居、合并回答/最多1次矛盾修正、weighted_terms选窗和8000-token原文预算保持。自动node→Fragment反查仍关闭，实际扩展原文统一选窗；没有题型路由、gold输入、旧答案/评分导入或按题挑选模型。原Full及GPT候选结果均保留，默认未切换。','',
        '| 类别 | GPT-4.1-mini v2＋时间（既有参照） | V4 Flash no thinking | V4 Pro no thinking |',
        '|---|---:|---:|---:|']
    for category,label in [('1','Multi-hop'),('2','Temporal'),('3','Open-domain'),('4','Single-hop')]:
        cells=[v['qa']['category_stats'][category] for v in groups]
        lines.append('| '+label+' | '+' | '.join(f"{v['correct']}/{v['total']}（{100*v['accuracy']:.2f}%）" for v in cells)+' |')
    lines.extend(['| Overall | '+' | '.join(f"{v['qa']['correct']}/1540（{100*v['qa']['accuracy']:.2f}%）" for v in groups)+' |','',
        '| 指标 | GPT-4.1-mini v2＋时间 | V4 Flash no thinking | V4 Pro no thinking |',
        '|---|---:|---:|---:|'])
    for label,extract in [
        ('QA调用',lambda v:str(v['tokens']['calls'])),
        ('QA输入tokens',lambda v:f"{v['tokens']['input_tokens']:,}"),
        ('QA输出tokens',lambda v:f"{v['tokens']['output_tokens']:,}"),
        ('QA总tokens',lambda v:f"{v['tokens']['total_tokens']:,}"),
        ('实际扩展题／图查询',lambda v:f"{v['metrics']['expansion']['questions_expanded']}/{v['metrics']['expansion']['calls']}"),
        ('QA均值秒（不含Judge/排队）',lambda v:f"{v['metrics']['latency']['qa_seconds']['mean']:.2f}"),
        ('QA P95秒',lambda v:f"{v['metrics']['latency']['qa_seconds']['p95']:.2f}"),
        ('QA/Judge批次秒',lambda v:f"{v['metrics']['batch_wall_seconds']:.2f}")]:
        lines.append('| '+label+' | '+' | '.join(extract(v) for v in groups)+' |')
    lines.extend(['','| 相同答案统一Judge配对（参考→候选） | 正确数 | 救回/翻错 | 完全相同答案原评分冲突 |','|---|---:|---:|---:|'])
    for key,label in [('flash','GPT v2→Flash'),('pro','GPT v2→Pro')]:
        pair=json.loads((Path(d['results'][key]['directory'])/'outcome.json').read_text())['reference_comparisons']['detail_time_vs_v2_gpt41']
        lines.append(f"| {label} | {pair['reference_snapshot_correct']}→{pair['candidate_snapshot_correct']} | {pair['rescued']}/{pair['regressed']} | {len(pair['conflicting_raw_grades'])} |")
    pair=d['flash_vs_pro'];lines.append(f"| Flash→Pro | {pair['reference_snapshot_correct']}→{pair['candidate_snapshot_correct']} | {pair['rescued']}/{pair['regressed']} | {len(pair['conflicting_raw_grades'])} |")
    lines.extend(['','两组均保留完整逐题tokens/调用/时延、检索轨迹/seed/距离/层级、原文窗口统计、答案/简短理由及prompt SHA；本轮关闭完整replay上下文副本，减少逐题检查点序列化开销，两种DS模型记录方式相同。GPT候选1329那轮启用了完整上下文记录，跨模型时延差不全是模型速度；顺序运行仍有跨时段中转负载差异。实际扩展/未扩展条件统计在每模型conditional_metrics.json，分组不是随机开关扩展的因果比较。','',
        'DeepSeek QA单价没有写入仓库PRICES，QA与总费用均记未知，不能把未定价模型当作免费。已知GPT-4o-mini Judge与embedding配置价组件分别记录；官方直连价格不能代替用户中转账单。两次非基准探针共98个返回tokens，另行保留，不混入3080条正式成绩。',''])
    for key,label in [('flash','Flash'),('pro','Pro')]:
        v=d['results'][key];known=sum(v['validation']['known_priced_components_usd'].values());meta=v['validation']['model_response_metadata'][v['validation']['model']];requests=v['validation']['request_stats']
        lines.append(f"{label}：正式QA {meta['calls']}次均记录disabled；reasoning_content计数0、reasoning tokens 0；LLM重试{requests['llm_retries']}次、最终失败{requests['llm_failures']}次；已知Judge/embedding组件估算${known:.8f}，DS QA费用未知。")
    lines.extend(['',
        'Pro组额外3次请求为1次APIConnectionError与2次APITimeoutError，随后均成功；这些未返回usage的尝试成本未知，返回usage与全部已评分题的账本已核对。两组3080道题最终均有答案和评分、错误项0。汇总曾因配置函数重复初始化而中断，修复后仅重新执行离线核验/派生汇总，QA重跑及新增模型调用均为0；原脚本、失败状态和恢复说明另存summary_recovery.json等文件。','',
        '此前2026-11-08的V4思考版使用4383节点旧图与原提示，本轮使用5760节点递归图和v2提示；两批差值不能解释为单独关闭思考的效果。上述GPT v2参照为同图同提示的既有结果，本次没有新跑GPT控制组。原始评分不改写；相同答案统一评分只是派生对照，不同措辞仍有Judge噪声。','',
        '产物：experiment/results/strategy_sweep_20261105/locomo_v4_nothinking_v2_20261109/保存目录/模式探针、顺序调度、汇总和Flash/Pro逐题配对；每模型独立目录locomo_v4_flash_nothinking_v2_20261109/、locomo_v4_pro_nothinking_v2_20261109/保存完整1540条答案/评分、CSV、用量/请求重试/模型元数据、CPU/RSS/10秒采样、冻结代码/提示/源图签名和最终核验。','',
        '复现：`python experiment/run_locomo_detail_grounding.py --scope full --modes detail_time --prompt-pack experiment/prompt_versions/locomo_recursive_full_20261109/v2/prompt_pack.json --qa-model deepseek-v4-flash --capture-context false --output <新目录>`；Pro仅将qa-model换成deepseek-v4-pro。',''])
    return lines


def v2_abstraction_ablations_report_lines():
    root=PROJECT_ROOT/'experiment/results/strategy_sweep_20261105'
    directory=root/'locomo_v2_abstractions_20261109';path=directory/'outcome.json'
    if not path.exists():return []
    d=json.loads(path.read_text())
    if d.get('status')!='complete':return []
    historical_full=json.loads((root/'locomo_prompt_granularity_v2_full_20261109/outcome.json').read_text())['results']['detail_time']
    fresh=d.get('fresh_full_control');full=fresh or historical_full
    full_label='Full同期独立对照' if fresh else 'Full既有参照'
    control_note=(f"三组消融先于Full完成；因前两组比历史Full1329多5/8题，额外独立运行一组Full对照，结果{full['qa']['correct']}/1540，表中以该组为主参照。历史Full1329仍保留。" if fresh else
        'Full参照为之前同图同提示独立运行的1329/1540，本次尚无新Full控制结果。')
    labels={'layer3_only':'只保留Layer≤3','without_abstraction':'去全部抽象（Layer≤2）',
        'without_abstraction_edges':'保留抽象，去全部关联边'}
    values=[full,*[d['results'][view] for view in labels]]
    lines=['## LOCOMO v2＋时间说明：层级与抽象全部关联边消融（2026-11-09）','',
        '按用户要求，GPT-4.1-mini QA/GPT-4o-mini Judge，各组1540题、50工作线程，三组依次运行。复用5760节点、最高L6的新递归图，以及已保存的v2粒度规则和时间说明。'+control_note+'原始题面、gold/Judge、初始预算、2跳/最多2次图查询/每轮50新邻居、合并回答和原文选窗共用；无题型路由、旧答案导入或自动node→Fragment反查。','',
        '**均为QA可见视图消融，原离线构建和源图保留。** 抽象指Layer3及以上的摘要/模式/偏好/规则：Layer≤3屏蔽L4+共406节点/4644条缓存关联边；去全部抽象屏蔽L3+共1981节点/9534边，屏蔽同时覆盖索引映射、召回、导航、Neo4j路径及seed水合。','',
        '**第三组按“所有abstract的边”字面实现：保留全部抽象节点和向量，移除9534条入/出关联边，包含CONTAINS以外的关系。** 内存边及索引映射、图导航预览和Neo4j正长度路径均受限，任何正长度路径都不能经过Layer3+；零跳seed水合仍保留孤立摘要文本。独立向量召回/语义导航不被删除，因而仍可检验额外抽象文本的贡献。这与旧实验只移除向下CONTAINS支持边的开关不同。','',
        '5项离线边界回归通过；对10个会话的Full及三种视图共160次实际Neo4j查询与对应屏蔽图BFS逐项一致，覆盖单/多seed、禁止Fragment中间跳、排除已见节点、排序/limit前过滤、屏蔽节点及孤立高层seed水合。仅删边的FAISS样例排名及索引大小保持，全部源cache/图/旧结果签名保持；预检无LLM或embedding调用。','',
        f'| 类别 | {full_label} | Layer≤3 | 去全部抽象 | 去抽象全部关联边 |',
        '|---|---:|---:|---:|---:|']
    for category,label in [('1','Multi-hop'),('2','Temporal'),('3','Open-domain'),('4','Single-hop')]:
        cells=[v['qa']['category_stats'][category] for v in values]
        lines.append('| '+label+' | '+' | '.join(f"{v['correct']}/{v['total']}（{100*v['accuracy']:.2f}%）" for v in cells)+' |')
    lines.extend(['| Overall | '+' | '.join(f"{v['qa']['correct']}/1540（{100*v['qa']['accuracy']:.2f}%）" for v in values)+' |','',
        '| 相同答案统一Judge，相对v2 Full | 参考→消融正确数 | 救回/翻错 | 完全相同答案原评分冲突 |',
        '|---|---:|---:|---:|'])
    for view,label in labels.items():
        pair=d['results'][view].get('vs_fresh_full',d['results'][view]['vs_v2_full']);lines.append(f"| {label} | {pair['reference_snapshot_correct']}→{pair['candidate_snapshot_correct']} | {pair['rescued']}/{pair['regressed']} | {len(pair['conflicting_raw_grades'])} |")
    repeat_path=directory/'full_repeat_comparison.json'
    if fresh and repeat_path.exists():
        repeat=json.loads(repeat_path.read_text());same=repeat['same_first_prompt_neither_expanded']
        lines.extend(['',f"两次同提示Full原始成绩1329→{full['qa']['correct']}，本轮三项消融相对新Full的原始差距分别为−4/−1/−2题。两次Full有{repeat['same_first_prompt']}题首答prompt完全相同，其中双方都未扩展的{same['questions']}题，原始正确数仍为{same['reference_correct']}→{same['candidate_correct']}。差异包含独立生成及评分波动，单轮几题差值不足以确认稳定层级/边收益；历史成绩不改写，候选不自动切为默认。",''])
    lines.extend(['',f'| 成本/行为 | {full_label} | Layer≤3 | 去全部抽象 | 去抽象全部关联边 |','|---|---:|---:|---:|---:|'])
    for label,extract in [
        ('QA调用',lambda v:str(v['tokens']['calls'])),('QA tokens',lambda v:f"{v['tokens']['total_tokens']:,}"),
        ('实际扩展题／图查询',lambda v:f"{v['metrics']['expansion']['questions_expanded']}/{v['metrics']['expansion']['calls']}"),
        ('未新增证据的图查询',lambda v:str(v['metrics']['expansion']['zero_new_evidence_queries'])),
        ('初始召回均值秒',lambda v:f"{v['metrics']['latency']['initial_recall_seconds']['mean']:.2f}"),
        ('QA均值秒',lambda v:f"{v['metrics']['latency']['qa_seconds']['mean']:.2f}"),
        ('QA P95秒',lambda v:f"{v['metrics']['latency']['qa_seconds']['p95']:.2f}"),
        ('批次秒',lambda v:f"{v['metrics']['batch_wall_seconds']:.2f}"),
        ('在线估算USD（含Judge/embedding）',lambda v:f"{v['qa']['online_cost_usd']+v['qa']['judge_cost_usd']:.4f}")]:
        lines.append('| '+label+' | '+' | '.join(extract(v) for v in values)+' |')
    lines.extend(['','| 条件统计 | Layer≤3 | 去全部抽象 | 去抽象全部关联边 |','|---|---:|---:|---:|'])
    for group,label in [('expanded','实际扩展组：题数／平均QA tokens／秒'),('not_expanded','未扩展组：题数／平均QA tokens／秒')]:
        cells=[d['results'][view]['conditional_metrics'][group] for view in labels]
        lines.append('| '+label+' | '+' | '.join(f"{v['questions']}/{v['qa_tokens']['mean']:,.0f}/{v['qa_seconds']['mean']:.2f}" for v in cells)+' |')
    lines.extend(['',
        '逐题QA/Judge/embedding用量与全局账本、完整原题位置/类别/答案评分、实际层级/路径/seed/调用预算、内存屏蔽ID和所有边类型、模型身份、FAISS索引及源图/cache/原Full保护签名均已核验；三组共4620题，最终错误项0。仅去边组每次实际正长度查询均记录屏蔽谓词，并与全部执行trace的namespace/seed次数对齐；正跳返回高层为0，抽象文本仍真实进入回答上下文。','',
        '查询审计另区分初始零跳读取和实际扩展：仅去边组截获6563次路径形式读取，其中6454次为初始max_hops=0/LIMIT0，邻居返回全部为0；其余109次才是模型明确请求的正跳扩展，与执行trace完全对齐。表中图查询指显式扩展，不含初始零跳读取和seed属性水合。审计最初将两者混算，修正仅重新执行离线核验/派生汇总，未重跑消融QA、未增加模型调用；模板签名与恢复说明保留query_template_classification.json及summary_recovery.json。','',
        ('补充Full与三组消融记录方式一致：保留完整检索轨迹/用量/答案/prompt签名，不复制整段replay上下文；四组共6160题，旧Full1329使用较重上下文记录，仅另存为历史参照。' if fresh else
         '三组保存完整检索轨迹/用量/答案/prompt签名，不复制整段replay上下文；既有Full参照启用了完整上下文记录。')+
        '跨时段API负载仍会影响时延，不把表中时延差全归因于层级/边消融；扩展/未扩展是实际行为分组，不等于随机开关的因果效果。费用为仓库配置价估算，不是账号账单；未返回usage的失败尝试费用未知。原始Judge成绩不改写，相同答案统一评分仅作派生对照，改写噪声和独立生成波动仍存在。','',
        '产物：experiment/results/strategy_sweep_20261105/locomo_v2_abstractions_20261109/保存调度、160查询预检、三组汇总与核验；独立组目录locomo_v2_layer3_only_20261109/、locomo_v2_without_abstraction_20261109/、locomo_v2_without_abstraction_edges_20261109/保存1540条原始答案/评分、逐题/分类CSV、相对同提示Full的配对、条件统计、实际屏蔽/查询审计、CPU/RSS/10秒采样和最终验证。原Full与提示词版本不变，未自动将任何消融替换为默认。','',
        '复现：`python experiment/run_locomo_detail_grounding.py --scope full --modes detail_time --qa-model gpt-4.1-mini --capture-context false --prompt-pack experiment/prompt_versions/locomo_recursive_full_20261109/v2/prompt_pack.json --ablation layer3_only --output <新目录>`；另两组ablation分别为without_abstraction、without_abstraction_edges。全部关联边屏蔽位于实验适配层experiment/qa_ablation_views.py，原core/search与Neo4j数据不改写。',''])
    return lines


def global_initial_recall_report_lines(directory_name='locomo_v2_global_top20_20261109', top_k=20):
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    directory = root / directory_name
    global_key = f'global_top{top_k}'
    top_label = f'Top{top_k}'
    date_token = directory_name.rsplit('_', 1)[-1]
    experiment_date = f'{date_token[:4]}-{date_token[4:6]}-{date_token[6:8]}'
    if not (directory / 'global_recall_analysis.json').exists():
        return []
    analysis = json.loads((directory / 'global_recall_analysis.json').read_text())
    outcome = json.loads((directory / 'outcome.json').read_text())
    if analysis['status'] != 'complete' or outcome['status'] != 'complete':
        return []
    candidate = outcome['results']['detail_time']
    full = json.loads((Path(analysis['reference']).parents[2] / 'outcome.json').read_text())['results']['detail_time']
    lines = [f'## LOCOMO跨层统一Top{top_k}初始召回（{experiment_date}）', '',
        f'GPT-4.1-mini QA、GPT-4o-mini Judge、50线程，1540题独立回答。使用同一5760节点递归图及v2＋时间说明提示。L0 Fragment至最高L6的全部节点按同一FAISS相似度排名，合计取{top_k}个；各层无配额、无Fragment保底、无额外摘要去重。比较对象为既有同提示Full1338/1540，均关闭完整replay上下文复制。', '',
        '仅改变初始向量召回策略；后续导航预览、最多2次显式图查询、每次2跳/50新邻居、合并回答、实际取回Fragment的8000 tokens/12片/64块选窗保持。导航可展示Top20之外的候选，模型仍须明确请求扩展才能取回完整证据；无自动node→Fragment反查。原图、旧答案及默认Full不变。', '',
        '统一召回直接使用cache节点属性，初始阶段不再执行原分层召回中的逐层零跳读取/seed属性水合。预检逐项确认全部5760节点的回答展示字段与实时Neo4j一致；初始时延变化同时包含召回组织及省去这些读取的影响。实际扩展仍走原Neo4j路径。', '',
        '**同时改变了召回分布和初始证据总量。** 本组不能单独识别取消配额的因果收益，也不把旧图上的分层半预算实验混为同期对照。5项边界测试和10会话共40次全库逐节点相似度预检通过；1540条运行期Top20记录与逐题实际召回完全匹配。', '',
        '| 类别 | 分层Full | 跨层Top20 |', '|---|---:|---:|']
    for category, label in [('1', 'Multi-hop'), ('2', 'Temporal'), ('3', 'Open-domain'), ('4', 'Single-hop')]:
        cells = []
        for value in (full, candidate):
            s = value['qa']['category_stats'][category]
            cells.append(f"{s['correct']}/{s['total']}（{pct(s['accuracy'])}）")
        lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
    lines.extend(['| Overall | ' + ' | '.join(f"{v['qa']['correct']}/1540（{pct(v['qa']['accuracy'])}）" for v in (full, candidate)) + ' |', '',
        '| 成本/行为 | 分层Full | 跨层Top20 |', '|---|---:|---:|'])
    for label, extract in [
        ('QA调用', lambda v: str(v['tokens']['calls'])),
        ('QA tokens', lambda v: f"{v['tokens']['total_tokens']:,}"),
        ('实际扩展题／图查询', lambda v: f"{v['metrics']['expansion']['questions_expanded']}/{v['metrics']['expansion']['calls']}"),
        ('初始召回均值秒', lambda v: f"{v['metrics']['latency']['initial_recall_seconds']['mean']:.2f}"),
        ('QA均值/P95秒', lambda v: f"{v['metrics']['latency']['qa_seconds']['mean']:.2f}/{v['metrics']['latency']['qa_seconds']['p95']:.2f}"),
        ('批次秒', lambda v: f"{v['metrics']['batch_wall_seconds']:.2f}"),
        ('在线估算USD（含Judge/embedding）', lambda v: f"{v['qa']['online_cost_usd']+v['qa']['judge_cost_usd']:.4f}")]:
        lines.append('| ' + label + ' | ' + ' | '.join(extract(v) for v in (full, candidate)) + ' |')
    lines.extend(['', '| 初始召回分布 | 分层Full均值 | 跨层Top20均值 |', '|---|---:|---:|'])
    recall = analysis['recall']
    for key in ['layer0', 'layer1', 'layer2', 'layer3', 'layer4', 'layer5', 'layer6']:
        lines.append(f"| {key} | {recall['full']['mean_by_layer'].get(key, 0):.3f} | {recall[global_key]['mean_by_layer'].get(key, 0):.3f} |")
    lines.extend(['| 合计 | ' + ' | '.join(f"{recall[k]['mean_nodes']:.3f}" for k in ('full', global_key)) + ' |', '',
        f"跨层Top20中{recall[global_key]['questions_without_initial_fragment']}题初始没有Fragment；{recall[global_key]['questions_with_initial_layer4plus']}题初始含L4+，分层Full分别为{recall['full']['questions_without_initial_fragment']}/{recall['full']['questions_with_initial_layer4plus']}题。", '',
        '| 条件统计：题数／平均QA tokens／QA秒 | 分层Full | 跨层Top20 |', '|---|---:|---:|'])
    for group, label in [('expanded', '实际扩展'), ('not_expanded', '未扩展')]:
        cells = [analysis['conditional_metrics'][key][group] for key in ('full', global_key)]
        lines.append('| ' + label + ' | ' + ' | '.join(f"{v['questions']}/{v['qa_tokens']['mean']:,.0f}/{v['qa_seconds']['mean']:.2f}" for v in cells) + ' |')
    pair = analysis['pair']
    delta = candidate['qa']['correct'] - full['qa']['correct']
    lines.extend(['', f"原始总分相对Full为{delta:+d}题；相同问题/gold/答案沿用Full评分的派生对照为{pair['reference_snapshot_correct']}→{pair['candidate_snapshot_correct']}，救回{pair['rescued']}、翻错{pair['regressed']}，原始评分冲突{len(pair['conflicting_raw_grades'])}项。原始Judge成绩保留。", '',
        f"本轮统一Top{top_k}的初始预算固定为{top_k}个，分层Full实际平均为{recall['full']['mean_nodes']:.2f}个；统一排序同时改变层间分布与总预算，不能只凭单轮结果认定配额或高层摘要的因果收益。应结合逐题配对和独立重复运行判断。", '',
        '各类别的共享评分/翻转、逐题token与时延、实际扩展组/未扩展组、各层排名与相似度、初始无Fragment比例、全局用量对账、源cache/Neo4j/旧Full/提示词签名及CPU/RSS采样均已保存。跨时间API负载与单次生成/Judge波动仍存在，费用为配置价估算。', '',
        '产物：experiment/results/strategy_sweep_20261105/locomo_v2_global_top20_20261109/；入口沿用run_locomo_detail_grounding.py，增加`--initial-recall global --initial-top-k 20`。实验适配器qa_recall_policy.py仅在该进程生效，默认仍为分层召回。', ''])
    if (directory / 'global_top20_diagnosis.json').exists():
        lines.extend(['差题核对：Maria志愿服务地点题中，Full可见的dog shelter具体事实state_53没有进入Top20，模型漏答该地点且未扩展；另一方面，瑞典entity_17和海龟event_113在对应Top20中仍可见，模型依然答错。观察到覆盖损失与已有事实整合失败同时存在，不能把全部掉分归为缺少原文或某一层。逐例来源/初始集合/最终取回池记录于global_top20_diagnosis.json，未增加模型调用。', ''])
    next_step = ('应比较接近原总量的统一Top40' if top_k == 20 else
                 '应继续区分配额与总量，并结合独立重复运行判断')
    return [line.replace('Top20', top_label)
                 .replace('应比较接近原总量的统一Top40', next_step)
                 .replace('locomo_v2_global_top20_20261109', directory_name)
                 .replace('--initial-top-k 20', f'--initial-top-k {top_k}')
            for line in lines]


def global_top30_initial_recall_report_lines():
    return global_initial_recall_report_lines('locomo_v2_global_top30_20261110', 30)


def global_top40_initial_recall_report_lines():
    return global_initial_recall_report_lines('locomo_v2_global_top40_20261110', 40)


def global_top40_ablation_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    control_dir = root / 'locomo_v2_global_top40_20261110'
    variants = {
        'without_abstraction': ('去Layer3+抽象', 'locomo_v2_global_top40_without_abstraction_20261110'),
        'without_abstraction_edges': ('保留抽象文本，去全部抽象关联边', 'locomo_v2_global_top40_without_abstraction_edges_20261110'),
        'no_fragment_hub': ('禁止Fragment作为扩展中间跳', 'locomo_v2_global_top40_no_fragment_hub_strict_20261110'),
    }
    directories = [control_dir] + [root / name for _, name in variants.values()]
    if not all((directory / 'global_recall_analysis.json').exists() and
               (directory / 'final_validation.json').exists() for directory in directories):
        return []
    outcomes = {}
    for directory in directories:
        outcome = json.loads((directory / 'outcome.json').read_text())
        validation = json.loads((directory / 'final_validation.json').read_text())
        if outcome['status'] != 'complete' or validation['status'] != 'complete':
            return []
        outcomes[directory.name] = outcome['results']['detail_time']
    control = outcomes[control_dir.name]
    lines = ['## 跨层Top40下的抽象边与Fragment hub消融（2026-11-10）', '',
        '三组均复用同一5760节点、最高L6的递归图及v2＋时间说明提示，初始召回固定为所有可见层共同竞争的Top40。QA为GPT-4.1-mini，Judge为GPT-4o-mini，各1540题、共享50线程；不重新构建记忆，不使用题型路由或gold。', '',
        '这里只改变QA可见视图或扩展路径，原cache和Neo4j源图不删除。去抽象屏蔽1981个L3+节点及其9534条缓存关联边；去抽象全部关联边保留所有节点和向量，但任何正长度扩展路径都不能经过L3+；Fragment hub过滤不删除节点或边，允许到达Fragment，但禁止经Fragment继续中转。', '',
        '| QA视图 | Overall /1540 | Multi-hop /282 | Temporal /321 | Open-domain /96 | Single-hop /841 | 相对Top40 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    ordered = [('跨层Top40对照', control)] + [(label, outcomes[directory])
        for label, directory in variants.values()]
    for label, value in ordered:
        q = value['qa']
        cells = [f"{q['correct']}/1540（{pct(q['accuracy'])}）"]
        cells.extend(f"{q['category_stats'][str(c)]['correct']}/{q['category_stats'][str(c)]['total']}（{pct(q['category_stats'][str(c)]['accuracy'])}）"
                     for c in (1, 2, 3, 4))
        delta = q['correct'] - control['qa']['correct']
        cells.append('—' if value is control else f'{delta:+d}题')
        lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
    if all((root / directory / 'vs_top40_control.json').exists() for _, directory in variants.values()):
        lines.extend(['', '| 相同答案统一Judge，相对Top40 | Top40→消融正确数 | 救回/翻错 | 原评分冲突 |',
            '|---|---:|---:|---:|'])
        for label, directory in variants.values():
            pair = json.loads((root / directory / 'vs_top40_control.json').read_text())
            lines.append(f"| {label} | {pair['reference_snapshot_correct']}→{pair['candidate_snapshot_correct']} | "
                         f"{pair['rescued']}/{pair['regressed']} | {len(pair['conflicting_raw_grades'])} |")
        lines.extend(['', '共享评分只复用完全相同question/gold/answer的Top40评分，原始成绩不改写；不同改写和独立生成波动仍然存在。', ''])
    lines.extend(['', '| 成本/行为 | 跨层Top40对照 | 去Layer3+抽象 | 去抽象全部关联边 | 禁止Fragment中间跳 |',
        '|---|---:|---:|---:|---:|'])
    values = [control] + [outcomes[directory] for _, directory in variants.values()]
    for label, extract in [
        ('QA调用', lambda v: str(v['tokens']['calls'])),
        ('QA tokens', lambda v: f"{v['tokens']['total_tokens']:,}"),
        ('实际扩展题／图查询', lambda v: f"{v['metrics']['expansion']['questions_expanded']}/{v['metrics']['expansion']['calls']}"),
        ('QA P50/P95秒', lambda v: f"{v['qa']['latency_seconds']['p50']:.2f}/{v['qa']['latency_seconds']['p95']:.2f}"),
        ('批次秒', lambda v: f"{v['metrics']['batch_wall_seconds']:.2f}"),
        ('在线估算USD（含Judge/embedding）', lambda v: f"{v['qa']['online_cost_usd'] + v['qa']['judge_cost_usd']:.4f}")]:
        lines.append('| ' + label + ' | ' + ' | '.join(extract(value) for value in values) + ' |')
    lines.extend(['',
        '12项召回/视图边界测试通过；10会话×5视图×4场景共200次真实Neo4j路径与屏蔽图BFS一致。每组1540条Top40运行审计、实际视图删除量、逐题usage、分类、原题位置、源图和旧结果保护均单独核验。严格hub组还逐次核对强制查询审计与回答轨迹；Fragment可作为任意跳的终点，但不能作为中间节点。', '',
        '首轮hub实现只在第一次扩展过滤，118次查询中36次未过滤，原目录`locomo_v2_global_top40_no_fragment_hub_20261110/`已标为invalid，1339分不纳入本表。修正适配器后，严格版在独立目录执行；27题曾被过严的二跳终点断言中断，随后按相同配置断点恢复，已成功的1513题没有重答。', '',
        '严格hub的总usage包含中断前未评分尝试的34次QA调用（317,923 tokens）和26次embedding调用（315 tokens），不能从1540条已评分题目的usage中剔除这些真实成本。全量全局账本与逐题账本的差额已逐项核对这些未评分尝试；Judge无差额。批次秒为两轮实际执行之和，不含离线排错时间。', '',
        '每组都是独立生成和Judge，不把若干题的差值直接解释为稳定的模块因果收益，也不与旧分层召回的81%系列拼接。延迟受跨时段API负载影响，费用为仓库配置价估算。默认策略不自动替换。', '',
        '正式产物目录为`locomo_v2_global_top40_without_abstraction_20261110/`、`locomo_v2_global_top40_without_abstraction_edges_20261110/`和`locomo_v2_global_top40_no_fragment_hub_strict_20261110/`，均位于`experiment/results/strategy_sweep_20261105/`。', ''])
    return lines


def global_top80_fragment_hub_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    directory = root / 'locomo_v2_global_top80_no_fragment_hub_strict_20261110'
    if not (directory / 'final_validation.json').exists():
        return []
    validation = json.loads((directory / 'final_validation.json').read_text())
    if validation['status'] != 'complete':
        return []
    value = json.loads((directory / 'outcome.json').read_text())['results']['detail_time']
    top40 = json.loads((root / 'locomo_v2_global_top40_no_fragment_hub_strict_20261110/outcome.json').read_text())['results']['detail_time']
    full = json.loads((root / 'locomo_v2_full_control_20261109/outcome.json').read_text())['results']['detail_time']
    analysis = json.loads((directory / 'global_recall_analysis.json').read_text())
    pair = analysis['pair']
    lines = ['## 跨层Top80＋严格禁止Fragment中间跳（2026-11-10）', '',
        '复用同一5760节点递归图与v2＋时间说明提示，初始全局向量预算增至80；每一轮扩展均禁止Fragment中转，但允许Fragment作为终点。GPT-4.1-mini QA、GPT-4o-mini Judge，1540题、50线程，不重建图。', '',
        '| 方案 | Overall /1540 | Multi-hop /282 | Temporal /321 | Open-domain /96 | Single-hop /841 |',
        '|---|---:|---:|---:|---:|---:|']
    for label, item in [('Top40严格组', top40), ('Top80严格组', value), ('分层Full', full)]:
        q = item['qa']
        cells = [f"{q['correct']}/1540（{pct(q['accuracy'])}）"]
        cells.extend(f"{q['category_stats'][str(c)]['correct']}/{q['category_stats'][str(c)]['total']}（{pct(q['category_stats'][str(c)]['accuracy'])}）" for c in (1, 2, 3, 4))
        lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
    lines.extend(['',
        f"Top80相对Top40多对{value['qa']['correct'] - top40['qa']['correct']}题，QA tokens由{top40['tokens']['total_tokens']:,}增至{value['tokens']['total_tokens']:,}；相对分层Full仅多对{value['qa']['correct'] - full['qa']['correct']}题。分类相对Full为Multi-hop +10、Temporal -1、Open-domain -2、Single-hop -6，整体呈明显边际收益递减。", '',
        f"相同答案统一Judge后，分层Full→Top80为{pair['reference_snapshot_correct']}→{pair['candidate_snapshot_correct']}，救回{pair['rescued']}、翻错{pair['regressed']}，相同答案原评分冲突{len(pair['conflicting_raw_grades'])}项；原始成绩仍作为主结果。", '',
        f"Top80 QA调用{value['tokens']['calls']}次，实际扩展{value['metrics']['expansion']['questions_expanded']}题／{value['metrics']['expansion']['calls']}次查询，QA均值/P50/P95为{value['metrics']['latency']['qa_seconds']['mean']:.2f}/{value['metrics']['latency']['qa_seconds']['p50']:.2f}/{value['metrics']['latency']['qa_seconds']['p95']:.2f}秒。1540题、usage、TopK和每轮路径过滤均核验，源图与旧结果未变。Top80仅比Full高1题，不能据此认定稳定替代分层召回。", '',
        '产物：`locomo_v2_global_top80_no_fragment_hub_strict_20261110/`；逐会话检查点合并为`results_conversations.jsonl`，配对明细合并为`paired_rows.jsonl`。', ''])
    return lines


def matched_evidence_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    directory = root / 'locomo_v2_global_top40_no_fragment_hub_strict_matched_evidence_full_20261110'
    if not (directory / 'final_validation.json').exists():
        return []
    validation = json.loads((directory / 'final_validation.json').read_text())
    if validation['status'] != 'complete':
        return []
    value = json.loads((directory / 'outcome.json').read_text())['results']['detail_time']
    control = json.loads((root / 'locomo_v2_global_top40_no_fragment_hub_strict_20261110/outcome.json').read_text())['results']['detail_time']
    full = json.loads((root / 'locomo_v2_full_control_20261109/outcome.json').read_text())['results']['detail_time']
    pair = json.loads((directory / 'vs_top40_strict.json').read_text())['summary']
    full_pair = json.loads((directory / 'global_recall_analysis.json').read_text())['pair']
    data = json.loads((directory / 'detail_time_2/qa_full/results.json').read_text())
    insufficient = sum('insufficient information' in row['answer'].casefold()
        for conversation in data['conversation_results'] for row in conversation['result']['results'])
    repeat_directory = root / 'locomo_v2_global_top40_no_fragment_hub_strict_matched_evidence_full_repeat_20261110'
    repeat = repeat_pair = repeat_analysis = None
    if (repeat_directory / 'final_validation.json').exists():
        repeat = json.loads((repeat_directory / 'outcome.json').read_text())['results']['detail_time']
        repeat_pair = json.loads((repeat_directory / 'vs_top40_strict.json').read_text())['summary']
        repeat_analysis = json.loads((repeat_directory / 'repeat_analysis.json').read_text())
    entries = [('Top40严格组', control), ('相关块不限量（首轮）', value)]
    if repeat:
        entries.append(('相关块不限量（独立重复）', repeat))
    entries.append(('分层Full', full))
    lines = ['## Top40严格组：相关原文块不限量全量验证（2026-11-10）', '',
        '实验适配器仅保留score>0的原文块，但取消12个Fragment、64块和8000 tokens的固定展示上限；生产默认不变。召回、图扩展、提示和模型与Top40严格组一致，1540题、50线程，不重建图。', '',
        '| 方案 | Overall /1540 | Multi-hop /282 | Temporal /321 | Open-domain /96 | Single-hop /841 |',
        '|---|---:|---:|---:|---:|---:|']
    for label, item in entries:
        q = item['qa']
        cells = [f"{q['correct']}/1540（{pct(q['accuracy'])}）"]
        cells.extend(f"{q['category_stats'][str(c)]['correct']}/{q['category_stats'][str(c)]['total']}（{pct(q['category_stats'][str(c)]['accuracy'])}）" for c in (1, 2, 3, 4))
        lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
    lines.extend(['',
        f"首轮相对Top40严格组净增{value['qa']['correct'] - control['qa']['correct']}题；统一相同答案Judge为{pair['reference_snapshot_correct']}→{pair['candidate_snapshot_correct']}，救回{pair['rescued']}、翻错{pair['regressed']}。相对分层Full净变化{value['qa']['correct'] - full['qa']['correct']}题；统一Judge为{full_pair['reference_snapshot_correct']}→{full_pair['candidate_snapshot_correct']}，救回{full_pair['rescued']}、翻错{full_pair['regressed']}。", '',
        f"首轮QA tokens为{value['tokens']['total_tokens']:,}，相对Top40严格组增加{100 * (value['tokens']['total_tokens'] / control['tokens']['total_tokens'] - 1):.2f}%；QA调用{value['tokens']['calls']}次，扩展{value['metrics']['expansion']['questions_expanded']}题／{value['metrics']['expansion']['calls']}次查询。明确回答信息不足的数量为{insufficient}，原Top40为21。", ''])
    if repeat:
        lines.extend([
            f"独立重复为{repeat['qa']['correct']}/1540，相对Top40净变化{repeat['qa']['correct'] - control['qa']['correct']}题；统一Judge为{repeat_pair['reference_snapshot_correct']}→{repeat_pair['candidate_snapshot_correct']}，救回{repeat_pair['rescued']}、翻错{repeat_pair['regressed']}。两轮相差{value['qa']['correct'] - repeat['qa']['correct']}题，答案文本完全一致{repeat_analysis['repeat_vs_first']['answer_text_identical']}/1540、Judge标签一致{repeat_analysis['repeat_vs_first']['judge_label_identical']}/1540。重复组信息不足{repeat_analysis['repeat_insufficient']}题，原21题在首轮/重复组分别答对5/6题。", '',
            f"重复组QA tokens为{repeat['tokens']['total_tokens']:,}，与首轮接近。首轮的小幅收益没有复现，两轮均未超过分层Full。", ''])
    lines.extend(['首轮的小幅收益不能视为稳定改进，独立重复进一步说明该策略不具备稳定收益，因此不替换默认策略。保留相关性筛选的思路可继续研究，但当前不采用取消硬上限的版本。', '',
        '产物：`locomo_v2_global_top40_no_fragment_hub_strict_matched_evidence_full_20261110/`及`_repeat_20261110/`；逐会话与配对记录分别合并为`results_conversations.jsonl`和`paired_rows.jsonl`。', ''])
    return lines


def fragments_only_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    directory = root / 'locomo_v2_global_top40_fragments_only_20261110'
    if not (directory / 'final_validation.json').exists():
        return []
    validation = json.loads((directory / 'final_validation.json').read_text())
    if validation['status'] != 'complete':
        return []
    value = json.loads((directory / 'outcome.json').read_text())['results']['detail_time']
    control = json.loads((root / 'locomo_v2_global_top40_no_fragment_hub_strict_20261110/outcome.json').read_text())['results']['detail_time']
    full = json.loads((root / 'locomo_v2_full_control_20261109/outcome.json').read_text())['results']['detail_time']
    data = json.loads((directory / 'detail_time_2/qa_full/results.json').read_text())
    insufficient = sum('insufficient information' in row['answer'].casefold()
        for conversation in data['conversation_results'] for row in conversation['result']['results'])
    lines = ['## 仅召回Layer0 Fragment的纯原文基线（2026-11-10）', '',
        '初始向量召回只使用Layer0 Fragment，Top40；屏蔽Entity、Event及全部高层摘要，并关闭图扩展。原文选窗恢复默认12个Fragment/64块/8000 tokens，GPT-4.1-mini QA、GPT-4o-mini Judge，1540题、50线程，不重建图。', '',
        '| 方案 | Overall /1540 | Multi-hop /282 | Temporal /321 | Open-domain /96 | Single-hop /841 |',
        '|---|---:|---:|---:|---:|---:|']
    for label, item in [('仅Fragment', value), ('Top40严格组', control), ('分层Full', full)]:
        q = item['qa']
        cells = [f"{q['correct']}/1540（{pct(q['accuracy'])}）"]
        cells.extend(f"{q['category_stats'][str(c)]['correct']}/{q['category_stats'][str(c)]['total']}（{pct(q['category_stats'][str(c)]['accuracy'])}）" for c in (1, 2, 3, 4))
        lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
    lines.extend(['',
        f"仅Fragment相对Top40严格组少{control['qa']['correct'] - value['qa']['correct']}题，相对分层Full少{full['qa']['correct'] - value['qa']['correct']}题；明确回答信息不足{insufficient}题。所有题目均为一次QA调用，扩展和其他层证据均为0。", '',
        f"QA tokens为{value['tokens']['total_tokens']:,}，QA均值/P50/P95为{value['metrics']['latency']['qa_seconds']['mean']:.2f}/{value['metrics']['latency']['qa_seconds']['p50']:.2f}/{value['metrics']['latency']['qa_seconds']['p95']:.2f}秒。纯原文基线明显弱于结构化图与原始证据共同使用的版本，说明Fragment虽重要，但不能单独承担全部检索与推理。", '',
        '产物：`locomo_v2_global_top40_fragments_only_20261110/`；逐会话与配对记录分别合并为`results_conversations.jsonl`和`paired_rows.jsonl`。', ''])
    return lines


def routing_experiment_report_lines():
    path = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105/locomo_routing_20261110/summary.json'
    if not path.exists():
        return []
    summary = json.loads(path.read_text())
    arms = summary['arms']
    lines = ['## 高层抽象 coarse-to-fine 路由实验（2026-11-10）', '',
        'A/B/C均使用完整Layer2（Event/State/Context）、K_high=5、最终20个Layer2节点、直接来源Fragment和默认原文选窗，不执行额外图扩展；高层摘要不进入回答prompt。Hybrid按10+10合并并去重。正式结果仅采用节点ID去重后的运行，早期重复节点实现不计入成绩。', '',
        '| 方案 | Overall /1540 | Multi-hop /282 | Temporal /321 | Open-domain /96 | Single-hop /841 |',
        '|---|---:|---:|---:|---:|---:|']
    for label, key in [('A：Global Layer2', 'A'), ('B：Hierarchical', 'B'), ('C：Hybrid', 'C')]:
        q = arms[key]
        cells = [f"{q['correct']}/1540（{pct(q['accuracy'])}）"]
        cells.extend(f"{q['categories'][str(c)]['correct']}/{q['categories'][str(c)]['total']}（{pct(q['categories'][str(c)]['accuracy'])}）" for c in (1, 2, 3, 4))
        lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
    lines.extend(['', '| 证据指标 | A：Global | B：Hierarchical | C：Hybrid |',
        '|---|---:|---:|---:|'])
    for label, key in [('候选池Evidence Recall', 'candidate_recall_rate'), ('最终Layer2 Evidence Recall', 'selected_recall_rate'), ('Prompt Evidence Recall', 'prompt_recall_rate')]:
        lines.append('| ' + label + ' | ' + ' | '.join(pct(arms[arm]['evidence'][key]) for arm in ('A', 'B', 'C')) + ' |')
    lines.extend(['',
        f"高层候选池平均仅占全图Layer2的{arms['B']['evidence']['mean_high_candidate_ratio']:.1%}，但候选Evidence Recall仅{arms['B']['evidence']['candidate_recall_rate']:.2%}，说明高层路由漏掉了关键证据，而不是单纯候选过宽。B/C平均每个问题有{arms['B']['evidence']['mean_zero_high_descendants']:.2f}个高层节点没有有效后代。C的Prompt Evidence Recall与A完全相同（均为{arms['A']['evidence']['prompt_recall_rate']:.2%}），没有形成新增证据优势。", '',
        f"A/B/C的QA tokens分别为{arms['A']['tokens']:,}、{arms['B']['tokens']:,}、{arms['C']['tokens']:,}；本地路由平均耗时为{arms['A']['routing_seconds']['mean']:.2f}/{arms['B']['routing_seconds']['mean']:.2f}/{arms['C']['routing_seconds']['mean']:.2f}秒。高层路由增加了一个检索阶段，没有带来token或延迟收益。", '',
        f"A vs C的McNemar精确检验p={summary['comparisons']['A_vs_C']['mcnemar']['exact_two_sided_p']:.3f}，没有显著差异。高层路由没有独立优势，Hybrid也未超过Global；分层Full 1338仅作系统级参考，其额外图扩展与本文A/B/C预算不同。", '',
        '产物：`locomo_A_global_layer2_dedup_v2_20261110/`、`locomo_B_hierarchical_dedup_v2_20261110/`、`locomo_C_hybrid_dedup_v3_20261110/`及`locomo_routing_20261110/summary.json`。', ''])
    return lines


def routing_expansion_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    directories = {
        'b': root / 'locomo_B_hierarchical_dedup_v2_20261110',
        'b_expanded': root / 'locomo_B_hierarchical_expansion_20261110',
        'c': root / 'locomo_C_hybrid_dedup_v3_20261110',
        'c_expanded': root / 'locomo_C_hybrid_expansion_20261111',
        'without_high_expanded': root / 'locomo_A_global_layer2_expansion_20261111',
        'top40_no_expansion': root / 'locomo_top40_no_fragment_hub_no_expansion_20261110',
        'top40': root / 'locomo_v2_global_top40_no_fragment_hub_strict_20261110',
    }
    if not all((directory / 'final_validation.json').exists() for directory in directories.values()):
        return []
    values = {key: json.loads((directory / 'outcome.json').read_text())['results']['detail_time']
              for key, directory in directories.items()}
    b_pair = json.loads((directories['b_expanded'] / 'vs_B_expansion.json').read_text())['summary']
    c_pair = json.loads((directories['c_expanded'] / 'vs_C_expansion.json').read_text())['summary']
    without_high_pair = json.loads((directories['without_high_expanded'] / 'vs_C_expansion_without_abstraction.json').read_text())['summary']
    top_pair = json.loads((directories['top40_no_expansion'] / 'vs_Top40_no_expansion.json').read_text())['summary']
    lines = ['## 高层路由与Top40的扩展补充实验（2026-11-10/11）', '',
        'B/C扩展版保留各自初始路由，并允许现有LLM Seed图扩展；C仍按高层10＋全局10合并去重。去高层组屏蔽Layer3+，保留20个全局Layer2初始节点及扩展。Top40不扩展版与既有严格Fragment-hub Top40使用相同初始召回，但完全关闭扩展。', '',
        '| 方案 | Overall /1540 | Multi-hop /282 | Temporal /321 | Open-domain /96 | Single-hop /841 |',
        '|---|---:|---:|---:|---:|---:|']
    for label, key in [('B：不扩展', 'b'), ('B：允许图扩展', 'b_expanded'),
                       ('C：不扩展', 'c'), ('C：允许图扩展', 'c_expanded'),
                       ('去高层：Global Layer2＋扩展', 'without_high_expanded'),
                       ('Top40：不扩展', 'top40_no_expansion'), ('Top40：允许扩展', 'top40')]:
        q = values[key]['qa']
        cells = [f"{q['correct']}/1540（{pct(q['accuracy'])}）"]
        cells.extend(f"{q['category_stats'][str(c)]['correct']}/{q['category_stats'][str(c)]['total']}（{pct(q['category_stats'][str(c)]['accuracy'])}）" for c in (1, 2, 3, 4))
        lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
    lines.extend(['',
        f"B允许扩展后多对{values['b_expanded']['qa']['correct'] - values['b']['qa']['correct']}题，说明高层后代漏检可被图扩展部分补回；但仍低于Global Layer2的1324。统一相同答案评分后，B不扩展→扩展为{b_pair['reference_snapshot_correct']}→{b_pair['candidate_snapshot_correct']}，救回{b_pair['rescued']}、翻错{b_pair['regressed']}。", '',
        f"C允许扩展后原始正确数变化{values['c_expanded']['qa']['correct'] - values['c']['qa']['correct']:+d}题，相对Global Layer2的1324为{values['c_expanded']['qa']['correct'] - 1324:+d}题。统一相同答案评分后，C不扩展→扩展为{c_pair['reference_snapshot_correct']}→{c_pair['candidate_snapshot_correct']}，救回{c_pair['rescued']}、翻错{c_pair['regressed']}。", '',
        f"C扩展基础上去掉高层后，原始正确数变化{values['without_high_expanded']['qa']['correct'] - values['c_expanded']['qa']['correct']:+d}题。统一相同答案评分后，C扩展→去高层扩展为{without_high_pair['reference_snapshot_correct']}→{without_high_pair['candidate_snapshot_correct']}，去高层组救回{without_high_pair['rescued']}、翻错{without_high_pair['regressed']}。两组初始均为20个Layer2且允许扩展；去高层同时改变高层路由、可见摘要和扩展可达节点，不是只删除摘要文字。", '',
        f"Top40关闭扩展少{values['top40']['qa']['correct'] - values['top40_no_expansion']['qa']['correct']}题；统一评分为{top_pair['reference_snapshot_correct']}→{top_pair['candidate_snapshot_correct']}，救回{top_pair['rescued']}、翻错{top_pair['regressed']}。这直接确认Top40后续扩展仍有明显收益。", '',
        f"B扩展的QA tokens为{values['b_expanded']['tokens']['total_tokens']:,}，相比B不扩展增加{100 * (values['b_expanded']['tokens']['total_tokens'] / values['b']['tokens']['total_tokens'] - 1):.1f}%，260题发生扩展、共332次图查询。C扩展的QA tokens为{values['c_expanded']['tokens']['total_tokens']:,}，相比C不扩展变化{100 * (values['c_expanded']['tokens']['total_tokens'] / values['c']['tokens']['total_tokens'] - 1):+.1f}%，{values['c_expanded']['metrics']['expansion']['questions_expanded']}题发生扩展、共{values['c_expanded']['metrics']['expansion']['calls']}次图查询。去高层扩展的QA tokens为{values['without_high_expanded']['tokens']['total_tokens']:,}，相对C扩展变化{100 * (values['without_high_expanded']['tokens']['total_tokens'] / values['c_expanded']['tokens']['total_tokens'] - 1):+.1f}%，{values['without_high_expanded']['metrics']['expansion']['questions_expanded']}题发生扩展、共{values['without_high_expanded']['metrics']['expansion']['calls']}次图查询。Top40不扩展tokens为{values['top40_no_expansion']['tokens']['total_tokens']:,}，比允许扩展减少{100 * (1 - values['top40_no_expansion']['tokens']['total_tokens'] / values['top40']['tokens']['total_tokens']):.1f}%，但准确率低44题。", '',
        '产物：`locomo_B_hierarchical_expansion_20261110/`、`locomo_C_hybrid_expansion_20261111/`、`locomo_A_global_layer2_expansion_20261111/`与`locomo_top40_no_fragment_hub_no_expansion_20261110/`。', ''])
    return lines


def navigation_rerank_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    directories = {
        'base': root / 'locomo_A_global_layer2_expansion_20261111',
        'deferred': root / 'locomo_A_global_layer2_deferred_navigation_20261111',
        'rerank': root / 'locomo_A_global_layer2_deferred_rerank50_20261111',
        'cross_encoder': root / 'locomo_A_global_layer2_cross_encoder_minilm_20261111',
    }
    if not all((directory / 'final_validation.json').exists() for directory in directories.values()):
        return []
    values = {key: json.loads((directory / 'outcome.json').read_text())['results']['detail_time']
              for key, directory in directories.items()}
    analyses = {key: json.loads((directory / 'global_recall_analysis.json').read_text())
                for key, directory in directories.items()}
    deferred_pair = json.loads((directories['deferred'] / 'vs_base_deferred.json').read_text())['summary']
    rerank_pair = json.loads((directories['rerank'] / 'vs_deferred_rerank.json').read_text())['summary']
    cross_pair = json.loads((directories['cross_encoder'] / 'vs_deferred_cross_encoder.json').read_text())['summary']
    lines = ['## 首轮导航预览隔离与50→20重排模型（2026-11-11）', '',
        '各组均屏蔽Layer3+，初始保留20个全局Layer2，回溯直接来源Fragment，并允许现有LLM Seed两跳扩展。预览隔离组首轮只显示正式答案证据；模型判定不足后，复用一次现有补正预算展示图/语义导航并重新选择seed。两种重排均先取50个Layer2再保留20个：一组使用weighted_terms，另一组使用cross-encoder/ms-marco-MiniLM-L-6-v2；后者在GPU本地推理，不产生API token。', '',
        '| 方案 | Overall /1540 | Multi-hop /282 | Temporal /321 | Open-domain /96 | Single-hop /841 |',
        '|---|---:|---:|---:|---:|---:|']
    for label, key in [('原Layer2＋扩展', 'base'), ('首轮无导航预览', 'deferred'),
                       ('预览隔离＋词项重排', 'rerank'), ('预览隔离＋MiniLM cross-encoder', 'cross_encoder')]:
        q = values[key]['qa']
        cells = [f"{q['correct']}/1540（{pct(q['accuracy'])}）"]
        cells.extend(f"{q['category_stats'][str(c)]['correct']}/{q['category_stats'][str(c)]['total']}（{pct(q['category_stats'][str(c)]['accuracy'])}）" for c in (1, 2, 3, 4))
        lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
    lines.extend(['',
        f"预览隔离使原始正确数变化{values['deferred']['qa']['correct'] - values['base']['qa']['correct']:+d}题；统一相同答案评分为{deferred_pair['reference_snapshot_correct']}→{deferred_pair['candidate_snapshot_correct']}，救回{deferred_pair['rescued']}、翻错{deferred_pair['regressed']}。", '',
        f"词项重排相对预览隔离变化{values['rerank']['qa']['correct'] - values['deferred']['qa']['correct']:+d}题；统一评分为{rerank_pair['reference_snapshot_correct']}→{rerank_pair['candidate_snapshot_correct']}，救回{rerank_pair['rescued']}、翻错{rerank_pair['regressed']}。", '',
        f"MiniLM相对预览隔离变化{values['cross_encoder']['qa']['correct'] - values['deferred']['qa']['correct']:+d}题，相对词项重排变化{values['cross_encoder']['qa']['correct'] - values['rerank']['qa']['correct']:+d}题；统一评分（预览隔离→MiniLM）为{cross_pair['reference_snapshot_correct']}→{cross_pair['candidate_snapshot_correct']}，救回{cross_pair['rescued']}、翻错{cross_pair['regressed']}。", '',
        '| 行为与成本 | 原Layer2＋扩展 | 首轮无导航预览 | 词项重排 | MiniLM |',
        '|---|---:|---:|---:|---:|'])
    for label, extract in [
        ('QA调用', lambda v: str(v['tokens']['calls'])),
        ('QA tokens', lambda v: f"{v['tokens']['total_tokens']:,}"),
        ('实际扩展题／图查询', lambda v: f"{v['metrics']['expansion']['questions_expanded']}／{v['metrics']['expansion']['calls']}"),
        ('QA均值/P95秒', lambda v: f"{v['metrics']['latency']['qa_seconds']['mean']:.2f}/{v['metrics']['latency']['qa_seconds']['p95']:.2f}")]:
        lines.append('| ' + label + ' | ' + ' | '.join(extract(values[key]) for key in ('base', 'deferred', 'rerank', 'cross_encoder')) + ' |')
    navigation = analyses['deferred']['experimental_policy']['navigation']
    rerank = analyses['rerank']['experimental_policy']['rerank']
    cross = analyses['cross_encoder']['experimental_policy']['rerank']
    lines.extend(['',
        f"预览隔离组有{navigation['completed_without_navigation']}题在未看导航的情况下完成，{navigation['deferred_decision_calls']}题进入带预览的补正决策。词项重排有{rerank['questions_with_added_nodes']}题从原FAISS Top20之外补入节点，MiniLM为{cross['questions_with_added_nodes']}题；两者最终均固定20个Layer2。跨时段时延只作描述，独立生成/Judge波动仍存在，默认策略不变。", '',
        '产物：`locomo_A_global_layer2_deferred_navigation_20261111/`、`locomo_A_global_layer2_deferred_rerank50_20261111/`与`locomo_A_global_layer2_cross_encoder_minilm_20261111/`。', ''])
    return lines


def bge_candidate_budget_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    directories = {
        'deferred': root / 'locomo_A_global_layer2_deferred_navigation_20261111',
        'minilm': root / 'locomo_A_global_layer2_cross_encoder_minilm_20261111',
        'bge50': root / 'locomo_A_global_layer2_bge_reranker_v2_m3_k50_20261111',
        'bge64': root / 'locomo_A_global_layer2_bge_reranker_v2_m3_k64_20261111',
        'bge128': root / 'locomo_A_global_layer2_bge_reranker_v2_m3_k128_20261111',
        'with_high': root / 'locomo_A_global_layer2_bge_reranker_v2_m3_k64_with_abstraction_20261111',
    }
    if not all((directory / 'final_validation.json').exists() for directory in directories.values()):
        return []
    repeat_directory = root / 'locomo_A_global_layer2_bge_reranker_v2_m3_k64_with_abstraction_repeat_20261111'
    repeat_pair_path = repeat_directory / 'vs_previous_repeat.json'
    has_repeat = (repeat_directory / 'final_validation.json').exists() and repeat_pair_path.exists()
    if has_repeat:
        directories['repeat'] = repeat_directory
    values = {key: json.loads((directory / 'outcome.json').read_text())['results']['detail_time']
              for key, directory in directories.items()}
    analyses = {key: json.loads((directory / 'global_recall_analysis.json').read_text())
                for key, directory in directories.items()}
    model_pair = json.loads((directories['bge50'] / 'vs_minilm_bge50.json').read_text())['summary']
    k64_pair = json.loads((directories['bge64'] / 'vs_bge50_k64.json').read_text())['summary']
    k128_pair = json.loads((directories['bge128'] / 'vs_bge50_k128.json').read_text())['summary']
    high_pair = json.loads((directories['with_high'] / 'vs_bge64_with_abstraction.json').read_text())['summary']
    repeat_pair = json.loads(repeat_pair_path.read_text()) if has_repeat else None
    lines = ['## BGE reranker与候选规模50/64/128→20（2026-11-11）', '',
        '先用相同50个候选比较MiniLM与BAAI/bge-reranker-v2-m3，再用BGE比较50/64/128个候选；最终均只保留20个Layer2。除保留高层及其复跑组外，其余各组均屏蔽Layer3+；全部首轮隔离导航预览、回溯直接来源Fragment并保留两跳扩展。BGE在GPU本地推理，不产生API token。', '',
        '| 方案 | Overall /1540 | Multi-hop /282 | Temporal /321 | Open-domain /96 | Single-hop /841 |',
        '|---|---:|---:|---:|---:|---:|']
    labels = [('仅预览隔离', 'deferred'), ('MiniLM 50→20', 'minilm'), ('BGE 50→20', 'bge50'),
              ('BGE 64→20', 'bge64'), ('BGE 128→20', 'bge128'), ('BGE 64→20＋保留高层', 'with_high')]
    if has_repeat:
        labels.append(('BGE 64→20＋保留高层·复跑', 'repeat'))
    for label, key in labels:
        q = values[key]['qa']
        cells = [f"{q['correct']}/1540（{pct(q['accuracy'])}）"]
        cells.extend(f"{q['category_stats'][str(c)]['correct']}/{q['category_stats'][str(c)]['total']}（{pct(q['category_stats'][str(c)]['accuracy'])}）" for c in (1, 2, 3, 4))
        lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
    lines.extend(['',
        f"同为50→20时，BGE相对MiniLM原始正确数变化{values['bge50']['qa']['correct'] - values['minilm']['qa']['correct']:+d}题；统一评分为{model_pair['reference_snapshot_correct']}→{model_pair['candidate_snapshot_correct']}，救回{model_pair['rescued']}、翻错{model_pair['regressed']}。", '',
        f"BGE 64相对50变化{values['bge64']['qa']['correct'] - values['bge50']['qa']['correct']:+d}题；统一评分为{k64_pair['reference_snapshot_correct']}→{k64_pair['candidate_snapshot_correct']}，救回{k64_pair['rescued']}、翻错{k64_pair['regressed']}。BGE 128相对50变化{values['bge128']['qa']['correct'] - values['bge50']['qa']['correct']:+d}题；统一评分为{k128_pair['reference_snapshot_correct']}→{k128_pair['candidate_snapshot_correct']}，救回{k128_pair['rescued']}、翻错{k128_pair['regressed']}。", '',
        f"BGE 64保留高层相对去高层变化{values['with_high']['qa']['correct'] - values['bge64']['qa']['correct']:+d}题；统一评分为{high_pair['reference_snapshot_correct']}→{high_pair['candidate_snapshot_correct']}，保留高层组救回{high_pair['rescued']}、翻错{high_pair['regressed']}。两组初始均为20个Layer2，高层只通过导航和扩展参与。", ''])
    if repeat_pair:
        summary = repeat_pair['summary']
        repeatability = repeat_pair['repeatability']
        lines.extend([f"保留高层同配置独立复跑的统一评分为{summary['reference_snapshot_correct']}→{summary['candidate_snapshot_correct']}，"
            f"复跑救回{summary['rescued']}、翻错{summary['regressed']}，McNemar精确双侧p={repeat_pair['mcnemar']['exact_two_sided_p']:.3f}。"
            f"两轮有{repeatability['identical_initial_layer2_set']}/1540题初始Layer2集合完全一致、{repeatability['identical_answers']}题答案文本完全一致；"
            '该对照估计生成与Judge波动，不是新的策略收益。', ''])
    lines.extend(['| 方案 | QA调用 | QA tokens | 扩展题／图查询 | QA均值/P95秒 |',
        '|---|---:|---:|---:|---:|'])
    for label, key in labels:
        value = values[key]
        lines.append(f"| {label} | {value['tokens']['calls']} | {value['tokens']['total_tokens']:,} | "
            f"{value['metrics']['expansion']['questions_expanded']}／{value['metrics']['expansion']['calls']} | "
            f"{value['metrics']['latency']['qa_seconds']['mean']:.2f}/{value['metrics']['latency']['qa_seconds']['p95']:.2f} |")
    lines.extend(['', '| 方案 | 从原FAISS Top20外补入节点的题数 | 补入节点总数 |', '|---|---:|---:|'])
    for label, key in labels[1:]:
        rerank = analyses[key]['experimental_policy']['rerank']
        lines.append(f"| {label} | {rerank['questions_with_added_nodes']} | {rerank['added_nodes']} |")
    artifact_line = '产物：`locomo_A_global_layer2_bge_reranker_v2_m3_k50_20261111/`、`locomo_A_global_layer2_bge_reranker_v2_m3_k64_20261111/`、`locomo_A_global_layer2_bge_reranker_v2_m3_k128_20261111/`与`locomo_A_global_layer2_bge_reranker_v2_m3_k64_with_abstraction_20261111/`'
    if has_repeat:
        artifact_line += '；独立复跑为`locomo_A_global_layer2_bge_reranker_v2_m3_k64_with_abstraction_repeat_20261111/`'
    lines.extend(['', '候选规模只改变重排前的FAISS overfetch，不改变最终20个Layer2预算。各组为独立生成/Judge，跨时段API限流和负载会影响时延；单次小幅差不直接等同于稳定模型优势，默认策略不变。', '',
        artifact_line + '。', ''])
    return lines


def recursive_pattern_build_report_lines():
    root=PROJECT_ROOT/'experiment/results/strategy_sweep_20261105'
    directory=root/'locomo_recursive_patterns_threshold30_20261109'
    if not (directory/'plan.json').exists():return []
    lines=['## LOCOMO递归多类输出正式重建（2026-11-09）','',
        '从原始10个会话重新构建，GPT-4.1-mini、会话并行10。L2→L3与递归各层统一30节点触发；下层相似度0.6、高层0.7，最小簇7，分段6000字符。递归prompt复用L2→L3的提炼任务，只换已有摘要/模式/偏好/规则输入，不写层号或递增概括指令。每簇一次模型调用，输出多类节点；程序去重并限制保留数量少于实际展示输入，保证递归收缩。','',
        '独立namespace locomo_recursive_patterns_t30_20261109_*；旧60、旧计数30和修复待处理池单摘要30三批图/cache均保留，150个缓存/索引/构建manifest文件及30个图的节点/边快照受保护。每次尝试含失败的provider用量、请求重试、CPU/RSS和阶段时延另存账本。本阶段只构建，不运行QA。151项回归通过。','']
    op=root/'locomo_recursive_patterns_threshold30_outcome_20261109.json'
    if not op.exists():
        state=json.loads((directory/'build_status.json').read_text()) if (directory/'build_status.json').exists() else {}
        lines.extend([f"状态：{state.get('status','preparing')}，完成{len(state.get('completed',[]))}/10。",''])
    else:
        d=json.loads(op.read_text());old=d['baseline_single_summary_layers'];layers=set(old)|set(d['new_layers'])
        lines.extend(['| 层级 | 上一轮修复池＋单摘要 | 新版修复池＋多类输出 |','|---|---:|---:|'])
        for layer in sorted(layers,key=int):lines.append(f"| Layer{layer} | {old.get(layer,0)} | {d['new_layers'].get(layer,0)} |")
        lines.extend(['','| 会话 | L3 | L4 | L5及以上 | 最高层 |','|---|---:|---:|---:|---:|'])
        for row in d['conversations']:
            counts=row['nodes_by_layer'];lines.append(f"| {row['conversation']} | {counts.get('3',0)} | {counts.get('4',0)} | {sum(v for k,v in counts.items() if int(k)>=5)} | {max(map(int,counts))} |")
        rec=d['recursive_decision_totals'];lines.extend(['','高层实际输出类型：'+ '，'.join(f'{k}={v}' for k,v in rec['outputs_by_type'].items())+
            f"；重复/超出数量预算未保留{rec['output_nodes_omitted']}项。各层成功组的实际输入/输出、逐Fragment候选组/输出/剩余池另存审计与CSV。",''])
        lines.extend(['| 实际提取方向 | 成功簇/模型调用 | 实际输入节点 | 保留输出节点 |','|---|---:|---:|---:|'])
        for layer,g in d['recursive_group_summary_by_source_layer'].items():
            lines.append(f"| L{layer}→L{int(layer)+1} | {g['groups']} | {g['inputs']} | {g['outputs']} |")
        lines.extend(['','当前最高L6在会话5：L3/L4/L5/L6为183/80/40/18；L5中30项参与一次提取，生成18个L6。不同会话的池不混用，剩余不足30的上层池继续等待。','',
            '| 输出层 | 节点数 | 正文与某个直接输入同文 |','|---|---:|---:|'])
        for layer,g in d['recursive_exact_copy_by_layer'].items():lines.append(f"| L{layer} | {g['nodes']} | {g['exact_content_copy_from_child']} |")
        lines.extend(['','同文按正文忽略大小写并合并空白比较，不要求人物/类型相同；该指标仅描述文字复用，不单独判断错误、概括质量或QA收益。输出层数增多不能直接解释为更好的概括。逐节点和支持组诊断保存在recursive_node_diagnostic.json、per_recursive_node.csv。',''])
        t=d['costs'];req=t['request_stats_all_attempts'];lines.extend([
            f"全部{t['attempts']}次构建尝试，失败{t['failed_attempts']}次；整批墙钟{d['batch_wall_seconds']:.2f}秒。LLM成功usage调用{t['llm_calls']:,}次，实际请求{req['llm']['calls']:,}次、重试{req['llm']['retries']}次、最终失败{req['llm']['failures']}次；输入/输出tokens {t['llm_input_tokens']:,}/{t['llm_output_tokens']:,}。embedding {t['embedding_calls']:,}次、{t['embedding_input_tokens']:,} tokens，重试{req['embedding']['retries']}次。全部已返回provider tokens {t['all_provider_tokens']:,}。",'',
            f"仓库配置单价估算${t['estimated_cost_usd']:.4f}，比单摘要版${d['baseline_single_summary_costs']['estimated_cost_usd']:.4f}变化{(t['estimated_cost_usd']/d['baseline_single_summary_costs']['estimated_cost_usd']-1)*100:+.2f}%；并非账号账单，未回usage的失败尝试费用未知。CPU合计{t['cpu_seconds']:.2f}秒，进程树采样峰值RSS {d['resource_monitor']['sampled_peak_process_tree_rss_kib']/1024**2:.3f}GiB，缓存/索引{d['cache_bytes']:,}字节，均不含Neo4j/远端资源。",'',
            '| 操作 | 调用 | 输入tokens | 输出tokens | provider累计秒 |','|---|---:|---:|---:|---:|'])
        for name,row in t['usage_all_attempts']['by_operation'].items():lines.append(f"| {name} | {row['calls']} | {row['input_tokens']:,} | {row['output_tokens']:,} | {row['latency_seconds']:.2f} |")
        ap=directory/'pending_pool_audit.json'
        if ap.exists():
            a=json.loads(ap.read_text());lines.extend(['','| 来源池 | 当前节点 | 当前版本已覆盖 | 继续等待 |','|---|---:|---:|---:|'])
            for stage,row in a['totals_by_stage'].items():lines.append(f"| {stage} | {row['eligible_nodes']} | {row['consumed_current_revision']} | {row['pending_nodes']} |")
            lines.extend(['','候选不足/未成簇成员保留；末尾当前Fragment的L2入缓存晚于抽象检查，未强制清池。缓存中的旧有符号人名关联单独计数，不等同于实际图边。',''])
        if (directory/'final_validation.json').exists():lines.extend(['各层阈值、原文顺序/说话人、成功图与逐次账本、所有递归组输出少于输入、输出类型/人物元数据与全部实际支持边、新图/cache/Neo4j、冻结代码和三批历史图/150文件签名均通过核验。独立重新抽取有波动，节点增长不直接等于QA收益；本轮没有新QA分数。',''])
    lines.extend(['入口：`python experiment/run_locomo_adapted.py build --abstraction-threshold 30 --recursive-patterns`；产物locomo_recursive_patterns_threshold30_20261109/，汇总locomo_recursive_patterns_threshold30_outcome_20261109.json。',''])
    return lines


def pending_pool_build_report_lines():
    root=PROJECT_ROOT/'experiment/results/strategy_sweep_20261105'
    directory=root/'locomo_pending_threshold30_20261109'
    if not (directory/'plan.json').exists():return []
    lines=['## LOCOMO持久待处理池修复后重建（2026-11-09）','',
        '从原始10个会话独立重建，GPT-4.1-mini、会话并行10。L2→L3及递归各层统一触发阈值30，未成簇/失败/未展示成员继续留池，实际成功输出缓存完成才消费输入；内容更新后重新入池。相似度保持下层0.6/高层0.7，最小簇7，原文分段6000字符，其余构建配置沿用修复图。原60图与上一轮旧计数机制30图均保留。','',
        '141项离线回归通过，代码/config/原文输入固定签名，每次尝试独立记录provider账本、请求重试、CPU/RSS和各阶段耗时。当前只重建图，不运行QA，层数增多不能直接解释为准确率提升。','']
    op=root/'locomo_pending_threshold30_outcome_20261109.json'
    if not op.exists():
        state=json.loads((directory/'build_status.json').read_text()) if (directory/'build_status.json').exists() else {}
        lines.extend([f"状态：{state.get('status','preparing')}，完成{len(state.get('completed',[]))}/10。",''])
    else:
        d=json.loads(op.read_text());layers=set(d['baseline_layers'])|set(d['baseline_previous30_layers'])|set(d['new_layers'])
        lines.extend(['| 层级 | 原60旧计数 | 上一轮30旧计数 | 修复待处理池30 |','|---|---:|---:|---:|'])
        for layer in sorted(layers,key=int):
            lines.append(f"| Layer{layer} | {d['baseline_layers'].get(layer,0)} | {d['baseline_previous30_layers'].get(layer,0)} | {d['new_layers'].get(layer,0)} |")
        lines.extend(['','| 会话 | L2 | L3 | L4 | L5及以上 |','|---|---:|---:|---:|---:|'])
        for row in d['conversations']:
            nl=row['nodes_by_layer']
            lines.append(f"| {row['conversation']} | {nl.get('2',0)} | {nl.get('3',0)} | {nl.get('4',0)} | {sum(v for k,v in nl.items() if int(k)>=5)} |")
        max4=max(row['nodes_by_layer'].get('4',0) for row in d['conversations'])
        if not any(int(k)>=5 and v for k,v in d['new_layers'].items()) and max4<30:
            lines.extend(['',f'本轮各会话最多{max4}个L4，均未达到L4→L5的30节点触发数量，因此尚无L5；不同会话的池独立，不能把全局L4合计与单池阈值比较。',''])
        t=d['costs'];lines.extend(['',
            f"整批墙钟{d['batch_wall_seconds']:.2f}秒；全部{t['attempts']}次构建尝试，失败{t['failed_attempts']}次。LLM调用{t['llm_calls']:,}次，输入/输出tokens {t['llm_input_tokens']:,}/{t['llm_output_tokens']:,}；embedding调用{t['embedding_calls']:,}次、输入tokens {t['embedding_input_tokens']:,}；全部provider tokens {t['all_provider_tokens']:,}。按仓库配置估算${t['estimated_cost_usd']:.4f}，并非账号账单。",'',
            f"构建CPU累计{t['cpu_seconds']:.2f}秒；进程树采样峰值RSS {d['resource_monitor']['sampled_peak_process_tree_rss_kib']/1024**2:.3f}GiB；缓存/索引{d['cache_bytes']:,}字节。资源统计不含Neo4j/远端。失败返回无usage时token成本未知，重试/失败计数另存。",'',
            '| 构建操作 | 调用 | 输入tokens | 输出tokens | provider累计秒 |','|---|---:|---:|---:|---:|'])
        for name,row in t['usage_all_attempts']['by_operation'].items():
            lines.append(f"| {name} | {row['calls']} | {row['input_tokens']:,} | {row['output_tokens']:,} | {row['latency_seconds']:.2f} |")
        req=t['request_stats_all_attempts']
        lines.extend(['',f"实际LLM请求{req['llm']['calls']}次、重试{req['llm']['retries']}次、最终失败{req['llm']['failures']}次；embedding请求{req['embedding']['calls']}次、重试{req['embedding']['retries']}次、失败{req['embedding']['failures']}次。1次LLM超时未返回usage，成功重试已计入token总账。成功usage调用数与包含重试的请求数分别保留。",'',
            f"与上一轮旧计数30图相比，估算费用变化{(t['estimated_cost_usd']/d['baseline_previous30_costs']['estimated_cost_usd']-1)*100:+.2f}%；L3抽象调用88→{t['usage_all_attempts']['by_operation']['layer3_abstraction']['calls']}，L4抽象4→{t['usage_all_attempts']['by_operation']['layer4_abstraction']['calls']}。两轮独立抽取，费用差并非只由池逻辑决定。",''])
        ap=directory/'pending_pool_audit.json'
        if ap.exists():
            a=json.loads(ap.read_text());lines.extend(['','| 待处理池来源层 | 当前节点 | 当前版本已成功覆盖 | 继续等待 |','|---|---:|---:|---:|'])
            for stage,row in a['totals_by_stage'].items():
                lines.append(f"| {stage} | {row['eligible_nodes']} | {row['consumed_current_revision']} | {row['pending_nodes']} |")
            lines.extend(['','已消费版本的输出、embedding和递归支持边逐项核验；未成簇及更新版本保留在最终池中。终止时池中仍有节点是预期行为，不能把未成簇节点记为处理成功。',''])
            lower=[row['stages']['event_layer2_to3'] for row in a['conversations']]
            groups=[size for row in lower for size in row['pending_candidate_group_sizes']]
            higher=[row['stages']['recursive_layer3'] for row in a['conversations']]
            lines.extend([f"待处理L3的各会话最大连通分量范围{min(row['max_pending_component_size'] for row in higher)}–{max(row['max_pending_component_size'] for row in higher)}，均不足最小簇7，因此保留等待。L2最后仍有{len(groups)}个合格候选簇、共{sum(groups)}个节点：现有构建顺序先检查抽象，再写入当前Fragment的L2缓存，本轮未额外强制结束时清池。这些候选未作为成功摘要计数。",'',
                '缓存包含旧有的人名符号关联记录，可能没有对应图端点；逐项记入审计文件，cache边数与Neo4j物理边数分开报告。所有摘要CONTAINS端点和递归实际支持边另行检查。',''])
        if (directory/'final_validation.json').exists():
            lines.extend(['新图/cache/Neo4j、原文顺序/说话人、实际各层阈值、构建账本、代码及原60/旧30文件签名已核验。独立重建含LLM生成波动，不将所有规模/开销变化都视为池修复的单独因果效应。',''])
    lines.extend(['入口：`python experiment/run_locomo_adapted.py build --abstraction-threshold 30 --pending-pool`；产物`locomo_pending_threshold30_20261109/`，汇总`locomo_pending_threshold30_outcome_20261109.json`。所有会话/操作CSV、逐次账本、资源采样及原图签名保留。',''])
    return lines


def abstraction_pending_fix_report_lines():
    root=PROJECT_ROOT/'experiment/results/strategy_sweep_20261105'
    directory=root/'abstraction_pending_fix_20261109'
    p=directory/'replay_validation.json'
    if not p.exists():return []
    d=json.loads(p.read_text())
    return ['## 抽象待处理池实现修复（2026-11-09）','',
        '确认L2→L3与递归L3→L4+均存在整批推进计数的问题：未成簇及抽象失败节点留在图中，但被永久排除出后续候选批次。此前60/30图及QA分数保持原始记录；这些图由旧实现构建，不能作为修复后待处理机制的结果。','',
        '现按节点ID/语义内容版本维护持久状态。待处理集合等于尚未被成功输出覆盖的当前节点版本；旧未成簇与新增节点一起满足数量阈值后聚类。成功输出节点/边及embedding缓存完成才消费其实际输入；未成簇、空摘要、模型/存储失败和未展示的prompt成员继续等待。内容更新可重新入池。失败不消费，缓存部分写入失败回滚新节点/边。','',
        '状态随cache metadata保存，重启不会重新消费成功的同一版本，节点编号从现有缓存继续。各层独立检查，不因L3不足阈值而跳过已有L4池；同次调用新生成的高层也继续检查。池子无变化且上次没有合格簇时跳过重复聚类，模型失败保留重试机会。Fragment抽象变体也保留未处理原文池，并沿用其Layer2调度预算。','',
        '输入覆盖对齐：保留原prompt限额，高层最多30项、L2的State/Context各最多10项；未展示成员不出池，也不为其建立虚假的摘要支持边。修复仅State/Context簇被误跳过、无效embedding_idx=-1误取最后向量的问题；DFS改为保持同序的迭代遍历，以支持扩大后的待处理池。','',
        '141项离线检查通过，覆盖跨批次聚合、部分成功/失败重试、空响应、未展示成员、缓存失败回滚、真实缓存save/load、语义版本变化、跨层独立/递归处理及1050节点大连通分量。','',
        f"真实向量重放：按原Fragment到达顺序使用阈值30图的1005个L3及原向量，旧切片逻辑精确复现{d['old_total_groups']}组支持成员；新待处理池模拟产生{d['fixed_total_simulated_groups']}次高层输出。摘要返回使用本地桩函数，追加API调用0、源图/cache未改；这验证候选流转，不是新L4实图、L5+质量或QA准确率。",'',
        '修复后重建入口：`python experiment/run_locomo_adapted.py build --abstraction-threshold 30 --pending-pool`；新目录locomo_pending_threshold30_20261109，新namespace locomo_pending_t30_20261109_*。30仍统一用于L2→L3和递归各层，最小簇及相似度保持；继承每次尝试成本账本。本节记录源码修复/测试/重放；随后正式重建状态见“持久待处理池修复后重建”一节。','',
        '记录：abstraction_pending_fix_20261109/replay_validation.json、replay.log、validation.json；回归日志abstraction_pending_tests_20261109.log。','']


def expansion_cost_report_lines():
    directory = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105/locomo_expansion_cost_20261108'
    path = directory / 'summary.json'
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    labels = {'depth_1':'1跳，50上限','depth_2':'2跳，50上限','depth_3':'3跳，50上限',
              'depth_4':'4跳，50上限','window_3':'3跳，全候选＋预算','window_4':'4跳，全候选＋预算'}
    lines = ['## LOCOMO 按实际扩展分组的QA开销（2026-11-08）', '',
        '从已完成的6组、9240条原始QA离线汇总，新增API调用0。已扩展定义为实际图查询次数>0，含查询后无新节点的题；未扩展定义为0次图查询。统计合规单次QA，4跳50上限中已归档的5次调用不合规尝试从主表减除，实际累计消耗另存并对账。', '',
        '时延为整题QA服务墙钟，含初始召回、全部QA调用、图查询与本地选窗，不含排队/Judge/批次初始化。tokens为QA模型provider返回的输入+输出总量，不含Judge和embedding；各分项在JSON/CSV中另存。', '',
        '| 方案 | 未扩展题数 | 未扩展均值：秒 / tokens | 已扩展题数 | 已扩展均值：秒 / tokens | 扩展/未扩展：时延倍数 / token倍数 |',
        '|---|---:|---:|---:|---:|---:|']
    for arm,label in labels.items():
        value = data['runs'][arm]; a = value['groups']['not_expanded']; b = value['groups']['expanded_any']; ratios=value['expanded_vs_none_ratios']
        lines.append(f"| {label} | {a['questions']} | {a['latency']['qa_seconds']['mean']:.2f} / {a['qa_means']['total_tokens']:,.0f} | "
            f"{b['questions']} | {b['latency']['qa_seconds']['mean']:.2f} / {b['qa_means']['total_tokens']:,.0f} | "
            f"{ratios['qa_seconds']:.2f} / {ratios['qa_tokens']:.2f} |")
    lines.extend(['', '只有约4.0%–4.4%的题实际执行扩展，所以整体平均会明显稀释扩展组的开销。分组均值描述实际运行；扩展题往往更难，不等于对同一题开/关扩展的因果差值。', '',
        '| 方案 | 实际扩展次数 | 题数 | QA均值秒 | QA输入tokens均值 | QA输出tokens均值 | 总QA tokens均值 | QA调用均值 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for arm,label in labels.items():
        for rounds,key in [(0,'not_expanded'),(1,'expanded_once'),(2,'expanded_twice')]:
            g=data['runs'][arm]['groups'][key]; q=g['qa_means']
            lines.append(f"| {label} | {rounds} | {g['questions']} | {g['latency']['qa_seconds']['mean']:.2f} | "
                f"{q['input_tokens']:,.0f} | {q['output_tokens']:,.0f} | {q['total_tokens']:,.0f} | {q['calls']:.3f} |")
    lines.extend(['', '| 两版都扩展的同题比较 | 题数 | QA均值秒：50上限→全候选预算 | tokens均值：50上限→全候选预算 | 时延变化 | token变化 |',
        '|---|---:|---:|---:|---:|---:|'])
    for h in (3,4):
        pair=data['pairs'][f'window_{h}_vs_depth_{h}']['groups']['both_expanded'];a=pair['reference'];b=pair['candidate']
        at,bt=a['latency']['qa_seconds']['mean'],b['latency']['qa_seconds']['mean'];ak,bk=a['qa_means']['total_tokens'],b['qa_means']['total_tokens']
        lines.append(f"| {h}跳 | {a['questions']} | {at:.2f}→{bt:.2f} | {ak:,.0f}→{bk:,.0f} | {100*(bt/at-1):+.1f}% | {100*(bk/ak-1):+.1f}% |")
    lines.extend(['', '| 已扩展组的阶段开销 | 图查询均值秒/题 | 图查询均值秒/次 | 本地节点选择均值秒/题 |', '|---|---:|---:|---:|'])
    for arm,label in labels.items():
        g=data['runs'][arm]['groups']['expanded_any']
        lines.append(f"| {label} | {g['graph_seconds_per_question']['mean']:.3f} | {g['graph_seconds_per_query']['mean']:.3f} | {g['node_selection_seconds_per_question']['mean']:.3f} |")
    lines.extend(['', '纯图查询和本地节点选择不调用LLM；token增长来自后续回答调用及其上下文。未扩展组主要为1次合并回答，扩展后通常再调用1–2次，另有至多一次决策补正；图查询无新增时可复用上次回答，故次数并非总是严格1+扩展次数。', '',
        '同题比较继续提供扩展次数相同、首答prompt相同、首次seed/已见集相同等子集；这些能减少组别差异，仍受独立生成和API/本地负载影响。每个类别的相同拆分、P50/P95、输入/输出、模型调用和Judge/embedding另存。', '',
        '结果：`locomo_expansion_cost_20261108/summary.json`；180行分组与分类CSV：`locomo_expansion_cost_20261108/group_stats.csv`；核验：`locomo_expansion_cost_20261108/validation.json`。未改写原答案、评分或评测结果，合规用量加归档尝试用量可精确还原实际累计总账。', ''])
    return lines


def fragment_window_timing_report_lines():
    directory = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105/locomo_fragment_window_timing_20261108'
    if not (directory / 'summary.json').exists():
        return []
    data = json.loads((directory / 'summary.json').read_text()); summary=data['summary']
    labels={'initial':'初始原文池','capped_3_expanded':'3跳50上限，扩展后','window_4_expanded':'4跳全候选，扩展后'}
    lines=['## Fragment原文选窗机制与组件耗时（2026-11-08）', '',
        '当前Full采用完整块选窗：只处理初始召回/显式图扩展已取回的Fragment，不自动反查来源或额外全库检索。按说话人轮次、段落拆块；较长单元沿完整句/行继续拆，约1400-token块大小为目标，保留表格/代码边界。选中原文保持内容、人物、来源ID和会话日期，片内按原始位置排列，间隔加省略标记。', '',
        '选窗本身复用本地词项匹配：关键词覆盖与较稀有词权重、名字等大写词匹配加分、长块适当降权、匹配且含数字的块略加分。全部候选块一起排序，再受8000-token、最多12个Fragment、总共64块、每片8块约束。因此8000为上限，输出经常不足8000。LOCOMO两名真人的角色加分为0；LME共用核心但匹配问题的user块另加3分。引用匹配使用实际展示的块。', '',
        '零LLM/embedding/Neo4j调用的本地组件；选出的文字随后作为回答prompt输入计费。Fragment内容分块按ID/文本哈希缓存；相同问题与同一原文池的最终视图也缓存，重复引用校验/补正可复用。', '',
        f"下表为本次离线组件复测，不是正式QA中事后拆出的在线时延。使用{data['cases']}份实际初始/扩展后原文上下文，共{data['measurements']}次计时，每次选择的片段/块/token数均与原QA记录核对一致；模型、磁盘/图读取、tokenizer初始化不在计时内。首次冷缓存采用确定性抽样，其他串行模式遍历全部选定上下文。", '',
        '| 原文场景 | 平均候选Fragment数 | 首次分块＋选窗：均值/P95 ms | 分块已缓存，重新选窗：均值/P95 ms | 视图缓存命中：均值/P95 ms |',
        '|---|---:|---:|---:|---:|']
    for stage,label in labels.items():
        cells=[]
        for mode in ('cold_blocks_and_view_serial','warm_blocks_new_view_serial','view_cache_hit_serial'):
            values=summary[mode][stage]['milliseconds'];cells.append(f"{values['mean']:.3f}/{values['p95']:.3f}")
        count=summary['warm_blocks_new_view_serial'][stage]['fragments']['mean']
        lines.append(f"| {label} | {count:.2f} | {' | '.join(cells)} |")
    lines.extend(['', '| 50线程本地压力复测（不含模型等待） | 去重上下文数 | 均值/P95 ms |', '|---|---:|---:|'])
    for stage,label in labels.items():
        row=summary['warm_blocks_50_threads_local_stress'][stage];v=row['milliseconds']
        lines.append(f"| {label} | {row['n']} | {v['mean']:.3f}/{v['p95']:.3f} |")
    lines.extend(['', '50线程压力复测没有模型等待，局部计算会集中竞争CPU，不等于正式50并发QA下的选窗时延。此前记录的节点选择P95约1.42/3.19秒属于新增结构化节点预算模块，不能当作Fragment选窗耗时。此处为LOCOMO测量；LME文本更长，不能直接套用这些时间。', '',
        '计时、候选文本规模、缓存模式、源码/原始结果/源缓存SHA及核验：`locomo_fragment_window_timing_20261108/summary.json`、`measurements.csv`、`validation.json`；新增付费API调用0，原评分和源缓存保持。', ''])
    return lines


def abstraction_efficiency_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    path = root / 'lme_structural_outcome_20261107.json'
    if not path.exists():
        return []
    d = json.loads(path.read_text()); full = d['results']['full']
    lines = ['## 高层抽象消融的QA调用与tokens趋势（2026-11-08）', '',
        '最新完整的Full/去Layer3+/保留Layer≤3三组为LongMemEval，同图、同GPT-4.1-mini、各430题。下表为QA provider用量，排除Judge和embedding；只比较同期同配置结果。', '',
        '| LME方案 | 正确 / 430 | QA调用 | 调用变化 | 输入tokens | 输出tokens | 总QA tokens | token变化 | 扩展题数 / 图查询 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for arm, label in [('full', 'Full'), ('without_abstraction', '去Layer3+'), ('layer3_only', '保留Layer≤3')]:
        q = d['results'][arm]; t = q['qa_usage']; base = full['qa_usage']
        lines.append(f"| {label} | {q['correct']} | {t['calls']} | {100 * (t['calls'] / base['calls'] - 1):+.2f}% | "
                     f"{t['input_tokens']:,} | {t['output_tokens']:,} | {q['qa_total_tokens']:,} | "
                     f"{100 * (q['qa_total_tokens'] / full['qa_total_tokens'] - 1):+.2f}% | {q['expanded_questions']} / {q['calls']['expansion_calls']} |")
    lines.extend(['', '观察：去高层抽象没有减少QA调用（495→500），总tokens仅少3.47%；只去Layer4+调用495→499、总tokens反而多0.87%。扩展题数分别39/39/43，图查询60/61/65，变化较小。移除高层不会直接减少固定阶段：QA读取现成摘要，不为每层另调大模型；调用数由扩展和补正决定。上下文缩短可省输入，更多调用可能抵消；本轮尚不能将几个调用的差异解释为稳定因果趋势。', '',
        '现有LME只有102个Layer4节点，分布于91/430题，去Layer4+对实际上下文影响很小。离线构建已保留，这些数据不包含省掉抽象构建所可能节约的成本；独立运行的时延还受到缓存、负载和API影响，不把单轮墙钟时间当作机制加速。', ''])
    old_path = root / 'locomo_fragment_access_outcome_20261107.json'
    if old_path.exists():
        old = json.loads(old_path.read_text()); a = old['results']['full']; b = old['results']['without_abstraction']
        x, y = a['tokens'], b['tokens']
        lines.extend([f"LOCOMO较早严格取证同图版本的参考也相近：去Layer3+时QA调用{x['calls']}→{y['calls']}，总tokens {x['total_tokens']:,}→{y['total_tokens']:,}（{100 * (y['total_tokens'] / x['total_tokens'] - 1):+.2f}%），图查询{a['audit']['calls']['expansion_calls']}→{b['audit']['calls']['expansion_calls']}。这是扩展Fragment预筛top2的旧版本，不能与当前Full或最新LME三组混为同一消融；当前Full的Layer≤3已补跑，见2026-11-09章节；采用既有同图Full参考。", ''])
    lines.extend(['数据源：`lme_structural_outcome_20261107.json`、`locomo_fragment_access_outcome_20261107.json`。统计复用已完成结果，新增QA/Judge/embedding调用0。', ''])
    return lines


def locomo_initial_budget_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    directory = root / 'locomo_initial_budget_20261107'
    if not (directory / 'plan.json').exists():
        return []
    from experiment.analyze_locomo_ablation import model_cost
    lines = ['## 初始证据召回预算减半的Full实验（2026-11-07）', '',
        '固定当前修复图谱，分别独立重跑原预算Full和半预算Full，各1540题，GPT-4.1-mini QA、GPT-4o-mini Judge、共享50线程。Layer0/1/2/3/4+的直接证据预算从2/10/20/5/3改为1/5/10/3/1：存在Layer4时40→20，无Layer4时37→19（整数分配）。缺少某层节点时不向其他层补齐。', '',
        '底层向量搜索使用原预算候选池，保持候选搜索范围，再按原相似度顺序保留各层前缀；仅减少进入初始证据集合的节点。原文反查关闭，所有实际扩展Fragment统一选窗；提示词、导航预览上限、8000 tokens/12 Fragment/64块选窗与最多2次图查询、单次决策补正预算保持。无gold/题型路由，不复用历史答案。90项离线回归通过。', '',
        '**这不是整个初始prompt或底层向量扫描量减半。** 导航预览仍可能显示移出直接证据的节点（每条最多150字符），实际节点数、预览重叠与总QA tokens分别记录。当前实验测量直接初始证据预算的变化，不把它解释成所有初始信息都减半。', '']
    path = root / 'locomo_initial_budget_outcome_20261107.json'
    if not path.exists():
        state = json.loads((directory / 'status.json').read_text()) if (directory / 'status.json').exists() else {}
        lines.extend([f"状态：{state.get('status', 'prepared')}；未完成组不填总准确率。", '',
                      '| 方案 | 已记录 | 有效评分 / 1540 |', '|---|---:|---:|'])
        for arm, label in [('full', '原预算Full'), ('half_initial', '半预算Full')]:
            rows = [r for p in conversation_files(directory / arm / 'qa_full')
                    for r in json.loads(p.read_text()).get('results', [])]
            lines.append(f"| {label} | {len(rows)} | {sum(bool(r.get('evaluation')) for r in rows)} |")
    else:
        outcome = json.loads(path.read_text())
        lines.extend(['| 方案 | Multi-hop | Temporal | Open-domain | Single-hop | Overall |',
                      '|---|---:|---:|---:|---:|---:|'])
        for arm, label in [('full', '原预算Full（本轮对照）'), ('half_initial', '半预算Full')]:
            q = outcome['results'][arm]['qa']
            cells = [f"{q['category_stats'][c]['correct']}/{q['category_stats'][c]['total']}（{pct(q['category_stats'][c]['accuracy'])}）"
                     for c in ('1', '2', '3', '4')]
            cells.append(f"{q['correct']}/1540（{pct(q['accuracy'])}）")
            lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
        lines.extend(['', '| 方案 | 平均初始证据节点 | 扩展题数 / 图查询 | QA调用 | 输入tokens | 输出tokens | 总tokens | QA估算成本 |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|'])
        for arm, label in [('full', '原预算Full'), ('half_initial', '半预算Full')]:
            value = outcome['results'][arm]; a = value['audit']; t = value['tokens']
            usage = (f"{t['calls']} | {t['input_tokens']:,} | {t['output_tokens']:,} | {t['total_tokens']:,} | "
                     f"${model_cost('gpt-4.1-mini', t['input_tokens'], t['output_tokens']):.4f}") if t['ledger_complete'] else '账本不完整 | — | — | — | —'
            lines.append(f"| {label} | {a['initial_budget']['mean_retained_nodes']:.3f} | "
                         f"{a['expanded_questions']} / {a['calls']['expansion_calls']} | {usage} |")
        pair = outcome['half_vs_full']; full = outcome['results']['full']; half = outcome['results']['half_initial']
        lines.extend(['', 'tokens/成本仅含QA provider，不含Judge与embedding；按实验配置价格估算。', '',
            f"原始正确数半预算相对同期原预算{half['qa']['correct'] - full['qa']['correct']:+d}题。统一相同question/gold/answer评分后，半预算{pair['candidate_snapshot_correct']}/1540、原预算{pair['reference_snapshot_correct']}/1540；救回{pair['rescued']}、翻错{pair['regressed']}，原评分冲突{len(pair['conflicting_raw_grades'])}项。主表保留原始Judge分。", ''])
        for arm, label in [('full', '原预算Full'), ('half_initial', '半预算Full')]:
            a = outcome['results'][arm]['audit']; b = a['initial_budget']
            lines.extend([f"{label}首轮原文平均{b.get('first_raw_tokens', 0) / 1540:.1f} tokens、{b.get('first_raw_blocks', 0) / 1540:.2f}块、{b.get('first_raw_fragments', 0) / 1540:.2f}个Fragment；{b.get('questions_with_discarded_seed_preview', 0)}题的导航预览显示了至少一个移出直接证据的节点。补正调用{a['execution'].get('repair_calls', 0)}次，原文反查{a['source_fragment_lookup_calls']}，最终失败{outcome['results'][arm]['qa']['errors']}。", ''])
        pool = outcome['initial_pool_comparison']
        lines.extend([f"两组底层搜索结果的节点ID及顺序在{pool['identical_candidate_pools']}/{pool['questions']}题完全相同；半预算逐题核验保留各层原排序前缀。历史修复图Full 1318/1540仅作重复波动参考，主要对照使用本轮两组，源图/cache/manifest/关系计数和记忆索引保持。", ''])
    audit_path = root / 'locomo_initial_budget_pair_audit_20261107.json'
    if audit_path.exists():
        groups = json.loads(audit_path.read_text())['groups']
        lines.extend(['', '| 描述性分组（统一评分） | 题数 | 原预算正确 | 半预算正确 | 原预算扩展题数 | 半预算扩展题数 |',
                      '|---|---:|---:|---:|---:|---:|'])
        for key, label in [('category_1', 'Multi-hop'), ('category_2', 'Temporal'),
                           ('category_3', 'Open-domain'), ('category_4', 'Single-hop'),
                           ('either_expanded', '至少一组发生扩展'), ('neither_expanded', '两组均未扩展'),
                           ('only_half_expanded', '只有半预算组扩展')]:
            g = groups.get(key)
            if g:
                lines.append(f"| {label} | {g['questions']} | {g['full_correct']} | {g['half_correct']} | {g['full_expanded_questions']} | {g['half_expanded_questions']} |")
        lines.extend(['', '扩展分组由模型行为产生，仅作描述性比较；独立QA还有生成与导航遍历波动，不将分组差值当成扩展的纯因果效应。', ''])
    lines.extend(['', '计划、配置/代码/源图签名、状态、日志与逐题结果：`locomo_initial_budget_20261107/`；汇总：`locomo_initial_budget_outcome_20261107.json`；离线配对：`locomo_initial_budget_pair_audit_20261107.json`；最终核验：`locomo_initial_budget_final_validation_20261107.json`。入口：`experiment/run_locomo_fragment_access.py run --recall-budget`。', ''])
    return lines


def locomo_event_graphs_report_lines():
    root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    directory = root / 'locomo_event_graphs_full_20261107'
    if not (directory / 'plan.json').exists():
        return []
    from experiment.analyze_locomo_ablation import model_cost
    lines = ['## 历史EVENT合并图与未合并图使用当前Full（2026-11-07）', '',
        '用户引用的EVENT update/merge 1238/1540与“105次supplement、52次错误”对应同一组图：`locomo_ab_event_merge_0..9`。105条构建更新与旧审核的namespace、EVENT ID、来源Fragment及更新前后内容逐条匹配。它与当前修复图谱不同：旧图允许改写已有EVENT，当前修复构建关闭EVENT update/merge；实体、状态等节点的整合机制仍保留。', '',
        '两组都仅重跑QA：合并图4023节点，对照`locomo_ab_event_current_0..9`为4276节点，各272个Fragment。对照采用同批次历史未合并图，保留两组原始构建及其输入格式，不重建。两组GPT-4.1-mini回答、GPT-4o-mini评分、全题共用50线程，当前Full的提示词、召回、选窗、最多2次图查询和单次决策补正相同；原文自动反查关闭，所有实际扩展Fragment参加选窗。最终实际回答上下文仅保存供离线分析，审核标签、gold与题型不进入QA。', '']
    path = root / 'locomo_event_graphs_full_outcome_20261107.json'
    if not path.exists():
        state = json.loads((directory / 'status.json').read_text()) if (directory / 'status.json').exists() else {}
        lines.extend([f"状态：{state.get('status', 'prepared')}；未完成组不填总体准确率。", '',
                      '| 图谱 | 已记录 | 有效评分 / 1540 | 完整组成绩 |', '|---|---:|---:|---:|'])
        for arm, label in [('event_merge', 'EVENT合并图'), ('event_current', '同期未合并对照图')]:
            rows = [r for p in sorted(conversation_files(directory / arm / 'qa_full'))
                    for r in json.loads(p.read_text()).get('results', [])]
            scored = sum(bool(r.get('evaluation')) for r in rows)
            score = (f"{sum(r['evaluation']['score'] for r in rows)}/1540（"
                     f"{pct(sum(r['evaluation']['score'] for r in rows) / 1540)}）") if scored == len(rows) == 1540 else '—'
            lines.append(f"| {label} | {len(rows)} | {scored} | {score} |")
    else:
        outcome = json.loads(path.read_text())
        entries = [('同期未合并图＋原QA', outcome['before']['event_current']),
                   ('EVENT合并图＋原QA', outcome['before']['event_merge']),
                   ('同期未合并图＋当前Full', outcome['results']['event_current']),
                   ('EVENT合并图＋当前Full', outcome['results']['event_merge']),
                   ('新版修复图＋当前Full（跨构建参考）', outcome['before']['full'])]
        lines.extend(['| 图谱与QA | Multi-hop | Temporal | Open-domain | Single-hop | Overall |',
                      '|---|---:|---:|---:|---:|---:|'])
        for label, value in entries:
            q = value['qa']
            cells = [f"{q['category_stats'][cat]['correct']}/{q['category_stats'][cat]['total']}（{pct(q['category_stats'][cat]['accuracy'])}）"
                     for cat in ('1', '2', '3', '4')]
            cells.append(f"{q['correct']}/1540（{pct(q['accuracy'])}）")
            lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
        lines.extend(['', '**合并影响的主要对照是上表两行“当前Full”的同期历史图；新版修复图1318/1540还改变了会话排序、姓名表示与构建结果，只作跨构建参考。** 历史两图也包含独立抽取/抽象随机性，因此分差不等于52次错误更新的纯因果效应。', '',
                      '| 当前Full使用的图 | QA调用 | 输入tokens | 输出tokens | 总tokens | QA估算成本 | 扩展题数 / 图查询 | 补正调用 |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|'])
        for arm, label in [('event_current', '同期未合并图'), ('event_merge', 'EVENT合并图')]:
            value = outcome['results'][arm]; t = value['tokens']; a = value['audit']
            usage = (f"{t['calls']} | {t['input_tokens']:,} | {t['output_tokens']:,} | {t['total_tokens']:,} | "
                     f"${model_cost('gpt-4.1-mini', t['input_tokens'], t['output_tokens']):.4f}") if t['ledger_complete'] else '账本不完整 | — | — | — | —'
            lines.append(f"| {label} | {usage} | {a['expanded_questions']} / {a['calls']['expansion_calls']} | {a['execution'].get('repair_calls', 0)} |")
        pair = outcome['merge_vs_control']
        lines.extend(['', '上述tokens及成本仅含QA provider，不含Judge或embedding；成本沿用实验配置价格估算。', '',
            f"相同question/gold/answer统一评分的派生对照：未合并图{pair['reference_snapshot_correct']}/1540，合并图{pair['candidate_snapshot_correct']}/1540；合并图救回{pair['rescued']}、翻错{pair['regressed']}，相同答案原评分冲突{len(pair['conflicting_raw_grades'])}项。主表保留各轮原始Judge分，不以共享评分覆盖原结果。", '',
            '两组完整性核验：每组1540题，源图/cache/构建记录/关系计数与记忆索引保持；原文反查0，合法且有预算的扩展请求均执行，所有实际扩展Fragment入池后统一按8000 tokens/12 Fragment/64块预算选窗。', ''])
    impact_path = root / 'locomo_event_graphs_impact_audit_20261107.json'
    if impact_path.exists():
        impact = json.loads(impact_path.read_text()); a = impact['operation_audit']
        lines.extend(['', f"旧审核复用：105次更新中52次WRONG_MERGE、53次SAME_OCCURRENCE（49.52%为操作错误率）。错误操作涉及{a['unique_events_ever_wrong']}个不同EVENT；最后一次已审核更新仍判错的有{a['last_audited_update_wrong_events']}个，其中{a['last_wrong_update_exactly_matches_final_content']}个最终缓存文本与该错误更新完全一致。这些节点占{a['final_event_nodes']}个EVENT的{pct(a['fraction_of_events_matching_last_wrong_update'])}，仅为已审更新可追踪的比例，不是全图完整错误率。不能把52次操作直接解释成52个最终错误节点或49.52%的QA错误率。", '',
                      '| 最终回答实际可见证据分组 | 题数 | 未合并图正确 | 合并图正确 | 合并图救回 / 翻错 |',
                      '|---|---:|---:|---:|---:|'])
        for key, label in [('ever_wrong_event_visible', '可见曾被错误更新的EVENT'),
                           ('no_ever_wrong_event_visible', '未见曾被错误更新的EVENT'),
                           ('exact_final_wrong_visible', '可见最终仍与错误更新文本相同的EVENT'),
                           ('ever_wrong_event_cited', '实际引用曾被错误更新的EVENT'),
                           ('exact_final_wrong_cited', '实际引用最终仍与错误更新文本相同的EVENT'),
                           ('wrong_event_visible_and_original_cited', '可见错误更新EVENT且引用原文Fragment')]:
            g = impact['groups'].get(key)
            if g:
                lines.append(f"| {label} | {g['questions']} | {g['control_correct']} | {g['merge_correct']} | +{g['rescued']} / -{g['regressed']} |")
        identical = sum(r['identical_fragment_ids_text_and_dates'] for r in impact['raw_fragment_comparison'])
        if impact.get('ordering_grade_conflicts'):
            lines.extend(['', f"额外评分敏感性核查：{len(impact['ordering_grade_conflicts'])}题的两版答案只是逗号列表条目顺序不同，却被判成一对一错。保留原始评分并单独记录，不将这些分歧作为EVENT合并致错的证据。", ''])
        lines.extend(['', f"分组采用相同答案统一评分，组间可能重叠，只作描述性分析；可见性仅检查最终回答实际输入的Layer2节点，不涵盖导航预览或高层摘要中的间接影响。两图原始Fragment的ID、正文及日期在{identical}/10个conversation完全相同。可见或被引用不等于已证明该更新导致答错；复用旧审核标签，没有新增LLM审核调用。离线审计保留具体翻错题、两版答案、错误更新及最终EVENT文本。", ''])
    lines.extend(['', '计划/状态/日志/逐题答案与实际最终上下文：`locomo_event_graphs_full_20261107/`；汇总：`locomo_event_graphs_full_outcome_20261107.json`；错误更新暴露分析：`locomo_event_graphs_impact_audit_20261107.json`；最终核验：`locomo_event_graphs_full_final_validation_20261107.json`。首次命令行参数校验失败发生在QA前，0回答/0评分；修正入口后才开始本轮两组实验，归档保留启动记录。', ''])
    return lines


def fused_error_report_lines():
    sweep_root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    path = sweep_root / 'fused_error_analysis.json'
    if not path.exists():
        return []
    analysis = json.loads(path.read_text())
    if analysis.get('status') != 'complete':
        return ['### 合并版差题分析（进行中）', '', '固定两版答案，重构初始检索并复核原始评分不同的题目；不覆盖原始评分。', '']
    review = analysis['judge_review']; groups = analysis['groups']; regret = groups['original_only_correct']
    lines = ['### 合并版具体损失与多调用的收益', '',
        f"原始评分为原Full独对59题、合并版独对41题，净差18题；完全相同答案统一评分后的辅助对照为59/40。原版独对的59题中，{regret['fused_supported_early_stop']}题合并版一次回答、零扩展且coverage判充分，原版这40题均实际扩展。另19题合并版已扩展，其中12题最终coverage仍不完整、7题有有效引文但答错。", '',
        f"对原始评分不同的100题、{review['unique_answers']}个唯一答案，各用原gpt-4o-mini Judge独立复核3次（{review['judge_trials']}次调用）。多数票为原版独对{review['majority_groups']['original_only_correct']}题、合并版独对{review['majority_groups']['fused_only_correct']}题、两版均对5题、均错2题；{review['unstable_unique_answers']}/199个答案在3次间发生标签变化。仅复核差异题，不能作为新的1540题全量准确率，也没有测量答案生成抖动。", '',
        '| 可定位例子（conversation / 结果index） | 原版 → 合并版 | 观察到的机制 |', '|---|---|---|',
        '| 3 / 81：Nate赢了几次比赛 | 7 → 6 | 合并版一次就停；重构初始证据缺少原版引用的首次夺冠event_1，支持补查可补齐计数证据的解释 |',
        '| 3 / 169：什么帮助Joanna专注并快乐 | 包含玩偶Tilly → 写作、徒步等泛化回答 | 原版引用fragment_17的Tilly原话，重构初始证据未展示；合并版把相关背景当成足够证据 |',
        '| 4 / 85：Tim喜欢写哪两部奇幻小说 | Harry Potter＋Game of Thrones → Harry Potter＋The Name of the Wind | 正确两部书已在初始state_75中，合并版也引用了它却选错第二本；不宜全部归因为少召回 |',
        '| 5 / 31：Andrew计划何时去海滩 | November → October（同时写next month from 1 October） | 相对日期计算/时间锚点错误；多轮收益也可能来自校验和重答 |',
        '| 4 / 20：慈善组织推荐；8 / 133：瑜伽建议 | 两版语义非常接近，却一对一错 | 3次复核仍有相同偏向，说明Judge也有表述敏感性；稳定复核不等于事实蕴含已被证明 |', '',
        '收益不是“调用次数本身越多越好”：多轮流程可触发缺失证据的检索，也可能纠正对现有证据的理解；合并版在原版答错的41题上答对，也说明扩展和重复作答存在损害。引用校验只验证引文存在，不能保证计数齐全、对象匹配或日期计算正确。', '',
        '原版整批多用4454次QA调用、约$6.18估算QA成本，净多对18题；按整批净增正确数摊销，约247次额外调用/$0.34对应净增1题。这个批次比值不代表某一道题调用了247次，也不是因果归因。', '',
        '重构局限：未保存历史完整提示词。40道早停回退题中，26道与保存的召回节点数量及已用引文相容；其中7道至少一条原版引用在重构初始证据不可见，13道全部引用已可见，6道原版最终无引用记录。它们支持两种机制的存在，不代表59题已完成严格因果拆解。', '',
        '**复跑公平性问题：** 发现旧QA把问题向量加入进程内记忆FAISS，可能占用固定候选池、使检索随题目累积/运行顺序变化；磁盘原图未改不等于进程内候选索引不变。已增加独立query向量缓存及索引不增长的检查，63项离线回归通过；修复前成绩保留，修复后原版和合并版成对复跑，不能跨修复版本混算收益。', '',
        '逐题答案、引用、扩展记录及3次复核分数：`experiment/results/strategy_sweep_20261105/fused_error_analysis.json`；重构上下文与597次复核分别合并为`fused_error_analysis/initial_contexts.jsonl`和`fused_error_analysis/judge_repeats.jsonl`，每条记录保留原路径和SHA256。分析仅使用类别做事后统计，没有在线类别路由。', '']
    return lines


def query_isolation_report_lines():
    sweep_root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    path = sweep_root / 'query_isolation_plan.json'
    if not path.exists():
        return []
    plan = json.loads(path.read_text())
    completed = {}
    lines = ['### 问题向量与记忆索引隔离后的成对复跑', '',
        '两版均1540题、GPT-4.1-mini / GPT-4o-mini、50并发；保持原QA策略，只修复query embedding进入记忆索引的问题。每个namespace记录运行前后的记忆索引向量数，验收要求完全相同。', '',
        '| 配置 | 有效评分 | 正确数/1540 | LLM准确率 | QA调用/题 |', '|---|---:|---:|---:|---:|']
    for job in plan['jobs']:
        if job['schema'] != 'locomo_query_isolation':
            continue
        output = Path(job['output']); raw = json.loads(output.read_text()) if output.exists() else {}
        overall = raw.get('overall_summary', {})
        scored = overall.get('total_evaluated', 0)
        if raw.get('status') != 'complete':
            scored = sum(bool(r.get('evaluation')) for f in conversation_files(output.parent)
                         for r in json.loads(f.read_text()).get('results', []))
        label = '原Full' if job['arm'] == 'full' else '合并Full'
        if raw.get('status') == 'complete' and scored == 1540 and overall.get('errors', 0) == 0:
            q = summarize_qa(output)
            completed[job['arm']] = q
            calls = f"{q['online_llm_calls'] / 1540:.3f}" if q['online_llm_calls'] is not None else 'N/A'
            lines.append(f"| {label} | {scored} | {q['correct']} | {pct(q['accuracy'])} | {calls} |")
        else:
            lines.append(f'| {label} | {scored}/1540 | 待完成 | — | — |')
    if len(completed) == 2:
        a, b = completed['full'], completed['fused']
        lines.extend(['', '| 配置 | Multi-hop /282 | Temporal /321 | Open-domain /96 | Single-hop /841 |',
                      '|---|---:|---:|---:|---:|'])
        for arm, label in [('full', '原Full'), ('fused', '合并Full')]:
            q = completed[arm]
            cells = [f"{q['category_stats'][str(c)]['correct']}/{q['category_stats'][str(c)]['total']}（{pct(q['category_stats'][str(c)]['accuracy'])}）"
                     for c in (1, 2, 3, 4)]
            lines.append('| ' + ' | '.join([label, *cells]) + ' |')
        lines.extend(['', f"修复后本次成对结果：合并版多对{b['correct'] - a['correct']}题，"
            f"准确率高{(b['accuracy'] - a['accuracy']) * 100:.2f}个百分点；Multi-hop相同、Temporal少4题、"
            'Open-domain多7题、Single-hop多9题。两组最终失败题0，20个namespace运行记录均通过记忆索引向量数不增长检查。', ''])
        if a['usage_available'] and b['usage_available']:
            lines.extend([f"QA逻辑调用{a['online_llm_calls']}→{b['online_llm_calls']}，"
                f"减少{1 - b['online_llm_calls'] / a['online_llm_calls']:.2%}；"
                f"账本估算QA总成本${a['online_cost_usd']:.4f}→${b['online_cost_usd']:.4f}，"
                f"下降{1 - b['online_cost_usd'] / a['online_cost_usd']:.2%}；"
                f"平均QA时延{a['latency_seconds']['mean']:.2f}→{b['latency_seconds']['mean']:.2f}秒，"
                f"下降{1 - b['latency_seconds']['mean'] / a['latency_seconds']['mean']:.2%}。"
                '次数不含embedding/Judge/重试，成本不含Judge但包含问题embedding，时延不含Judge。', ''])
        summary_path = sweep_root / 'summary.json'
        pair = json.loads(summary_path.read_text()).get('query_isolation_retests', {}).get('fused', {})
        if pair.get('shared_judge'):
            shared = pair['shared_judge']
            lines.extend([f"完全相同question/gold/answer统一Judge的辅助对照仍为合并版"
                f"{shared['candidate_snapshot_correct']}/1540、原版{shared['reference_snapshot_correct']}/1540，"
                f"救回{shared['rescued']}、翻错{shared['regressed']}，原始评分分歧"
                f"{len(shared['conflicting_raw_grades'])}条。主表保持原始评分。", ''])
        lines.extend(['修复前为原版1319、合并1301；修复后本次为原版1308、合并1320。分差方向反转，先前差题说明的早停风险依然是具体案例，但不能据此认定合并会稳定降低准确率。索引修复与生成变化同时存在，不能把全部分差归因于任一因素，也不能用单次复跑宣称稳定提升。合并版在这次公平对照中同时降低调用成本和平均时延、提高总体分数，值得保留为候选Full。', ''])
    lines.extend(['', '计划与源码指纹：`experiment/results/strategy_sweep_20261105/query_isolation_plan.json`；输出：`locomo_query_isolation_20261106/`。', ''])
    return lines


def fused_qa_report_lines(data):
    sweep_root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    plan_path = sweep_root / 'fused_full_plan.json'
    if not plan_path.exists():
        return []
    plan = json.loads(plan_path.read_text())
    path = Path(plan['output'])
    raw = json.loads(path.read_text()) if path.exists() else {}
    checkpoints = conversation_files(path.parent)
    scored = raw.get('overall_summary', {}).get('total_evaluated', 0)
    if raw.get('status') != 'complete':
        scored = sum(bool(row.get('evaluation')) for checkpoint in checkpoints
                     for row in json.loads(checkpoint.read_text()).get('results', []))
    reference = summarize_qa(plan['reference'])
    rows = [('原Full：决策与回答分开', reference)]
    if raw.get('status') == 'complete' and scored == 1540 and raw['overall_summary'].get('errors', 0) == 0:
        rows.append(('合并Full：回答＋下一步检索动作', summarize_qa(path)))
    lines = ['## 合并回答与检索决策的Full对照（2026-11-06）', '',
        '用户指定把初始决策和追加决策均合入回答：每轮一次调用同时返回答案、证据覆盖、是否继续检索及扩展节点ID。模型在同一提示词中选用适合的问题处理方式，程序执行图扩展；没有独立初始/追加决策调用。扩展没有新增证据时复用已生成的答案。', '',
        f"合并Full进度：{scored}/1540；状态：{raw.get('status', 'queued')}。固定同一图谱、gpt-4.1-mini / gpt-4o-mini、50并发、原召回预算、原文选窗和最多2次图扩展。每题生成模型调用预算1–3次，Judge另计。", '',
        '| 配置 | Multi-hop | Temporal | Open-domain | Single-hop | Overall | QA调用/题 | QA成本USD/题 | QA时延均值(s) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    if (sweep_root / 'query_isolation_outcome.json').exists():
        lines[2:2] = ['**版本说明：本节首表及差题分析属于索引隔离修复前的历史运行。修复后的最新同版本对照为原Full 1308/1540（84.94%）、合并Full 1320/1540（85.71%）；分类与效率数据见下方“问题向量与记忆索引隔离后的成对复跑”。**', '']
    for label, q in rows:
        cells = [pct(q['category_stats'][str(c)]['accuracy']) for c in (1, 2, 3, 4)]
        calls = f"{q['online_llm_calls'] / q['scored']:.3f}" if q['online_llm_calls'] is not None else 'N/A（续跑账本不完整）'
        cost = f"${q['online_cost_usd'] / q['scored']:.6f}" if q['online_cost_usd'] is not None else 'N/A'
        cells.extend([f"{q['correct']}/1540（{pct(q['accuracy'])}）", calls, cost,
                      f"{q['latency_seconds']['mean']:.2f}"])
        lines.append('| ' + ' | '.join([label, *cells]) + ' |')
    lines.extend(['', 'QA调用次数从完整usage账本统计，包含决策和回答，不用旧stats.llm_calls（该字段只记回答）；次数不含embedding、Judge及网络重试。QA成本口径排除Judge、保留问题embedding；QA时延为问题到答案、排除Judge的实测时间。', '',
        '导航候选预览用于选择扩展种子，不能通过回答证据引用校验。种子ID按已召回节点与语义候选白名单过滤、去重并限制10个；证据覆盖检查保持启用。不能依据更少调用预判准确率是否保持。', ''])
    result = data.get('fused_qa', {})
    if result:
        q = result['qa']; audit = result['call_audit']; shared = result['shared_judge']
        lines.extend([f"完成核验：{audit['questions_checked']}题；独立决策调用{audit['separate_decision_calls']}；"
            f"合并调用分布{audit['fused_call_distribution']}；无新增证据复用答案{audit['reused_final_answers']}题；"
            f"缺失/非法规划响应{audit['malformed_or_rejected_plans']}次（程序使用保留的种子兜底，不另调模型）。", '',
            f"逐题统一相同答案Judge的辅助对照：救回{shared['rescued']}、翻错{shared['regressed']}，"
            f"候选{shared['candidate_snapshot_correct']}/{shared['total']}，完全相同答案的原始评分分歧"
            f"{len(shared['conflicting_raw_grades'])}条；主表保持原始评分。", ''])
        if q['usage_available'] and reference['usage_available']:
            call_drop = 1 - q['online_llm_calls'] / reference['online_llm_calls']
            cost_drop = 1 - q['online_cost_usd'] / reference['online_cost_usd']
            latency_drop = 1 - q['latency_seconds']['mean'] / reference['latency_seconds']['mean']
            lines.extend([f"本次合并版较原Full少对{reference['correct'] - q['correct']}题，"
                f"准确率下降{(reference['accuracy'] - q['accuracy']) * 100:.2f}个百分点；"
                f"QA逻辑调用减少{call_drop:.2%}，账本估算QA成本下降{cost_drop:.2%}，"
                f"平均QA时延下降{latency_drop:.2%}。Multi-hop少9题、Temporal少3题、Open-domain少2题、Single-hop少4题。"
                '原Full保留为准确率主对照，合并版记录为低调用成本方案；本次单次全量不支持准确率无损的结论。', ''])
    lines.extend(['配置与源码指纹：`experiment/results/strategy_sweep_20261105/fused_full_plan.json`；原始输出：`locomo_fused_20261106/fused_full/qa_full/results.json`。', ''])
    lines.extend(fused_error_report_lines())
    lines.extend(query_isolation_report_lines())
    return lines


def structural_retest_report_lines(data):
    sweep_root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    plan_path = sweep_root / 'structural_retest_plan.json'
    if not plan_path.exists():
        return []
    plan = json.loads(plan_path.read_text())
    state = json.loads((sweep_root / 'status.json').read_text())
    labels = {'full': 'Full Model：当前全策略组合（同期重跑）',
              'without_abstraction': 'w/o Abstraction：去掉Layer3及以上',
              'without_fragment': 'w/o Fragment：去掉Layer0与原文通道',
              'without_expansion': 'w/o Expansion：仅初始召回'}
    results = {}
    progress = []
    for arm in plan['arms']:
        path = sweep_root / 'locomo_structural_20261106' / ('structural_' + arm) / 'qa_full/results.json'
        raw = json.loads(path.read_text()) if path.exists() else {}
        overall = raw.get('overall_summary', {})
        scored = overall.get('total_evaluated', raw.get('partial_summary', {}).get('scored', 0))
        if raw.get('status') != 'complete':
            checkpoints = conversation_files(path.parent)
            scored = sum(bool(row.get('evaluation')) for checkpoint in checkpoints
                         for row in json.loads(checkpoint.read_text()).get('results', []))
        if raw.get('status') == 'complete' and scored == 1540 and overall.get('errors', 0) == 0:
            results[arm] = summarize_qa(path)
        progress.append(f"{arm}：{scored}/1540")
    lines = ['## 当前Full下重跑的结构与检索消融（2026-11-06）', '',
             '四组均用gpt-4.1-mini回答、gpt-4o-mini评分，1540题、50并发，沿用同一份Event图谱及向量。Full为全策略组合的新鲜同期对照；旧Full的1317/1540（85.52%）作为历史参考保留。', '',
             f"已完成{len(results)}/4组；队列状态{state['status']}，当前任务{state.get('active')}。" + '；'.join(progress) + '。', '',
             '| 配置 | Multi-hop /282 | Temporal /321 | Open-domain /96 | Single-hop /841 | Overall /1540 | 相对同期Full |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for arm, label in labels.items():
        if arm not in results:
            lines.append(f'| {label} | — | — | — | — | 待完成 | — |')
            continue
        q = results[arm]
        cells = [f"{q['category_stats'][str(c)]['correct']}/{q['category_stats'][str(c)]['total']}（{pct(q['category_stats'][str(c)]['accuracy'])}）"
                 for c in (1, 2, 3, 4)]
        delta = (f"{(q['accuracy'] - results['full']['accuracy']) * 100:+.2f} pp"
                 if 'full' in results else '—')
        cells.extend([f"{q['correct']}/1540（{pct(q['accuracy'])}）", delta])
        lines.append('| ' + ' | '.join([label, *cells]) + ' |')
    lines.extend(['',
        '- 去抽象：保留Layer0/1/2；初始召回、候选、整条扩展路径和回答上下文均不使用Layer3+。',
        '- 去Fragment：不召回Layer0，不回查原文，不注入种子Fragment，扩展路径也不经过Fragment；保留Layer1+。',
        '- 不扩展：只用初始向量召回，不读取图邻居候选或额外全库语义候选，不执行图扩展或缺口回退；保留初始节点的直接原文来源。决策门控不能阻止其直接作答。', '',
        '本批测量已有记忆中各类证据与检索机制对QA的贡献；使用内存过滤及只读查询，源图谱和缓存不删除、不重建。每题记录实际证据层数、原文数量和扩展次数，完成验收会检查消融边界。新实验的F1/BLEU尚未按原历史表口径计算，不沿用旧值。', '',
        '运行定义：`experiment/results/strategy_sweep_20261105/structural_retest_plan.json`；原始结果：`locomo_structural_20261106/structural_<arm>/qa_full/results.json`。', ''])
    verified = data.get('structural_retests', {})
    if len(verified) == 4 and len(results) == 4:
        lines.extend(['四组共6160条有效评分，最终失败题0。逐题消融核验通过：无抽象组仅L0/1/2；无Fragment组原文上下文为0；无扩展组扩展调用及新增节点均为0。源图谱和缓存保留核验通过。', '',
            '同question/gold/answer沿用同期Full评分的辅助对照：无抽象1317、无Fragment1264、无扩展1287，三组各有1条完全相同答案的原始Judge分歧。上表保留原始分数，辅助对照不混入主成绩。', '',
            '本次无抽象比Full少1题：Multi-hop相同，Temporal少4题、Open-domain少2题、Single-hop多5题，存在题型间抵消。同配置Full历史1317、本次1319；单次对照不足以证明高层抽象有稳定的总体准确率增益。去Fragment少54题（其中Single-hop少43题）；不扩展少31题（其中Multi-hop少17题）。', ''])
    return lines


def structural_ablation_inventory_lines(data):
    path = ROOT / 'user_structural_ablation_history_20261106.json'
    if not path.exists() or 'locomo_full_all' not in data.get('locomo_full', {}):
        return []
    archive = json.loads(path.read_text())
    historical = archive['historical_results']
    legacy = json.loads((ROOT / 'summary.json').read_text())['variants']
    retests = data.get('structural_retests', {})
    full = retests.get('full', {}).get('qa', data['locomo_full']['locomo_full_all']['qa'])
    full_note = '当前QA统一消融的同期对照' if 'full' in retests else '策略筛选批次实测，1317/1540'
    lines = ['## 结构与检索消融数值清单（用户历史记录＋本机记录）', '',
             'Full Model采用当前gpt-4.1-mini全策略组合。已统一重跑的三项移除使用新成绩，其余行标明历史QA版本；跨QA版本的差值不解释为单模块贡献。', '',
             '| 设置 | LLM准确率 | 正确数 / 1540 | 来源及条件 |',
             '|---|---:|---:|---|',
             f"| Full Model：当前全策略组合 | {pct(full['accuracy'])} | {full['correct']}/1540 | {full_note} |"]
    for key in ('without_abstraction', 'without_fragment', 'without_expansion'):
        row = historical[key]
        if key in retests:
            q = retests[key]['qa']
            lines.append(f"| {row['label']} | {pct(q['accuracy'])} | {q['correct']}/1540 | 当前QA统一重跑；定义见上表 |")
        else:
            lines.append(f"| {row['label']} | {row['overall']['llm']:.1f}% | 未提供原始计数 | 用户提供的历史表 |")
    for key, label, note in [
        ('fragment', '直接用Fragment作为抽象输入', '历史QA，保留Layer1/2'),
        ('no_integration', '保留事件表示，关闭supplement/link整合', '历史QA；EVENT原本不做update'),
        ('fragment_no_support', '保留摘要文本，移除其支持边', 'Fragment抽象图；保留支持边时为80.84%'),
        ('no_integration_single_layer', '仅使用到Layer3，不使用Layer4+', '去整合图上的QA层级消融；保留Layer1/2/3'),
    ]:
        q = legacy[key]['qa']
        lines.append(f"| {label} | {pct(q['accuracy'])} | {q['correct']}/1540 | {note} |")
    lines.extend(['', 'Layer3层级消融采用去整合版本作为底座：允许高层时为1240/1540（80.52%），QA仅使用Layer≤3时为1252/1540（81.30%）。它通过查询视图屏蔽L4+，不改写已有图。', '',
                  '另外，Event图原QA去支持边为1246/1540（80.91%），对应保留边的1231/1540（79.94%）；组合QA下去支持边为1249/1540（81.10%），对应保留边的1254/1540（81.43%）。这些是不同配置的成对实验，不合并为一行贡献值。', '',
                  '用户历史表的F1/BLEU完整保存在user_structural_ablation_history_20261106.json；旧Full的47.5/39.4/80.9不沿用为新版Full成绩。新版Full的F1/BLEU尚未按原表口径重算。', '',
                  '| 历史消融 | F1 | BLEU | LLM |', '|---|---:|---:|---:|'])
    for key in ('without_expansion', 'without_fragment', 'without_abstraction'):
        r = historical[key]
        lines.append(f"| {r['label']} | {r['overall']['f1']:.1f} | {r['overall']['bleu']:.1f} | {r['overall']['llm']:.1f} |")
    lines.extend(['', '重复事件涉及比例已按(namespace, event_id)去重修正；判重标签与错误合并判断均未重跑。详情见audit/duplicate_node_count_correction_20261106.json及重复/错误合并章节。实体supplement和独立EVENT合并的错误率属于不同审核对象。', ''])
    return lines


def strategy_sweep_report_lines():
    sweep_root = PROJECT_ROOT / 'experiment/results/strategy_sweep_20261105'
    path = sweep_root / 'summary.json'
    if not path.exists():
        status_path = sweep_root / 'status.json'
        if not status_path.exists():
            return []
        state = json.loads(status_path.read_text())
        lines = ['## 后续策略批量实验与 LongMemEval 迁移（进行中）', '',
                 f"生成报告时队列状态：{state['status']}；阶段：{state.get('active')}。实时进度以 `experiment/results/strategy_sweep_20261105/status.json` 为准。", '',
                 'LOCOMO继续做固定初始召回的200题策略筛选；通过预设门槛的至多两个候选进入全量，超过既有1297/1540的最佳方案再迁移到LongMemEval。QA为gpt-4.1-mini，Judge为gpt-4o-mini，50并发。', '']
        recovery_path = sweep_root / 'lme_recovery.json'
        if recovery_path.exists():
            lines.extend(['LongMemEval已从旧离线数据库恢复430题、606,996个节点及原有向量，以独立7688实例只读运行；没有重新调用模型构建。FAISS索引与结构边ID经过重建，因此重跑新基线，与仅原文选窗、组合QA加选窗分别比较。旧311/430为历史成绩，不能直接作为新策略的同次基线。', '',
                          '以下仅列已完成全部430题评分的方案：', ''])
            finished = {}
            for result_path in sorted((sweep_root / 'longmemeval').glob('*.json')):
                if 'before_resume' in result_path.name:
                    continue
                value = json.loads(result_path.read_text())
                if value.get('scored') != 430 or value.get('status') != 'complete':
                    continue
                finished[result_path.stem] = value
            lines.extend(longmemeval_category_report_lines(finished))
        lines.extend(['尚未完成的方案不填成绩。完整队列、检查点及日志保存在 `experiment/results/strategy_sweep_20261105/`；完成后调度器自动重写本节，并核验源图谱与缓存。', ''])
        return lines
    d = json.loads(path.read_text())
    p = d['pilot']
    extension = (sweep_root / 'full_all_plan.json').exists()
    state = json.loads((sweep_root / 'status.json').read_text())
    progress = '首轮小样本对照与LongMemEval三组各430题评分已完成，所有题型错误项为0。'
    if extension:
        arm_ids = {'locomo_full_' + name for name in json.loads((sweep_root / 'full_all_plan.json').read_text()).get('arms', {})}
        count = len(arm_ids.intersection(state['completed']))
        if state['status'] == 'complete':
            progress += f"用户指定的{count}/10组全量及追加LME验证均已完成，全部队列结束时间{state['completed_at']}（Asia/Shanghai）。"
        else:
            progress += f"用户随后指定全部策略直接全量：{count}/10组完成；队列状态{state['status']}，当前阶段{state.get('active')}。"
    lines = ['## 后续策略批量实验与 LongMemEval 迁移', '',
             progress, '',
             '本批候选使用相同LOCOMO图谱；200题试验固定初始召回、语义候选和首次LLM决策。后续回答与扩展允许因策略不同而变化。模型统一gpt-4.1-mini，Judge为gpt-4o-mini。', '',
             '| 策略 | 开发正确 / 140 | 验证正确 / 60 | 全部正确 / 200 | 救回 / 翻错 | Temporal正确 / 39 |',
             '|---|---:|---:|---:|---:|---:|']
    labels = {'control':'原文重选基线','time':'时间锚定与片段日期','short':'移除短答案长度门槛',
              'seed_sources':'保留初始召回的原文证据','coverage':'证据覆盖提示','coverage_stop':'证据覆盖控制停止',
              'gap_fallback':'证据缺口驱动Fragment路径回退','time_short':'时间+短答案停止',
              'time_coverage':'时间+证据覆盖停止','all':'上述机制组合', 'window_only':'仅原文重选＋选窗（精确交叉补测）'}
    for name, r in p['results'].items():
        lines.append(f"| {labels.get(name,name)} | {r['development']['correct']} | {r['validation']['correct']} | "
                     f"{r['all']['correct']} | +{r['all']['rescued']} / -{r['all']['regressed']} | {r['temporal_correct']} |")
    lines.extend(['', f"按预设开发/验证门槛选入全量：{', '.join(p['selected']) or '无'}。开发集须比对照至少多对{p['minimum_development_gain']}题，验证集不退步，Temporal最多退1题；门槛取max(2, |独立采集组开发正确数−对照开发正确数|+1)。失败候选同样保留。划分用于探索性筛选，既有研究已看过LOCOMO，不能称为全新未见测试集。", ''])
    if extension:
        lines.extend(['用户随后要求不经小样本筛选，直接测试全部策略。已安排9个新策略加1组同期选窗组合基线，各1540题，重新执行完整召回与QA；上述晋级门槛不再限制本批全量运行。仅在最佳固定配置同时超过历史1297题与同期对照时，追加该配置的LongMemEval QA。', ''])
    if d['locomo_full']:
        lines.extend(['| LOCOMO新增全量 | 原始正确 / 1540 | Multi-hop | Temporal | Open-domain | Single-hop | 统一Judge参考 / 新方案 | 救回 / 翻错 |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|'])
        for name, value in d['locomo_full'].items():
            q, s = value['qa'], value.get('contemporary_shared_judge', value['shared_judge'])
            categories = ' | '.join(f"{q['category_stats'][str(c)]['correct']}/{q['category_stats'][str(c)]['total']}" for c in range(1, 5))
            label = labels.get(name.removeprefix('locomo_full_'), name)
            lines.append(f"| {label} | {q['correct']}（{pct(q['accuracy'])}） | {categories} | {s['reference_snapshot_correct']} / {s['candidate_snapshot_correct']} | +{s['rescued']} / -{s['regressed']} |")
        lines.extend(['', '统一Judge优先使用本轮同期对照；历史1297题对照的配对结果另存于summary.json，原始成绩均保留。', ''])
        control = d['locomo_full'].get('locomo_full_control', {}).get('qa')
        combined = d['locomo_full'].get('locomo_full_all', {}).get('qa')
        if control and combined:
            lines.extend([f"全策略组合相对同期对照的原始类别净变化：Multi-hop {combined['category_stats']['1']['correct'] - control['category_stats']['1']['correct']:+d}、"
                          f"Temporal {combined['category_stats']['2']['correct'] - control['category_stats']['2']['correct']:+d}、"
                          f"Open-domain {combined['category_stats']['3']['correct'] - control['category_stats']['3']['correct']:+d}、"
                          f"Single-hop {combined['category_stats']['4']['correct'] - control['category_stats']['4']['correct']:+d}。"
                          f"在线LLM调用{control['online_llm_calls']}→{combined['online_llm_calls']}；观测到的平均逐题耗时"
                          f"{control['latency_seconds']['mean']:.2f}→{combined['latency_seconds']['mean']:.2f}秒（不同运行时段，非严格交错测速）。", ''])
    elif extension:
        lines.extend(['新增全量正在排队或执行，未完成的方案不填成绩；逐组检查点在`locomo_full/sweep_<name>/qa_full/results.json`，完成后自动补入本节。', ''])
    else:
        lines.extend(['本批10组200题策略对照（含对照组，另有1组初始状态采集）均已完成；没有候选通过晋级门槛，因此没有追加1540题全量。既有同图全量最佳仍为组合QA＋原文重选/选窗1297/1540（84.22%）。', ''])
    lines.extend(['', '**LongMemEval：仅QA，430题五类；另外单列原四类374题与Temporal验收。**', '',
                  '当前主实例的旧LME缓存缺失；从10月14日离线Neo4j数据副本恢复了原图及原向量，在独立7688端口只读运行。原图606,996个节点、430个namespace与历史逐层统计完全一致；74个空内容无向量节点原样保留。FAISS索引及结构边ID重新生成，因此同时重新跑基线QA，不能只与旧311/430作严格方法归因。', '',
                  ''])
    lines.extend(longmemeval_category_report_lines(d['longmemeval']))
    for name, value in d['longmemeval'].items():
        shared = value.get('shared_judge')
        if shared:
            lines.extend([f"{name}逐题对新基线：救回{shared['rescued']}、翻错{shared['regressed']}；统一完全相同question/gold/answer的参考评分后仍为{shared['candidate_snapshot_correct']}/{shared['total']}，评分冲突{len(shared['conflicting_raw_grades'])}。", ''])
    if not d['data_availability']['lme_ready']:
        lines.append('\nLongMemEval尚待恢复数据，未把缺失题计为错误，也未启动LLM重建。')
    lines.extend(['', '证据覆盖校验仅验证ID存在、引用来自展示证据，不等同于语义蕴含或事实正确性的证明。缺口回退最多两次图扩展，Fragment仍可作为证据终点；没有使用数据集类别或gold进行在线路由。', '',
                  '完整配置、重试检查点、原始答案及汇总：`experiment/results/strategy_sweep_20261105/`。当前LOCOMO原图与恢复后的LME只读图在运行前后均做保留核验。', ''])
    if (sweep_root / 'cross_best_plan.json').exists():
        lines.extend(cross_benchmark_report_lines(d))
    lines.extend(model_comparison_report_lines(d))
    lines.extend(lme_fused_report_lines())
    lines.extend(lme_adapted_report_lines())
    lines.extend(lme_structural_report_lines())
    lines.extend(lme_support_edge_report_lines())
    lines.extend(locomo_adapted_report_lines())
    lines.extend(locomo_repaired_ablation_report_lines())
    lines.extend(locomo_explicit_expansion_report_lines())
    lines.extend(locomo_fragment_access_report_lines())
    lines.extend(locomo_fragment_window_report_lines())
    lines.extend(qa_expansion_execution_report_lines())
    lines.extend(locomo_expansion_fixed_report_lines())
    lines.extend(locomo_event_graphs_report_lines())
    lines.extend(locomo_abstraction_sources_report_lines())
    lines.extend(current_full_gpt5_report_lines())
    lines.extend(rebuilt_model_comparison_report_lines())
    lines.extend(v4_model_report_lines())
    lines.extend(graph_depth_report_lines())
    lines.extend(graph_depth_four_report_lines())
    lines.extend(neighbor_window_report_lines())
    lines.extend(fragment_diversity_report_lines())
    lines.extend(fragment_bm25_report_lines())
    lines.extend(layer_ceiling_report_lines())
    lines.extend(threshold30_build_report_lines())
    lines.extend(abstraction_pending_fix_report_lines())
    lines.extend(pending_pool_build_report_lines())
    lines.extend(recursive_pattern_extraction_report_lines())
    lines.extend(recursive_pattern_build_report_lines())
    lines.extend(recursive_layer_qa_report_lines())
    lines.extend(recursive_full_repeat_report_lines())
    lines.extend(detail_grounding_report_lines())
    lines.extend(prompt_granularity_version_report_lines())
    lines.extend(prompt_granularity_full_report_lines())
    lines.extend(v4_nothinking_v2_report_lines())
    lines.extend(v2_abstraction_ablations_report_lines())
    lines.extend(global_initial_recall_report_lines())
    lines.extend(global_top30_initial_recall_report_lines())
    lines.extend(global_top40_initial_recall_report_lines())
    lines.extend(global_top40_ablation_report_lines())
    lines.extend(global_top80_fragment_hub_report_lines())
    lines.extend(matched_evidence_report_lines())
    lines.extend(fragments_only_report_lines())
    lines.extend(routing_experiment_report_lines())
    lines.extend(routing_expansion_report_lines())
    lines.extend(navigation_rerank_report_lines())
    lines.extend(bge_candidate_budget_report_lines())
    lines.extend(expansion_cost_report_lines())
    lines.extend(fragment_window_timing_report_lines())
    lines.extend(abstraction_efficiency_report_lines())
    lines.extend(locomo_initial_budget_report_lines())
    lines.extend(fused_qa_report_lines(d))
    lines.extend(structural_retest_report_lines(d))
    lines.extend(structural_ablation_inventory_lines(d))
    return lines


def fragment_hub_report_lines(analysis):
    """Shared evidence and proposed follow-up, used by both report renderers."""
    summaries = analysis['summaries']
    pair = analysis['comparisons']['hub_full_vs_baseline']['groups']
    combined_pair = analysis['comparisons']['combined_hub_subset_vs_combined']['groups']
    full_names = ['event_grounded_current', 'baseline_no_fragment_hub_full', 'baseline_no_support_full', 'baseline_combined_full'] + analysis.get('new_full_variants', [])
    best_name = max(full_names, key=lambda name: summaries[name]['correct'])
    best = summaries[best_name]
    current_choice = (f"早期hub与原文展示批次的同图全量结果中，{LABELS[best_name]}为 {best['correct']}/1540（{pct(best['accuracy'])}）。"
                      'hub 过滤是较省扩展的可选机制；按缺口回退的后续筛选与全量验证状况见下方策略批量实验。')
    completed_cells = [row for row in analysis.get('factorial', []) if row['scored'] == 1123]
    factorial_complete = len(completed_cells) == 8
    component_plan = (
        '2. 三因素消融八组现已补齐，见下表。完整性回答与门控分别加 hub 的结果用于定位冲突；子集上胜出不等于全量胜出，后续全量仍固定配置重新 QA，不从各版本按题挑选答案。'
        if factorial_complete else
        '2. 最小组合排查可先补“仅完整性回答 + hub”和“仅决策门控 + hub”，结合已有六组结果补齐三因素消融。前者尝试保留原基线先答再扩展的节奏，同时改善列举与具体名称；后者检验是否门控强制扩展与路径过滤发生冲突。目前这两格尚未完成，优先级建议不代表预期一定提升。')
    lines = [
        '## Fragment hub 过滤复核与策略组合（2026-11-05 补充）', '',
        '本节复核已保存的 QA 结果；报告生成不发起模型调用。所有版本复用同一批 `locomo_ab_event_current_0..9` 图；构建/QA 为 gpt-4.1-mini，judge 为 gpt-4o-mini。', '',
        '`QA_BLOCK_FRAGMENT_INTERMEDIATE=true` 允许 EVENT→Fragment 作为终点，禁止 EVENT→Fragment→其他节点；不关闭摘要证据边，也不改变 `get_fragments_by_nodes` 的直接原文查询。过滤作用于图扩展路径，原 cache 不改写。', '',
        '| 同图全量版本 | 总正确 / 1540 | Multi-hop / 282 | Temporal / 321 | Open-domain / 96 | Single-hop / 841 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for name in full_names:
        row = summaries[name]
        cats = row['category_stats']
        lines.append(f"| {LABELS[name]} | {row['correct']}（{pct(row['accuracy'])}） | " +
                     ' | '.join(str(cats[str(c)]['correct']) for c in (1, 2, 3, 4)) + ' |')
    if analysis.get('new_full_variants'):
        lines.extend(['', '新增全量候选由cat1/4子集筛选后执行，1540题均重新QA；全量包含该筛选子集，因此不是独立留出测试。子集和全量重跑的分项成绩分别保留，不挑高分拼接。', ''])
        for name in analysis['new_full_variants']:
            p = analysis['comparisons'][name + '_vs_combined']['groups']['all']
            lines.append(f"新增{LABELS[name]}相对组合QA：{p['reference_correct']}→{p['candidate_correct']}，救回{p['rescued']} / 翻错{p['regressed']}。")
            new, base = summaries[name], summaries['event_grounded_current']
            deltas = [new['category_stats'][str(c)]['correct'] - base['category_stats'][str(c)]['correct'] for c in (1, 2, 3, 4)]
            lines.append(f"相对原基线净增{new['correct'] - base['correct']:+d}题；Multi-hop、Temporal、Open-domain、Single-hop依次为"
                         + '、'.join(f'{delta:+d}' for delta in deltas) + '题。全量总分及各类差异一起判断，不能将子集小幅提升视为稳定收益。')
    lines.extend(['', 'hub 过滤全量 1540/1540 有效评分，最终 API 失败 0；相对原基线救回 35 题、翻错 27 题，净增 8 题（+0.52 个百分点）。类别净变化依次为 0、0、+6、+2；不能表述为多跳路径无损。', '',
                  '| 类别 | 救回 | 翻错 | 原基线平均扩展节点 | hub 过滤平均扩展节点 |',
                  '|---|---:|---:|---:|---:|'])
    for category, label in [('1', 'Multi-hop'), ('2', 'Temporal'), ('3', 'Open-domain'), ('4', 'Single-hop'), ('all', '全部')]:
        p = pair[category]
        lines.append(f"| {label} | {p['rescued']} | {p['regressed']} | {num(p['reference_mean_expanded'])} | {num(p['candidate_mean_expanded'])} |")
    lines.extend(['', '| 在线指标（全量，均为 50 并发） | 原基线 | hub 过滤 |', '|---|---:|---:|'])
    base, hub = summaries['event_grounded_current'], summaries['baseline_no_fragment_hub_full']
    for label, before, after in [
        ('P50 秒', base['latency_seconds']['p50'], hub['latency_seconds']['p50']),
        ('P95 秒', base['latency_seconds']['p95'], hub['latency_seconds']['p95']),
        ('平均秒', base['latency_seconds']['mean'], hub['latency_seconds']['mean'])]:
        lines.append(f'| {label} | {num(before)} | {num(after)} |')
    def tokens(row):
        return sum(v['input_tokens'] + v['output_tokens'] for k, v in row['usage']['by_operation'].items()
                   if k not in ('embedding', 'judge'))
    lines.extend([f"| LLM 输入+输出 tokens（不含 judge/embedding） | {tokens(base):,} | {tokens(hub):,} |", '',
                  '平均扩展节点减少约 50.75%，在线 LLM tokens 减少约 3.92%。延迟为各自运行的观测值，未做交错或重复测速，服务负载可能影响差值。', '',
                  '**组合 QA 已试过直接叠加 hub 过滤，但只有 cat1+cat4 子集结果，不能外推成全量准确率。**', '',
                  '| 子集类别 | 组合 QA | 组合 QA + hub 过滤 | 相对组合 QA 救回 / 翻错 |', '|---|---:|---:|---:|'])
    for category, label in [('1', 'Multi-hop'), ('4', 'Single-hop'), ('all', '合计')]:
        p = combined_pair[category]
        lines.append(f"| {label} | {p['reference_correct']}/{p['total']} | {p['candidate_correct']}/{p['total']} | +{p['rescued']} / -{p['regressed']} |")
    lines.extend(['',
                  '组合 QA 在同一 1123 题上的正确数为 930，直接加 hub 过滤后为 920（-10 题，-0.89 个百分点）。原基线 hub 过滤的独立子集重跑则为 cat1=228、cat4=692；全量重跑为 226、691，两次结果不拼接、不按类别挑高分。', '',
                  '可复核例子：conv0 中“Caroline 推荐 Melanie 读了哪本书”以及反向询问推荐书名的题，组合版回答 Becoming Nicole，加 hub 过滤后回答 Insufficient information。这提示过滤可能让某些具体名称缺少可用证据，但现有结果未保存对应扩展路径，不能据此断言具体是哪条路径丢失。另有“Caroline 创作哪种艺术”的翻错例子，两版回答均未明确给出 gold 的 abstract art，却得到不同 Judge 标签；需要人工审查评分噪声，不能把所有翻转都归因于图过滤。', '',
                  '子集会重新编号，且数据集中存在重复题面；本次以原数据集过滤顺序恢复 `(conversation, 全量位置)`，逐题校验 question、gold、category，避免直接按子集 index 或题面字典配对串题。', '',
                  '**三因素消融：同一 cat1+cat4 集合，1123 题。** 各行来自独立运行；原基线 hub 行采用已有子集运行，不能与其全量重跑的分项成绩拼接。', '',
                  '| 决策门控 | 完整性回答 | hub 过滤 | Multi-hop 正确 | Single-hop 正确 | 合计正确 / 1123 |',
                  '|---|---|---|---:|---:|---:|'])
    for row in analysis.get('factorial', []):
        flags = ['是' if row[key] else '否' for key in ('gate', 'complete', 'hub')]
        values = [str(row['categories'][str(c)]) for c in (1, 4)] + [str(row['correct'])] if row['scored'] else ['待完成'] * 3
        lines.append('| ' + ' | '.join(flags + values) + ' |')
    for name in ('baseline_complete_answers_no_fragment_hub', 'baseline_decision_gate_no_fragment_hub'):
        key = name + '_vs_component'
        if key in analysis['comparisons']:
            p = analysis['comparisons'][key]['groups']['all']
            label = '完整性回答 + hub' if 'complete_answers' in name else '决策门控 + hub'
            lines.append(f"\n{label}相对对应无 hub 组件：{p['reference_correct']}→{p['candidate_correct']}，救回 {p['rescued']} / 翻错 {p['regressed']}。")
    if factorial_complete:
        cells = {r['variant']: r for r in analysis['factorial']}
        complete_delta = cells['baseline_complete_answers_no_fragment_hub']['correct'] - cells['baseline_complete_answers']['correct']
        gate_delta = cells['baseline_decision_gate_no_fragment_hub']['correct'] - cells['baseline_decision_gate']['correct']
        lines.extend(['',
            f'新增两格的组件净变化：完整性回答加 hub 为 {complete_delta:+d} 题，门控加 hub 为 {gate_delta:+d} 题。'
            '本次单次运行没有支持先前“优先完整性回答+hub、门控可能与过滤冲突”的猜测；不能把该猜测写成已证实机制。'
            '八组结果的生成/评分随机性及组件旧子集25并发、hub旧子集16并发、新两格50并发的运行差异仍需考虑，不作稳定因果结论。', ''])
    lines.extend(['',
                  '**先前提出的组合方向；验证进展见下方原文展示与策略批量实验。**', '',
                  '1. 将组合 QA 的决策门控和完整性回答作为机制对照，保留摘要证据边、初始向量召回和原文反查。直接全局去边和 LLM 一次性开关在已测全量上未超过组合版；组合版全程禁止 Fragment 中间跳在已测子集下降。不将这些开关机械叠加。',
                  component_plan,
                  '3. 若做两阶段扩展：第一阶段限制 Fragment 中间跳；回答仍缺少具体姓名、日期、列举项或关系时，仅对明确缺口开放相关 Fragment 的 sibling 路径。新增节点仍受统一预算约束，避免把两次 LIMIT 简单相加。利用现有回答调用输出缺失项和证据 ID，不必对所有问题新增一次路由调用。',
                  '4. 原文查询接口保留不等于关键信息一定进入提示：原基线默认只展示前3个 fragment、每个前300字符。在同样3×300字符预算内，选择与问题实体/关系相关的句段替代固定前缀；这不增加全库召回，也不删除合法多跳路径。此项已经完成原文展示试验及全量验证，结果见下文。',
                  '5. 放开路径必须有问题实体、关系或时间约束的依据；候选排序可研究稳定排序和路径来源，而不是再次无差别扩大 top-k 或硬截为20。此前扩展重排+限20已在cat1/4降分，不能把同样设置重新当作正面证据。',
                  '6. 先审查组合版被过滤翻错的题和 hub 版独有救回题，区分真正证据丢失、列举不完整、错误推断与生成/评分随机性。然后按 conversation 分开开发与验证，并重复配对实验；路由只使用问题和在线证据，不使用 category、gold 或 Judge 分数。确认候选后再做固定配置全量测试。', '',
                  current_choice, '',])
    for key, label in [('combined_vs_hub_full', 'hub 过滤'), ('combined_vs_no_support', '全局去证据边')]:
        p = analysis['comparisons'][key]['groups']['all']
        union = p['candidate_correct'] + p['regressed']
        lines.append(f"离线互补性诊断：{label}有 {p['regressed']} 题答对而组合 QA 答错，组合 QA 独有答对 {p['rescued']} 题。逐题事后择优并集为 {union}/1540，仅是使用真值的 oracle 上界，不能作为可部署路由的准确率或收益预测。")
    lines.extend(['', '复核产物：`analysis_fragment_hub_verified.json`（原始配对位置、六个翻错例子及调用/延迟/扩展统计）；全量 hub 结果：`baseline_no_fragment_hub_full/qa_full/results.json`；组合 hub 子集：`baseline_combined_no_fragment_hub/qa_cat1_cat4/results.json`。', ''])
    return lines


def main():
    hub_analysis = analyze_fragment_hub(ROOT)
    for name in hub_analysis.get('new_full_variants', []):
        if name not in FULL_VARIANTS:
            FULL_VARIANTS.append(name)
        BUILD_SOURCES[name] = 'event_grounded_current'
    qa = {}
    for name in FULL_VARIANTS:
        path = ROOT / name / 'qa_full/results.json'
        qa[name] = summarize_qa(path)
        if name not in ('event_grounded_H', 'event_grounded_E'):
            assert qa[name]['questions'] == 1540 and qa[name]['scored'] == 1540
            for request in qa[name]['request_stats'].values():
                assert request['failures'] == 0
    builds = {name: summarize_build(ROOT / name / 'build') for name in BUILD_VARIANTS}
    for build in builds.values():
        assert build['completed_conversations'] == 10
        for request in build['request_stats'].values():
            assert request['failures'] == 0

    graph = {}
    for name, prefix in PREFIXES.items():
        node_count = 0
        layers = {}
        for index in range(10):
            with open(PROJECT_ROOT / f'cache/{prefix}_{index}/cache.json', encoding='utf-8') as handle:
                cache = json.load(handle)
            node_count += len(cache['nodes'])
            for node in cache['nodes'].values():
                layer = node.get('layer', 0)
                layers[layer] = layers.get(layer, 0) + 1
        graph[name] = {'nodes': node_count, 'layers': layers}

    lines = [
        '# LOCOMO 全部实验结果汇总',
        '',
        '本文件保留本轮所有已完成实验的结果。所有全量新版本均使用 gpt-4.1-mini 构建和 QA、gpt-4o-mini judge，过滤 category=5，共 1,540 题。构建与 QA 最终 API 失败均为 0；28 项离线测试通过。停止的扩大召回实验不计入正式结果。',
        '',
        '## 1. 方法对照与实验口径',
        '',
        '| 方法 | 构建侧差异 | QA 侧差异 | 是否复用既有图 |',
        '|---|---|---|---|',
        '| H/E | 历史 event-grounded，含实体整合 | 历史 QA 流程 | 是，历史结果 |',
        '| Fragment-based | Layer3 直接以原始 fragment 为证据，保留 Layer1/2 和触发阈值 | 与当前基线相同 | 新构建 |',
        '| 去整合 | 隐藏历史节点，禁止 supplement/update/link，EVENT 仍正常抽取 | 与当前基线相同 | 新构建 |',
        '| Fragment 去支持边 | 与 Fragment 相同 | 仅屏蔽摘要→下层证据的 CONTAINS；摘要文本和内部组织边保留 | 同一 Fragment 图 |',
        '| 去整合、单层 | 与去整合相同 | 仅允许 Layer≤3 | 同一去整合图 |',
        '| 当前 event-grounded 基线 | 当前代码重新构建，EVENT 只创建和关联、不合并 | 原始 QA | 新构建 |',
        '| EVENT merge | 允许同一事件/持续计划的 EVENT supplement/update | 原始 QA | 新构建 |',
        '| 决策门控 | 与当前基线相同 | can_answer_early=False 时先扩展再答 | 同一当前基线图 |',
        '| 完整性回答 | 与当前基线相同 | 列举题跨层聚合、保留具体名称、禁止相似事件猜答 | 同一当前基线图 |',
        '| 组合版 | 与当前基线相同 | 决策门控 + 完整性回答 | 同一当前基线图 |',
        '',
        '历史 H/E 与新构建的代码并不逐行一致；新构建包含有界实体列表、重试等修复。不同构建之间还存在抽取随机性，因此方法差值需要结合同图 A/B 和逐题配对解释。',
        '',
        '## 2. 历史单 conversation 探索（conv0，152 题）',
        '',
        '| 实验 | 准确率 | 主要变化 |',
        '|---|---:|---|',
        '| A | 73.0% (111/152) | 旧基线 |',
        '| B3 | 65.1% (99/152) | 强制递归阈值 2 |',
        '| C | 52.0% | Layer2 prompt 内嵌绝对时间换算 |',
        '| C2 | 50.0% | C 图重跑 |',
        '| C3 | 49.3% | C 图 + 旧时间渲染 |',
        '| D | 80.3% (122/152) | 回退旧 prompt |',
        '| E | 80.9% (123/152) | 恢复 LLM 决策和 seed 扩展 |',
        '| F | 80.3% (122/152) | 增加语义候选通道 |',
        '| G | 80.3% (122/152) | 保细节指令 + 两步法时间换算 |',
        '| H | 82.9% (126/152) | absolute_time 与 session 时间交叉渲染 |',
        '',
        '这些单 conv 结果用于说明演进过程，不能替代后面的全量对照。C 的下跌说明在 Layer2 主抽取 prompt 中堆叠时间换算任务会干扰抽取；H 的改进来自独立 resolver 和交叉时间渲染。',
        '',
        '## 3. 早期全量准确率（1540 题；后续策略全量见后文）',
        '',
        '| 方法 | 总准确率 | Multi-hop (282) | Temporal (321) | Open-domain (96) | Single-hop (841) |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for name in FULL_VARIANTS:
        row = qa[name]
        cats = row['category_stats']
        lines.append(
            f"| {LABELS[name]} | **{pct(row['accuracy'])}** ({row['correct']}/1540) | "
            f"{pct(cats['1']['accuracy'])} ({cats['1']['correct']}) | {pct(cats['2']['accuracy'])} ({cats['2']['correct']}) | "
            f"{pct(cats['3']['accuracy'])} ({cats['3']['correct']}) | {pct(cats['4']['accuracy'])} ({cats['4']['correct']}) |")

    lines.extend([
        '',
        '## 4. 各 conversation 准确率',
        '',
        '| Conv | ' + ' | '.join(LABELS[name] for name in FULL_VARIANTS) + ' |',
        '|---|' + '---:|' * len(FULL_VARIANTS),
    ])
    per_conversation = {name: {} for name in FULL_VARIANTS}
    for name in FULL_VARIANTS:
        with open(ROOT / name / 'qa_full/results.json', encoding='utf-8') as handle:
            data = json.load(handle)
        for conversation in data['conversation_results']:
            idx = conversation['conversation_idx']
            rows = conversation['result']['results']
            correct = sum(row['evaluation']['score'] for row in rows)
            per_conversation[name][idx] = (correct, len(rows))
    for idx in range(10):
        cells = []
        for name in FULL_VARIANTS:
            correct, total = per_conversation[name][idx]
            cells.append(f'{100 * correct / total:.1f}% ({correct})')
        lines.append(f'| {idx} | ' + ' | '.join(cells) + ' |')

    lines.extend([
        '',
        '## 5. 在线延迟与调用成本',
        '',
        '全量 QA 使用共享线程池；组件旧 A/B 子集为25并发，hub旧子集为16并发，新两格子集为50并发。各全量实际并发见下表。在线延迟和成本不含离线 judge。',
        '',
        '| 方法 | 并发 | P50 秒 | P95 秒 | 平均秒 | 在线总成本 |',
        '|---|---:|---:|---:|---:|---:|',
    ])
    for name in FULL_VARIANTS:
        row = qa[name]
        lines.append(
            f"| {LABELS[name]} | {row['parallel'] or 'N/A'} | {num(row['latency_seconds']['p50'])} | "
            f"{num(row['latency_seconds']['p95'])} | {num(row['latency_seconds']['mean'])} | {money(row['online_cost_usd'])} |")

    lines.extend([
        '',
        '### 单题在线 token 与调用（不含 judge）',
        '',
        '| 方法 | LLM 输入 tokens/题 | LLM 输出 tokens/题 | LLM 调用/题 | 在线成本/题 |',
        '|---|---:|---:|---:|---:|',
    ])
    for name in FULL_VARIANTS:
        row = qa[name]
        if not row['usage_available']:
            lines.append(f'| {LABELS[name]} | N/A | N/A | N/A | N/A |')
            continue
        operations = row['usage']['by_operation']
        llm_rows = [value for operation, value in operations.items() if operation not in ('embedding', 'judge')]
        count = row['questions']
        input_tokens = sum(value['input_tokens'] for value in llm_rows) / count
        output_tokens = sum(value['output_tokens'] for value in llm_rows) / count
        lines.append(
            f"| {LABELS[name]} | {num(input_tokens, 1)} | {num(output_tokens, 1)} | "
            f"{num(row['online_llm_calls'] / count, 2)} | {money(row['online_cost_usd'] / count, 6)} |")

    lines.extend([
        '',
        '### Fragment 固定 60 题并发基准（无 judge）',
        '',
        '| 并发 | P50 秒 | P95 秒 | 平均秒 | 在线成本 |',
        '|---|---:|---:|---:|---:|',
    ])
    for parallel in (1, 10, 30, 50):
        row = summarize_qa(ROOT / f'fragment/benchmark/p{parallel}/results.json')
        lines.append(
            f"| {parallel} | {num(row['latency_seconds']['p50'])} | {num(row['latency_seconds']['p95'])} | "
            f"{num(row['latency_seconds']['mean'])} | {money(row['online_cost_usd'])} |")

    lines.extend([
        '',
        '## 6. 构建、更新与图规模',
        '',
        '| 方法 | 平均构建分钟/conv | LLM 输入 / 输出 tokens | LLM 调用 | Embedding tokens / 调用 | 总成本 | 每 fragment 更新 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ])
    for name in BUILD_VARIANTS:
        build = builds[name]
        operations = build['usage']['by_operation']
        llm_rows = [value for operation, value in operations.items() if operation != 'embedding']
        llm_input = sum(value['input_tokens'] for value in llm_rows)
        llm_output = sum(value['output_tokens'] for value in llm_rows)
        embedding = operations['embedding']
        update = build['update_cost']
        lines.append(
            f"| {LABELS[name]} | {num(build['wall_time_seconds_mean_per_conversation'] / 60)} | "
            f"{llm_input:,} / {llm_output:,} | {build['llm_calls']} | {embedding['input_tokens']:,} / {embedding['calls']} | "
            f"{money(build['cost_usd'])} | {num(update['seconds_per_fragment'])}s / {money(update['usd_per_fragment'], 5)} |")
    lines.extend([
        '',
        '去支持边、单层摘要、决策门控、完整性回答和组合版都复用对应图，**没有额外构建成本**。每 fragment 更新包含抽取、时间换算、抽象、embedding 和 Neo4j 写入。',
        '',
        '| 图版本 | 总节点 | Layer0 | Layer1 | Layer2 | Layer3 | Layer4 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ])
    for name in BUILD_VARIANTS:
        layers = graph[name]['layers']
        lines.append(
            f"| {LABELS[name]} | {graph[name]['nodes']} | {layers.get(0, 0)} | {layers.get(1, 0)} | "
            f"{layers.get(2, 0)} | {layers.get(3, 0)} | {layers.get(4, 0)} |")
    lines.extend([
        '',
        'EVENT merge：EVENT 从 1,034 降至 857（-16.5%），共执行 105 次 EVENT update。去支持边实际屏蔽 256 条证据边；单层实际移除 6 个 Layer4 节点和 87 条关联边。',
        '',
        '历史 H 的构建总 LLM tokens 记录为 1,862,594，但旧脚本未完整记录输入/输出拆分、resolver 和 embedding，不能与上表直接比较。',
        '',
        '## 7. 不同查询次数下的摊销成本（每 conversation）',
        '',
        '公式：平均每 conversation 构建成本 + N × 单题在线成本。去支持边/单层复用各自源图，组合版复用当前基线图。',
        '',
        '| 方法 | N=1 | N=10 | N=100 | N=1,000 | N=10,000 |',
        '|---|---:|---:|---:|---:|---:|',
    ])
    amortization = {}
    for name, source in BUILD_SOURCES.items():
        build = builds[source]
        row = qa[name]
        if not row['usage_available']:
            continue
        build_per_conversation = build['cost_usd'] / 10
        query = row['online_cost_usd'] / row['questions']
        values = {count: build_per_conversation + count * query for count in (1, 10, 100, 1000, 10000)}
        amortization[name] = values
        lines.append(f"| {LABELS[name]} | " + ' | '.join(money(values[count]) for count in (1, 10, 100, 1000, 10000)) + ' |')

    lines.extend([
        '',
        '## 8. QA 改进 A/B 与逐题配对',
        '',
        'A/B 子集只含 cat1+cat4，共 1,123 题；基线正确数为 Multi-hop 226、Single-hop 689。组合版为全量结果。',
        '',
        '| 方法 | Multi-hop 正确 | Single-hop 正确 | Multi-hop 救回/翻错 | Single-hop 救回/翻错 |',
        '|---|---:|---:|---:|---:|',
    ])
    with open(ROOT / 'analysis_qa_improvement_ab.json', encoding='utf-8') as handle:
        ab = json.load(handle)
    for name in ('baseline_decision_gate', 'baseline_complete_answers'):
        entry = ab[name]
        cat1, cat4 = entry['categories']['1'], entry['categories']['4']
        lines.append(
            f"| {LABELS[name]} | {cat1['new_correct']} | {cat4['new_correct']} | "
            f"+{cat1['rescued']} / -{cat1['regressed']} | +{cat4['rescued']} / -{cat4['regressed']} |")
    with open(ROOT / 'analysis_combined_full.json', encoding='utf-8') as handle:
        combined = json.load(handle)
    cat = combined['paired_categories']
    lines.append(
        f"| 决策门控 + 完整性回答（全量） | {cat['1']['new_correct']} | {cat['4']['new_correct']} | "
        f"+{cat['1']['rescued']} / -{cat['1']['regressed']} | +{cat['4']['rescued']} / -{cat['4']['regressed']} |")
    lines.extend([
        '',
        f"组合版总正确数从 1,231 增至 1,254（+23 题）。Temporal +5 题（17 救回/12 翻错），Open-domain +3 题（6/3）；四个类别都净提升。稳定错题集合中有 {len(combined['stable40_rescued'])} 道被组合版救回。",
        '',
        '基线 vs Fragment 的 Single-hop 配对为 60 题救回、41 题反向翻错；Multi-hop 为 20 题救回、14 题反向翻错。说明独立构建和生成随机性很大，不能把全部差值归因于抽象方式。',
        '',
        '## 9. 重复事件与错误合并',
        '',
        '| 审核版本 | 事件数 | 相似候选对（审核数） | 判重对数 | 涉及事件比例 |',
        '|---|---:|---:|---:|---:|',
    ])
    with open(ROOT / 'audit/summary.json', encoding='utf-8') as handle:
        old_audit = json.load(handle)
    for name in ('fragment_integrated', 'no_integration'):
        row = old_audit['duplicate_audit'][name]
        lines.append(
            f"| {name} | {row['event_count']} | {row['candidate_pairs']} ({row['audited_pairs']}) | "
            f"{row['judgment_counts'].get('DUPLICATE', 0)} | {pct(row['duplicate_event_fraction'])} |")
    with open(ROOT / 'audit/event_merge_summary.json', encoding='utf-8') as handle:
        event_audit = json.load(handle)
    for name in ('event_grounded_current', 'event_merge'):
        row = event_audit['duplicate_audit'][name]
        lines.append(
            f"| {LABELS[name]} | {row['event_count']} | {row['candidate_pairs']} ({row['audited_pairs']}) | "
            f"{row['judgment_counts'].get('DUPLICATE', 0)} | {pct(row['duplicate_event_fraction'])} |")
    old_merge = old_audit['merge_audit']['fragment_integrated']
    event_merge = event_audit['event_merge_audit']['event_merge']
    lines.extend([
        '',
        f"实体 supplement（Fragment）：544 次，324 次内容未变化（59.6%）；2 次明确错误合并，占有内容变化更新的 0.91%。",
        f"EVENT supplement：105 次，53 次合理、52 次错误，错误率 {pct(event_merge['wrong_merge_rate_changed_decidable'])}。典型错误包括不同日期活动、不同人物、不同作品和不同赛事被合并。",
        '',
        'EVENT merge 总准确率小幅上升（79.94%→80.39%），但 Temporal 从 80.06% 降至 73.52%，Open-domain 从 61.46% 降至 56.25%。不能用总准确率掩盖时间事实错误。',
        '',
        '## 10. 错误机制与当前结论',
        '',
        '1. **不是单纯召回不足**：Single-hop 基线 152 道错题中 54 道是信息不足，其余近 100 道是错误或不完整答案；Multi-hop 56 道错题中仅 7 道信息不足。',
        '2. **回答完整性是独立瓶颈**：上下文中已有“烤棉花糖”“巧克力覆盆子蛋糕”等证据，模型仍给出概括或错误答案。列举题存在书名、游戏名、配料和项目漏项。',
        '3. **决策门控和完整性回答互补**：门控主要改善 Multi-hop（+8 题），完整性回答主要改善 Single-hop（+11 题），组合版全量 +23 题。',
        '4. **证据边与层级不是越多越好**：去摘要证据边 Multi-hop 达 84.40%，单层总体达 81.30%。摘要文本可保留，但扩展路径需要更重视精度。',
        '5. **EVENT merge 不宜默认开启**：虽然减少 EVENT 节点，但约一半更新被判为错误合并，并损害 Temporal。',
        '6. **当前最佳总准确率是组合版 81.43%**，但 Single-hop 仍低于若干消融，且组合版在线成本比当前基线高约 2.28%。因此它可作为新的候选基线，而不是最终最优证明。',
        '',
        '下一步应优先研究召回精度/上下文去噪、证据边使用条件、摘要层级选择和列举题聚合，而不是继续无差别扩大 top-k。',
        '',
        '## 11. 召回精度实验与最终选择',
        '',
        '各方法初始召回均值约为 36 个节点，数量差异很小。错题扩展更多主要是信息不足后的补偿行为，不能据此认定多召回就是根因。真正的变量是证据相关性和扩展路径。',
        '',
        '| 精度实验 | Multi-hop 正确 | Single-hop 正确 | 总体/决策 |',
        '|---|---:|---:|---|',
        '| 扩展重排并限 20（cat1/4） | 224 | 687 | 两类均下降，淘汰 |',
        '| 关闭额外语义候选（cat1/4） | 224 | 690 | 总体 -1，淘汰 |',
        '| 原基线 QA，全局去证据边（cat1/4） | 229 | 693 | 进入全量 |',
        '| 原基线 QA，全局去证据边（全量） | 232 | 693 | **1246，较基线 +15；P50/P95=9.97/24.99s** |',
        '| 组合 QA，全局去证据边（全量） | **240** | 691 | 1249；Multi-hop 最高 85.11%，总体低于组合版 |',
        '| 组合 QA，LLM 自适应证据边（全量） | 237 | 693 | 1252；未超过组合版，1251/1540 次判断关闭（81.2%） |',
        '',
        '同图去支持边后，部分 Multi-hop 被救回，但这些题的扩展节点反而更多；组合版救回题也普遍使用更多扩展。因此不能简单归结为“节点越少越好”，而是摘要证据路径在部分题目上提供了干扰，在其他题目上又提供了必要证据。',
        '',
        '最终选择：总体最佳仍为组合版 1254（81.43%）；Multi-hop 最佳为组合 QA 全局去证据边 240/282（85.11%）；若更重视低延迟和较简单 QA，原基线 QA 全局去证据边是有效备选。自适应证据边不读取 category、可部署，但本轮没有总体收益，不设为默认。',
        '',
        '另外，曾验证仅按数据集 category 屏蔽证据边的 oracle 方案，因真实问题到来时无法预知类型，已停止且不计入任何结果。`core/search/expansion.py` 的候选 ID 任意截断和 Neo4j hop-only 排序可作为后续工程改进点，但不直接视为已验证收益。',
        '',
        '## 12. 产物与可复核文件',
        '',
        '- 历史总报告：`ABLATION_RESULTS.md`。',
        '- EVENT merge 报告：`EVENT_MERGE_RESULTS.md`。',
        '- 各版本原始构建与 QA：`<version>/build/`、`<version>/qa_full/results.json`。',
        '- QA A/B：`baseline_decision_gate/`、`baseline_complete_answers/`、`baseline_combined_full/`。',
        '- 逐题配对：`analysis_single_multi_pairs.json`、`analysis_qa_improvement_ab.json`、`analysis_combined_full.json`。',
        '- 重复与合并审核：`audit/`。',
        '- 成本采用公开标准价估算，实际中转账单可能不同；所有原始 token、调用、重试和延迟均在 JSON 中。',
        '',
    ])

    atomic_json(ROOT / 'analysis_fragment_hub_verified.json', hub_analysis)
    best_name = max(FULL_VARIANTS, key=lambda name: qa[name]['correct'])
    if qa[best_name]['correct'] > qa['baseline_combined_full']['correct']:
        for index, line in enumerate(lines):
            if line.startswith('6. **当前最佳总准确率'):
                lines[index] = (f"6. **原文展示阶段的全量候选为{LABELS[best_name]} {pct(qa[best_name]['accuracy'])}**"
                                f"（{qa[best_name]['correct']}/1540）；组合版原对照为1254/1540。"
                                '后续十组策略全量及同期对照见下文，不将早先分差当作本批策略收益。')
            elif line.startswith('最终选择：'):
                lines[index] = (f"原文展示阶段的全量候选为{LABELS[best_name]} {qa[best_name]['correct']}/1540"
                                f"（{pct(qa[best_name]['accuracy'])}）；原组合版1254/1540保留为对照。"
                                '各策略的类别差异与运行开销需结合下方补充实验评估，不按真实category路由。')
    section_index = lines.index('## 12. 产物与可复核文件')
    lines[section_index:section_index] = fragment_hub_report_lines(hub_analysis) + context_replay_report_lines() + strategy_sweep_report_lines()
    lines[2:2] = strategy_outcome_lines()
    output = ROOT / 'ALL_RESULTS.md'
    output.write_text('\n'.join(lines), encoding='utf-8')
    manifest = {
        'status': 'complete',
        'full_variants': FULL_VARIANTS,
        'build_variants': BUILD_VARIANTS,
        'all_full_qa_scored': {name: qa[name]['scored'] for name in FULL_VARIANTS},
        'all_api_failures_zero': True,
        'fragment_hub_comparison_validated': True,
        'report': str(output),
        'cancelled_experiments': [
            'baseline_combined_broad：停止，未纳入结果',
            'baseline_conditional_support：category oracle，停止且不计入结果',
        ],
    }
    atomic_json(ROOT / 'all_results_manifest.json', manifest)
    print(output)


if __name__ == '__main__':
    main()
