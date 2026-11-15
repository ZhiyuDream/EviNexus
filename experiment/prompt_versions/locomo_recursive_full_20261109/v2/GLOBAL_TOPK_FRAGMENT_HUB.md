## 禁止 Fragment 中间跳下的初始召回 TopK 扫描（2026-11-10）

五组均复用同一 5760 节点、最高 L6 的递归图及 v2＋时间说明提示。初始召回为所有可见层共同竞争的全局向量 TopK；后续每一轮图扩展都禁止把 Fragment 作为中间节点，但允许 Fragment 作为任意跳的终点。QA 为 GPT-4.1-mini，Judge 为 GPT-4o-mini，各 1540 题、共享 50 线程；不重新构建记忆，不使用题型路由或 gold。

| 初始召回 | Overall /1540 | Multi-hop /282 | Temporal /321 | Open-domain /96 | Single-hop /841 |
|---|---:|---:|---:|---:|---:|
| Top10＋禁止 Fragment 中间跳 | 1289/1540（83.70%） | 230/282（81.56%） | 265/321（82.55%） | 64/96（66.67%） | 730/841（86.80%） |
| Top20＋禁止 Fragment 中间跳 | 1304/1540（84.68%） | 225/282（79.79%） | 268/321（83.49%） | 69/96（71.88%） | 742/841（88.23%） |
| Top30＋禁止 Fragment 中间跳 | 1320/1540（85.71%） | 236/282（83.69%） | 272/321（84.74%） | 66/96（68.75%） | 746/841（88.70%） |
| Top40＋禁止 Fragment 中间跳 | 1333/1540（86.56%） | 238/282（84.40%） | 275/321（85.67%） | 68/96（70.83%） | 752/841（89.42%） |
| Top80＋禁止 Fragment 中间跳 | 1339/1540（86.95%） | 243/282（86.17%） | 272/321（84.74%） | 67/96（69.79%） | 757/841（90.01%） |

Overall 随 TopK 增大单调上升，但增幅逐步缩小。Top80 相对 Top10、Top20、Top30、Top40 分别多答对 50、35、19、6 题；各题型不是全部单调，尤其 Multi-hop 的 Top20 低于 Top10，Open-domain 也有波动。每组均为独立生成和 Judge，小差值不能直接解释为稳定因果收益。

| 成本/行为 | Top10 | Top20 | Top30 | Top40 | Top80 |
|---|---:|---:|---:|---:|---:|
| QA 调用 | 1712 | 1680 | 1659 | 1679 | 1627 |
| QA tokens | 12,958,259 | 13,626,143 | 14,217,473 | 15,236,584 | 20,442,576 |
| 实际扩展题／图查询 | 130/186 | 97/148 | 85/126 | 74/111 | 65/96 |

Top40 用量包含已逐项核对的中断前未评分尝试；其余各组 provider usage 均与逐题记录完全对账。较小的初始召回触发了更多后续扩展，但整体准确率仍较低。Top80 相对 Top40 的 QA tokens 增加约 34.17%，Overall 提高 6 题（0.39 个百分点），表现出明显的边际收益递减。

与此前不禁止 Fragment 中间跳的统一召回结果相比：Top20 为 1298→1304（+6 题），Top30 为 1323→1320（-3 题），Top40 为 1331→1333（+2 题）；此前没有 Top10 全量对照。因此，禁止 Fragment 中间跳本身并未在各 TopK 上表现出一致增益。既有分层 Full 对照为 1338/1540（86.88%）；Top80 严格组为 1339/1540（86.95%），仅高 1 题，且召回组织不同，不能据此认定 Top80 稳定优于分层 Full。相对分层 Full，Top80 的分类净变化为 Multi-hop +10、Temporal -1、Open-domain -2、Single-hop -6；相同答案统一 Judge 后 Overall 为 1338→1340，分类为 233→243、273→273、69→67、763→757，原始成绩仍作为主结果保留。

五组均为 1540/1540 有效评分、最终错误项 0，初始 TopK、每轮扩展过滤、逐题 usage、分类与原题位置均已离线核验，源 cache、Neo4j 图和旧结果保持不变。预检与分析不调用 QA/Judge；召回/视图边界测试通过。

原始产物位于 `experiment/results/strategy_sweep_20261105/`：

- `locomo_v2_global_top10_no_fragment_hub_strict_20261110/`
- `locomo_v2_global_top20_no_fragment_hub_strict_20261110/`
- `locomo_v2_global_top30_no_fragment_hub_strict_20261110/`
- `locomo_v2_global_top40_no_fragment_hub_strict_20261110/`
- `locomo_v2_global_top80_no_fragment_hub_strict_20261110/`

每个目录均保存 `plan.json`、`outcome.json`、`global_recall_analysis.json`、`final_validation.json`、逐题结果及召回/视图审计。Top80 的逐会话检查点合并为 `results_conversations.jsonl`，五组配对明细合并为 `paired_rows.jsonl`，每条记录保留原路径和 SHA256。默认策略未修改。
