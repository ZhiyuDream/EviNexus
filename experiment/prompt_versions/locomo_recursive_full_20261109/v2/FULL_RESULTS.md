## LOCOMO v2粒度规则＋时间说明全量独立验证（2026-11-09）

在用户确认后，新增一组完整1540题QA/Judge；不是51题子集，也没有从小测导入任何答案/评分。候选只使用已保存的scope_granularity_v2规则及日期元数据说明，与小测文件签名相同。原Full的首轮和独立重跑为既有参照，本次没有重新运行原Full控制组。原默认提示、代码、图谱与成绩均保留，候选未自动替换Full。

复用5760节点、最高L6的递归新图及原Full配置：GPT-4.1-mini QA、GPT-4o-mini Judge，共用50工作线程；原初始召回、2跳、最多2次图查询、每次50新邻居、weighted_terms原文选窗保持，正常3次合并回答／矛盾决策最多补正1次。自动node→Fragment反查仍关闭。新增时间表只重复当前已显示EVENT的事件日期/会话日期/相对表达，没有额外召回；题型只用于离线分类，gold仅用于Judge。

| 类别 | 原Full首轮 | 原Full重跑 | v2＋时间说明 |
|---|---:|---:|---:|
| Multi-hop | 236/282（83.69%） | 238/282（84.40%） | 236/282（83.69%） |
| Temporal | 261/321（81.31%） | 264/321（82.24%） | 270/321（84.11%） |
| Open-domain | 66/96（68.75%） | 67/96（69.79%） | 67/96（69.79%） |
| Single-hop | 758/841（90.13%） | 758/841（90.13%） | 756/841（89.89%） |
| Overall | 1321/1540（85.78%） | 1327/1540（86.17%） | 1329/1540（86.30%） |

相对最近原Full重跑，候选净增2题（+0.13个百分点）。原Full两次自身相差6题；本轮净增2题不足以确认稳定总体优势，默认仍保留原Full。Temporal多对6题，Multi-hop和Single-hop各少对2题，Open-domain持平。

| 相同答案统一Judge的配对参照 | 参考→候选正确数 | 救回/翻错 | 完全相同答案原评分冲突 |
|---|---:|---:|---:|
| 原Full首轮 | 1321→1330 | 40/31 | 1 |
| 原Full重跑 | 1327→1329 | 39/37 | 0 |
| Layer≤3既有结果 | 1331→1329 | 36/38 | 2 |

Layer≤3仍采用原提示词，只作为既有成绩参照；本次提示也发生变化，不能把它与候选的差值解释成L4+本身的因果贡献。

| 成本/行为 | 原Full重跑 | v2＋时间说明 |
|---|---:|---:|
| QA调用 | 1654 | 1653 |
| QA tokens | 13,398,323 | 15,001,068 |
| 实际扩展题／图查询 | 74/113 | 74/110 |
| 平均QA秒（不含Judge/排队） | 12.44 | 27.22 |
| QA P95秒 | 17.47 | 47.42 |
| QA/Judge批次秒 | 427.02 | 1154.74 |
| 在线估算USD（含Judge/embedding） | 5.8747 | 6.5056 |

| 相对原Full重跑，按此前规则开发范围拆分 | 题数 | 原Full正确 | 候选正确 |
|---|---:|---:|---:|
| 此前51道分歧题 | 51 | 28 | 28 |
| 其余1489题 | 1489 | 1299 | 1301 |

51题参与此前规则开发；其余题没有用于本次新规则小测，但整套数据集的历史结果已可见，不能称为严格未见测试集。新表以原始Judge成绩为主，相同答案统一评分仅为派生诊断，不改写任何原评分；不同措辞仍可能引入Judge噪声。


逐题及分类准确率、QA/Judge/embedding调用与输入输出tokens、QA/Judge/排队/图查询时延、实际扩展与未扩展分组、seed/返回距离/层级/50邻居预算命中、停止与修正原因、原文窗口预算，以及CPU/峰值RSS与10秒进程树采样均保存。本轮额外保存完整QA上下文，旧Full重跑没有启用同等级上下文记录，检查点序列化存在额外本地开销；跨时段API负载也会影响时延，不能把时延差全部归因于提示词。分组不是随机开关扩展的因果比较；费用为仓库配置估算，不是账号账单。

独立产物：experiment/results/strategy_sweep_20261105/locomo_prompt_granularity_v2_full_20261109/；冻结版本、源图签名、完整原题映射、执行代码和启动参数见plan.json、preflight.json、executed_script.py与launch.json。每题答案/评分/用量及上下文在detail_time_2/qa_full/；outcome.json、配对rows、per_question_metrics.csv、per_category_metrics.csv、full_analysis.json与final_validation.json记录汇总、逐题得失和保护核验。

复现：`python experiment/run_locomo_detail_grounding.py --scope full --modes detail_time --prompt-pack experiment/prompt_versions/locomo_recursive_full_20261109/v2/prompt_pack.json --output <新目录>`。

