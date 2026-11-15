## LOCOMO DeepSeek V4 Flash／Pro关闭思考：v2＋时间说明全量（2026-11-09）

按用户要求，精确调用deepseek-v4-flash和deepseek-v4-pro，各独立回答/评分1540题。Flash→Pro依次运行，每组QA/Judge共用50工作线程；GPT-4o-mini Judge和text-embedding-3-small保持。复用同一批5760节点、最高L6的递归新图，离线构建仍是GPT-4.1-mini，本轮只换QA模型，不重建图。使用已冻结的v2粒度规则＋独立日期说明，与GPT-4.1-mini候选1329/1540的文件签名相同。

两种DS模型显式设置thinking.type=disabled，max_tokens=8192，不发送reasoning_effort；该覆盖仅作用于精确QA模型，Judge保持普通请求。先分别用非基准题探针验证模型标识、disabled及reasoning统计，再全量运行；所有正式返回再次核对精确模型标识/请求模式，思考内容和reasoning tokens均为0。参数依据[DeepSeek官方思考模式说明](https://api-docs.deepseek.com/guides/thinking_mode/)；实际请求及返回记录model_probe.json和每模型final_validation.json。

原始初始召回、2跳/最多2次图查询、每次50新邻居、合并回答/最多1次矛盾修正、weighted_terms选窗和8000-token原文预算保持。自动node→Fragment反查仍关闭，实际扩展原文统一选窗；没有题型路由、gold输入、旧答案/评分导入或按题挑选模型。原Full及GPT候选结果均保留，默认未切换。

| 类别 | GPT-4.1-mini v2＋时间（既有参照） | V4 Flash no thinking | V4 Pro no thinking |
|---|---:|---:|---:|
| Multi-hop | 236/282（83.69%） | 226/282（80.14%） | 231/282（81.91%） |
| Temporal | 270/321（84.11%） | 261/321（81.31%） | 261/321（81.31%） |
| Open-domain | 67/96（69.79%） | 50/96（52.08%） | 55/96（57.29%） |
| Single-hop | 756/841（89.89%） | 737/841（87.63%） | 736/841（87.51%） |
| Overall | 1329/1540（86.30%） | 1274/1540（82.73%） | 1283/1540（83.31%） |

| 指标 | GPT-4.1-mini v2＋时间 | V4 Flash no thinking | V4 Pro no thinking |
|---|---:|---:|---:|
| QA调用 | 1653 | 2093 | 2080 |
| QA输入tokens | 14,664,316 | 21,851,466 | 21,286,504 |
| QA输出tokens | 336,752 | 414,243 | 484,299 |
| QA总tokens | 15,001,068 | 22,265,709 | 21,770,803 |
| 实际扩展题／图查询 | 74/110 | 324/516 | 323/526 |
| QA均值秒（不含Judge/排队） | 27.22 | 15.25 | 17.21 |
| QA P95秒 | 47.42 | 30.09 | 35.19 |
| QA/Judge批次秒 | 1154.74 | 514.77 | 623.60 |

| 相同答案统一Judge配对（参考→候选） | 正确数 | 救回/翻错 | 完全相同答案原评分冲突 |
|---|---:|---:|---:|
| GPT v2→Flash | 1329→1274 | 48/103 | 2 |
| GPT v2→Pro | 1329→1284 | 61/106 | 3 |
| Flash→Pro | 1274→1285 | 71/60 | 2 |

两组均保留完整逐题tokens/调用/时延、检索轨迹/seed/距离/层级、原文窗口统计、答案/简短理由及prompt SHA；本轮关闭完整replay上下文副本，减少逐题检查点序列化开销，两种DS模型记录方式相同。GPT候选1329那轮启用了完整上下文记录，跨模型时延差不全是模型速度；顺序运行仍有跨时段中转负载差异。实际扩展/未扩展条件统计在每模型conditional_metrics.json，分组不是随机开关扩展的因果比较。

DeepSeek QA单价没有写入仓库PRICES，QA与总费用均记未知，不能把未定价模型当作免费。已知GPT-4o-mini Judge与embedding配置价组件分别记录；官方直连价格不能代替用户中转账单。两次非基准探针共98个返回tokens，另行保留，不混入3080条正式成绩。

Flash：正式QA 2093次均记录disabled；reasoning_content计数0、reasoning tokens 0；LLM重试0次、最终失败0次；已知Judge/embedding组件估算$0.10067451，DS QA费用未知。
Pro：正式QA 2080次均记录disabled；reasoning_content计数0、reasoning tokens 0；LLM重试3次、最终失败0次；已知Judge/embedding组件估算$0.10022871，DS QA费用未知。

Pro组额外3次请求为1次APIConnectionError与2次APITimeoutError，随后均成功；这些未返回usage的尝试成本未知，返回usage与全部已评分题的账本已核对。两组3080道题最终均有答案和评分、错误项0。汇总曾因配置函数重复初始化而中断，修复后仅重新执行离线核验/派生汇总，QA重跑及新增模型调用均为0；原脚本、失败状态和恢复说明另存summary_recovery.json等文件。

此前2026-11-08的V4思考版使用4383节点旧图与原提示，本轮使用5760节点递归图和v2提示；两批差值不能解释为单独关闭思考的效果。上述GPT v2参照为同图同提示的既有结果，本次没有新跑GPT控制组。原始评分不改写；相同答案统一评分只是派生对照，不同措辞仍有Judge噪声。

产物：experiment/results/strategy_sweep_20261105/locomo_v4_nothinking_v2_20261109/保存目录/模式探针、顺序调度、汇总和Flash/Pro逐题配对；每模型独立目录locomo_v4_flash_nothinking_v2_20261109/、locomo_v4_pro_nothinking_v2_20261109/保存完整1540条答案/评分、CSV、用量/请求重试/模型元数据、CPU/RSS/10秒采样、冻结代码/提示/源图签名和最终核验。

复现：`python experiment/run_locomo_detail_grounding.py --scope full --modes detail_time --prompt-pack experiment/prompt_versions/locomo_recursive_full_20261109/v2/prompt_pack.json --qa-model deepseek-v4-flash --capture-context false --output <新目录>`；Pro仅将qa-model换成deepseek-v4-pro。

