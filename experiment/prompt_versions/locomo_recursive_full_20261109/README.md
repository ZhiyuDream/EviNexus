# LOCOMO Full 与候选提示词版本

原 Full 保持原样。候选提示只通过实验入口在该进程里加载，不写回 `core/search/`，不覆盖旧答案、评分或源图。

- `baseline/`：原 Full 的代码、全部 QA 提示文件、实际 QA 配置、原实验计划及源图/旧成绩签名。89 个文件保留逐字副本；其中实验入口自身可以继续迭代，生产代码和原提示文件运行前逐项核验。
- `v1/detail.txt`：要求具体事实有匹配证据，缺失时沿支持关系查低层。
- `v1/time.txt`：区分事件日期、会话日期和相对表达，避免重复换算。
- `v1/prompt_pack.json`：以上已实测版本的文件及 SHA256。51 道事后分歧题的原 Full/细节/时间/组合为 25/24/26/25；不据此替换 Full。
- `v2/granularity.txt`：候选规则，区分宽泛规律与某次事件的具体属性；问题范围有歧义时先查对应上下文。保留 v1 的独立日期规则，没有改写题目或使用题型标签、参考答案。
- `v2/prompt_pack.json`：第二版候选的文件及 SHA256。新对照/粒度规则/粒度＋时间规则为 26/29/31（各 51 题，按现有 Judge）；结果见下方独立目录。

每版规则单独保存。修改规则须新建版本及新的结果目录；已有版本、计划和结果不覆盖。`prompt_pack.json` 中任一规则、基线副本或实际 Full 代码/提示文件与签名不一致，实验入口会停止。

复现实验（使用一个尚不存在计划文件的新目录）：

```bash
TMPDIR=/data/users/zzy/.tmp PYTHONHASHSEED=0 \
  /data/users/zzy/.tmp/hamem-venv/bin/python experiment/run_locomo_detail_grounding.py \
  --prompt-pack experiment/prompt_versions/locomo_recursive_full_20261109/v2/prompt_pack.json \
  --modes control detail detail_time \
  --output experiment/results/strategy_sweep_20261105/<新的实验名>
```

`control` 使用原 Full 提示；`detail` 使用该版本的细节/粒度规则；`time` 使用日期规则；`detail_time` 为两者组合。省略 `--prompt-pack` 时也从已保存的 v1 文件加载并校验。默认最多两次原有图查询，真实执行扩展，不增加自动原文反查或额外决策调用。

结果分别保存于：

- v1：`experiment/results/strategy_sweep_20261105/locomo_detail_grounding_targeted_20261109/`。
- v2：`experiment/results/strategy_sweep_20261105/locomo_prompt_granularity_v2_20261109/`。

这些都是固定 51 道历史分歧题的诊断，不能当作全量正确率。规则也来自此前错题分析，存在对子集的适配风险。判断是否替换 Full，需要在完整原题集上独立运行，并检查相同答案评分、逐题回退、调用次数、tokens 和时延；有提升后再讨论切换。当前尚无全量稳定提升证明，原 Full 默认配置继续保持。v2 组合组对绘画材料仍只给出宽泛描述却被 Judge 判对，说明同答案共享评分也不能消除不同改写的评分噪声。

原 Full 的首轮结果为 1321/1540，独立重跑为 1327/1540；两份原始结果均按签名保护。新实验不导入旧答案或旧评分。

## v2＋时间说明全量验证

1540题独立QA/Judge完成，1329/1540（86.30%）；参照既有两次原Full1321/1327，本次没有重新跑原Full控制组。原Full默认提示保持，候选未自动切换。分类、逐题配对与成本见v2/FULL_RESULTS.md；完整产物experiment/results/strategy_sweep_20261105/locomo_prompt_granularity_v2_full_20261109/。

## DeepSeek V4 no-thinking验证

同一批递归新图及v2＋时间说明，Flash1274/1540（82.73%）、Pro1283/1540（83.31%）；各50并行、原始提示文件不变。全部有效QA返回均验证disabled，reasoning内容和tokens均为0；QA输入/输出、模型调用与检索轨迹完整保存。两者低于GPT-4.1-mini同图同提示参照1329/1540（86.30%）。详情v2/DEEPSEEK_NO_THINKING_RESULTS.md；原Full与既有结果继续保留。

## v2层级与全部抽象关联边消融

GPT-4.1-mini，同图同v2＋时间说明：本轮独立Full1338/1540（86.88%），Layer≤3为1334（86.62%），去Layer3+为1337（86.82%），保留全部抽象并移除全部入/出关联边为1336（86.75%）。三组各1540题，另补一组Full，旧Full1329保留。所有实验均为QA视图，源图和默认提示不变；全部关联边消融不同于旧CONTAINS-only开关。详情v2/ABSTRACTION_ABLATIONS.md。
