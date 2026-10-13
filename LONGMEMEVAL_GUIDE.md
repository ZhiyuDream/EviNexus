# LongMemEval 评测交接文档

> 本文档交接 LongMemEval（LME）评测任务的现状、已修复的 bug、推荐跑法与并行注意事项。
> 前置背景见 `EXPERIMENT_LOG.md`（LOCOMO 全部实验记录，H 版本全量 79.61%）。
> 代码已 commit 到 main（本地，未 push）。

## 任务目标

- 用 H 版本（两步法 absolute_time + session 交叉渲染）跑 LongMemEval_s
- 数据集：`/data/users/zzy/RUC/datasets/longmemeval/longmemeval_s`（500 题，JSON 数组）
- 只跑 4 类：**temporal-reasoning(133) / multi-session(133) / knowledge-update(78) / single-session-preference(30)**，共 374 题
- **验收标准：temporal-reasoning 准确率 ≥ 60.1%**
- 问题类型分布：multi-session 133 / temporal-reasoning 133 / knowledge-update 78 / single-session-user 70 / single-session-assistant 56 / single-session-preference 30

## 跑法（一句话）

```bash
cd /data/users/zzy/RUC/HAmem && set -a && . ./.env && set +a
export FRAGMENT_MAX_LENGTH=30000   # 关键提速参数，见下
/data/users/zzy/.tmp/hamem-venv/bin/python -u experiment/run_longmemeval.py \
  --types temporal-reasoning --build-parallel 16 --qa-parallel 4
```

- 脚本：`experiment/run_longmemeval.py`（自包含：加载→构建→QA→judge→汇总 JSON）
- venv：`/data/users/zzy/.tmp/hamem-venv/bin/python`
- 结果：`experiment/results/lme_eval_<ts>.json`（含每题 question_id/answer/judge/耗时）
- 断点续跑：已构建的 namespace 自动跳过；`--skip-build` / `--skip-qa` 可单独跑两阶段
- 每题独立 namespace `lme_<question_id>`，Neo4j 内互不干扰

## 关键参数：FRAGMENT_MAX_LENGTH=30000

- 默认 6000 字符 ≈ 1500 tokens，LME 单 session 平均 7000 字符 → 每 session 被切 2-6 刀
- 实测（题 e47becba，54 sessions）：默认阈值 **470+ fragment / 100+ 分钟**；30000 字符 **~230 fragment / 40-50 分钟**（2-3 倍提速）
- LLM 切分机制不变（保留语义边界），只是窗口变大；fragment ≈ 7-10k tokens，远未触顶 gpt-4.1-mini 128k
- 该参数走环境变量（config.py 已支持），**不改代码**

## 本次已修复的 bug（均已 commit，按时间序）

| commit | 修复 | 触发场景 |
|---|---|---|
| `bc697ba` | OpenBLAS 单线程（test_qa.py numpy 导入前 setdefault） | 高并发 QA native 崩溃（segfault/double free） |
| `1d152ab` | 关系类型 sanitize（"IS A TYPE OF"→`IS_A_TYPE_OF`） | LME 开放式对话抽出带空格关系类型 → Cypher 语法错误构建失败 |
| `5bed583` | **根因**：Layer2 prompt 实体列表从全量累积改为"召回top10+本fragment新建" | 构建越到后期 prompt 越膨胀（500+ 实体），API 变慢变贵。原实现违背"逐层向量召回"设计 |
| `59d4f70` | LLM 调用补 3 次指数退避重试（embedding 本来就有） | 高并发超时时静默丢抽取（上层拿到空 JSON 提取 0 节点） |

注意：以上修复对 LOCOMO 行为无影响（LOCOMO 未触发这些路径），可放心沿用 H 版本全部结论。

## 并行注意事项（踩坑记录，重要）

1. **构建多进程并行：推荐 16，不要超过**。实测 50 并行 27 分钟触发 141 次中转超时（embedding 有重试兜住、LLM 重试是后来才加的）；16 并行无明显超时。LOCOMO 时 10 并行无压力是因为单题对话小、API 压力低。
2. **QA 多进程并行：会 native 崩溃**（double free / segfault），多进程同时加载 numpy/faiss 共享库时 OpenBLAS 线程竞争。安全做法：QA 用单进程 `-p 20` 内部线程并行（10 个 conv 验证稳定）。脚本默认 `--qa-parallel 4` 是多进程，**建议改 2 或 1**（LME 每题只 1 问，QA 总共 374 次调用，串行 1-2 小时而已，瓶颈在构建）。
3. **重启前必须清半成品**：worker 被杀会留下部分构建的 namespace，而断点判断是 `节点数>5` → 半成品会被误判"已构建"而跳过，QA 将基于残缺图谱（准确率必低）。清理方法：
   ```bash
   # Neo4j: MATCH (n) WHERE n.namespace STARTS WITH 'lme_' DETACH DELETE n
   # cache: rm -rf cache/lme_*
   ```
4. **worker 假死诊断**：日志文件 `stat -c %y` 超过 5 分钟无更新 = 卡 API。`ps` 状态 S + do_poll = 等网络，多半是中转限流，先降并行观察，别急着杀。
5. 构建单题 40-60 分钟（30000 阈值），133 题 16 并行 ≈ **6-8 小时**；374 题全量 ≈ 18-24 小时。建议分批跑（一个类型一批），每批结束看结果 JSON。

## 成本预估（gpt-4.1-mini + gpt-4o-mini judge，走 yibuapi 中转）

- 单题构建 ~30-50 万 tokens（30000 阈值下），QA+judge ~1 万
- 374 题 ≈ **1.5-2 亿 tokens**。账号余额请先确认充足。

## 当前状态（交接时点）

- 所有后台任务已停止，Neo4j/cache 中 LME 数据**已清空**，接手人从干净状态开始
- LOCOMO 全量结果不受影响（locomo_conv_* namespace 完整保留）
- git 本地 main 最新 commit：`59d4f70`（未 push，push 时网络对 GitHub 时断时续，多试几次或挂代理）

## 结果分析方法

```bash
# 汇总某次结果 JSON
python3 - <<'EOF'
import json, sys
from collections import defaultdict
d = json.load(open(sys.argv[1]))
by_type = defaultdict(lambda: [0,0])
for r in d["results"]:
    if r.get("evaluation"):
        t = r.get("question_type","?")
        by_type[t][1] += 1
        by_type[t][0] += r["evaluation"]["label"]=="CORRECT"
for t,(c,n) in sorted(by_type.items()):
    print(f"{t}: {c}/{n} = {c/n:.2%}")
EOF experiment/results/lme_eval_xxx.json
```

## 附：H 版本 QA 流程要点（供排查问题时参考）

纯向量多路召回（layer0×2/layer1×10/layer2×20/layer3×5，不带图扩展）→ LLM 决策（选 module + 从召回节点/语义候选 top40 中选 ≤10 个 expansion seed）→ 试答 → Insufficient 则沿 seed 2 跳图扩展重答。时间渲染 `time: <abs>, session: <conv_time>, relative: <rel>` 三字段并列。
