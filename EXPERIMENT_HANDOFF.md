# HAmem 实验接手指南：脚本、修改位置与复现方法

更新于 **2026-11-10**。面向接着做实验的 code agent；先看本文，再按链接查代码。本文是操作索引，详细历史仍在 [LONGMEMEVAL_GUIDE.md](LONGMEMEVAL_GUIDE.md) 和 [ALL_RESULTS.md](experiment/results/locomo_ablations/ALL_RESULTS.md)。

**当前任务背景：** 用户怀疑分层召回配额引入弱相关高层摘要。Top20/30/40 已完成全量对照：Top40 为1331/1540（86.43%），高于Top30的1323但仍低于Full1338。当前以Top40为固定初始召回，依次补做去L3+抽象、去抽象全部关联边和Fragment hub三组QA-only消融；复用原图，不重新构建。

## 1. 先确认环境和实验身份

| 项目 | 当前值 |
|---|---|
| 工作目录 | `/data/users/zzy/RUC/HAmem` |
| Python | `/data/users/zzy/.tmp/hamem-venv/bin/python`；裸 `python` 可能不存在 |
| 凭据文件 | `/data/users/zzy/RUC/.env`；不要打印密钥或整份文件 |
| LOCOMO 数据 | `locomo/data/locomo10.json`；10会话，排除category 5，共1540题 |
| LOCOMO 分类 | Multi-hop 282 / Temporal 321 / Open-domain 96 / Single-hop 841 |
| 最近一批实验目录 | `experiment/results/strategy_sweep_20261105/`；目录名是历史命名，里面有11月9日新实验 |
| 当前 LOCOMO Neo4j | `neo4j://localhost:7687` |
| 当前图 namespace | `locomo_recursive_patterns_t30_20261109_0` 至 `_9` |
| 当前源cache | `experiment/results/strategy_sweep_20261105/locomo_recursive_patterns_threshold30_20261109/cache/` |
| 当前提示词包 | `experiment/prompt_versions/locomo_recursive_full_20261109/v2/prompt_pack.json` |
| QA / Judge | GPT-4.1-mini / GPT-4o-mini；当前入口使用共享50线程完成QA与评分 |

当前新递归图共 **5760节点，最高L6**：L0/1/2/3/4/5/6分别为272/975/2532/1575/317/71/18。不要误用旧的 `locomo_ab_event_current` 图，也不要把 LongMemEval 的大图计数当成这批图。

所有路径和参数以本地文件为准；不少有效脚本尚未被Git跟踪。用户明确接受本地能运行，不要求先commit/push。不要用 `git clean` 或重置工作区“清理”这些产物。

先读父目录约束：[`../AGENTS.md`](../AGENTS.md)。临时文件只能放 `/data/users/zzy/.tmp/` 或 `/data/users/zzy/RUC/.tmp/`，**禁止写 `/tmp`**；日志、结果、报告保留在项目内。

```bash
cd /data/users/zzy/RUC/HAmem
export TMPDIR=/data/users/zzy/.tmp
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
HAMEM_PY=/data/users/zzy/.tmp/hamem-venv/bin/python
HAMEM_RESULTS=experiment/results/strategy_sweep_20261105
```

下文命令默认先执行上述设置。LOCOMO实验入口会自动读取父目录 `.env`。自己写入口时，必须先加载环境，再导入 `Config`；其dataclass默认值在导入时绑定，导入后改环境可能不生效。

## 2. 当前对照成绩，避免混用版本

以下全部使用上面的5760节点新图、**v2粒度规则＋时间说明**，各1540题。Full是本系列使用的对照，**不表示已经把v2写回生产默认提示词**。

| 方案 | 正确数 / 1540 | Multi-hop正确数 / 282 | 结果目录简称 |
|---|---:|---:|---|
| 最新独立Full对照 | 1338（86.88%） | 233 | `locomo_v2_full_control_20261109` |
| 只保留L3及以下 | 1334（86.62%） | 239 | `locomo_v2_layer3_only_20261109` |
| 去全部抽象，即去L3+ | 1337（86.82%） | 237 | `locomo_v2_without_abstraction_20261109` |
| 保留抽象文本，去全部抽象关联边 | 1336（86.75%） | 237 | `locomo_v2_without_abstraction_edges_20261109` |
| 跨层统一Top20 | 1298（84.29%） | 227 | `locomo_v2_global_top20_20261109` |
| 跨层统一Top30 | 1323（85.91%） | 233 | `locomo_v2_global_top30_20261110` |
| 跨层统一Top40 | 1331（86.43%） | 240 | `locomo_v2_global_top40_20261110` |

这些目录均在 `$HAMEM_RESULTS/` 下；原始完整结果统一位于 `<目录>/detail_time_2/qa_full/results.json`。

同提示的更早一次Full是1329/1540，保存在 `locomo_prompt_granularity_v2_full_20261109`；更早原提示Full的1321、1327也保留。不要挑不同版本成绩拼成一组消融。Full1338与Layer≤3的Multi-hop原始差6题，其中2题是**完全相同答案被Judge判出相反结果**；几题差距需要考虑生成和评分波动。

Top20的QA token为13,891,794，Full为14,914,332，仅省6.86%；QA调用1702 vs 1645，扩展题103 vs 74。它同时把平均初始节点数39.00降到20：实体10→1.66、Fragment1.31→0.25。不能只凭这轮认定“取消配额无效”或“分层配额必然有益”。

详细报告：

- [层级与全部关联边消融](experiment/prompt_versions/locomo_recursive_full_20261109/v2/ABSTRACTION_ABLATIONS.md)。
- [跨层Top20](experiment/prompt_versions/locomo_recursive_full_20261109/v2/GLOBAL_TOP20_RESULTS.md)。
- [跨层Top30](experiment/prompt_versions/locomo_recursive_full_20261109/v2/GLOBAL_TOP30_RESULTS.md)。
- [跨层Top40](experiment/prompt_versions/locomo_recursive_full_20261109/v2/GLOBAL_TOP40_RESULTS.md)。
- [Full与L3的Multi-hop差题诊断](experiment/results/strategy_sweep_20261105/locomo_v2_abstractions_20261109/MULTIHOP_DIAGNOSIS.md)。
- [提示词版本登记](experiment/prompt_versions/locomo_recursive_full_20261109/README.md)。

## 3. 主要脚本：分别负责什么

| 文件 / 入口 | 作用与修改位置 |
|---|---|
| [`experiment/run_locomo_detail_grounding.py`](experiment/run_locomo_detail_grounding.py) | **当前LOCOMO优先入口**。选择全量/诊断子集、提示词包、模型、可见层消融、初始召回策略；复用正式QA/Judge、统计和图验证 |
| [`experiment/qa_recall_policy.py`](experiment/qa_recall_policy.py) | **新增召回策略改这里**。`global_node_recall()`做跨层向量排名；`apply_initial_recall_policy()`只在实验进程替换初始召回及预算处理 |
| [`experiment/preflight_locomo_recall_policy.py`](experiment/preflight_locomo_recall_policy.py) | 真cache逐节点打分核对排名，检查cache展示字段与Neo4j一致；没有模型调用。`--top-k`选择预算，默认20 |
| [`experiment/test_qa_recall_policy.py`](experiment/test_qa_recall_policy.py) | 无层保底、边向量挤占候选时扩大搜索、节点屏蔽、异常后恢复默认等5项边界测试 |
| [`experiment/analyze_locomo_global_recall.py`](experiment/analyze_locomo_global_recall.py) | 全量结果、1540条召回审计、预算、用量、源图/旧成绩保护核验；从plan读取K，检查实际视图路径，输出配对和条件统计 |
| [`experiment/qa_ablation_views.py`](experiment/qa_ablation_views.py) | `apply_qa_ablation()`：可见层屏蔽、保留文本但删除所有抽象入/出边；只作用于实验进程 |
| [`experiment/preflight_locomo_ablation_views.py`](experiment/preflight_locomo_ablation_views.py) | 10会话×5视图×4场景，共200次Neo4j查询与屏蔽图BFS核对，包含Fragment hub |
| [`experiment/test_qa_ablation_views.py`](experiment/test_qa_ablation_views.py) | 全部关联边屏蔽的5项边界测试 |
| [`experiment/run_locomo_fragment_access.py`](experiment/run_locomo_fragment_access.py) | 多批历史实验配置、源图冻结检查、通用统计；当前入口调用 `configure_recursive_layer_qa()` 选择新递归图 |
| [`experiment/run_locomo_ablation.py`](experiment/run_locomo_ablation.py) | 底层QA驱动；`qa()`、`VARIANTS`、`set_variant_environment()`。不要仅凭其旧variant名字判断当前源图 |
| [`experiment/test_qa.py`](experiment/test_qa.py) | 题目执行、共享线程池、Judge、逐题usage/时延/检查点。一般复用，不另写一套答题和评分循环 |
| [`experiment/analyze_locomo_ablation.py`](experiment/analyze_locomo_ablation.py) | 复用 `summarize_qa()`、`graph_depth_metrics()`、`export_graph_depth_metrics()`、`compare_with_shared_judge()` |
| [`experiment/render_all_locomo_results.py`](experiment/render_all_locomo_results.py) | 报告生成；当前Top20在 `global_initial_recall_report_lines()`，消融在 `v2_abstraction_ablations_report_lines()` |
| [`experiment/run_strategy_sweep.py`](experiment/run_strategy_sweep.py) | `refresh_markdown_reports()`更新两份总报告；不要为了新增实验随意重写其冻结身份 |

实际调用链：

```text
run_locomo_detail_grounding.main
  → configure_recursive_layer_qa / frozen / load_prompt_pack
  → apply_qa_ablation + apply_initial_recall_policy
  → run_locomo_ablation.qa → test_qa → QASystem.answer_question
  → QA + Judge + usage/trace
  → 分类汇总、配对、CSV、源图与旧结果复核
```

## 4. 可以直接复用的全量运行命令

**必须使用新的输出目录**；其父目录仍用 `$HAMEM_RESULTS`。入口根据 `--output` 的父目录寻找既有对照，任意换成别的父目录会导致引用路径失效。已有 `plan.json` 的目录会被拒绝，入口目前不是通用断点续跑器。

### 4.1 新跑一次当前分层Full

```bash
HAMEM_OUT="$HAMEM_RESULTS/locomo_v2_full_new_run_20261109"
"$HAMEM_PY" -u experiment/run_locomo_detail_grounding.py \
  --scope full --modes detail_time \
  --prompt-pack experiment/prompt_versions/locomo_recursive_full_20261109/v2/prompt_pack.json \
  --qa-model gpt-4.1-mini --capture-context false \
  --ablation none --initial-recall layered \
  --output "$HAMEM_OUT" > "${HAMEM_OUT}.log" 2>&1
```

### 4.2 跨层统一Top40：QA入口本身已经支持

先按第5节把预检和核验参数化，再运行；不要跑完才发现分析器还断言20。

```bash
HAMEM_OUT="$HAMEM_RESULTS/locomo_v2_global_top40_20261109"
"$HAMEM_PY" -u experiment/run_locomo_detail_grounding.py \
  --scope full --modes detail_time \
  --prompt-pack experiment/prompt_versions/locomo_recursive_full_20261109/v2/prompt_pack.json \
  --qa-model gpt-4.1-mini --capture-context false \
  --ablation none --initial-recall global --initial-top-k 40 \
  --output "$HAMEM_OUT" > "${HAMEM_OUT}.log" 2>&1
```

不要改成“先按各层配额召回，再从这些候选取40”；那仍受分层候选池限制。当前实现直接在可见全库节点中排名，包含Fragment。输出仍按layer分组展示，仅为沿用回答格式，不是分层选取。

### 4.3 层级 / 边消融

复用4.1的命令，每组使用新目录，并将 `--ablation` 改成下列一个值：

| 值 | 语义 |
|---|---|
| `layer3_only` | 屏蔽L4+，保留L0～L3 |
| `without_abstraction` | 屏蔽L3+，保留L0～L2 |
| `without_abstraction_edges` | 保留所有节点/文本/向量，删除所有L3+节点的入/出边，且正长度Neo4j路径不能经过L3+ |

这些都是 **QA可见视图消融**，离线构建保留。最后一组不等同于旧 `QA_DISABLE_ABSTRACTION_SUPPORT_EDGES=true`：旧开关只去特定向下CONTAINS支持边。

### 4.4 入口默认值的几个陷阱

- `--scope` 默认是 `disagreements`：**51道事后分歧题**。全量必须显式 `--scope full`。
- `--prompt-pack` 默认v1；本轮对照要显式指定v2。`detail_time`表示v2粒度规则＋时间说明；`control`是原始提示，并非“当前v2 Full”。
- `--capture-context`默认true；当前对照均显式false。false仍保留答案、用量、检索轨迹和prompt签名，只是不复制完整replay上下文。
- 本入口把QA并行写为50，没有 `--qa-parallel` 参数。若调整并行，修改 `main()`调用 `qa(...)` 的参数并记录。
- 本入口当前模型choices仅支持 `gpt-4.1-mini`、`deepseek-v4-flash`、`deepseek-v4-pro`；两个DeepSeek选项明确关闭thinking。新增模型需同时适配请求参数、实际返回模型核验、usage/价格与分析器，不能只改一处模型字符串。

## 5. TopK参数化与本轮消融状态

TopK预检、分析和报告已经参数化，旧Top20结果保留。`preflight_locomo_recall_policy.py`使用`--top-k <K>`；分析器从本组`plan.json`读取K并核对1540条运行轨迹。Top40原始结果为：Multi-hop 240/282、Temporal 273/321、Open-domain 68/96、Single-hop 750/841，总计1331/1540（86.43%）；QA tokens 15,198,020、QA调用1664，P50/P95为31.20/82.69秒。

Top40完成后只补做离线汇总时，曾因运行期间新增未使用的`no_fragment_hub`映射触发适配器SHA保护。已验证删除这一新增映射可精确恢复启动时SHA，即`none`行为未变；随后仅做离线收尾，1540条QA/Judge没有重跑。恢复说明保留在`outcome.json`、`status.json`和`final_validation.json`，不要将旧`status=failed`误认为答案缺失。

本轮新消融均固定`--initial-recall global --initial-top-k 40`，三组均已完成全量验证：去抽象1332/1540（86.49%），去抽象全部关联边1318/1540（85.58%），严格Fragment hub 1333/1540（86.56%）。正式目录分别为：

- `locomo_v2_global_top40_without_abstraction_20261110`
- `locomo_v2_global_top40_without_abstraction_edges_20261110`
- `locomo_v2_global_top40_no_fragment_hub_strict_20261110`

首次hub运行`locomo_v2_global_top40_no_fragment_hub_20261110`暴露了真实实现缺口：`QA_GAP_FRAGMENT_FALLBACK=true`时core只在hop0传入过滤参数，后续扩展忽略环境开关。118次查询有36次未过滤，因此其`final_validation.json`标为invalid，1339原始分不得当作严格消融成绩。适配器现强制每轮`expand_from_nodes(..., block_fragment_intermediate=True)`并同步修正trace，分析器还逐次比对强制查询审计与图扩展次数。

视图预检已扩展为10会话×5视图×4场景，共200次Neo4j/BFS核对；12项边界测试通过，包含调用方显式传`False`时仍强制过滤、退出后恢复，以及允许第二跳Fragment作为合法终点。严格版曾有27题被过严的“二跳Fragment一律拒绝”断言中断；该断言已移除，随后只恢复27题，1513道成功题未重答。严格版全部1540题、实际路径、usage及源图保护已核验。未评分中断尝试的34次QA和26次embedding调用保留在总成本中，并与已评分题用量分开对账。

独立报告为`experiment/prompt_versions/locomo_recursive_full_20261109/v2/GLOBAL_TOP40_ABLATIONS.md`，机器可读汇总为`experiment/results/strategy_sweep_20261105/locomo_v2_global_top40_ablations_20261110/summary.json`。三组相对Top40仅为+1/-13/+2题，均未超过Full1338；不自动替换默认策略。

## 6. 改其他机制时，从哪里下手

| 要改什么 | 优先位置 | 注意 |
|---|---|---|
| 初始全局排名、去重、多样性、总预算 | `qa_recall_policy.py` | 在实验适配层增加策略；FAISS还含边向量，不能只取前K个向量就当K个节点；当前已有扩大候选的处理 |
| 原分层召回实现 | `core/search/neo4j_hybrid_recall.py::multi_layer_recall_with_expansion`、`qa_system.py::_apply_initial_recall_budget` | 这些属于冻结Full代码；先用实验进程包装，不要直接改坏现有对照 |
| 合并回答/扩展决策、seed合法性与预算 | `core/search/qa_system.py::QASystem.answer_question` | 扩展轮数与单次图查询半径是两回事；维持明确请求才执行，不能增加隐式兜底 |
| 图查询半径、路径过滤、邻居cap | `core/infrastructure/neo4j_vector_search.py::expand_from_nodes` | `QA_GRAPH_EXPANSION_DEPTH`控制每次1～4跳；`QA_GRAPH_EXPANSION_LIMIT`控制新邻居数量；不是LLM轮数 |
| 图导航候选 | `core/search/expansion.py::find_candidates`、`qa_system.py`的semantic候选分支 | 预览上限与进入完整证据的节点数不同；导航可以显示初始TopK外的节点 |
| Fragment分块/选窗/BM25 | `core/search/evidence.py::SemanticEvidence` | `blocks/select/rank_blocks/rank_bm25_blocks`；本地抽取选窗，不增加LLM调用 |
| 扩展后结构化节点选窗 | 同文件的 `select_nodes()`，由`qa_system.py`调用 | 与Fragment选窗不同；保持初始节点固定、记录候选/选中/省略节点 |
| 候选回答提示词 | `run_locomo_detail_grounding.py::enhanced_prompt`及新的prompt_pack版本 | 复制为新版本并更新规则SHA；保留既有v1/v2文件与原Full |
| 构建、L2→L3及递归高层 | `run_locomo_adapted.py`、`core/layer3/processor.py`、`recursive_processor.py`、`pending.py`、`higher_extractor.py` | QA实验无需重建；构建变更必须使用独立namespace/cache/manifest |

只 `export QA_GRAPH_EXPANSION_DEPTH=3` 等环境变量通常不够：入口会清空已知QA开关，再按 `original_plan` 和 `VARIANTS`重设。应把实验差异显式加入本次 `options/VARIANTS`并写入plan；不要修改冻结的旧plan伪装成同一实验。

当前递归构建在L2→L3和更高层都使用触发阈值30。未成簇、未展示的节点留在pending池；高层复用多类模式/规则/偏好抽取，不能退回“整个簇只生成一个泛摘要”。实际聚类参数看源build plan：该批L2→L3 cosine为0.6，更高层为0.7，最小簇7；不要用类默认值替代实跑配置。现有 `run_locomo_adapted.py build --abstraction-threshold 30 --recursive-patterns`绑定旧输出/namespace，改构建代码后应先隔离新身份再执行。

## 7. 冻结检查、预检和常见失败

已保存的Full快照在 `experiment/prompt_versions/locomo_recursive_full_20261109/baseline/`。`load_prompt_pack()`会检查原提示/运行代码及规则SHA，`runner.frozen()`还检查源图、cache、构建记录和旧成绩。候选规则按新版本保存，不覆盖原文件。

如果出现冻结身份不一致，先分辨是意外修改，还是这次实验确实改变了机制。对后者建立新的实验身份和对照记录；**不要删断言、改旧签名或重写历史plan来绕过检查。** 实验适配层、独立提示词包和新输出目录正是为了减少对既有Full的影响。

几个特别容易踩的坑：

- `configure_recursive_layer_qa()`不是幂等函数，同一进程不要调用两次；复用工具时用 `if not runner.RECURSIVE_LAYER_QA: ...`。否则可能抛 `KeyError: 'without_fragment'`。
- `run_locomo_fragment_access.audit()`等旧核验器会假设初始最多2个Fragment，**不能原样核验全局TopK**；Top20实测就有初始14个Fragment的题。全局策略应复用 `audit_data()`及专用TopK核验，保留实际选窗的12片/64块/8000 tokens限制。
- 历史配置仍含一些兼容开关，例如Full计划里的 `QA_GAP_FRAGMENT_FALLBACK=true`；实际fused执行是否走某分支要看代码及trace，不能仅凭开关名字判断。当前实验实际 `source_fragment_lookup_calls=0`，扩展必须有明确请求。
- 若LOCOMO任务中断，先保留plan、执行脚本和逐会话检查点，核对同一配置后再恢复底层驱动；不要删除plan绕过启动断言，也不要将不同配置的已评分答案混入新组。

离线测试与预检：

```bash
"$HAMEM_PY" -m unittest experiment.test_qa_recall_policy -v
"$HAMEM_PY" -m unittest experiment.test_qa_ablation_views -v
"$HAMEM_PY" experiment/preflight_locomo_recall_policy.py \
  --output "$HAMEM_RESULTS/<新预检目录>/preflight.json"
# 上条目前检查Top20；测试其他K必须先按第5节参数化。
```

预检与QA可以使用同一新目录：只有预检文件、尚无 `plan.json` 时，QA入口允许继续初始化该目录。

## 8. 跑完如何核验、看结果和记录成本

| 产物 | 看什么 |
|---|---|
| `plan.json`、`launch.json`、`executed_script.py` | 实际问题范围、配置、提示词/代码/源图签名、启动命令 |
| `status.json` | QA和派生汇总是否完成；`failed`要看error及日志 |
| `detail_time_2/qa_full/results_conversations.jsonl` | 已整理实验的逐会话检查点；每条保留原路径和SHA256。运行中的新实验仍可能先写`results_conversations/conv_*.json` |
| `detail_time_2/qa_full/results.json` | 1540条完整答案、原始Judge、逐题usage、时间、检索轨迹 |
| `detail_time_2_recall_audit.json` | 全局初始排名、分层分布、相似度；与逐题trace逐一匹配 |
| `detail_time_2_view_audit.json` | QA视图/关联边屏蔽审计；普通Full视图可能为空记录 |
| `outcome.json` | 分类得分、token、扩展/时延指标、引用对照、CSV路径 |
| `per_question_metrics.csv`、`per_category_metrics.csv` | 做分类、逐题和成本比较 |
| `*_vs_*_rows.json` | 配对差题；`reference_score/candidate_score`为相同答案共享评分的派生值 |
| `global_recall_analysis.json` | 初始层/类型分布、原文缺失、扩展/未扩展条件统计、模型身份及请求重试 |
| `final_validation.json` | 专门核验完成后才有；不是只看进程exit 0就算实验完成 |

对Top20可按下列方式重新做离线核验，不重答、不新增Judge调用。该命令会重写派生analysis/final_validation；对现有已完成组通常只需读取核验文件，确需重算时先保留旧核验副本，并重新补齐报告同步校验。

```bash
"$HAMEM_PY" experiment/analyze_locomo_global_recall.py \
  --output "$HAMEM_RESULTS/locomo_v2_global_top20_20261109"
```

新Top40需要第5节的K参数化。调用通用 `compare_with_shared_judge()`可与Full1338配对；原始Judge成绩不改写，共享评分只减少完全相同答案的评分冲突，不能消除不同改写的噪声。

每组至少记录：四类正确数/分母及整体；QA/Judge/embedding调用与输入/输出token；重试/失败；初始节点各层/类型/原文分布；扩展题数/次数/实际返回跳数、层数、cap命中；未新增证据次数；召回、导航、图查询、QA、Judge、排队及批次时延；P50/P95；CPU/RSS；源图与原成绩保护签名。对扩展题和未扩展题分别报告token/时延，不能只给全量均值。

资源采样可复用 `experiment/results/strategy_sweep_20261105/locomo_v4_nothinking_v2_20261109/run_models.py`的 `start_monitor()`/`wait_for_qa()`。这是历史产物中的工具：**只导入复用函数，不要直接启动其main**，否则会调度另外的DeepSeek实验。

时延比较要区分本地检索和远端模型API：Top20初始召回变快，但本轮模型API耗时更高，整题反而更慢。费用按仓库配置价估算，不是账号账单；无usage的失败尝试费用未知。全局账本与逐题用量需要对账。

## 9. 更新报告，不要手工改两份总表后被覆盖

先在 `render_all_locomo_results.py`增加/参数化本组渲染函数，并从 `strategy_sweep_report_lines()`注册，然后执行：

```bash
"$HAMEM_PY" - <<'PY'
from experiment.run_strategy_sweep import refresh_markdown_reports
refresh_markdown_reports()
PY
```

它更新：

- `experiment/results/locomo_ablations/ALL_RESULTS.md`
- `experiment/results/locomo_ablations/ABLATION_RESULTS.md`

另外保存本组独立Markdown，并把同一节补入 `LONGMEMEVAL_GUIDE.md`。仅调用refresh不会自动为任意新实验生成独立报告或更新Guide。现有Top20专用收尾脚本展示了完整流程；新组改用新目录/报告名。报告写完后核对内容及SHA，保存新的 `final_validation.json`，勿改旧QA答案。

## 10. LongMemEval继续实验时的入口与边界

当前LOCOMO全局TopK包装**尚未接到LongMemEval入口**。不要把LOCOMO脚本的dataset路径换成LME后直接跑。

| 项目 | 入口 / 位置 |
|---|---|
| QA/Judge适配入口 | [`experiment/run_longmemeval_adapted.py`](experiment/run_longmemeval_adapted.py)；仅复用已验收图，不自动重建 |
| 数据/日期/回答prompt适配 | [`experiment/longmemeval_adapter.py`](experiment/longmemeval_adapter.py)，`MemoryQuestion`、`LongMemEvalQASystem` |
| LME专用提示 | `core/search/prompt/longmemeval_fused.txt` |
| 缓存与实例恢复配置 | `experiment/results/strategy_sweep_20261105/lme_recovery.json` |
| recovery记录的实例 / cache | `bolt://127.0.0.1:7688`；`experiment/results/strategy_sweep_20261105/restored_lme_cache/`；运行前再次核验 |
| 历史消融 | `experiment/results/strategy_sweep_20261105/lme_structural_20261107/` |

五类430题：Temporal133、Multi-session133、Knowledge-update78、Preference30、Assistant56；原四类374也单独报告。图源、提示词和构建版本与当前LOCOMO新递归图不同，不能混称同一批图。

适配入口支持 `--ablation full/without_expansion/without_fragment/without_abstraction/layer3_only`，QA和Judge各有50并行参数；`--source`提供旧构建元数据，**不导入旧QA/Judge答案**。新实验要用新的 `--out`，同一配置断点续跑保留已评分CORRECT和WRONG。先核验recovery、图计数和completion manifest；图不在7687时先查7688/7689和配置，不要直接重建或清图。

现有LME Full入口示例（仍使用LME自己的提示与分层召回，不是把LOCOMO v2或统一TopK自动带过去）：

```bash
"$HAMEM_PY" -u experiment/run_longmemeval_adapted.py \
  --source "$HAMEM_RESULTS/longmemeval/fused_full.json" \
  --recovery "$HAMEM_RESULTS/lme_recovery.json" \
  --types temporal-reasoning multi-session knowledge-update single-session-preference single-session-assistant \
  --qa-model gpt-4.1-mini --judge-model gpt-4o-mini \
  --qa-parallel 50 --judge-parallel 50 --ablation full \
  --out "$HAMEM_RESULTS/longmemeval/<新的实验名>.json"
```

移植全局TopK时，应在LME实际QA执行作用域接入 `apply_initial_recall_policy()`，同时将适配器及策略参数加入本组身份/签名、轨迹和报告。保留LME提问日期及原文格式适配；QA端不接收题型、gold或标注answer-session。先完成LOCOMO验证，再按新的任务要求决定是否迁移。

## 11. 交接时的完成标准

1. 明确记下图谱namespace、cache、提示版本、QA/Judge模型、修改点和新结果目录。
2. 新机制先做相关边界/真图预检；旧Full和旧结果保留。
3. 全量必须1540题、各类别分母正确；失败要修复并如实记录，不能当普通WRONG掩盖。
4. 逐题轨迹与用量账本对齐，确认无自动原文反查、无隐藏扩展/旧答案导入。
5. 保存原始成绩、共享评分配对、扩展条件统计和时延范围；不要把少量差题的抖动当稳定提升。
6. 更新独立报告和两份总表，留下可复现命令及核验结果，再向用户报告。

本文的命令与路径已按当前本地代码核对；没有为编写交接文档启动QA或构建。
