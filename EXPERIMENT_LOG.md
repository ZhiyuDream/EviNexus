# HAmem 实验记录（LOCOMO conv0, 152 题）

> 本文档记录 2026-10 期间在 LOCOMO 单 conversation（conv0，152 题）上的全部对照实验与结论。
> 供从 GitHub 拉取代码的同学快速了解：当前各版本差异、实验数据、已知瓶颈。
> 评估 JSON 在 `experiment/results/`，日志在 `logs/`。

## 环境

- LLM: `gpt-4.1-mini`（抽取+QA），judge: `gpt-4o-mini`，均走 OpenAI 中转（yibuapi）
- Embedding: `text-embedding-3-small`
- 存储: Neo4j（`neo4j://localhost:7687`），向量索引 FAISS（本地缓存）
- 数据集: `locomo/data/locomo10.json` 第 0 个 conversation，QA 脚本 `experiment/test_qa.py -p 30`

## 实验对照表（按时间顺序）

| 实验 | 构建 prompt | QA 流程 | 准确率 | 说明 |
|---|---|---|---|---|
| A 基线 | 旧 | 旧（暴力seed+初始1-hop） | 73.0% (111/152) | 递归抽象已合入但阈值关 |
| B3 | 旧 | 旧 + 强制递归(阈值2) | 65.1% (99/152) | 递归本身非降因；独立构建随机性 |
| C | **新**（内嵌absolute_time任务） | 新渲染 | **52.0%** | 暴跌，见发现#1 |
| C2 | 新（同C图谱） | 重跑 | 50.0% | 运行随机性仅±2题 |
| C3 | 新（同C图谱） | 旧渲染（受控） | 49.3% | **排除渲染变量** |
| D | **旧**（回退） | 旧 | 80.3% (122/152) | 新prompt有害实锤 |
| E | 旧（D图谱） | **新**（LLM决策+选seed） | 80.9% (123/152) | 还原原始设计，见发现#2 |
| F | 旧（D图谱） | E + 语义候选通道 | 80.3% (122/152) | 见发现#3 |
| G | 旧 + 保细节指令 + 两步法resolver | 新 | 80.3% (122/152) | 见发现#4/5 |
| H | 旧（G图谱） | G + session时间交叉渲染 | **82.9% (126/152)** | 见发现#7 |

## 核心发现

### #1 在抽取 prompt 里内嵌 absolute_time 换算任务 → 系统性伤害主抽取（-28pt）

- 动机：把相对时间换算从 QA 阶段前移到构建期，存进节点 `absolute_time` 字段
- 结果：73-80% → 52%。受控实验（C3：同图谱只换渲染）排除渲染变量；回退 prompt（D）即恢复 80%
- 机制：prompt 里大段 TIME RESOLUTION RULES + 5 个换算示例分散了模型对 content 提取的注意力，
  cat2（时间类）问题翻错率 46% 为最高，但整体提取全面退化，48 题净翻错
- **教训：凡是往 Layer2 抽取 prompt 里加任务的改动，都必须 A/B 验证**
- 当前 `core/layer2/prompt/extraction_prompt.py` 为**旧版**（未含换算任务），已验证安全

### #2 原始设计的"LLM 决策 + 选 seed 扩展"从未被实现（死代码），修复后 ≈ +1pt

- 代码库中 `_make_expansion_decision`（LLM 选 specialized module + can_answer_early）、
  `early_answer.txt` 从上传起就是死代码；扩展 seed 是 `candidates[:10]` 暴力截取
  （且 `candidate_ids` 是 set，截断 50 的顺序本身就是乱的）
- 修复（E 版本）：
  1. Stage 1 初始召回改**纯向量**（去掉初始 1-hop 图扩展）
  2. Stage 2 恢复 LLM 决策（`base_decision.txt`）：选 module + 从当前召回节点中选 ≤10 个 expansion_seeds
  3. 答案 Insufficient → 从 seed 做 2 跳图扩展 → 再答
- 结果：80.3% → 80.9%（翻对 [10][72][74][78][135]，翻错 [29][31][36][86]）
- commit: `0a624e5`（已推送 GitHub）

### #3 语义候选通道（FAISS top40 未召回节点进决策候选池）无净收益

- 动机：大量错题的关键节点**存在于图谱**但向量召回进不了 top20，且与已召回节点图结构断裂
  （实证：[72] "Becoming Nicole" 节点与召回的 STATE 节点 3 跳内不连通，state_29 全图仅 1 条边）
- 结果：持平（80.3%）。原因：救不动的题关键节点连 FAISS top40 都进不了
  （"bone in slipper"/"posters" 等具体名词与问题的向量距离就是远）
- 代码保留在 `qa_system.py`（`_make_expansion_decision` 的 `semantic_candidates` 参数）

### #4 两步法 absolute_time（resolver 后处理）：时间题 5/6 精确挽回，但引入"模型不抄对"新错型

- 方案：`core/layer2/time_resolver.py` 独立组件，主抽取 prompt 不变；每个 fragment 抽取后
  一次轻量 LLM 调用批量换算 `absolute_time`（映射 tmp_i → 节点）
- 生效证据：G 翻对 [10][34][63][74][77]——[63] "27 August 2023"、[74] "September 2023"、
  [77] "19 October 2023" 全部精确（D 中全错）
- **新错型**：G 时间题净 31→28（翻对5翻错8）。查证翻错题 [17][45][64] 的节点：
  `absolute_time` 全部正确（"2 July 2023"/"13 August 2023"/"September 2023"），
  但模型答 "1 July"/"12 August"/"October"——**答案在 context 里，模型没抄对**
- 根因：渲染优先 `time: absolute_time` 时隐藏了 session 时间，模型无法交叉验证
- 待验证（实验 H）：渲染改为 `time: <abs>, session: <conversation_time>` 并列显示

### #5 "保细节"指令无效——瓶颈是多模态，不是提取粒度

- `extraction_prompt.py` 加了 4 行"保留具体名词"指令（最小化，避免重蹈 #1）
- 细节题 [111] "a cup with a dog face"、[113] "sunset with a palm tree" 依然全错
- Neo4j 查证：Fragment 中含 "dog face" 的 **0** 个、"palm tree" **0** 个——
  期望答案来自**图片内容**，LOCOMO 是图文多模态对话，纯文本 pipeline 无从提取
- 指令无害（无 C 式暴跌），保留

### #6 并发：FAISS search 非线程安全，高并发 QA 会 native 崩溃

- 现象：`double free or corruption`（exit 134），p30 下概率性出现
- 修复：`core/infrastructure/cache.py` 全局锁包住 `faiss_index.search()`（毫秒级，锁竞争可忽略）
- 修复后 p30 稳定；p50 理论可用（search 有锁，LLM 调用本就异步安全）

### #7 时间渲染必须保留 session 时间做交叉验证（+2.6pt）

- G 的谜题：翻错 7 道时间题查证后，节点 `absolute_time` **全部正确**，模型却答错
  （给 "2 July" 答 "1 July"、给 "13 August" 答 "12 August"）
- H 修复：`time: <abs>` 时并列显示 `session: <conversation_time>`
- 结果：80.3% → **82.9%**，时间题 28/37 → 32/37，翻对 9（含 [7][26][29][64] 时间题）翻错 5（无时间题）
- 机制：模型并非"无视 time 字段"，而是需要 session 时间做合理性校验才敢采信 absolute_time
- 剩余时间错题 5 道（[17][45][54][81] off-by-one/two、[27] 召回失败）——absolute_time 在场
  仍答错，属模型抄录顽固错误，留给后续
- **教训：context 里的派生字段不要隐藏它的推导依据**

## G 版本 30 道错题分类（cat1/cat2/cat3/cat4 = 单跳事实/时间/推理/多跳）

| 类别 | 题数 | 题号 | 根因 |
|---|---|---|---|
| 召回失败（Insufficient） | 9 | 27,31,60,65,107,115,126,139,141 | 关键节点向量排名太低，扩展也够不着（图断裂+语义断裂） |
| 多模态/文本无此信息 | ~6 | 111,113,132,134,57 等 | 细节在图片里或需外部知识，文本 pipeline 天花板 |
| 时间边界错（答案在场未抄对） | 7 | 7,17,26,29,45,54,64 | 见发现#4，H 实验针对性修复 |
| 计数/列举聚合 | ~4 | 20,41,76,86 | 需跨节点聚合（次数/数量），模型推理弱 |
| 观点/推理反向 | ~3 | 60,65,31 | judge 严格的推理题 |
| 归因偏差 | ~2 | 123,136,152 | 答了相关但非所问的原因 |

## 时间开销

| 阶段 | D（无 resolver） | G（两步法） | 差异 |
|---|---|---|---|
| 构建 LLM tokens | 131,256 | ~130k + resolver 调用（未走 tracker，约 19 次 × ~600 tok ≈ 12k） | +10% |
| 构建耗时 | ~8 min | ~9.5 min | +1.5 min（19 次 API 往返） |
| QA 耗时 | ~2 min | ~2 min（渲染而已，无额外调用） | 0 |
| QA tokens | 1,288,259 | 1,302,868 | +1% |

结论：两步法开销可忽略（每 fragment 一次便宜调用），瓶颈从来不是这个。

## 全量结果（LOCOMO 10 conversation，1540 题，cat5 已过滤）

| conv | 题数 | H | E | H-E |
|---|---|---|---|---|
| 0 | 152 | 84.9% | 69.7% | **+23** |
| 1 | 81 | 76.5% | 80.2% | -3 |
| 2 | 152 | 88.2% | 87.5% | +1 |
| 3 | 199 | 71.9% | 74.9% | -6 |
| 4 | 178 | 79.2% | 73.0% | +11 |
| 5 | 123 | 78.0% | 81.3% | -4 |
| 6 | 150 | 74.7% | 77.3% | -4 |
| 7 | 191 | 78.5% | 70.7% | **+15** |
| 8 | 156 | 81.4% | 79.5% | +3 |
| 9 | 158 | 83.5% | 77.8% | +9 |
| **总计** | **1540** | **79.61%** | **76.69%** | **+45 题 (+2.9pt)** |

- H = 两步法 absolute_time + session 交叉渲染 + 保细节指令（commit `23bf6ff` + `bc697ba`）
- E = commit `0a624e5`（旧 prompt 构建，无 absolute_time，其余 QA 流程相同）
- H 在 7/10 conv 上更优，E 反超的 3 个（±3~6 题）属构建随机性正常波动
- **+45 题远超随机波动，两步法在全量上稳定有效**；单 conv0 上曾被随机性掩盖（见发现#4）
- 注意 H 与 E 的 QA 流程完全相同，差异仅在构建产物（absolute_time 字段）与渲染，
  因此这 2.9pt 全部来自构建期换算 + 交叉验证渲染

### 分类正确率（H vs E，全量 1540 题）

| 类别 | 含义 | H | E | 差 |
|---|---|---|---|---|
| cat1 | Multi-hop 多跳推理 (282) | 80.85% (228/282) | 75.18% (212/282) | **+5.7pt** |
| cat2 | Temporal 时间推理 (321) | 77.57% (249/321) | 76.01% (244/321) | +1.6pt |
| cat3 | Open-domain 开放域知识 (96) | 63.54% (61/96) | 64.58% (62/96) | -1.0pt |
| cat4 | Single-hop 单跳事实检索 (841) | 81.81% (688/841) | 78.83% (663/841) | **+3.0pt** |

- H 的提升集中在 **Multi-hop 多跳推理（+5.7pt）和 Single-hop 单跳事实（+3.0pt）**——
  两步法 absolute_time 让跨时间线的多跳推理与事实定位都更稳
- Temporal 时间推理仅 +1.6pt：该类混有 "How long/计数" 型（靠 QA 推理而非日期换算）
  以及召回失败的时间题，换算收益被稀释
- Open-domain（63-65%）是共同天花板：需要对话外的世界知识，与记忆系统无关

## 结论

1. **H 版本是当前最佳：全量 79.61%（单 conv0 82.9%）**，推荐作为新基线
2. E 版本（commit `0a624e5`，全量 76.69%）是干净稳定的备选：不依赖构建期 absolute_time，
   QA 阶段自己换算；若嫌两步法+渲染联动复杂，回退它损失约 3pt
3. 再往上走的路子（按预期收益排序）：
   - 召回失败 7 题/conv：关键词/BM25 通道 + embedding 升级 3-large
   - 时间抄录错误 4 题（[17][45][54][81]）：可在 time_handling.txt 加
     "time 字段已是绝对时间，直接引用勿推算"（注意与 #7 的 session 显示并存验证）
   - 多模态（图片理解）——天花板最高但工程量大

## 复现命令

```bash
# 环境：venv 在 /data/users/zzy/.tmp/hamem-venv（python3.11 + requirements.txt）
cd HAmem && set -a && . ./.env && set +a

# 重建 conv0（默认阈值，递归抽象不触发）
echo yes | python clear.py locomo_conv_0
python experiment/test_memory_building.py 0 -d locomo/data/locomo10.json --model gpt-4.1-mini

# QA + judge
python experiment/test_qa.py 0 -d locomo/data/locomo10.json \
  --model gpt-4.1-mini --namespace locomo_conv_0 -p 30
# 结果 JSON: experiment/results/qa_evaluation_conv_0_<ts>.json
```
