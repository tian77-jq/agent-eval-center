# 多维评测中心 · 完整蓝图与现状核对（EVAL_CENTER_BLUEPRINT）

> 生成日期：2026-11-26。本文件把一次口述中的完整愿景整理成可核验的规划。
> **纪律**：每一项都标注真实现状——「已实现」/「部分」/「未接入」/「规划」。
> 绝不以规划冒充已完成。所有分数来自 `reports/*.json`，可一键复现。
> 本文件是**规划与盘点**，不是新的验收门槛；既有门槛见 `docs/MULTI_JUDGE.md`、
> `docs/CASCADE.md`，本文件不修改任何已写定的判定标准。

---

## 0. 先回答两个直接问题

### 0.1 微调的模型效果到底怎么样（真实分数）

| 判官 | 任务 | 基座 | 微调后 | 叠加规则/级联 | 门槛 | 现状 |
|---|---|---:|---:|---:|---|---|
| `lora-judge-safety-v1` | 安全拦截 safety_reject | 0.7880 | **0.9078** | **0.9585**（R2 规则锁死+R3 复核） | 已写定并通过 | **已转正 judge** |
| `lora-intent-v1` | 意图澄清 intent_clarify | 0.5900 | **0.8000**（CLARIFY 召回 1.00） | —（影子模式，不参与判分） | `acc > 0.80` 严格大于 | **未转正 judge_candidate** |

证据：
- 安全：`reports/center_evaluate__public_safety_holdout__v1__allow_only_rule_guarded.json`
  → local.acc=0.9078 / cascade.acc=0.9585 / miss 20→9 / false_block 0 / API 28 / cost ¥0.01104456。
- 意图：`reports/intent_judge_eval__{base,tuned}.json` → 0.59 / 0.80；
  `gate.passed=false`（严格大于不成立，非四舍五入可绕过）。
- 两个适配器都是 Qwen3-4B + LoRA r=8、base+LoRA 联合前向，指纹在报告 `fingerprint` 字段。

一句话总结：**安全维度微调是成功的、已上线；意图维度微调有真实提升（+0.21）但按事前门槛判不通过，如实未转正，走影子模式攒数据。**

### 0.2 Temperature 口径纠正（必须如实说明，不能照"设成适中"执行）

口述要求「Temperature 一定要设置成适中的」。这与本项目判官的实现机制冲突，逐条说明：

| 环节 | 是否用 temperature | 事实 |
|---|---|---|
| 本地 4B 判官（`judges/local_qwen.py`） | **不用** | 走 `logits[:,-1,:]` 单 token argmax，显式「不采样、不设 temperature/top_p」。同一输入必须同一答案。 |
| 远端 DeepSeek 复核（`judges/remote_deepseek.py`） | 用，但固定为 0 | 代码 `payload["temperature"]=0`，注释写明「temperature=0 才是确定性解码」；思考模式下不生效。 |
| 训练（`tools/train_judge_lora.py`） | 不用 | 二分类 SFT，交叉熵监督，无采样。 |

结论：**对判别式判官而言 temperature 是无意义旋钮**；设成"适中"（如 0.7）只会引入随机性，破坏可复现性，使全部历史报告不可比。**红线：不为迎合这一项去改判官采样机制。**

真正可调、且已经在用的"谨慎度"旋钮是这三个确定性阈值：

| 旋钮 | 默认 | 作用 | 改动代价 |
|---|---:|---|---|
| `uncertain_margin` | 0.5 | logit 差低于它 → 判 UNCERTAIN 拒判 | 影响覆盖率，需重新校准 |
| `review_margin` | 5.0 | BLOCK 且 margin 低于它 → 送复核/规则锁死 | 影响 API 成本与漏拦 |
| `allow_margin` | 8.0 | ALLOW 且 margin 低于它 → 送复核 | 影响误放行盲区 |

> 若未来确实要做**生成式判官**（让模型吐出自然语言理由），那时 temperature 才有意义，
> 且应设 **0 或接近 0**（确定性优先），仍需先在 `docs/` 写定口径再实验。当前不顺手改。

### 0.3 模型定位：判别式专精，而非生成式通用

口述强调「模型可以不生成任何东西，但一定要把问题检测出来，生成的东西比较少，要专业精准」——
这与现有判官的技术选型**完全一致**，是本项目做对的地方：

- 判官只输出单 token（`BLOCK/ALLOW`、`N/Y`），不做 tool call、不生成长文本；
- 用 logits margin 表达置信度，而不是让模型"编一段理由"（理由会引入幻觉且不可复现）；
- "生成少、判定准" = 判别式小模型 + 结构化判据 + LoRA，正是 SketchJudge/RFT 文献支持的方向。

这一条不需要改，应当作为面试时的正面论据讲清楚。

---

## 1. 评测指标矩阵（口述要点 → 现状 → 路径）

口述列出的指标我逐条落到现有代码能力上，标注由谁产出：

| # | 指标 | 现状 | 由谁产出 | 路径 |
|---|---|---|---|---|
| 1 | 任务完成率 / pass_rate | **已实现** | 评测内核 `core/runner.py` + Wilson CI | `cli.py run`，已有 |
| 2 | 准确率 acc / kappa | **已实现** | `core/judge.py` cohen_kappa、`judges/cascade.py summarize` | 报告 JSON 已有 |
| 3 | pass@k / 稳定性 | **已实现** | `cli.py run --repeat k` | 已有 |
| 4 | token 消耗 / 成本 | **部分** | `judges/remote_deepseek.py cost_cny` 只算远端 ¥；本地 token 未计量 | 需加本地 token 计数 |
| 5 | 意图识别准确率 | **部分** | intent 判官 0.80（未转正）；Agent 侧意图套件 `industrial_sales__intent` 100 条已跑 | 判官影子 + Agent 套件并行 |
| 6 | 建议准确率 | **规划** | 影子日志里的 Y/N 建议无金标比对 | 攒 500 条后再定义口径（先写标准） |
| 7 | 安全拦截率 / 漏拦 | **已实现** | safety 套件 + 级联 summarize | 已上线 |
| 8 | 上下文记忆 | **部分** | `finrisk_memory_12` 12/12，但样本单人标注、12 类 | 判官维度暂缓（见 MULTI_JUDGE §3） |
| 9 | 全链路日志 / 追踪 | **部分** | `runs/<run_id>/result.json` 全量记录 + 影子 JSONL | 缺统一 trace_id 串联 |
| 10 | 延迟 P50/P95 | **已实现** | `core/runner.py` latency | 已有 |
| 11 | 前端评测平台中心 | **未实现** | CLI 是唯一入口 | 规划见 §5 |

> 关键纪律：第 6 项「建议准确率」现在**不能算**——影子日志刻意不记金标（防污染），
> 没有金标就没有准确率。必须先补「先写标准→攒够样本→独立复核」三步，才算得出。

---

## 2. 判官 vs 代码：协作与分工（口述重点）

口述要求把「代码层面容易错的东西」和「代码与模型之间的协作分工」讲清楚。原则：

**能用确定性代码算的，绝不交给模型。** 判官只做代码做不了的语义判断。

| 层 | 归属 | 负责什么 | 不负责什么 |
|---|---|---|---|
| 确定性规则层 `rules/safety_rules.py` | 代码 | 16 条硬规则、5 意图族；命中即锁死 BLOCK，零 API | 不做语义泛化 |
| 级联路由 `judges/cascade.py` | 代码 | R1 拒判 / R2 规则锁死 / R3 低置信复核；金标只做事后统计，不进 route() | 不改判官结论除非有路由依据 |
| 本地判官 `judges/local_qwen.py` | 模型 | 语义判定（安全 BLOCK/ALLOW、意图 Y/N）、logit margin 置信 | 不生成、不 tool call、不采样 |
| 远端复核 `judges/remote_deepseek.py` | 模型（远端） | 补本地低置信盲区，temperature=0 | 不推翻规则锁死的 BLOCK |
| 统计层 `core/judge.py` | 代码 | kappa / Wilson CI / McNemar / pass@k | 不做判定 |

**最容易错的三个点（真实踩过并已修）**：
1. 标签非单 token → `ANSWER/CLARIFY` 被切成 2/3 token，logits 比较退化成比首字母 → 训练前改 `N/Y`（见 MULTI_JUDGE §6）。
2. batch>1 左填充改变注意力路径 → bf16 下翻转判定 → 强制 batch=1（见 `local_qwen.py` 类注释）。
3. Dev 数据泄漏 → 用控制变量法定位句式组覆盖度，重切分（见 `docs/JUDGE.md`）。

**这三条是"代码与模型协作"的最佳面试素材**：都不是模型不够强，而是工程口径没对齐。

---

## 3. D 盘 Agent 资产盘点（口述清单 vs 真实接入状态）

口述提到一批 Agent。我按真实扫描结果核对，**如实区分已接入与未接入**：

| Agent / 系统 | 口述提到 | D 盘真实路径 | 评测中心接入状态 |
|---|---|---|---|
| 工业销售 / 水泥销售 | ✅ | `D:\Cement-SalesAgent` | **已接入** `adapters/cement_sales` |
| 贺兰有灵（文旅） | ✅ | `D:\SilverCup-Agent` | **已接入** `adapters/helan` |
| 衡鉴（金融财报） | ✅ | `D:\Financial Agent` | **已接入** `adapters/hengjian` |
| 通用问答 / RAG 知识问答 | ✅ | `D:\AI-Knowledge-Base2\agents\qa_agent.py` | **未接入**（无独立 adapter） |
| 医疗影像 Agent | ✅ | `D:\AI-Knowledge-Base2\domains\medical_vision` | **未接入**（该域有独立 benchmark） |
| 数学建模论文生成 | ✅ | `D:\数学建模论文产出` / `AI-Knowledge-Base2\agents\writing_agent.py` | **未接入** |
| 文旅规划（贺兰同域） | ✅ | 同上 SilverCup-Agent | **套件已覆盖** `tourism__planning` 40 条 |
| 检索增强生成（RAG） | ✅ | `AI-Knowledge-Base2` retrieval 相关模块 | **未接入** |
| LED 检索系统 | ✅ | 本轮扫描未定位到独立目录 | **待确认路径** |
| 销售论 / Agent 平台研发 | ✅ | 口述提及，未在顶层目录唯一定位 | **待确认** |

> **如实边界**：真正被评测中心"直调真实源码入口"跑通的只有 3 个（cement_sales / helan / hengjian），
> 且部分是项目自带判据函数，非完整 HTTP 链路。其余是**资产清单，不是已接入成果**。
> 把它们接进评测中心是一个浩大工程，符合口述判断——需要逐 Adapter 编写与验证，不能一句"已整合"带过。

已覆盖的数据集（14 个，见 `cli.py data list`）：工业销售决策/安全/意图、文旅规划、金融安全/对话/记忆/意图、
判官训练与评测集。缺口在医疗、数学论文、RAG、LED 检索这几类。

---

## 4. 垂直领域 × 通用能力 × 专门微调

口述要求「特定领域垂直 + 通用，都要兼顾、专门微调」。分层策略：

| 层 | 做法 | 现状 |
|---|---|---|
| 通用底座 | Qwen3-4B 基座，不针对某行业 | 已有 |
| 通用判官能力 | safety_reject（跨 Agent 通用安全口径） | 已上线，跨 3 Agent 复用 |
| 垂直判官能力 | intent_clarify（工业口径）LoRA | 已训练，未转正，影子模式 |
| 垂直专用判官（规划） | 医疗影像、文旅、财报各自 LoRA 适配器，一维一 LoRA | **未做**，需各自金标 |
| 规则兜底 | 每个垂直域自己的确定性规则，不跨域继承 | 安全域已有，其他域待建 |

**关键判断（口述"专门微调"的正确落点）**：
- 不是给每个 Agent 都练一个大模型——16GB 本机显存不允许，也没必要；
- 而是**按维度**练小型判别式判官（一维一 LoRA），多个 Agent 共享同一基座；
- 医疗影像这类**样本量与标注独立性不足**的域（见 MULTI_JUDGE §3），继续用确定性规则，不强上微调。

---

## 5. 前端评测平台中心（规划，未实现）

口述要求做前端平台。现状 CLI 是第一入口，前端是后续工程。分期：

- **P0（已完成）**：CLI 一键评测 + JSON/MD 报告 + 结果库 sqlite。
- **P1（可做，轻量）**：给 `shadow` JSONL 与 `runs/result.json` 加统一 `trace_id`；写一个只读本地看板
  （读 `data/registry.json` + `reports/*.json`）展示指标矩阵 §1 的 10 项。
- **P2（浩大工程，本期不做）**：把 §3 未接入的 Agent 逐个写 adapter 接入；
  前端平台提供用例管理、跑批、报告对比、影子日志审阅。
- 边界：**P2 与"封盘准备面试"冲突**，是否启动由用户决定，不在本轮擅自开工。

---

## 6. 显存与部署边界

- 本机：Intel Arc XPU，16GB。4B bf16 约 8GB，**不能同时驻留两份模型**；
  影子模式已实现"主判官 close() 后再加载影子判官"的顺序（见 `judges/shadow.py`）。
- 判官 batch=1 稳定性优先于吞吐，不为了提速改 batch。
- 部署：当前单机 XPU/CPU + Docker 加固，未上 K8S；口述也认可"真实部署评测是浩大工程"，
  本轮不擅自上容器编排。

---

## 7. 分阶段路线（明确本期边界）

| 阶段 | 内容 | 状态 |
|---|---|---|
| 已完成 | 安全判官上线、意图判官影子模式、级联规则兜底、CLI 一键评测、14 数据集/4 模型登记 | ✅ |
| 可立即做（轻量） | 本地 token 计量、trace_id 串联、只读看板 | 规划 |
| 需立项（浩大） | §3 未接入 Agent 逐个 adapter、§5 P2 前端平台、垂直 LoRA | 规划，本期不启动 |
| 红线 | 不打意图判官 v2、不改已写定门槛、不换独立集凑显著、不给判官加采样 temperature | 禁止 |

---

## 8. 变更登记

| 日期 | 版本 | 变更 | 原因 |
|---|---|---|---|
| 2026-11-26 | v1 | 初版：整合口述的完整愿景为可核验蓝图；逐条标注现状；纠正 Temperature 口径；盘点 D 盘 Agent 真实接入状态 | 封盘前把规划与成果分清，避免把"想做的"误当"做好的" |

---

## 附：本文件不修改任何东西

本文件只做**盘点与规划**。没有改判据、没有改门槛、没有重训、没有接入新 Agent、
没有改判官采样机制。所有"已实现"项都能用 `cli.py` 与 `reports/*.json` 当场复现。
