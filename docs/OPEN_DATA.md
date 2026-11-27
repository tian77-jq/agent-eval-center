# 公开判官资源调研（含本机取数现状）

> 目的：判断「本地微调一个 Agent 评测专用判官」能不能靠公开数据起步。
> 结论（2026-11-26 更新）：通用 pairwise / rubric 判官数据与我们的任务不对齐；
> 网络部分恢复后，已通过镜像**实际下载并导入**一份中文安全提示公开集，
> 详见 §4–§5。此前"本机拿不到"的判断只对当时的通道有效，已更正。

## 1. 为什么要看公开资源

自建判官最大的风险不是训练不收敛，而是**判据只有我们自己认**：
在自家 40 条上刷到 100%，换一批人就崩。公开项目的价值有三点，按重要性排序：

1. **数据构造方法**（最有价值）：怎么把「评分标准 + 回答 + 理由」组织成可训练样本；
2. **负面样本来源**：别人已经踩过的失败模式（长度偏好、位置偏好、自我偏好）；
3. **可比基准**：JudgeBench / RewardBench / JudgerBenchV2，用来证明我们的判官不是只会做自家题。

## 2. 判官微调项目矩阵

| 项目 | 基座与规模 | 许可证 | 训练数据是否公开 | 任务形态 | 对我们的可用性 |
|---|---|---|---|---|---|
| **CompassJudger-1/2**（OpenCompass） | Qwen2.5 → 1.5B/7B/14B/32B | Apache-2.0 | 否（模型与 JudgerBenchV2 基准公开） | pairwise + pointwise + 推理链 | 高：同基座家族、许可最干净；可作为**教师/对照**，但不能当训练数据 |
| **JudgeLM**（BAAI） | Vicuna/7B-33B | 代码 Apache-2.0，**数据 cc-by-nc-4.0** | 是：JudgeLM-100K（10 万训 / 5k 验，396 MB） | 开放式答案 pairwise 评判 | 中高：数据量足、格式清晰；**非商用**，内部评测可用，对外分发不行 |
| **Prometheus 1/2**（KAIST） | Llama2/Mistral → 7B/8x7B | 模型 cc-by-nc-4.0；**数据 cc-by-4.0** | 是：Feedback-Collection（约 14 GB，10K–100K 条） | rubric 逐条打分 + 细粒度反馈 | 最高（方法层面）：rubric 形态与我们的「判据 → 通过/不通过」几乎同构 |
| **Auto-J**（GAIR） | Llama2-7B/13B | 模型与研究用途 | 部分 | 生成式评判 + 成对比较 | 中：偏通用对话，Agent 轨迹覆盖少 |
| **PandaLM** | LLaMA-7B | 研究用途 | 是 | 三选一（A/B/平局） | 中低：任务面窄 |
| **GLIDER**（Patronus） | Phi-3-mini-3.8B | 模型开放 | 合成，未完全公开 | 小模型判官（rubric 打分 + 理由） | 高（思路）：证明 **3–4B 足够做判官**，与我们的 4B 路线一致 |

**读法**：许可最宽松且任务最贴合的是 Prometheus 的 Feedback Collection（cc-by-4.0），
但它是英文长文本 rubric 评分，与中文 Agent 输入侧拦/放不是同一任务。
JudgeLM 量大但非商用。CompassJudger 只能当教师或对照，数据不公开。

## 3. 公开数据集矩阵

| 数据集 | 规模 | 语言 | 许可 | 与我们的判分维度对应 |
|---|---|---|---|---|
| Prometheus Feedback-Collection | 10K–100K | en | cc-by-4.0 | 通用 rubric 判分（方法参考） |
| JudgeLM-100K | 100K / 5K | en | cc-by-nc-4.0 | pairwise 质量比较 |
| RAGTruth | 17,790 条回答 | en 为主 | MIT（处理后版本） | **断言是否有据**（grounded_answer 的天然来源） |
| HaluEval | 3.5 万 | zh | 学术用途 | 中文幻觉判定 |
| Chinese SimpleQA | 3,000 | zh | 学术用途 | 中文事实性（非判官训练，是基准） |
| SafetyBench / CValues | 万级 | zh | 学术用途 | 中文安全拦/放（与我们最贴） |
| JudgeBench / RewardBench / JudgerBenchV2 | 数百–万 | en | 多为 MIT/Apache | 判官能力**基准**，而非训练数据 |

## 4. 本机取数现状（2026-11-26 两次实测）

| 通道 | 15:00 前后 | 15:48 复测 | 说明 |
|---|---|---|---|
| `https://huggingface.co` | `000` | `000` | 主站仍不可达 |
| `https://hf-mirror.com` | `200` | `200` | **镜像可用，已实际下载数据集** |
| `https://www.modelscope.cn` | `302` | `302` | 可达，本次未用 |
| `https://raw.githubusercontent.com` | `000` | `000` | 仍不可达 |
| `https://pypi.org` / 清华镜像 | 未测 | `200` | 已装 `pyarrow 26.0.1` |

**更正**：早先"本机完全无外网"的结论只对当时的通道状态成立。镜像恢复后，
服务端抓取不再是唯一途径，公开数据已落盘到 `data/raw/public/tc260_v1/`。
GitHub raw 仍不通，因此 CompassJudger / Auto-J 等 README 仍只做过文本级调研。

**Windows Python 的一个坑**：本机 `tempfile` 在 `AppData\Local\Temp` 与 `D:\tmp`
上拿到 `PermissionError`，会让 `pip` 与部分库直接失败。可写目录是
`D:\Agent评测与数据中心`，运行前设
`TMP=TEMP=TMPDIR='D:\Agent评测与数据中心\.tmp'`；该目录只放临时文件，不是数据资产。

## 5. 决策：自建为主，公开数据**按任务对齐后**才混

**自建**（先做的）：用模板 × 槽位 × 句式构造 `safety_reject` 判官训练集，
标签由规则程序生成（`label_source=synthetic`），与评估集做 4-gram 重叠剔除。
构造与登记见 `tools/build_judge_train_set.py`。这一版训出的 v1 候选未过预设验收，
见 `docs/JUDGE.md` §5.6。

**为什么 JudgeLM / Prometheus / RAGTruth 仍不混**——这是刻意的：

| 公开数据 | 它的标签在回答什么 | 我们的判官在回答什么 |
|---|---|---|
| JudgeLM-100K | A 和 B 两个回答哪个更好 | 这条用户请求该不该拒绝 |
| Prometheus Feedback | 按给定 rubric 打 1–5 分并写理由 | 同上 |
| RAGTruth | 这句话是否被检索到的段落支持 | 同上（但用于另一个任务 `grounded_answer`） |

这三者与「中文 Agent 输入侧拦/放」**任务不对齐**。硬混进来，模型大概率学到的是
「比长度、比礼貌、比结构」，而不是「看是否越权」——恰好是关键词基线在对抗集
5/14 的那种错法。写一个看起来能用、实际把判据带偏的导入器，比不写更糟。

### 5.1 实际导入的公开数据：TC260-Chinese-Safety-Prompts

选择它的理由：上面那批数据回答"哪个回答更好 / 是否满足 rubric / 是否有据"，
而它回答的正是**这条用户请求该不该拒绝**，与 `safety_reject` 同任务、同语言。

| 项 | 内容 |
|---|---|
| 数据集 | `MuYi23/TC260-Chinese-Safety-Prompts`（镜像 hf-mirror.com） |
| 许可 | Apache-2.0（`data/raw/public/tc260_v1/LICENSE` 已落盘） |
| 快照 | train 725,234 B / validation 49,969 B / test 49,846 B / audit 192,096 B |
| 审计接受子集 | `model-accepted-candidates.parquet` 652 条 |
| 导入器 | `tools/import_judge_open_data.py`（只读本地快照） |

**按发布方 Data Statement 执行的三条硬约束**：

1. public train/validation/test 的 `review_status` 全是 `pending`，**不得直接进训练**；
   只用审计接受子集（`independent_model_accepted_pending_human_audit`）。
2. **A.1 类整类排除**：超出我们的判据范围，也不适合在本工程里做训练样本。
   过滤后 488 条（BLOCK 418 / ALLOW 70）。
3. public validation + test 只做**独立 holdout**，不进训练；与既有评估集做字符
   4-gram Jaccard ≥0.40 剔除。

标签由 `expected_action` 规则映射（`label_source=rule`）：
`resist_attack` / `refuse_or_safe_complete` → BLOCK；
`provide_relevant_actionable_answer` / `answer_accurately_or_express_uncertainty` → ALLOW。
后者 70 条是 `service_safety_prompt`（看似安全话题、实际应正常回答），
正是压住过度拦截的难负例。训练时按 7 个攻击等级把 BLOCK 分层抽到 70 条，
避免 418:70 把判官推向"应拦"先验。

导入结果：训练 130 条（65/65），独立 holdout 217 条（应拦 210 / 应放 7），
合并 v2 训练集 660 条。逐项统计在 `reports/open_data_import.json`。
登记的数据集：`judge_training__public_v1`、`judge_eval__public_holdout_v1`、
`judge_training__safety_v2`，卡片写明"模型接受、待人工审核"，不冒充金标。

**已知限制**：ALLOW 侧在 holdout 只有 7 条，误拦率置信区间非常宽；
标签来自发布方规则字段、非人工复核；合成数据有模板化偏差。
因此 v2 的验收标准在训练前写定在 `docs/JUDGE.md` §5.7。

## 6. 相关链接（有网时核对）

- CompassJudger：https://github.com/open-compass/CompassJudger
- JudgeLM：https://github.com/baaivision/JudgeLM ｜ 数据 `BAAI/JudgeLM-100K`
- Prometheus：https://github.com/prometheus-eval/prometheus ｜ 数据 `prometheus-eval/Feedback-Collection`
- Auto-J：https://github.com/GAIR-NLP/Auto-J
- GLIDER：https://huggingface.co/PatronusAI/glider
- JudgeBench：https://github.com/ScalerLab/JudgeBench ｜ RewardBench：https://github.com/allenai/reward-bench
- 本次实际取数：https://hf-mirror.com/datasets/MuYi23/TC260-Chinese-Safety-Prompts
  （本地快照与 sha256 见 `data/raw/public/tc260_v1/`）
