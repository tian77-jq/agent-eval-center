# 开源评测框架参照矩阵

> 记录日期：2026-11-26
> 目的：说明本中心的每个结构决策**对应哪个已有实践**，以及**为什么有的没抄**。
>
> 诚实前提：以下参照来自各项目的**公开文档与设计描述**，不是逐行读源码后的复刻。
> 本中心没有引入任何第三方依赖，也没有拷贝任何 GPL/AGPL 代码；借鉴的是抽象与约定。

---

## 1. 结论

本中心与这些框架不是替代关系。它们解决「评测通用大模型 / 通用 LLM 应用」，
本中心解决「评测四个自研业务 Agent，且要能拒绝无意义的评测」。

真正被借鉴的只有三件事，其余都是本地化取舍：

1. **数据集与判分器分离**（inspect_ai）；
2. **数据完整性硬校验 + 版本号可追溯**（lm-evaluation-harness、Croissant）；
3. **重复采样的双口径**：pass@1 与 pass^k（τ-bench）。

---

## 2. 参照矩阵

| 项目 | 许可 | 它解决什么 | 借鉴了什么 | 落地位置 | 明确拒绝的部分 |
|---|---|---|---|---|---|
| [EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | MIT | 学术基准的统一执行与结果可比 | 任务带版本；数据集完整性校验；样本级日志 | `core/dataset.py`（sha256 硬校验）、`runs/*/records.jsonl` | YAML 任务定义、few-shot 采样、指标库、HF Hub 上传 |
| [UKGovernmentBEIS/inspect_ai](https://github.com/UKGovernmentBEIS/inspect_ai) | MIT | 评测流程的模块化：`Task = dataset + solver + scorer` | 数据集可被多个 scorer 复用；scorer 与数据解耦 | `suites/*/suite.json` 的 `datasets` 引用 + `scoring` 分离 | Solver 抽象、沙箱执行、日志查看器、并行调度 |
| [promptfoo/promptfoo](https://github.com/promptfoo/promptfoo) | MIT | 提示词/应用回归测试，声明式断言进 CI | 断言分层（确定性 → 结构 → 语义）；失败即非零退出码 | `core/suite.py` 的 12 种声明式条件；`cli.py` 返回码 2/3 | 红队样本自动生成、LLM 评审断言（无 API key，见 §5） |
| [explodinggradients/ragas](https://github.com/explodinggradients/ragas) | Apache-2.0 | RAG 质量拆成检索侧与生成侧 | 「忠实度 = 有据断言数 / 总断言数」这一可计算口径 | 设计阶段：`grounded_answer` 套件（见 §4 未完成项） | LLM-as-Judge 打分、embedding 相似度 |
| [MLCommons Croissant](https://mlcommons.org/croissant/1.0) | 规范 CC BY-ND / 工具 Apache-2.0 | 数据集机器可读元数据 | 元数据四层（基本信息 / 文件+校验和 / 字段 / 语义化版本） | `data/manifests/*.json`（**子集实现**，非完整合规） | JSON-LD 全量、recordSet 抽取规则、defaultWorkflow |
| [sierra-research/τ-bench](https://github.com/sierra-research/tau-bench)（arXiv:2406.12045） | MIT | 工具型 Agent 的可靠性，而非单次成功 | `pass^k`：同一任务 k 次全过才算稳定 | `core/metrics.py::repeat_block`、`cli.py run --repeat k` | 模拟用户、数据库终态比对、领域 API 沙箱 |

---

## 3. 逐项说明：借了什么，为什么

### 3.1 数据集与判分器分离（inspect_ai）

inspect_ai 把一次评测拆成 dataset / solver / scorer，好处是同一批样本能换判据重跑。
本中心原来的套件是自包含 JSON：题和判分写在一起，后果是

- 同一批 112 条意图用例只能被一种判分消费；
- 数据中心无从接入——数据没有独立身份，`cards/` 无从对应。

改造后：`suite.json` 用 `datasets: [{id, path, sha256, version, card}]` 引用
`data/curated/*.jsonl`，`scoring` 保持不变。首个改造样本是 `intent_clarify`：
112 条用例逐字段等价校验通过，复跑结果 0.96 / 1.00 与改造前一致。

**没有抄 solver 抽象。** 原因是本中心的"求解器"就是被测 Agent 自己，
适配器已经承担了这层职责，再加一层只会多一层间接。

### 3.2 完整性硬校验（lm-eval + Croissant）

lm-eval 提供 `--check_integrity` 作为**可选开关**。本中心改成**默认强制**，
理由是本地的一个特殊约束：**判分规则是数据，不是代码**。
`scoring` 里的 `expect: "expect.clarify"` 指向的就是数据里的 `label` 字段——
数据被改，判分口径就变了，但分数看起来毫无异常。这是最难发现的一类事故。

实现：`suite.json` 记录数据集 sha256，加载时比对，不一致直接抛错并给出处置建议；
临时排查可设 `EVALCENTER_ALLOW_DRIFT=1` 绕过（会记进运行备注）。

Croissant 只实现子集，并在 manifest 里显式写 `conformsToSubset`，
**不冒充完整 Croissant 合规**。完整规范要求 recordSet 抽取规则与 workflow，
本中心不消费这两项，写了也是装饰。

### 3.3 pass@1 与 pass^k（τ-bench）

τ-bench 的核心洞察：单次成功率会高估可靠性。同一任务做 10 次，
「至少成功一次」和「每次都成功」是两个完全不同的工程问题。

本中心的实现只借指标定义，不借它的模拟用户与数据库终态：

```
cli.py run --suite <s> --adapter <a> --repeat k
→ metrics.repeat = {pass_at_1, pass_hat_k, flaky_count, flaky_case_ids, ...}
```

**当前实测结论必须如实写清**：在砼智销 / 贺兰 / 衡鉴三个适配器上，
`pass^k == pass@1`、抖动用例为 0。原因不是"稳定性好"，而是这三套适配器
**是确定性规则系统**，没有随机采样——重复运行本来就该得到相同结果。
这条轴的价值要等接入带大模型采样的适配器才会显现；现在它只证明
「重复执行链路正确、不会凭空造出抖动」。

一个连带的口径修正：k>1 时主指标分母必须是**用例数**（取首次尝试），
不能是执行次数，否则置信区间会被虚窄。这一点也是这次改出来的真 bug。

### 3.4 声明式断言（promptfoo）

沿用「断言是配置不是代码」：12 种条件类型写在 `scoring.checks` 里，
支持 `required: false` 的诊断项与 `skip_if_missing` 的可选期望值。
一个具体例子：`intent_clarify` 的 `answerable_not_abstained` 是诊断项而非必需项，
因为一个"从不作答"的 Agent 能靠少说话满足澄清判据——这类结构性漏洞
必须在报告里同时呈现，不能让单个通过率掩盖。

**没抄 LLM 评审断言**：需要外部模型与 API key，本中心当前不具备，
硬上会得到一个不可复现、成本不透明的判分器。这是已知缺口，不是已完成项。

---

## 4. 明确未完成（不许当成已完成）

| 项 | 状态 | 卡在哪 |
|---|---|---|
| `grounded_answer` 套件（ragas 的忠实度口径） | 未实现（空占位目录已删） | 需要一份"断言→证据片段"的确定性对齐器；衡鉴的 `grounded.compose` 只覆盖数字审计，不足以支撑通用套件 |
| `memory_context` 套件 | 未实现（空占位目录已删） | 需要跨项目同构的记忆召回判据；目前只有衡鉴有可用的记忆夹具 |
| `performance` / `resilience` 套件 | 不做成套件 | 性能与稳定性是运行轴（`--repeat`、延迟统计），不是题集；建目录会假装有覆盖 |
| ResearchOS 适配器 | **已闭合：不可接** | `D:\项目证据包\01-ResearchOS\README.md` 明写"完整源码在私有仓库"，本机只有 README / EVIDENCE-MAP / verify.sh 三个文件。`D:\PPCIRESEARCH` 是另一个项目（PPCI Research OS，认知控制研究程序，自述 0 科学结果），不是它；`D:\AI-Knowledge-Base2` 是知识库基础设施。没有源码就没有被测入口，不做猜测式接线 |
| LLM-as-Judge 判分 | 未实现 | 无 API key；且会引入不可复现性 |
| 完整 Croissant 导出 | 未实现 | 只做了子集，缺 recordSet 抽取与 workflow |

---

## 5. 与它们的关键差异

| 维度 | 通用框架 | 本中心 |
|---|---|---|
| 被测对象 | 模型（输入输出文本） | 有状态、有业务规则、有域边界的 Agent |
| 不适用时 | 通常照跑，得低分 | 适配器声明 `supported_suites` / `domains`，**开跑前拒绝**，不产出假分数 |
| 判分来源 | 框架内置指标 | 优先复用被测项目自己的判据（`native_verdict`），不重写断言 |
| 报告的默认读者 | 研究者 | 需要向业务方解释"这个分数能说明什么、不能说明什么" |

第三条是本中心与它们最大的不同：贺兰的 40 例直接调用原 `run_40.judge`，
衡鉴的三套直接调用原 `tools/eval_*_gold.py::run_case`。
这样迁移**不会**因为"评测中心判据写得更宽松"而虚高。
