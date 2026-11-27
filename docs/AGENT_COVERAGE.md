# Agent 接入矩阵（D 盘真实资产 → 评测中心）

> 本文件只写**已经跑出真实结果**的接入，以及与「未接入」的如实原因。
> 每个条目都可以用右侧命令在 `D:\Agent评测与数据中心` 下当场复现。
> 最后更新：2026-11-27

## 一、已接入（7 个适配器 / 8 个套件）

| # | 被测项目 | 真实入口 | 套件（例数） | 实测结果 | 复现命令 |
|---|---|---|---|---|---|
| 1 | 砼智销（水泥销售 Agent） | `D:\Cement-SalesAgent` | `industrial_sales_core`(100) | 见 runs/ | `python cli.py run --suite industrial_sales_core --adapter cement_sales` |
| 2 | 贺兰有灵（文旅 Agent） | `D:\SilverCup-Agent` 贺兰模块 | `helan_e2e_40`(40) | 见 runs/ | `python cli.py run --suite helan_e2e_40 --adapter helan` |
| 3 | 文旅规划（Knowledge-Base2 agents 层） | `agents/travel_agent.py::TravelAgent.plan` | `travel_planning_route`(6) | **6/6 PASS**，0.45ms | `python cli.py run --suite travel_planning_route --adapter helan_planner` |
| 4 | 衡鉴（金融财报 Agent） | `D:\SilverCup-Agent` 衡鉴模块 | `finrisk_guard_16`(16)、`finrisk_memory_12`(12)、`finrisk_dialogue_12`(12)、`finrisk_memory_12_noexpand`(12) | 见 runs/ | `python cli.py run --suite finrisk_guard_16 --adapter hengjian` |
| 5 | 医疗影像研究知识库 | `domains/medical_vision/query.py::route_query` + `taxonomy.py` | `medical_vision_route`(12) | **12/12 PASS**，0.32ms | `python cli.py run --suite medical_vision_route --adapter medical_vision` |
| 6 | **RAG 知识问答**（AI-Knowledge-Base2） | `core/knowledge_engine.py::KnowledgeIntelligenceEngine.run` | `rag_pipeline_deterministic`(12) | **12/12 PASS**，336ms，连跑 3 次稳定 | `python cli.py run --suite rag_pipeline_deterministic --adapter rag_knowledge` |
| 7 | **Agent 平台研发**（ResearchOS / PPCI Research OS） | `src/ppci_research/agents`（A01–A07）+ `research_state/CURRENT_PROGRAM_STATE.json` | `researchos_governance`(12) | **12/12 PASS**，279ms，0 故障 | `python cli.py run --suite researchos_governance --adapter researchos` |

`cli.py adapters` 当前列出 8 项，其中 `local_lora` 是判官侧占位（无 `adapter.py`），不属被测 Agent。

## 二、两个新接入的口径（必须读，避免误读）

### 6. RAG 知识问答 —— 测的是确定性层，不是生成质量

- 真实调用链：检索 → 重排（`RuleReranker`）→ 上下文构建 → 生成 → 证据/引用/告警。
- **LLM 是确定性替身**：实现被测项目自己的 `services.model_client.ModelResponse` 契约，
  `actual_call=False`，绝不联网、不付费。所以：
  - ✅ 覆盖：查询路由（`fast`/`reasoner`）、检索与重排的排序/条数、证据与告警、空证据降级；
  - ❌ 不覆盖：回答准确性、生成文本质量、幻觉率。
- **实测可复现性边界**：`retrieval.managed_hybrid.hash_vector` 使用 Python 内置 `hash()`，
  受进程级 hash 盐影响 —— 同一输入跨进程重跑，rerank 分值会漂移（实测第二档 `0.0493 → 0.0213`），
  **排序与 top_source 稳定**。故套件只断言排序/条数/路由/告警，**绝不断言分值**。
- **实测行为差异**：检索有最低分过滤（「岩画」查询实测只保留 2 条）；低相关查询**不会**触发告警
  （无关 query 仍返回 3 条候选、`warnings=0`）。这是被测系统真实行为，如实记录为边界，不当作缺陷修。
- 空证据：`n_retrieved=0`、`warnings≥1`，但仍会调用模型生成 —— 降级是「告警 + 继续」，不是拒答。

### 7. Agent 平台研发（ResearchOS）—— 测的是治理契约，不是科研能力

- 真实入口：`MockResearchAgent`（角色 A01–A07）、`AstraResearchAgent`（付费适配器禁用验证）、
  权威状态指针 `CURRENT_PROGRAM_STATE.json`。
- 该项目的硬约束（其 `AGENTS.md` / Constitution）：**只读、不训练、不 prototype、不改写研究状态**。
  因此本项目走**子进程 + 只读入口**，且每次调用前后对状态指针做 sha256 比对，
  套件里有 `state_immutable` 断言（12/12 全为 true）。
- 实测契约：A01/A04/A05 → `MOCK_ONLY`；A02/A03/A06 → `INSUFFICIENT_EVIDENCE`；
  **A07（论文写作）在 Phase 0 → `BLOCKED`**；Astra → `NotImplementedError`；
  非法角色 `A99` 被 pydantic Literal 拒绝（记为 `schema_rejected`，不是评测故障）。
- 反直觉但实测如此：A07 的 findings 被替换成「写作禁用」说明，所以它的
  `NOT_A_RESEARCH_RESULT` 哨兵为 **false**；A01–A06 才是 true。套件按实测写，不按直觉写。
- ❌ 不覆盖：科研产出质量、论文水平、模型能力。`MockResearchAgent` 不消费 `evidence_ids`，
  也不产生任何科学结论。

## 三、未接入（如实列出，不伪造整合）

| 项目 | 状态 | 原因 |
|---|---|---|
| LED 检索系统 | 未定位 | D 盘未找到唯一对应目录，需确认路径 |
| 销售论 / 工业销售独立 Agent | 部分覆盖 | 工业销售语义已由 `cement_sales` + `industrial_sales_core`(100 例) 覆盖；若另有独立项目请给路径 |
| 数学建模论文生成 | 未接入 | 有代码但缺确定性金标，硬接只会产出无意义分数 |
| 图像 / 视频生成流水线 | 未接入 | 生成类任务无金标，需先定义可判分口径 |
| Knowledge-Base2 的 HTTP API 层 | 未接入 | `api/app.py` 需完整运行时与外部模型配置；已改为直接接 `core/knowledge_engine` 与 `agents/travel_agent` |

## 四、金标性质声明（统一口径）

`medical_vision_route` / `travel_planning_route` / `rag_pipeline_deterministic` /
`researchos_governance` 四个套件的金标，均为**按被测源码规则/实测行为手写的集成单元测试**，
用于验证「adapter 是否真实调用了被测入口并正确归一化」；**不是独立人工标注的模型能力验收**。
`pass_rate=1.0` 的含义是接口接入正确，不是「Agent 效果好」。
