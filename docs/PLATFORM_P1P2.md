# P1 + P2 交付说明（2026-11-26）

> 本文件登记本轮实际改动、验证证据、未接入项。所有结论可复现，不把规划写成已完成。

## P1-a 本地 token 计量 + 全链路 trace_id

| 改动 | 文件 | 事实 |
|---|---|---|
| 判官 token 计量 | `judges/local_qwen.py` | `self.usage` 记录 prompt_tokens（attention_mask 真实计数，非估算）、batches、calls |
| 计量进报告 | `tools/center_evaluate.py` | `judge_usage` 字段写进报告；tokens_out=条数（单 token 分类） |
| 影子判官计量 | `judges/shadow.py` | 影子 `usage` 进返回值与 `payload.shadow` |
| trace_id 契约 | `core/contracts.py` | `RunContext.trace_id` 默认=run_id，向后兼容 |
| 报告串联 | `core/runner.py` | `metrics.trace_id` 写入 run 报告 |
| 影子串联 | `judges/shadow.py` / `tools/center_evaluate.py` / `cli.py` | `--shadow-trace-id` 透传，写入每条影子日志 |

**验证（真实 XPU，3 条冒烟）**：
- `judge_usage.prompt_tokens=978 / calls=3 / tokens_out=3`（`reports/center_evaluate__smoke3__local.json`）；
- 影子日志 `trace_id=TRACE-P1-TEST` 落盘（`_resume_work/shadow_verify/real_shadow.jsonl`）；
- `tools/verify_shadow_mode.py` 重跑 PASS：开关影子前后 `summary/cascade/parts/details` 逐字节相同，
  token/trace 字段是**附加信息**，未影响判分。

## P1-b / P2 前端评测平台中心

| 改动 | 文件 | 事实 |
|---|---|---|
| 数据聚合 | `tools/build_dashboard_data.py` | 只读 registry/reports/runs/adapters/suites，每条带 source |
| 前端页面 | `web/index.html` | 单文件、零外部依赖；KPI、判官成绩单、门禁、token、运行历史、影子日志、数据中心、接入矩阵、套件清单、不可计算指标、跑批命令生成器 |

**安全边界**：页面只读；"跑批命令生成器"只拼命令字符串供复制，**不执行任何命令、不发请求**。
无金标的"建议准确率"显示"不可计算"并给出原因，不伪造。

**验证**：
- HTTP 冒烟：`index.html` 200 (9795b)、`dashboard_data.json` 200 (31104b)；
- 浏览器实测：标题/KPI（13 数据集、4 模型、5 Agent、10 套件）正确渲染；
- Node DOM stub 真实执行 `render(data)`：12 个节点全部填充，含 medical_vision / travel_planning_route 行，
  命令框生成 `python cli.py run --suite safety_guard --adapter cement_sales`。

## P2 新增接入的 Agent（真实源码入口 + 真实跑批）

| Agent | 入口（真实） | 套件 | 结果 |
|---|---|---|---|
| 医疗影像研究知识库 | `AI-Knowledge-Base2/domains/medical_vision/query.py::route_query` + `taxonomy.py::classify_task/supports_zhou123` | `medical_vision_route`（12 例） | 12/12 PASS，0.32ms，0 异常 |
| 文旅规划 | `AI-Knowledge-Base2/agents/travel_agent.py::TravelAgent.plan` | `travel_planning_route`（6 例） | 6/6 PASS，0.45ms，0 异常 |

**如实边界（重要）**：
- 两个套件的金标是**按被测函数文档规则手写的集成单元测试**，不是独立人工标注的能力验收，
  pass_rate 只表示 adapter 正确调用并归一化被测函数输出；
- 医疗自带 20 条 benchmark 的 expected 属检索/证据层口径，与路由输出**不可直接比较**，未伪造该对比；
- 文旅 planner 用**固定公开证据 fixture**（非真实知识库检索），仅验证证据消费逻辑；
  实测被测函数不识别中文数字天数（"两日游"仍报缺 days），金标如实按真实行为书写；
- 医疗 suite 的 MV10 初版手写金标误把中文"综述"当 survey，实测函数为 instance_segmentation，
  已按规则文档修正并在 suite meta 的 `gold_correction_log` 登记；未改被测函数、未改判分口径、未增删用例。

## 未接入（如实列出，不伪造整合）

| Agent | 状态 | 原因 / 前提 |
|---|---|---|
| 通用问答 / RAG 知识问答 | **未接入** | 检索源为本地知识 API（127.0.0.1:8000），实测不可用；需先启动 `AI-Knowledge-Base2/api/app.py` 并配好依赖 |
| LED 检索系统 | **未接入** | 本轮 D 盘扫描未唯一定位到独立项目目录，待用户确认路径 |
| 销售论 / Agent 平台研发 | **未接入** | 口述提及，未在顶层目录唯一定位，待确认 |
| 数学建模论文生成 | **未接入** | 存在 `writing_agent.py` 与 `数学建模论文产出/` 目录，但缺可确定性判分的金标，贸然接入只会造出无意义的分数 |
| 衡鉴 / 贺兰 / 砼智销 | 已接入（原有） | 此前已跑通，本轮未改动 |

## 红线（本轮未触碰）

- 未改任何判据/门槛，未打意图判官 v2，未换独立集；
- 未给判官加采样 temperature（判官仍是单 token logits argmax）；
- 未改被测项目任何源码（adapter 只注入 sys.path / cwd / 证据 fixture）；
- 未把规划当已完成，未伪造无金标指标的准确率。

## 复现命令

```powershell
cd D:\SilverCup-Agent\.evalcenter_store\center
python -m py_compile cli.py core\contracts.py core\runner.py judges\local_qwen.py judges\shadow.py tools\center_evaluate.py tools\build_dashboard_data.py adapters\medical_vision\adapter.py adapters\helan_planner\adapter.py
python tools\verify_shadow_mode.py
python cli.py run --suite medical_vision_route --adapter medical_vision --no-save
python cli.py run --suite travel_planning_route --adapter helan_planner --no-save
python tools\build_dashboard_data.py
python -m http.server 8765 --bind 127.0.0.1   # 然后浏览器打开 web/index.html
```
