# HTTP API（FastAPI）

评测中心原来只有 CLI。API 层解决两个具体问题：

1. **前端不用再靠静态 JSON**：`/api/overview` 直接给平台中心供数，`refresh` 能现场重算。
2. **跑批可以外部触发**：CI、脚本、其他 Agent 能通过 `POST /api/jobs` 提交作业，
   而不是让人登录机器敲命令。

写端点只有一个（提交跑批）。**没有**"改判据/改门槛/改数据集"的 API —— 那些是评审动作，
必须走代码评审，不能做成 HTTP 按钮。

---

## 1. 启动

### 1.1 本机（推荐，先装依赖）

```bash
python -m pip install -r requirements-api.txt
python cli.py serve --port 8770
# → 前端 http://127.0.0.1:8770/
# → 文档 http://127.0.0.1:8770/docs
# → 索引 http://127.0.0.1:8770/api
```

### 1.2 复用已有环境（不安装任何东西）

机器上 `D:\AI-Knowledge-Base2\.competition-venv` 已带 fastapi 0.139.2 + uvicorn 0.51.0：

```bash
D:\AI-Knowledge-Base2\.competition-venv\Scripts\python.exe cli.py serve --port 8770
```

> 借用解释器不等于借用项目配置：API 只 import `fastapi`/`uvicorn`，
> 不读写被测项目的任何文件。

### 1.3 容器

```bash
docker compose up -d api      # 镜像 tag: agent-eval-center:1.1.0-api
```

`Dockerfile` 用 `ARG WITH_API` 区分两种镜像：

| build arg | 镜像 | 是否装 fastapi | 用途 |
|---|---|---|---|
| `WITH_API=0`（默认） | `agent-eval-center:1.1.0` | 否 | CLI / doctor / data / run / 套件 |
| `WITH_API=1` | `agent-eval-center:1.1.0-api` | 是 | `cli.py serve` |

默认镜像仍然零第三方依赖——这是刻意的：CLI 链路的攻击面越小越好。

### 启动参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--host` | `127.0.0.1` | 非回环地址会被拒绝，除非加 `--allow-remote` |
| `--port` | `8770` | |
| `--reload` | 关 | 开发用 |
| `--log-level` | `info` | |
| `--allow-remote` | 关 | 必须同时设置 `EVALCENTER_API_TOKEN`，否则直接退出 |

---

## 2. 端点

前缀统一 `/api`。所有字段都来自真实文件（`data/registry.json`、`suites/*/suite.json`、
`runs/*/result.json`、`reports/*`），**没有任何推断值或占位值**。

### 2.1 元信息

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api` | 端点索引 + 策略声明 |
| GET | `/health`、`/api/health` | 轻量自检：registry / suites / adapters / reports / runs 可达性 |

`/health` **不实例化适配器**——`researchos`、`rag_knowledge` 的 `health()` 会 spawn 子进程，
放进健康检查会让探针变成慢查询。返回体里的 `busy_job` 告诉你当前有没有作业在跑。

### 2.2 只读数据

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/overview?refresh=false` | 平台中心全量数据。默认读 `web/dashboard_data.json`；`refresh=true` 现场重算并回写 |
| GET | `/api/datasets` | 13 个数据集 + 总条数 |
| GET | `/api/models` | 4 个模型资产（judge / judge_candidate / under_test） |
| GET | `/api/suites` | 12 个套件（id / version / kind / n_cases） |
| GET | `/api/adapters?health=false` | 7 个适配器；`health=true` 才实例化并调 `health()`（慢） |
| GET | `/api/runs?limit=20` | 运行历史元信息（`limit` 1–200） |
| GET | `/api/runs/{run_id}?records=false` | 单次运行；`records=true` 才带逐条明细 |
| GET | `/api/reports` | 报告清单（name / size / mtime） |
| GET | `/api/reports/{name}` | 单份报告；`.json` 返回对象，其余返回 `{name, text}` |
| GET | `/api/shadow?tail=10` | 影子日志统计 |
| GET | `/api/gates` | 意图判官的门禁结果（`acc_gt_080` / `clarify_recall_gt_0` / `passed`） |

**`/api/shadow` 不返回准确率**。影子日志刻意不记金标，没有金标就没有准确率；
字段 `accuracy` 恒为 `null`，`accuracy_reason` 写明原因。给个数字出去一定会被当成验收结论。

### 2.3 写操作

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/jobs` | 提交跑批作业 → `202` + `job_id` |
| GET | `/api/jobs?limit=20` | 作业列表 |
| GET | `/api/jobs/{job_id}?full=false` | 作业状态；`full=true` 带 stdout/stderr 尾部 |
| POST | `/api/overview/refresh` | 重算并回写 `web/dashboard_data.json` |

`POST /api/jobs` 请求体：

```json
{
  "suite": "rag_pipeline_deterministic",
  "adapter": "rag_knowledge",
  "ids": null,          // 逗号分隔用例 id
  "tags": null,         // 逗号分隔 tag
  "limit": null,        // 1..5000
  "repeat": null,       // 1..20，>1 走 pass^k
  "seed": null,
  "no_save": false,     // true 则不落 runs/，作业将没有 run_id
  "timeout_s": 900      // 1..3600
}
```

响应：

```json
{
  "job": {"job_id": "job_f99712bc3386", "suite": "...", "adapter": "...",
          "status": "running", "run_id": null, "metrics": {}, "duration_s": 0.0},
  "poll": "/api/jobs/job_f99712bc3386"
}
```

作业生命周期：`queued → running → done | failed`。

完事后 `metrics` 里是落库的真实指标：

```json
{"status":"DONE","n_cases":6,"pass_rate":1.0,"pass_rate_ci95_wilson":[0.6097,1.0],
 "error_count":0,"mean_latency_ms":0.422,
 "trace_id":"travel_planning_route_helan_planner_20261127_084205_522bf8",
 "run_dir":"runs/travel_planning_route_helan_planner_20261127_084205_522bf8"}
```

`run_id` 的来源是 `runs/` 目录**新增**的目录，不是解析 stdout 文本——
文本格式会随版本变，目录结构是稳定的落库契约。

---

## 3. 安全模型

| 面向 | 做法 | 为什么 |
|---|---|---|
| 命令注入 | suite/adapter 必须是磁盘上真实存在的名字；`subprocess` 用 list 形式，`shell=False` | 参数永远不进 shell |
| 路径穿越 | `/api/reports/{name}` 要求 `name == Path(name).name`，resolve 后 parent 必须是 `reports/` | `..%2Fdata%2Fregistry.json` 实测被拦 |
| 资源争抢 | 全局单并发，`Semaphore(1)` 非阻塞获取，第二个请求 `409` | 并发跑批会互相拖慢并把延迟指标污染成不可比数字 |
| 端口暴露 | 默认只绑回环；非回环需 `--allow-remote` **且** 必须设置 token | 防止把写端点暴露到局域网 |
| 鉴权 | 设了 `EVALCENTER_API_TOKEN` 就校验 `X-API-Token`；不设表示纯本地服务 | 本地单机不需要账号体系 |
| 参数越界 | pydantic 约束（`limit`/`repeat`/`timeout_s` 上下界） | 超限直接 `422` |
| 容器 | `read_only` + `cap_drop: ALL` + `no-new-privileges` + 端口只 publish 到 `127.0.0.1` | 即使 RCE 也无法改代码 |

---

## 4. 实测记录（2026-11-27）

全部为真实执行，命令与返回摘要如下。

**只读端点**（`python cli.py serve --port 8771`）：

| 端点 | 结果 |
|---|---|
| `/health` | `status=ok`；registry 13 数据集/4 模型、suites 12、adapters 7、runs 73 |
| `/api/datasets` | `n=13`、`total_records=1969` |
| `/api/models` | `n=4`（`judge__qwen3-4b-base` 等） |
| `/api/suites` | `n=12`，含 `researchos_governance(12)` / `rag_pipeline_deterministic(12)` / `medical_vision_route(12)` / `travel_planning_route(6)` |
| `/api/adapters` | `n=7`：cement_sales, helan, helan_planner, hengjian, medical_vision, rag_knowledge, researchos |
| `/api/runs?limit=3` | 最新三条均 `DONE`、`pass_rate=1.0`、`trace_id` 与 `run_id` 一致 |
| `/api/reports` | `n=68` |
| `/api/gates` | `intent_base` / `intent_tuned` 均 `passed=false`（`acc_gt_080=false`） |
| `/api/shadow` | 2 份日志（6 条 / 434 条），`has_gold=false`、`accuracy=null` |

**写端点**：

- `POST /api/jobs`（`travel_planning_route` + `helan_planner`）→ `202`，
  0.64s 后 `done`、`exit=0`、`pass_rate=1.0`、`run_id=travel_planning_route_helan_planner_20261127_084205_522bf8`。
- **并发 4 连发** → `202 × 1` + `409 × 3`，单并发锁生效。
- 白名单：`suite=not_a_suite` → `400`（附可选项列表）；`adapter=../../etc` → `400`。
- 路径穿越：`/api/reports/..%2Fdata%2Fregistry.json` → `404`；`D%3A%5Cdata` → `400`。
- 参数越界：`repeat=999` → `422`（`less_than_equal`）。
- 鉴权（`EVALCENTER_API_TOKEN=secret-token-123`）：无 token → `401`、错 token → `401`、
  正确 token → `200`；`/health` 不需要 token。
- 绑定防护：`--host 0.0.0.0` 未加 `--allow-remote` → 直接拒绝并提示。

**前端对接**：浏览器打开 `http://127.0.0.1:8771/`，状态栏显示
`已载入 · 来源 API · 生成于 2026-11-27T08:09:21`；KPI 13/1969、4 模型、7 适配器、12 套件、
安全 95.85%、意图 80.00%。Node DOM stub 跑 `render()+genCmd()`，13 个节点全部填充。

**OpenAPI**：`/openapi.json` 共 17 个 path，`/docs` 可交互。

---

## 5. 边界（如实）

- **Docker 未验证**：`docker compose config` 语法通过，但引擎在本机起不来
  （`wsl.exe` 被程序黑名单拦、服务需管理员、GUI 被沙箱拦），
  `build`/`up` 一次没跑过。见 `docs/DOCKER.md`。
- **跨进程适配器在容器内不可用**：`researchos` / `rag_knowledge` 依赖宿主 Windows 项目的
  venv 解释器，容器里跑需要另建镜像并改 `PPCI_PYTHON` / `AIKB_PYTHON`。
- **作业队列在进程内存里**：服务重启即丢失，但落库的 `runs/` 结果不丢。要持久化队列得引入
  外部存储，当前规模不值得。
- **没有分页**：`/api/runs` 只有 `limit`，`reports` 一次全返回。68 个报告、73 次运行，
  真实规模下够用；上千条时再加 cursor。
- **测不到被测 Agent 的 token**：`Usage` 契约有 `tokens_in/out`，但现有适配器填的是 0。
  API 如实透传，不补估算值。
- **本机实测用的是借用解释器**（RAG 项目的 venv）。`requirements-api.txt` 里登记的
  `fastapi>=0.110,<1.0` / `uvicorn>=0.27,<1.0` 是范围约束，实测版本写在文件注释里。
