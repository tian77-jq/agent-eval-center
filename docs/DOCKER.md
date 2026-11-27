# Docker 容器化 —— 现状与操作手册

> 最后更新：2026-11-27 08:10
> **状态：交付物已完成，容器构建与运行未验证（宿主机 Docker 守护进程未能启动）。**

## 一、诚实说明：这部分没做完，卡在哪

| 尝试 | 结果 |
|---|---|
| `docker --version` / `docker compose version` | ✅ Docker 29.8.0 / Compose v5.5.1，CLI 已装 |
| `docker info` | ❌ `failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine` |
| 启动 Docker Desktop（GUI） | ❌ 被沙箱安全策略拦截，无法发起审批 |
| `Start-Service com.docker.service` | ❌ 需要管理员权限（`无法打开计算机"."上的服务`） |
| `wsl -l -v` | ❌ **`wsl.exe` 被机器安全策略列入程序黑名单**，直接禁止执行 |

结论：Docker Desktop 的 Linux 引擎依赖 `com.docker.service` + WSL2，而
**WSL 被安全策略黑名单封死、服务启动需管理员、GUI 启动被沙箱拦**，三条路我这边都走不通。
所以：

- ✅ 已完成：`Dockerfile`、`.dockerignore`、`docker-compose.yml`（`docker compose config` 语法校验通过）
- ❌ 未完成：`docker compose build`、镜像体积、容器内自检、`docker run` 冒烟
- ⚠️ 下面所有「预期行为」都是设计意图，**不是实测结果**，请勿引用为已验证

## 二、需要您做的一步

1. 双击 `C:\Program Files\Docker\Docker\Docker Desktop.exe`，等托盘图标变绿（引擎就绪）；
   - 若提示 WSL 相关错误，需在「安全中心 → 命令安全 → 程序黑名单」里放开 `wsl.exe`；
   - 若提示需要权限，右键以管理员身份运行一次。
2. 告诉我一声，我立刻执行 `docker compose build` + `docker compose run --rm verify`，并把真实输出贴给您。

## 三、镜像设计（为什么这么写）

评测中心 `core / suites / adapters / rules / cli` **全部只依赖 Python 标准库**
（判官侧的 torch/peft 是唯一第三方依赖，且只在 `judges/local_qwen.py` 里懒加载）。
HTTP API 层（`api/`）需要 fastapi + uvicorn，所以用 **build arg 分两个镜像**：

```dockerfile
ARG WITH_API=0
RUN if [ "$WITH_API" = "1" ]; then pip install -r requirements-api.txt; fi
```

| build arg | 镜像 tag | 装 fastapi | 用途 |
|---|---|---|---|
| `WITH_API=0`（默认） | `agent-eval-center:1.1.0` | 否 | CLI / doctor / data / run / verify |
| `WITH_API=1` | `agent-eval-center:1.1.0-api` | 是 | `cli.py serve`（HTTP API + 前端） |

`docker compose` 里 `center` / `verify` 用前者，`api` 用后者，互不影响。
默认镜像保持零第三方依赖是刻意的——CLI 链路的攻击面越小越好。

其余：

- 基础镜像 `python:3.12-slim`；
- 内置 `data/`（金标数据集仅 3.5M，套件运行必需），排除 `out/`（148M LoRA 权重）；
- `runs/` `reports/` `web/` 用 bind mount 落到宿主，容器只读代码；
- 非 root（uid 10001）、`cap_drop: ALL`、`no-new-privileges`、`read_only: true` + tmpfs；
- `HEALTHCHECK` 用 `python cli.py doctor`（只读自检）；`api` 服务改用 `urllib` 探 `/health`；
- `api` 端口只 publish 到宿主 `127.0.0.1:8770`，即使 token 用默认值也不进局域网。

## 四、能覆盖什么 / 不能覆盖什么

| 能力 | 容器内 | 说明 |
|---|---|---|
| `cli.py doctor` / `data verify` / `data list` | ✅ | 纯 stdlib |
| `tools/verify_shadow_mode.py`（影子非侵入验证） | ✅ | 用测试替身，不需要 torch |
| `tools/build_dashboard_data.py`（看板数据） | ✅ | 读 runs/reports 卷 |
| `tools/verify_api.py`（API 冒烟） | ✅（仅 api 镜像） | `WITH_API=1` 才有 fastapi |
| `cli.py serve`（HTTP API + 平台中心） | ✅（仅 api 镜像） | `docker compose up -d api` |
| `cli.py run --suite <无torch套件> --adapter <纯python适配器>` | ✅ | 取决于适配器 |
| `cli.py center evaluate --policy local`（本地 4B 判官） | ❌ | 需要 torch/peft/Intel XPU，请在宿主 XPU 环境跑 |
| `adapters/researchos`（子进程调宿主 venv） | ❌ | 依赖 Windows 项目自带 `.venv` 解释器 |
| `adapters/rag_knowledge`（子进程调宿主 venv） | ❌ | 同上（`.competition-venv`） |

> 后两者若要在容器内跑，需另建**包含被测项目依赖的 Linux 镜像**，把被测项目一起装进去，
> 再把 `PPCI_PYTHON` / `AIKB_PYTHON` 指向容器内解释器（compose 里已留注释位）。

## 五、命令速查（待守护进程就绪后执行）

```bash
cd D:\Agent评测与数据中心

docker compose build                     # 构建
docker compose run --rm center suites    # 容器内列套件
docker compose run --rm verify           # 容器内自检：doctor + data verify + 影子验证 + 看板数据
docker compose run --rm center data verify
docker image ls agent-eval-center

# HTTP API（WITH_API=1 的镜像）
docker compose up -d api
curl -s http://127.0.0.1:8770/health
curl -s -H "X-API-Token: evalcenter-local" http://127.0.0.1:8770/api/datasets
docker compose logs -f api
docker compose down
```

> `docker compose config --quiet` 已实测通过（含 `api` 服务的 env/healthcheck/ports 解析）；
> 但 `build` 与 `up` **一次都没跑过**，因此上面这些命令的真实输出目前无法提供。

## 六、若守护进程始终起不来的降级方案

容器化的价值是「环境可复现 + 隔离」。若 Docker 一直不可用，等价降级：

1. **依赖冻结**：`pip freeze` 导出判官环境（XPU venv），写入 `requirements-xpu.txt`；
2. **一键自检脚本**：把 compose 的 `verify` 那串命令写成 `tools/verify_all.ps1`，宿主机一键跑；
3. **产物归档**：`runs/` + `reports/` 打 tar 归档，保证结果可追溯。

这三条不依赖 Docker，能在任何机器复现「同一套检查」。需要的话我现在就补 2 和 3。
