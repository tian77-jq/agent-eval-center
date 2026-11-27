"""评测中心 HTTP API（FastAPI）。

跑法（在评测中心根目录）：

    uvicorn api.server:app --host 127.0.0.1 --port 8770
    # 或
    python cli.py serve --port 8770

挂载关系：`/` 是平台中心前端（web/index.html），`/api/*` 是数据与作业接口，
同源，所以前端不需要 CORS。

写操作只有一个：`POST /api/jobs` 提交跑批，且必须命中白名单。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

CENTER = Path(__file__).resolve().parents[1]
if str(CENTER) not in sys.path:
    sys.path.insert(0, str(CENTER))

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from api.jobs import DEFAULT_TIMEOUT_S, MANAGER, allowed, python_executable  # noqa: E402

APP_VERSION = "1.0.0"
DATA = CENTER / "data"
REPORTS = CENTER / "reports"
RUNS = CENTER / "runs"
SUITES = CENTER / "suites"
ADAPTERS = CENTER / "adapters"
WEB = CENTER / "web"

app = FastAPI(
    title="Agent 评测与数据中心 · API",
    version=APP_VERSION,
    description=(
        "只读端点直接读真实文件（data/suites/runs/reports），不产生任何推断值；"
        "唯一的写端点是 POST /api/jobs（白名单 + 全局单并发）。"
        "无金标的指标（如建议准确率）不提供端点，因为算不出来。"
    ),
)

# ---------------------------------------------------------------- 可选鉴权
def require_token(x_api_token: str | None = Header(default=None)) -> None:
    """设置了 EVALCENTER_API_TOKEN 才校验；未设置表示纯本地只读服务。"""
    expect = os.environ.get("EVALCENTER_API_TOKEN")
    if expect and x_api_token != expect:
        raise HTTPException(status_code=401, detail="X-API-Token 缺失或不匹配")


# ---------------------------------------------------------------- 工具函数
def _read_json(p: Path) -> Any:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="不存在：%s" % p.relative_to(CENTER))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=500, detail="JSON 损坏：%s (%s)" % (
            p.relative_to(CENTER), exc))


def _registry() -> dict[str, Any]:
    return _read_json(DATA / "registry.json")


def _safe_report(name: str) -> Path:
    """只允许 reports/ 下的普通文件名，挡掉 ../ 与绝对路径。"""
    if not name or name != Path(name).name or name.startswith("."):
        raise HTTPException(status_code=400, detail="非法文件名")
    p = (REPORTS / name).resolve()
    if p.parent != REPORTS.resolve():
        raise HTTPException(status_code=400, detail="越界访问被拒绝")
    if not p.exists():
        raise HTTPException(status_code=404, detail="报告不存在：%s" % name)
    return p


def _run_meta(p: Path) -> dict[str, Any]:
    d = _read_json(p)
    meta, m = d.get("meta") or {}, d.get("metrics") or {}
    return {
        "run_id": meta.get("run_id") or p.parent.name,
        "suite": meta.get("suite_id"),
        "adapter": meta.get("adapter_name"),
        "status": meta.get("status"),
        "started_at": meta.get("started_at"),
        "pass_rate": m.get("pass_rate"),
        "pass_rate_ci95_wilson": m.get("pass_rate_ci95_wilson"),
        "mean_latency_ms": (m.get("latency") or {}).get("mean_ms"),
        "trace_id": m.get("trace_id"),
        "error_count": m.get("error_count"),
        "source": "runs/%s/result.json" % p.parent.name,
    }


# ---------------------------------------------------------------- 元信息
@app.get("/api", tags=["meta"])
def api_index() -> dict[str, Any]:
    """端点索引——给人和 Agent 看的入口清单。"""
    return {
        "service": "evalcenter-api",
        "version": APP_VERSION,
        "center_root": str(CENTER),
        "python": python_executable(),
        "read": [
            "GET /health", "GET /api/overview", "GET /api/datasets", "GET /api/models",
            "GET /api/suites", "GET /api/adapters", "GET /api/runs", "GET /api/runs/{run_id}",
            "GET /api/reports", "GET /api/reports/{name}", "GET /api/shadow", "GET /api/gates",
        ],
        "write": ["POST /api/jobs", "POST /api/overview/refresh"],
        "policy": {
            "auth": "仅当设置 EVALCENTER_API_TOKEN 时要求 X-API-Token",
            "write_scope": "跑批必须命中磁盘上真实存在的 suite/adapter 白名单",
            "concurrency": "全局单并发，第二个请求返回 409",
        },
    }


@app.get("/health", tags=["meta"])
@app.get("/api/health", tags=["meta"])
def health() -> dict[str, Any]:
    """轻量自检：只查文件可达性，不实例化适配器（那会 spawn 子进程）。"""
    checks: dict[str, Any] = {}
    try:
        reg = _registry()
        checks["registry"] = {"ok": True, "datasets": len(reg.get("datasets") or []),
                              "models": len(reg.get("models") or [])}
    except HTTPException as exc:
        checks["registry"] = {"ok": False, "detail": exc.detail}
    wl = allowed()
    checks["suites"] = {"ok": len(wl["suites"]) > 0, "n": len(wl["suites"])}
    checks["adapters"] = {"ok": len(wl["adapters"]) > 0, "n": len(wl["adapters"])}
    checks["reports_dir"] = {"ok": REPORTS.is_dir()}
    checks["runs_dir"] = {"ok": RUNS.is_dir(), "n": len(_all_run_paths())}
    ok = all(bool(v.get("ok")) for v in checks.values())
    payload = {"status": "ok" if ok else "degraded", "version": APP_VERSION,
               "busy_job": (MANAGER.busy().job_id if MANAGER.busy() else None),
               "checks": checks}
    return JSONResponse(payload, status_code=200 if ok else 503)


def _all_run_paths() -> list[Path]:
    return sorted(RUNS.glob("*/result.json"))


# ---------------------------------------------------------------- 只读数据
@app.get("/api/overview", tags=["read"], dependencies=[Depends(require_token)])
def overview(refresh: bool = Query(default=False, description="true 则重算并回写 web/dashboard_data.json")):
    """平台中心全量数据。

    默认读磁盘缓存（`web/dashboard_data.json`，由 `tools/build_dashboard_data.py` 生成）；
    `refresh=true` 现场重算——注意重算会实例化所有适配器并调 health()，
    researchos / rag_knowledge 这类会 spawn 子进程，大约几秒。
    """
    if refresh:
        from tools.build_dashboard_data import build

        data = build()
        out = WEB / "dashboard_data.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        data["_cached"] = False
        data["_source"] = "recomputed"
        return data

    p = WEB / "dashboard_data.json"
    if not p.exists():
        raise HTTPException(status_code=503,
                            detail="缓存不存在，先调 /api/overview/refresh 或跑 tools/build_dashboard_data.py")
    data = _read_json(p)
    data["_cached"] = True
    data["_source"] = "web/dashboard_data.json"
    return data


@app.post("/api/overview/refresh", tags=["write"], dependencies=[Depends(require_token)])
def overview_refresh() -> dict[str, Any]:
    from tools.build_dashboard_data import build

    data = build()
    (WEB / "dashboard_data.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"ok": True, "generated_at": data.get("generated_at"),
            "datasets": len(data.get("datasets") or []),
            "adapters": len(data.get("adapters") or []),
            "suites": len(data.get("suites") or []),
            "path": "web/dashboard_data.json"}


@app.get("/api/datasets", tags=["read"], dependencies=[Depends(require_token)])
def datasets() -> dict[str, Any]:
    reg = _registry()
    rows = reg.get("datasets") or []
    return {"n": len(rows), "total_records": sum(int(r.get("n") or 0) for r in rows),
            "source": "data/registry.json", "datasets": rows}


@app.get("/api/models", tags=["read"], dependencies=[Depends(require_token)])
def models() -> dict[str, Any]:
    reg = _registry()
    rows = reg.get("models") or []
    return {"n": len(rows), "source": "data/registry.json", "models": rows}


@app.get("/api/suites", tags=["read"], dependencies=[Depends(require_token)])
def suites() -> dict[str, Any]:
    from core.suite import load_suite

    rows = []
    for p in sorted(SUITES.glob("*/suite.json")):
        try:
            s = load_suite(p)
            rows.append({"id": s.id, "version": s.version, "kind": s.kind,
                         "n_cases": len(s.cases), "source": "suites/%s/suite.json" % p.parent.name})
        except Exception as exc:  # noqa: BLE001
            rows.append({"id": p.parent.name, "error": "%s: %s" % (type(exc).__name__, exc),
                         "source": "suites/%s/suite.json" % p.parent.name})
    return {"n": len(rows), "suites": rows}


@app.get("/api/adapters", tags=["read"], dependencies=[Depends(require_token)])
def adapters(health_check: bool = Query(default=False, alias="health",
                                        description="true 则实例化适配器并调 health()（慢，可能 spawn 子进程）")):
    import importlib

    rows = []
    for name in allowed()["adapters"]:
        row: dict[str, Any] = {"name": name, "source": "adapters/%s/adapter.py" % name}
        if health_check:
            try:
                cls = importlib.import_module("adapters.%s.adapter" % name).Adapter
                obj = cls()
                h = obj.health()
                row.update({"health": "OK" if h.get("ok") else "MISSING",
                            "supported_suites": sorted(getattr(obj, "supported_suites", []) or []),
                            "entry": (obj.describe() or {}).get("entry", ""),
                            "domain": (obj.describe() or {}).get("domain", "")})
            except Exception as exc:  # noqa: BLE001
                row["health"] = "LOAD_FAIL: %s: %s" % (type(exc).__name__, exc)
        rows.append(row)
    return {"n": len(rows), "health_checked": health_check, "adapters": rows}


@app.get("/api/runs", tags=["read"], dependencies=[Depends(require_token)])
def runs(limit: int = Query(default=20, ge=1, le=200)) -> dict[str, Any]:
    paths = sorted(_all_run_paths(), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]
    rows = []
    for p in paths:
        try:
            rows.append(_run_meta(p))
        except HTTPException:
            continue
    return {"n": len(rows), "limit": limit, "runs": rows}


@app.get("/api/runs/{run_id}", tags=["read"], dependencies=[Depends(require_token)])
def run_detail(run_id: str, records: bool = Query(default=False, description="true 则带每条用例明细")):
    p = RUNS / run_id / "result.json"
    if not p.exists():
        hit = None
        for c in _all_run_paths():
            try:
                if (_read_json(c).get("meta") or {}).get("run_id") == run_id:
                    hit = c
                    break
            except HTTPException:
                continue
        if hit is None:
            raise HTTPException(status_code=404, detail="run 不存在：%s" % run_id)
        p = hit
    d = _read_json(p)
    out = {"run_id": run_id, "meta": d.get("meta"), "metrics": d.get("metrics"),
           "source": "runs/%s/result.json" % p.parent.name}
    if records:
        out["records"] = d.get("records")
    else:
        out["n_records"] = len(d.get("records") or [])
        out["hint"] = "加 ?records=true 取逐条明细"
    return out


@app.get("/api/reports", tags=["read"], dependencies=[Depends(require_token)])
def reports() -> dict[str, Any]:
    rows = []
    for p in sorted(REPORTS.glob("*")):
        if p.is_file():
            rows.append({"name": p.name, "size": p.stat().st_size,
                         "mtime": int(p.stat().st_mtime)})
    return {"n": len(rows), "source": "reports/", "reports": rows}


@app.get("/api/reports/{name}", tags=["read"], dependencies=[Depends(require_token)])
def report_detail(name: str):
    p = _safe_report(name)
    if p.suffix.lower() == ".json":
        return _read_json(p)
    # .md / .jsonl 原样返回文本
    return JSONResponse({"name": name, "text": p.read_text(encoding="utf-8", errors="replace")})


@app.get("/api/shadow", tags=["read"], dependencies=[Depends(require_token)])
def shadow(tail: int = Query(default=10, ge=0, le=200)) -> dict[str, Any]:
    """影子日志统计。

    这里**不给准确率**：影子日志刻意不记金标，无金标无法比对。
    要算建议准确率，必须先补"先写标准 → 攒样本 → 独立复核"这一整套流程。
    """
    out = []
    for p in sorted(REPORTS.glob("shadow_*.jsonl")) + \
            sorted((CENTER / "_resume_work" / "shadow_verify").glob("*shadow*.jsonl")):
        rows = []
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        labels: dict[str, int] = {}
        for r in rows:
            k = str(r.get("shadow_label") or "?")
            labels[k] = labels.get(k, 0) + 1
        out.append({
            "source": str(p.relative_to(CENTER)),
            "n": len(rows),
            "labels": labels,
            "affects_score": all(r.get("affects_score") is False for r in rows) if rows else None,
            "trace_ids": sorted({str(r["trace_id"]) for r in rows if r.get("trace_id")}),
            "has_gold": any("gold" in r for r in rows),
            "accuracy": None,
            "accuracy_reason": "无金标 → 不可计算；不提供端点值以免被误当成验收结论。",
            "samples": rows[-tail:] if tail else [],
        })
    return {"n": len(out), "logs": out}


@app.get("/api/gates", tags=["read"], dependencies=[Depends(require_token)])
def gates() -> dict[str, Any]:
    rows = []
    for key, rel in (("intent_base", "intent_judge_eval__base.json"),
                     ("intent_tuned", "intent_judge_eval__tuned.json")):
        p = REPORTS / rel
        if not p.exists():
            continue
        d = _read_json(p)
        if "gate" in d:
            rows.append({"judge": key, "source": "reports/" + rel, **d["gate"]})
    return {"n": len(rows), "gates": rows}


# ---------------------------------------------------------------- 跑批作业
class JobCreate(BaseModel):
    suite: str = Field(description="套件 id，必须在 suites/*/suite.json 中真实存在")
    adapter: str = Field(description="适配器目录名，必须在 adapters/<name>/adapter.py 中真实存在")
    ids: str | None = Field(default=None, description="逗号分隔的用例 id 过滤")
    tags: str | None = Field(default=None, description="逗号分隔的 tag 过滤")
    limit: int | None = Field(default=None, ge=1, le=5000)
    repeat: int | None = Field(default=None, ge=1, le=20, description="重复次数，>1 时输出 pass^k")
    seed: int | None = None
    no_save: bool = Field(default=False, description="true 则只出报告不落 runs/（作业将没有 run_id）")
    timeout_s: float = Field(default=DEFAULT_TIMEOUT_S, ge=1, le=3600)


@app.post("/api/jobs", status_code=202, tags=["write"], dependencies=[Depends(require_token)])
def create_job(body: JobCreate) -> dict[str, Any]:
    extra: list[str] = []
    if body.ids:
        extra += ["--ids", body.ids]
    if body.tags:
        extra += ["--tags", body.tags]
    if body.limit:
        extra += ["--limit", str(body.limit)]
    if body.repeat:
        extra += ["--repeat", str(body.repeat)]
    if body.seed is not None:
        extra += ["--seed", str(body.seed)]
    if body.no_save:
        extra.append("--no-save")
    extra.append("--quiet")

    job, err = MANAGER.submit(body.suite, body.adapter, extra=extra, timeout_s=body.timeout_s)
    if job is None:
        code = 409 if err.startswith("busy") else 400
        raise HTTPException(status_code=code, detail=err)
    return {"job": job.to_dict(), "poll": "/api/jobs/" + job.job_id}


@app.get("/api/jobs", tags=["write"], dependencies=[Depends(require_token)])
def list_jobs(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
    return {"n": len(MANAGER.list(limit)), "jobs": [j.to_dict() for j in MANAGER.list(limit)]}


@app.get("/api/jobs/{job_id}", tags=["write"], dependencies=[Depends(require_token)])
def get_job(job_id: str, full: bool = Query(default=False, description="true 则带 stdout/stderr 尾部")):
    job = MANAGER.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="作业不存在：%s" % job_id)
    return job.to_dict(full=full)


# ---------------------------------------------------------------- 前端挂载
if WEB.is_dir():
    # mount 在最后：Starlette 按注册顺序匹配，/api/* 已被上面的路由吃掉
    app.mount("/", StaticFiles(directory=str(WEB), html=True), name="web")
