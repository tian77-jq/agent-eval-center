"""跑批作业管理器。

三条设计红线（都不是"最佳实践"，是踩过的坑）：

1. **白名单 + 不拼 shell**：suite / adapter 必须是磁盘上真实存在的名字，
   命令用 list 形式交给 subprocess，永远不经过 shell。杜绝路径穿越与命令注入。
2. **全局单并发**：跑批会吃满 CPU（本地判官还吃 XPU），并发只会互相拖慢，
   并且把延迟指标污染成不可比的数字。第二个请求直接 409，不排队。
3. **结果以 runs/ 新增目录为准**，不解析 stdout 文本——文本格式随版本变，
   目录结构是稳定的落库契约。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

CENTER = Path(__file__).resolve().parents[1]
RUNS = CENTER / "runs"
SUITES = CENTER / "suites"
ADAPTERS = CENTER / "adapters"

DEFAULT_TIMEOUT_S = 900.0
MAX_KEEP = 100          # 内存里最多保留多少个作业记录
TAIL_STDOUT = 20_000    # 作业 stdout 只留尾部，避免撑爆内存
TAIL_STDERR = 8_000


def python_executable() -> str:
    """跑 cli.py 用哪个解释器。

    默认沿用当前进程解释器（API 服务若跑在带 fastapi 的 venv 里，cli.py
    本身是纯标准库，能直接跑）。需要指定带 torch 的解释器时用环境变量覆盖。
    """
    return os.environ.get("EVALCENTER_PYTHON") or sys.executable


def _suite_ids() -> list[str]:
    out = []
    for p in sorted(SUITES.glob("*/suite.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        out.append(str(d.get("id") or p.parent.name))
    return out


def _adapter_names() -> list[str]:
    out = []
    for p in sorted(ADAPTERS.iterdir()):
        if p.is_dir() and not p.name.startswith(("_", ".")) and (p / "adapter.py").exists():
            out.append(p.name)
    return out


def allowed() -> dict[str, list[str]]:
    """当前机器上真实可跑的 suite / adapter 白名单。"""
    return {"suites": _suite_ids(), "adapters": _adapter_names()}


def _snapshot_runs() -> set[str]:
    return {p.parent.name for p in RUNS.glob("*/result.json")}


@dataclass
class Job:
    job_id: str
    suite: str
    adapter: str
    argv: list[str]
    timeout_s: float = DEFAULT_TIMEOUT_S
    status: str = "queued"          # queued | running | done | failed | cancelled
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    exit_code: int | None = None
    run_id: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    stdout_tail: str = ""
    stderr_tail: str = ""
    error: str = ""

    def to_dict(self, full: bool = False) -> dict[str, Any]:
        d = asdict(self)
        d.pop("argv", None)
        if not full:
            d.pop("stdout_tail", None)
            d.pop("stderr_tail", None)
        d["duration_s"] = (round((self.finished_at or time.time()) - self.started_at, 2)
                           if self.started_at else None)
        return d


class JobManager:
    def __init__(self) -> None:
        self._mu = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._slot = threading.Semaphore(1)

    # ---- 查询 ----------------------------------------------------------
    def get(self, job_id: str) -> Job | None:
        with self._mu:
            return self._jobs.get(job_id)

    def list(self, limit: int = 20) -> list[Job]:
        with self._mu:
            ids = list(reversed(self._order))[:limit]
            return [self._jobs[i] for i in ids if i in self._jobs]

    def busy(self) -> Job | None:
        with self._mu:
            for i in reversed(self._order):
                j = self._jobs.get(i)
                if j and j.status in ("queued", "running"):
                    return j
        return None

    # ---- 提交 ----------------------------------------------------------
    def submit(self, suite: str, adapter: str, *,
               extra: list[str] | None = None,
               timeout_s: float = DEFAULT_TIMEOUT_S) -> tuple[Job | None, str]:
        """返回 (job, err)。err 非空表示未受理。"""
        wl = allowed()
        if suite not in wl["suites"]:
            return None, "suite 不在白名单：%r（可选：%s）" % (suite, ", ".join(wl["suites"]))
        if adapter not in wl["adapters"]:
            return None, "adapter 不在白名单：%r（可选：%s）" % (adapter, ", ".join(wl["adapters"]))

        if not self._slot.acquire(blocking=False):
            cur = self.busy()
            return None, "busy: 已有作业在跑 %s（全局单并发，避免污染延迟指标）" % (
                cur.job_id if cur else "?")

        job_id = "job_" + uuid.uuid4().hex[:12]
        argv = [python_executable(), "cli.py", "run", "--suite", suite, "--adapter", adapter]
        argv += (extra or [])
        job = Job(job_id=job_id, suite=suite, adapter=adapter, argv=argv, timeout_s=timeout_s)

        with self._mu:
            self._jobs[job_id] = job
            self._order.append(job_id)
            self._gc()

        threading.Thread(target=self._run, args=(job,), daemon=True,
                         name="evalcenter-" + job_id).start()
        return job, ""

    # ---- 执行 ----------------------------------------------------------
    def _run(self, job: Job) -> None:
        job.status = "running"
        job.started_at = time.time()
        before = _snapshot_runs()
        try:
            cp = subprocess.run(
                job.argv, cwd=str(CENTER), capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=job.timeout_s,
            )
            job.exit_code = cp.returncode
            job.stdout_tail = (cp.stdout or "")[-TAIL_STDOUT:]
            job.stderr_tail = (cp.stderr or "")[-TAIL_STDERR:]
            self._collect(job, before)
            job.status = "done" if cp.returncode == 0 else "failed"
            if cp.returncode != 0 and not job.error:
                job.error = "cli.py 退出码 %d" % cp.returncode
        except subprocess.TimeoutExpired:
            job.status = "failed"
            job.exit_code = -9
            job.error = "超时被杀：%.0fs（可用 timeout_s 调大）" % job.timeout_s
            self._collect(job, before)
        except Exception as exc:  # noqa: BLE001
            job.status = "failed"
            job.error = "%s: %s" % (type(exc).__name__, exc)
        finally:
            job.finished_at = time.time()
            self._slot.release()

    def _collect(self, job: Job, before: set[str]) -> None:
        """从 runs/ 新增目录取落库结果，并摘出关键指标。"""
        new = _snapshot_runs() - before
        if not new:
            return
        latest = max(new, key=lambda n: (RUNS / n / "result.json").stat().st_mtime)
        try:
            d = json.loads((RUNS / latest / "result.json").read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            job.run_id = latest
            return
        meta = d.get("meta") or {}
        m = d.get("metrics") or {}
        job.run_id = str(meta.get("run_id") or latest)
        job.metrics = {
            "status": meta.get("status"),
            "n_cases": m.get("n_cases"),
            "pass_rate": m.get("pass_rate"),
            "pass_rate_ci95_wilson": m.get("pass_rate_ci95_wilson"),
            "error_count": m.get("error_count"),
            "mean_latency_ms": (m.get("latency") or {}).get("mean_ms"),
            "trace_id": m.get("trace_id"),
            "run_dir": "runs/" + latest,
        }

    def _gc(self) -> None:
        while len(self._order) > MAX_KEEP:
            old = self._order.pop(0)
            self._jobs.pop(old, None)


MANAGER = JobManager()
