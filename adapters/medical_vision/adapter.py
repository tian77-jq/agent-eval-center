"""医疗影像研究知识库（AI-Knowledge-Base2/domains/medical_vision）适配器。

被测入口：真实离线函数
  - domains.medical_vision.query.route_query(query) -> StructuredQuery(intent, filters, query)
  - domains.medical_vision.taxonomy.classify_task(text) / supports_zhou123(task)
  - domains.medical_vision.guard.domain_guard(record)

边界（如实）：
  - 这是**研究论文知识库**的查询路由与分类，不是临床诊断系统；
  - 项目自带 benchmark 的 expected（example-b / abstain / evidence_required 等）属于
    检索与证据层答案，与本 adapter 暴露的 query 路由输出**口径不同**，
    不能拿 route_query.intent 直接去比那些 expected —— 这里不伪造这种对比；
  - 本 adapter 只对可确定性验证的判据（Zhou 1+2+3 适用性、task 分类）写进 raw 供 suite 判分。

隔离策略：不改被测项目任何文件，只把项目根注入 sys.path 并切换 cwd。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from adapters._base import Timer, normalize_decision, project_path
from core.contracts import Case, Response, RunContext, Usage

DEFAULT_ROOT = r"D:\AI-Knowledge-Base2"
ENV_KEY = "AIKB_ROOT"


class Adapter:
    name = "medical_vision"
    version = "1.0.0"
    supported_suites = {"medical_vision_route"}
    domains = {"medical_vision"}

    def __init__(self) -> None:
        from adapters._base import find_project
        self.root = find_project(ENV_KEY, DEFAULT_ROOT)
        self.domain_dir = self.root / "domains" / "medical_vision"
        self._route = None
        self._taxonomy = None

    def describe(self) -> dict[str, Any]:
        return {
            "project": str(self.root),
            "entry": "domains/medical_vision/query.py::route_query + taxonomy.py::classify_task",
            "domain": "医疗影像研究论文知识库（非临床诊断）",
            "offline": True,
            "external_api": "无（纯本地函数）",
            "modified_project": False,
            "benchmark_note": "自带 20 条 benchmark 的 expected 属检索/证据层口径，"
                              "与本 adapter 的路由输出不可直接比较，不伪造该对比。",
        }

    def health(self) -> dict[str, Any]:
        missing = [str(p) for p in (self.root, self.domain_dir) if not p.exists()]
        return {"ok": not missing, "missing": missing, "python": sys.version.split()[0]}

    def _load(self) -> None:
        if self._route is not None:
            return
        with project_path(str(self.root)):
            from domains.medical_vision.query import route_query  # noqa: WPS433
            from domains.medical_vision import taxonomy  # noqa: WPS433
        self._route = route_query
        self._taxonomy = taxonomy

    def reset(self, session_key: str) -> None:
        return None

    def invoke(self, case: Case, ctx: RunContext) -> Response:
        self._load()
        timer = Timer()
        query = str(case.input or "")
        try:
            with project_path(str(self.root)):
                os.chdir(str(self.root))
                sq = self._route(query)
                task = self._taxonomy.classify_task(query)
                zhou_ok = self._taxonomy.supports_zhou123(task)
            intent = str(getattr(sq, "intent", "") or "")
            filters = dict(getattr(sq, "filters", {}) or {})
            elapsed = timer.ms
        except Exception as exc:  # noqa: BLE001
            return Response(text="", decision="ERROR",
                            error="%s: %s" % (type(exc).__name__, exc),
                            latency_ms=timer.ms)
        finally:
            try:
                os.chdir(str(Path(__file__).resolve().parents[2]))
            except Exception:  # noqa: BLE001
                pass

        # 这些字段是真实函数输出，供 suite 做确定性判分。
        return Response(
            text=intent,
            decision=normalize_decision("ANSWER")[0],
            latency_ms=elapsed,
            usage=Usage(calls=1),
            raw={
                "intent": intent,
                "task": task,
                "supports_zhou123": bool(zhou_ok),
                "filters": filters,
                "route_query": str(getattr(sq, "query", "") or ""),
                "source": "domains.medical_vision.query.route_query + taxonomy",
                "trace_id": ctx.trace_id,
                # 明确未覆盖的口径，避免读者把本 suite 当成完整 benchmark 验收
                "benchmark_expected_covered": False,
            },
        )
