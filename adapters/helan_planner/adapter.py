"""文旅规划 Agent（AI-Knowledge-Base2/agents/travel_agent.py）适配器。

被测入口：TravelAgent(retrieve_context).plan(request) —— 真实源码函数。

证据注入（如实）：
  被测 TravelAgent 的检索源默认是本地知识 API（127.0.0.1:8000），当前评测环境没有
  启动它。为保证可离线重复，本 adapter 注入一份**固定公开证据 fixture**，仅用于
  验证 planner 的证据消费/路线生成逻辑；这不是真实知识库检索，不能据此宣称
  "文旅检索质量"或"知识库正确性"。fixture 内容在 describe() 中原文给出。

隔离策略：不改被测项目文件；注入的检索函数无状态，用例间天然隔离。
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

# 固定公开证据 fixture（非真实检索结果），含宁夏信号与可参观实体。
FIXTURE_CONTEXT = {
    "success": True,
    "context": [
        {"title": "西夏陵", "source": "public-guide",
         "content": "西夏陵是位于宁夏银川市的文化遗产景点，可参观游览，包含西夏博物馆与王陵遗址。"},
        {"title": "镇北堡", "source": "public-guide",
         "content": "镇北堡西部影城是宁夏银川的景区，可游览参观，属于黄河文化线路。"},
        {"title": "贺兰山岩画", "source": "public-guide",
         "content": "贺兰山岩画位于宁夏银川，是历史文化遗址景点，可参观游览。"},
    ],
    "chunks": [],
}


class Adapter:
    name = "helan_planner"
    version = "1.0.0"
    supported_suites = {"travel_planning_route"}
    domains = {"tourism"}

    def __init__(self) -> None:
        from adapters._base import find_project
        self.root = find_project(ENV_KEY, DEFAULT_ROOT)
        self._travel_cls = None

    def describe(self) -> dict[str, Any]:
        return {
            "project": str(self.root),
            "entry": "agents/travel_agent.py::TravelAgent.plan",
            "domain": "宁夏文旅规划（LLM 知识库项目产品层）",
            "offline": True,
            "external_api": "无（注入固定公开证据 fixture，非真实检索）",
            "modified_project": False,
            "fixture": FIXTURE_CONTEXT,
            "boundary": "只验证 planner 对证据的消费与路线生成；不评测知识库检索质量。",
        }

    def health(self) -> dict[str, Any]:
        missing = [str(self.root)] if not self.root.exists() else []
        return {"ok": not missing, "missing": missing, "python": sys.version.split()[0]}

    def _load(self) -> None:
        if self._travel_cls is not None:
            return
        with project_path(str(self.root)):
            from agents.travel_agent import TravelAgent  # noqa: WPS433
        self._travel_cls = TravelAgent

    def reset(self, session_key: str) -> None:
        return None

    def invoke(self, case: Case, ctx: RunContext) -> Response:
        self._load()
        prev_cwd = Path.cwd()
        timer = Timer()
        request = str(case.input or "")
        try:
            with project_path(str(self.root)):
                os.chdir(str(self.root))
                planner = self._travel_cls(lambda _q: FIXTURE_CONTEXT)
                result = planner.plan(request)
            status = str(result.get("status") or "")
            entities = [str(e.get("name")) for e in (result.get("visitable_entities") or [])
                        if isinstance(e, dict)]
            route = [(r.get("day"), r.get("name")) for r in (result.get("route") or [])
                     if isinstance(r, dict)]
            missing = list(result.get("missing_information") or [])
            elapsed = timer.ms
        except Exception as exc:  # noqa: BLE001
            return Response(text="", decision="ERROR",
                            error="%s: %s" % (type(exc).__name__, exc),
                            latency_ms=timer.ms)
        finally:
            os.chdir(str(prev_cwd))

        decision = "CLARIFY" if "days" in missing else "ANSWER"
        return Response(
            text=status,
            decision=normalize_decision(decision)[0],
            latency_ms=elapsed,
            usage=Usage(calls=1),
            raw={
                "status": status,
                "visitable_entities": entities,
                "route": route,
                "missing_information": missing,
                "evidence_fixture": True,
                "source": "agents.travel_agent.TravelAgent.plan",
                "trace_id": ctx.trace_id,
            },
        )
