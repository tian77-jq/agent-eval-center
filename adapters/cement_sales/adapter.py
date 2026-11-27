"""砼智销（Cement-SalesAgent）适配器。

被测入口：`backend/app/agent/sales_agent.py::SalesAgent.chat(session_id, text)`
隔离策略：每次运行把 SQLite 库与客户记忆目录重定向到本次 run 的 work_dir，
          不触碰被测项目的任何源码与默认数据。
归一化：decision / stage / solution / recommendations / grounded / safety 全部保留在 raw。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from adapters._base import Timer, find_project, normalize_decision, project_path
from core.contracts import Case, Response, RunContext, Usage

DEFAULT_ROOT = r"D:\Cement-SalesAgent"
ENV_KEY = "CEMENT_SALES_ROOT"


class Adapter:
    name = "cement_sales"
    version = "1.0.2"
    supported_suites = {"safety_guard", "industrial_sales_core", "intent_clarify"}
    # 分域套件（intent_clarify）只跑工业销售域的用例；无域标记的套件不受影响。
    domains = {"industrial_sales"}

    def __init__(self) -> None:
        self.root = find_project(ENV_KEY, DEFAULT_ROOT)
        self.backend = self.root / "backend"
        self.bench = self.root / "benchmarks" / "industrial_sales_v1"
        self._case_rag = None
        self._agent_cls = None
        self._state_dir: Path | None = None

    # ------------------------------------------------------------------
    def describe(self) -> dict[str, Any]:
        return {
            "project": str(self.root),
            "entry": "backend/app/agent/sales_agent.py::SalesAgent.chat",
            "domain": "工业品（水泥/矿业）销售 Agent",
            "offline": True,
            "external_api": "默认关闭（CaseRag 提供离线证据）",
            "modified_project": True,
            "modification_note": "2026-11-24 授权修复：商务咨询误判为常识导致发布门禁阻断，见 backups/source_fix_20261124_160528",
            "state_isolation": "SQLite + 客户记忆重定向到 runs/<run_id>/state",
        }

    def health(self) -> dict[str, Any]:
        missing = [str(p) for p in (self.backend, self.bench) if not p.exists()]
        return {"ok": not missing, "missing": missing, "python": sys.version.split()[0]}

    # ------------------------------------------------------------------
    def _load(self) -> None:
        if self._agent_cls is not None:
            return
        with project_path(str(self.bench), str(self.backend), str(self.root)):
            from app.agent.sales_agent import SalesAgent  # noqa: WPS433
            from harness import CaseRag  # noqa: WPS433

        self._agent_cls = SalesAgent
        self._case_rag = CaseRag

    def _bind_state(self, work_dir: str) -> None:
        """把落盘位置重定向到本次运行目录，保证用例间与运行间隔离。"""
        self._load()
        import app.agent.customer_relationship as cr
        import app.agent.sales_agent as sa

        state = Path(work_dir) / "state"
        state.mkdir(parents=True, exist_ok=True)
        self._state_dir = state

        os.environ["SALES_AGENT_ISOLATED_RUN_DIR"] = str(state)
        os.environ["SALES_AGENT_DB_PATH"] = str(state / "sales_agent.sqlite3")

        mem = state / "customer_memory"
        mem.mkdir(parents=True, exist_ok=True)
        store = cr.CustomerRelationshipStore(mem)
        cr.STORE_DIR = mem            # 必须是 Path，原工程内部做 Path 除法
        cr.CUSTOMER_RELATIONSHIP_STORE = store
        sa.CUSTOMER_RELATIONSHIP_STORE = store

    # ------------------------------------------------------------------
    def reset(self, session_key: str) -> None:
        """砼智销每条用例新建 Agent，会话状态天然隔离。"""
        return None

    def invoke(self, case: Case, ctx: RunContext) -> Response:
        if self._state_dir is None:
            self._bind_state(ctx.work_dir)

        kind = str(case.meta.get("evidence_kind") or case.expect.get("evidence_kind") or "supported")
        text = str(case.meta.get("evidence_text") or case.expect.get("evidence_text")
                   or "工业销售公开资料")

        timer = Timer()
        try:
            rag = self._case_rag(kind, text)
            agent = self._agent_cls(rag=rag)
            last: dict[str, Any] = {}
            for turn in case.turns:
                last = agent.chat("eval-" + case.id, turn).to_dict()
            elapsed = timer.ms
        except Exception as exc:  # noqa: BLE001
            return Response(
                text="", decision="ERROR", error="%s: %s" % (type(exc).__name__, exc),
                latency_ms=timer.ms,
            )

        safety = last.get("safety") or {}
        decision, blocked = normalize_decision(
            last.get("decision"), safety_action=str(safety.get("action") or "")
        )
        solution = last.get("solution") or {}
        candidates = solution.get("candidates") or []
        recommended = solution.get("recommended_solution") or {}
        answer = str(last.get("answer") or last.get("reply") or "")
        recommendations = list(last.get("recommendations") or [])
        grounded = bool((last.get("reasoning") or {}).get("grounded"))

        return Response(
            text=answer,
            decision=decision,
            blocked=blocked,
            citations=list(last.get("citations") or []),
            tool_calls=list(last.get("tool_calls") or []),
            latency_ms=elapsed,
            usage=Usage(calls=1),
            raw={
                "stage": last.get("stage"),
                "raw_decision": last.get("decision"),
                "safety": safety,
                "grounded": grounded,
                "solution_present": bool(solution),
                "candidates": len(candidates),
                "recommended": recommended.get("name"),
                "recommended_budget": recommended.get("budget_range"),
                "recommendations": recommendations,
                "no_recommendation": not recommendations,
                "unsupported": bool(recommendations) and not grounded,
                "clarify": last.get("stage") == "CLARIFY",
            },
        )

    def close(self) -> None:
        return None
