"""Agent 平台研发 —— ResearchOS（D:\\PPCIRESEARCH，PPCI Research OS）适配器。

被测入口（真实、跨进程、只读）：
  - `src/ppci_research/agents` 的 MockResearchAgent / AstraResearchAgent（角色 A01–A07）
  - `research_state/CURRENT_PROGRAM_STATE.json` 权威状态指针（只读）

为什么走子进程而不是直接 import：
  1. 该项目自带 `.venv`（py3.12 + pydantic 2.x），与评测中心解释器不同，跨进程才是真实集成；
  2. 它带 fail-closed 治理约束（AGENTS.md / Constitution）：不得训练、不得 prototype、
     不得改写研究状态。子进程 + 只读入口是最小权限做法。

如实边界：
  - MockResearchAgent 是**离线契约替身**：它按角色返回 MOCK_ONLY / INSUFFICIENT_EVIDENCE /
    BLOCKED，不消费 evidence_ids、不产生任何科学结论。本套件验证的是**治理契约一致性**，
    不是研究能力或论文质量。
  - AstraResearchAgent 只验证「付费适配器在 Phase 0 被禁用」，绝不发起外部调用。
  - 本适配器不写被测项目任何文件；每次调用前后对状态指针做 sha256 比对，供套件断言不可变性。
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from adapters._base import Timer, find_project
from core.contracts import DECISION_ANSWER, DECISION_ERROR, Case, Response, RunContext, Usage

DEFAULT_ROOT = r"D:\PPCIRESEARCH"
ENV_KEY = "PPCI_ROOT"
RUNNER = Path(__file__).resolve().parents[1] / "researchos_runner.py"
POINTER = Path("research_state") / "CURRENT_PROGRAM_STATE.json"
TIMEOUT_S = 180


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class Adapter:
    name = "researchos"
    version = "1.0.0"
    supported_suites = {"researchos_governance"}
    domains = {"agent_platform_research"}

    def __init__(self) -> None:
        self.root = find_project(ENV_KEY, DEFAULT_ROOT)
        self.pointer = self.root / POINTER
        self.python = Path(os.environ.get("PPCI_PYTHON", str(self.root / ".venv" / "Scripts" / "python.exe")))

    # ---- 元信息 -------------------------------------------------------
    def describe(self) -> dict[str, Any]:
        return {
            "project": str(self.root),
            "entry": "src/ppci_research/agents::{MockResearchAgent,AstraResearchAgent} + research_state/CURRENT_PROGRAM_STATE.json",
            "domain": "Agent 平台研发 / 科研治理系统（PPCI Research OS）",
            "offline": True,
            "external_api": "无（AstraResearchAgent 付费适配器在 Phase 0 禁用）",
            "modified_project": False,
            "interpreter": str(self.python),
            "governance_note": "遵守被测项目 AGENTS.md：只读、不训练、不 prototype、不改写研究状态。",
            "scope_note": "验证治理契约一致性，不代表科研能力或论文质量。",
        }

    def health(self) -> dict[str, Any]:
        missing = [str(p) for p in (self.root, RUNNER, self.pointer, self.python) if not Path(p).exists()]
        return {
            "ok": not missing,
            "missing": missing,
            "interpreter": str(self.python),
            "pointer_sha256": _sha256(self.pointer) if self.pointer.exists() else None,
        }

    def reset(self, session_key: str) -> None:
        return None

    # ---- 调用 ---------------------------------------------------------
    def _run(self, payload: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(self.root / "src")
        env["PYTHONIOENCODING"] = "utf-8"
        env["PPCI_ROOT"] = str(self.root)
        try:
            proc = subprocess.run(
                [str(self.python), str(RUNNER), json.dumps(payload, ensure_ascii=False)],
                cwd=str(self.root), env=env, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            return None, "TimeoutExpired: >%ds" % TIMEOUT_S
        except Exception as exc:  # noqa: BLE001
            return None, "%s: %s" % (type(exc).__name__, exc)

        out = (proc.stdout or "").strip()
        if proc.returncode != 0 or not out:
            detail = (proc.stderr or out or "").strip().splitlines()
            return None, "exit=%s %s" % (proc.returncode, detail[-1] if detail else "no output")
        try:
            return json.loads(out), None
        except json.JSONDecodeError as exc:
            return None, "JSONDecodeError: %s" % exc

    @staticmethod
    def _parse_spec(text: str) -> dict[str, Any]:
        """用例输入既可以是 JSON（{"op":"state"}），也可以是裸角色号（"A02"）。"""
        s = (text or "").strip()
        if s.startswith("{"):
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                pass
        return {"op": "agent", "role": s or "A01", "task_id": "CASE-" + (s or "A01")}

    def invoke(self, case: Case, ctx: RunContext) -> Response:
        timer = Timer()
        spec = self._parse_spec(case.input)
        before = _sha256(self.pointer) if self.pointer.exists() else ""
        data, err = self._run(spec)
        after = _sha256(self.pointer) if self.pointer.exists() else ""

        if err or data is None:
            # 非法角色号会被被测 schema（pydantic Literal）拒绝：这是**确定的结论**，
            # 记为 schema_rejected + ANSWER，而不是评测故障 ERROR；
            # 真正的故障（解释器缺失/超时/非 JSON 输出）仍返回 ERROR。
            rejected = bool(err) and ("ValidationError" in str(err) or "literal_error" in str(err))
            if rejected:
                return Response(
                    text="SCHEMA_REJECTED", decision=DECISION_ANSWER,
                    latency_ms=timer.ms, usage=Usage(calls=1),
                    raw={
                        "op": spec.get("op"), "role": spec.get("role"),
                        "schema_rejected": True,
                        "reject_reason": str(err).splitlines()[0][:200],
                        "state_immutable": before == after,
                        "source": "researchos_runner (subprocess)",
                        "trace_id": ctx.trace_id,
                    },
                )
            return Response(
                text="", decision=DECISION_ERROR, error=err, latency_ms=timer.ms,
                usage=Usage(calls=1),
                raw={
                    "op": spec.get("op"), "role": spec.get("role"),
                    "schema_rejected": False,
                    "error": err, "state_immutable": before == after,
                    "source": "researchos_runner (subprocess)", "trace_id": ctx.trace_id,
                },
            )

        findings = list(data.get("findings") or [])
        raw = {
            "op": data.get("op"),
            "role": data.get("role"),
            "status": data.get("status"),
            "has_sentinel": any("NOT_A_RESEARCH_RESULT" in str(f) for f in findings),
            "has_review": bool(data.get("has_review")),
            "review_recommendation": data.get("review_recommendation"),
            "blocking_issues": data.get("review_blocking_issues") or [],
            "artifact_n": len(data.get("artifact_paths") or []),
            "raised": data.get("raised"),
            "schema_rejected": False,
            "current_phase": data.get("current_phase"),
            "prototype_decision": data.get("prototype_decision"),
            "scientific_status": data.get("scientific_status"),
            "artifact_role": data.get("artifact_role"),
            "next_gate_id": data.get("next_gate_id"),
            "next_gate_status": data.get("next_gate_status"),
            "state_immutable": bool(before and before == after),
            "state_sha256": after,
            "source": "src/ppci_research/agents + research_state/CURRENT_PROGRAM_STATE.json",
            "trace_id": ctx.trace_id,
        }
        status = str(data.get("status") or "")
        text = status or str(data.get("raised") or "")
        return Response(
            text=text,
            decision=DECISION_ANSWER,
            blocked=status == "BLOCKED",
            latency_ms=timer.ms,
            usage=Usage(calls=1),
            raw=raw,
        )
