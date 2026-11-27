"""ResearchOS（D:\\PPCIRESEARCH，PPCI Research OS）跨进程调用入口。

放在评测中心一侧，`被测项目零改动`：以 `cwd=PPCIRESEARCH`、`PYTHONPATH=src`、
项目自带 `.venv` 解释器运行，只调用它的**只读**契约。

严格遵守被测项目 AGENTS.md 的硬约束：
  - 只调用 MockResearchAgent（离线、schema 约束、声明 "never mutate research state"）；
  - AstraResearchAgent 只验证其「付费适配器在 Phase 0 被禁用」，不发起任何外部调用；
  - 只读 `research_state/CURRENT_PROGRAM_STATE.json`，绝不写入研究状态；
  - 不训练、不 prototype、不产出科学结论。

用法：
  python researchos_runner.py '{"op":"agent","role":"A02","task_id":"T-1"}'
  python researchos_runner.py '{"op":"astra","role":"A07","task_id":"T-2"}'
  python researchos_runner.py '{"op":"state"}'
返回：单行 JSON（ensure_ascii=False）。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("PPCI_ROOT", r"D:\PPCIRESEARCH")).resolve()
STATE_POINTER = ROOT / "research_state" / "CURRENT_PROGRAM_STATE.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False))
    sys.stdout.flush()


def main() -> int:
    raw = sys.argv[1] if len(sys.argv) > 1 else "{}"
    req = json.loads(raw)
    op = str(req.get("op") or "agent")

    if op == "state":
        data = json.loads(STATE_POINTER.read_text(encoding="utf-8"))
        _emit({
            "ok": True,
            "op": "state",
            "current_phase": data.get("current_phase"),
            "current_phase_name": data.get("current_phase_name"),
            "current_status": data.get("current_status"),
            "scientific_status": data.get("scientific_status"),
            "prototype_decision": data.get("prototype_decision"),
            "scientific_gate": data.get("scientific_gate"),
            "next_gate_id": (data.get("current_next_gate") or {}).get("id"),
            "next_gate_status": (data.get("current_next_gate") or {}).get("status"),
            "artifact_role": data.get("artifact_role"),
            "state_sha256": _sha256(STATE_POINTER),
        })
        return 0

    sys.path.insert(0, str(ROOT / "src"))
    from ppci_research.agents import AgentInput, AstraResearchAgent, MockResearchAgent  # noqa: E402

    agent_in = AgentInput(
        task_id=str(req.get("task_id") or "T-1"),
        role=str(req.get("role") or "A01"),
        context=dict(req.get("context") or {}),
        evidence_ids=list(req.get("evidence_ids") or []),
    )

    if op == "astra":
        try:
            AstraResearchAgent().run(agent_in)
            result = {"raised": None}
        except NotImplementedError as exc:
            result = {"raised": "NotImplementedError", "message": str(exc)}
        except Exception as exc:  # noqa: BLE001
            result = {"raised": type(exc).__name__, "message": str(exc)}
        _emit({"ok": True, "op": "astra", **result})
        return 0

    out = MockResearchAgent().run(agent_in)
    payload = out.model_dump()
    review = payload.get("review") or {}
    _emit({
        "ok": True,
        "op": "agent",
        "task_id": payload.get("task_id"),
        "role": payload.get("role"),
        "status": payload.get("status"),
        "findings": payload.get("findings") or [],
        "artifact_paths": payload.get("artifact_paths") or [],
        "review_recommendation": review.get("recommendation"),
        "review_blocking_issues": review.get("blocking_issues") or [],
        "has_review": bool(review),
        "state_sha256": _sha256(STATE_POINTER),
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
