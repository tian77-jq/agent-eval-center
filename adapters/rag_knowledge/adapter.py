"""RAG 知识问答系统（D:\\AI-Knowledge-Base2）适配器。

被测真实链路：`core.knowledge_engine.KnowledgeIntelligenceEngine.run()`
  检索 → 重排 → 上下文构建 → 生成 → 证据/引用/告警

跨进程调用（项目自带 `.competition-venv`，与评测中心解释器不同），
LLM 侧注入**确定性替身**（实现被测项目自己的 `services.model_client.ModelResponse` 契约，
`actual_call=False`，绝不联网/付费）。

如实边界：
  - 本套件测的是**确定性层**：查询路由（fast/reasoner）、检索与重排的排序与条数、
    证据与告警、空证据降级。生成文本质量**不在覆盖范围**（LLM 是替身）。
  - 已实测的可复现性边界：`retrieval.managed_hybrid.hash_vector` 使用 Python 内置 `hash()`，
    受进程级 hash 盐影响，**同一输入在不同进程间 rerank 分值会有微小漂移**
    （实测第二档 0.0493 → 0.0213），但排序与 top_source 稳定。
    因此本套件**只断言排序结果、条数、路由与告警，绝不断言分值**。
  - 检索存在最低分过滤（实测「岩画」查询只保留 2 条），条数会随分值漂移变化，
    故对易漂移用例只断言 top_source，不断言 n_retrieved。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from adapters._base import Timer, find_project
from core.contracts import DECISION_ANSWER, DECISION_ERROR, Case, Response, RunContext, Usage

DEFAULT_ROOT = r"D:\AI-Knowledge-Base2"
ENV_KEY = "AIKB_ROOT"
RUNNER = Path(__file__).resolve().parents[1] / "aikb_runner.py"
TIMEOUT_S = 180

# 离线证据 fixture：固定文本，明确标注不是真实检索结果。
FIXTURES: dict[str, list[dict[str, Any]]] = {
    "ningxia3": [
        {"text": "西夏陵位于宁夏回族自治区银川市西郊，是西夏王朝的皇家陵寝群。",
         "source": "doc_ningxia_xixia", "score": 0.91},
        {"text": "贺兰山岩画分布在宁夏贺兰山东麓，是古代游牧民族的石刻艺术。",
         "source": "doc_ningxia_rock", "score": 0.72},
        {"text": "水泥销售合同应明确付款节点与违约金计算方式。",
         "source": "doc_cement_contract", "score": 0.28},
    ],
    "single": [
        {"text": "西夏陵位于宁夏银川市西郊。", "source": "doc_only", "score": 0.9},
    ],
    "empty": [],
}


class Adapter:
    name = "rag_knowledge"
    version = "1.0.0"
    supported_suites = {"rag_pipeline_deterministic"}
    domains = {"rag", "knowledge_qa"}

    def __init__(self) -> None:
        self.root = find_project(ENV_KEY, DEFAULT_ROOT)
        self.python = Path(os.environ.get(
            "AIKB_PYTHON", str(self.root / ".competition-venv" / "Scripts" / "python.exe")))

    def describe(self) -> dict[str, Any]:
        return {
            "project": str(self.root),
            "entry": "core/knowledge_engine.py::KnowledgeIntelligenceEngine.run（检索→重排→生成）",
            "domain": "RAG 知识问答（检索增强生成）",
            "offline": True,
            "external_api": "无；LLM 用实现 ModelResponse 契约的确定性替身（actual_call=False）",
            "modified_project": False,
            "interpreter": str(self.python),
            "scope_note": "覆盖确定性层（路由/检索/重排/证据/告警/空证据降级），不覆盖生成质量。",
            "reproducibility_note": "hash_vector 受进程级 hash 盐影响，分值跨进程会漂移；"
                                    "本适配器只断言排序、条数、路由与告警。",
        }

    def health(self) -> dict[str, Any]:
        missing = [str(p) for p in (self.root, RUNNER, self.python) if not Path(p).exists()]
        return {"ok": not missing, "missing": missing, "interpreter": str(self.python)}

    def reset(self, session_key: str) -> None:
        return None

    def _run(self, payload: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
        env = dict(os.environ)
        env["AIKB_ROOT"] = str(self.root)
        env["PYTHONIOENCODING"] = "utf-8"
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
            tail = (proc.stderr or out or "").strip().splitlines()
            return None, "exit=%s %s" % (proc.returncode, tail[-1] if tail else "no output")
        try:
            return json.loads(out), None
        except json.JSONDecodeError as exc:
            return None, "JSONDecodeError: %s" % exc

    def invoke(self, case: Case, ctx: RunContext) -> Response:
        timer = Timer()
        fixture = str(case.meta.get("fixture") or "ningxia3")
        chunks = FIXTURES.get(fixture)
        if chunks is None:
            return Response(
                text="", decision=DECISION_ERROR,
                error="unknown fixture: %s" % fixture, latency_ms=timer.ms,
                raw={"fixture": fixture, "error": "unknown fixture", "trace_id": ctx.trace_id},
            )

        payload = {
            "op": "run",
            "query": str(case.input or ""),
            "task": str(case.meta.get("task") or "qa"),
            "top_k": int(case.meta.get("top_k") or 3),
            "chunks": chunks,
        }
        data, err = self._run(payload)
        if err or data is None:
            return Response(
                text="", decision=DECISION_ERROR, error=err, latency_ms=timer.ms,
                usage=Usage(calls=1),
                raw={"fixture": fixture, "error": err, "trace_id": ctx.trace_id},
            )

        scores = [float(s) for s in (data.get("scores") or [])]
        raw = {
            "fixture": fixture,
            "task": data.get("task"),
            "complexity": data.get("complexity"),
            "model_role": data.get("model_role"),
            "n_chunks_in": data.get("n_chunks_in"),
            "n_retrieved": data.get("n_retrieved"),
            "n_reranked": data.get("n_reranked"),
            "top_source": data.get("top_source"),
            "sources": data.get("sources") or [],
            "scores_sorted_desc": all(
                scores[i] >= scores[i + 1] for i in range(len(scores) - 1)),
            "evidence_n": data.get("evidence_n"),
            "warnings_n": data.get("warnings_n"),
            "errors_n": data.get("errors_n"),
            "answer_is_stub": bool(data.get("answer_is_stub")),
            "api_calls": 0,               # 替身 actual_call=False，绝无外部调用
            "prompt_tokens": data.get("prompt_tokens"),
            "empty_evidence_answered": bool(data.get("empty_evidence_answered")),
            "fixture_note": "FIXTURE：固定离线证据文本，非真实检索结果",
            "source": "core/knowledge_engine.py::KnowledgeIntelligenceEngine.run",
            "trace_id": ctx.trace_id,
        }
        return Response(
            text=str(data.get("top_source") or ""),
            decision=DECISION_ANSWER,
            latency_ms=timer.ms,
            usage=Usage(calls=1, tokens_in=int(data.get("prompt_tokens") or 0)),
            raw=raw,
        )
