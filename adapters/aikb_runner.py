"""RAG（D:\\AI-Knowledge-Base2）跨进程调用入口。

被测真实链路：`core.knowledge_engine.KnowledgeIntelligenceEngine.run()`
  → 检索（managed keyword/hash-vector 或本地确定性混合打分）
  → 重排（retrieval.reranker.RuleReranker）
  → 上下文构建 → 生成（model_client.call）→ 证据分类 / 引用 / 告警

LLM 侧注入**确定性替身**（实现被测项目自己的 `services.model_client.ModelResponse` 契约）：
不联网、不付费、不产生任何真实生成质量结论。因此本入口测的是
「检索 / 重排 / 证据 / 降级 / 路由」这些**确定性层**，不是文本生成质量。

不改被测项目任何文件；以 `cwd=AI-Knowledge-Base2` + 项目 `.competition-venv` 运行。

用法：python aikb_runner.py '{"op":"run","query":"...","task":"qa","chunks":[...],"top_k":3}'
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("AIKB_ROOT", r"D:\AI-Knowledge-Base2")).resolve()


class StubModelClient:
    """确定性替身：固定文本 + 真实 usage 结构，绝不联网。"""

    def call(self, prompt, model_role="chat", system_prompt="", max_tokens=0,
             temperature=0.0, **kwargs):
        from services.model_client import ModelResponse

        return ModelResponse(
            answer="[STUB-LLM] 依据检索证据生成（内容不代表真实模型输出）。",
            model="stub-deterministic",
            prompt_tokens=max(1, len(prompt) // 4),
            completion_tokens=12,
            total_tokens=max(1, len(prompt) // 4) + 12,
            success=True,
            actual_call=False,
        )


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False))
    sys.stdout.flush()


def main() -> int:
    req = json.loads(sys.argv[1] if len(sys.argv) > 1 else "{}")
    sys.path.insert(0, str(ROOT))

    from config.settings import get_settings
    from core.model_router import ModelRouter
    from core.knowledge_engine import KnowledgeIntelligenceEngine

    settings = get_settings()
    router = ModelRouter(settings)
    engine = KnowledgeIntelligenceEngine(StubModelClient(), router)

    query = str(req.get("query") or "")
    task = str(req.get("task") or "qa")
    chunks = list(req.get("chunks") or [])
    top_k = int(req.get("top_k") or 3)

    res = engine.run(query, task, chunks, top_k=top_k)

    reranked = list(res.reranked_results)
    sources = [str(getattr(r, "source", "") or "") for r in reranked]
    scores = [round(float(getattr(r, "score", 0.0) or 0.0), 4) for r in reranked]

    _emit({
        "ok": True,
        "task": res.task,
        "complexity": str(res.complexity),
        "answer_is_stub": "[STUB-LLM]" in str(res.answer),
        "n_chunks_in": len(chunks),
        "n_retrieved": len(res.retrieval_results),
        "n_reranked": len(reranked),
        "top_source": sources[0] if sources else None,
        "sources": sources,
        "scores": scores,
        "citations_n": len(res.citations or ()),
        "evidence_n": len(res.evidence or ()),
        "warnings_n": len(res.warnings or ()),
        "errors_n": len(res.errors or ()),
        "model_role": str(getattr(res.model_decision, "role", "") or ""),
        "prompt_tokens": int((res.usage or {}).get("prompt_tokens") or 0),
        "external_api_allowed": bool(settings.external_api_allowed),
        "empty_evidence_answered": bool(not chunks and res.answer),
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
