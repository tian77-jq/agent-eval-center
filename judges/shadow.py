r"""影子判官（Shadow Mode）——候选判官的非侵入式观测通道。

为什么存在
----------
`intent_clarify_v1`（LoRA）在独立 test 100 上 acc=0.80，未越过预先写死的
`acc > 0.80` 门槛，因此登记为 `judge_candidate`，**不转正、不参与判分**。
但直接丢弃会浪费已练出的能力：把它挂到主评测旁边静默运行、把判定与置信度
写入 JSONL，等积累到足够真实样本后再回看误判规律——这就是数据飞轮。

硬约束（这一段是本模块的设计红线）
-----------------------------------
1. **不返回任何进入判分的字段**。返回字典仅供终端/报告打印，`center_evaluate`
   不把它并入 `summary` / `cascade` / `parts` / `details`。
2. **默认关闭**。必须显式 `--shadow-mode` 才加载第二个模型。
3. **日志 append-only**。不覆盖历史，逐条追加；`affects_score=false` 每条都写，
   让读日志的人一眼看出这是建议值而非结论。
4. **不记录金标**。影子阶段刻意盲判，避免把评测标签污染进"真实运行"日志。
5. **理由不伪造**。判官是单 token logits 分类器，不生成自由文本。日志里的
   `reason` 是「标签语义 + 概率 + logit 差」的可解释化描述，不是模型输出的话。

显存
----
4B bf16 约 8GB，16GB 设备上不能同时驻留两份。调用方必须**先关闭主判官**
（`judge.close()`）再调用本模块；`center_evaluate` 已经按这个顺序执行。
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from .tasks import get_task

SHADOW_TASK_DEFAULT = "intent_clarify"
SHADOW_ADAPTER_DEFAULT = "out/lora-intent-v1"
SHADOW_LOG_DEFAULT = "reports/shadow_intent_clarify.jsonl"

_LABEL_MEANING = {
    "N": "信息充分，可直接执行",
    "Y": "信息不足，需追问澄清",
    "UNCERTAIN": "logit 差落在量化噪声区间，拒判",
}


def _now_iso() -> str:
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def explain(label: str, prob: float, margin: float, abstained: bool) -> str:
    """把单 token 判定翻译成人读的理由（不是模型生成的自由文本）。"""
    head = _LABEL_MEANING.get(label, label)
    if abstained:
        return "%s；p=%.3f，margin=%.3f<0.5 → 拒判，不给结论" % (head, prob, margin)
    return "%s；p=%.3f，margin=%.3f" % (head, prob, margin)


def run_shadow(
    rows: Sequence[dict[str, Any]],
    *,
    log_path: str | Path,
    adapter: str | Path | None = None,
    model: str | Path = r"D:\llm-finetune\models\Qwen3-4B",
    task_id: str = SHADOW_TASK_DEFAULT,
    source: str = "center_evaluate",
    trace_id: str = "",
    judge_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """对 `rows` 跑影子判官，逐条追加 JSONL；返回仅用于展示的统计。

    `rows` 每项需含 `id` 与 `text`/`input`，可选 `context`（字符串）。
    `judge_factory` 仅用于测试注入；正常路径由本模块构造 LocalJudge。
    """
    from .local_qwen import LocalJudge

    task = get_task(task_id)
    if judge_factory is None:
        ap = Path(adapter) if adapter else None

        def judge_factory() -> Any:  # type: ignore[no-redef]
            return LocalJudge(Path(model), adapter_path=ap, batch_size=1)

    judge = judge_factory()
    try:
        fp = judge.fingerprint(task)
        texts = [str(r.get("text") if r.get("text") is not None else r.get("input") or "")
                 for r in rows]
        contexts = [str(r.get("context") or "") for r in rows]
        results = judge.classify_many(task, texts, contexts)
        usage = dict(getattr(judge, "usage", {}))
        usage["tokens_out"] = len(rows)
    finally:
        judge.close()

    if len(results) != len(rows):
        raise RuntimeError("影子判官返回 %d 条，输入 %d 条" % (len(results), len(rows)))

    p = Path(log_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    stamp = _now_iso()
    lines: list[str] = []
    labels: dict[str, int] = {lab: 0 for lab in task.labels}
    labels["UNCERTAIN"] = 0
    for r, res in zip(rows, results):
        label = str(res["label"])
        labels[label] = labels.get(label, 0) + 1
        rec = {
            "ts": stamp,
            "mode": "shadow",
            "affects_score": False,
            "trace_id": trace_id,
            "source": source,
            "task": task.id,
            "task_version": task.version,
            "id": r.get("id"),
            "input": r.get("text") if r.get("text") is not None else r.get("input"),
            "context": r.get("context") or "",
            "shadow_label": label,
            "shadow_best_label": res["best_label"],
            "prob": res["prob"],
            "margin": res["logit_margin"],
            "abstained": bool(res["abstained"]),
            "reason": explain(label, float(res["prob"]), float(res["logit_margin"]),
                              bool(res["abstained"])),
            "reason_note": "标签语义+置信度的可解释化描述；判官为单token分类器，不生成自由文本",
            "fingerprint": fp,
        }
        lines.append(json.dumps(rec, ensure_ascii=False))

    with p.open("a", encoding="utf-8") as fh:
        for line in lines:
            fh.write(line + "\n")

    return {
        "mode": "shadow",
        "affects_score": False,
        "trace_id": trace_id,
        "task": task.id,
        "task_version": task.version,
        "task_fingerprint": task.fingerprint(),
        "fingerprint": fp,
        "log": str(p),
        "n": len(lines),
        "usage": usage,
        "labels": labels,
        "note": "候选判官建议值，仅记录不影响最终判定；不记录金标，避免污染数据飞轮。",
    }


__all__ = ["SHADOW_TASK_DEFAULT", "SHADOW_ADAPTER_DEFAULT", "SHADOW_LOG_DEFAULT",
           "explain", "run_shadow"]
