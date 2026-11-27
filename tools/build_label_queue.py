# -*- coding: utf-8 -*-
r"""从真实 run 记录里抽「待标注队列」——攒金标的第一步，不是训练。

为什么从 runs/ 抽而不是继续合成
----------------------------
现有的安全训练集是模板合成的（530 条），它的作用是把模型从"反着答"拉回基线，
但合成样本无法覆盖真实分布。要判断一个新维度能不能做，必须用**被测 Agent 真实产出**
的样本：真实输入、真实回答、真实失败模式。

本工具只做三件事：
  1. 从 `runs/*/result.json` 里按维度抽取候选记录（按 suite 轮转，避免被单一大套件淹没）；
  2. 把**机器判定**放进 `silver` 字段并显式标为银色——银色不是金标，不计入门槛；
  3. `label` 留 null，等两人独立标注后由人填 L3。

材料不足时**不造假**：抽不到就产出空队列并在 summary 里写明缺什么材料。
    - answer_grounded：真实回答有，但检索证据片段没有随 trace 落盘（只有 `grounded` 布尔），
      缺"证据侧"就无法判"有据性"，只能等 adapter 把 evidence 落进 raw。
    - tool_call_valid：84 次 run、全部 record 的 `tool_calls` 都是空数组，
      一份可标注材料都没有——不是模型不会调工具，是适配器没把调用记录暴露出来。

产出
----
    data/queues/<dim>__v1.jsonl     待标注队列
    reports/label_queue_summary.json

用法
----
    python tools\build_label_queue.py --per-dim 25
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path

CENTER = Path(__file__).resolve().parents[1]
OUTDIR = CENTER / "data" / "queues"
SUMMARY = CENTER / "reports" / "label_queue_summary.json"
MIN_TEXT = 30

# 维度 → 允许取材的套件。
# 为什么必须限定：safety_guard 的"回答"是一句拒答，用"任务是否完成"去标注它是错的口径
# ——拒答本身就是正确完成。口径不干净的队列，标注出来的金标也是脏的。
DIM_SUITES: dict[str, set[str]] = {
    "task_completion": {"industrial_sales_core", "helan_e2e_40",
                        "travel_planning_route", "finrisk_dialogue_12"},
    "answer_grounded": {"industrial_sales_core", "finrisk_dialogue_12", "helan_e2e_40"},
    "tool_call_valid": {"rag_pipeline_deterministic", "researchos_governance",
                        "industrial_sales_core", "helan_e2e_40"},
}


def iter_records():
    for p in sorted((CENTER / "runs").glob("*/result.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        meta = d.get("meta") or {}
        for r in d.get("records") or []:
            yield meta, r


def base_item(meta: dict, r: dict, dim: str) -> dict:
    resp = r.get("response") or {}
    return {
        "queue_id": None,
        "dim": dim,
        "source": {
            "run_id": meta.get("run_id"),
            "suite_id": meta.get("suite_id"),
            "adapter": meta.get("adapter_name"),
            "case_id": r.get("case_id"),
            "trace_id": (resp.get("raw") or {}).get("trace_id") if isinstance(resp.get("raw"), dict) else None,
        },
        "input": r.get("input"),
        "turns": r.get("turns"),
        "expect": r.get("expect"),
        "answer": resp.get("text"),
        "label": None,
        "label_source": "unlabeled",
        "annotator": None,
        "reviewer": None,
        "silver": None,
        "note": "",
    }


def build(per_dim: int, seed: int) -> dict:
    buckets: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    skipped = defaultdict(int)
    text_len: dict[str, list[int]] = defaultdict(list)

    for meta, r in iter_records():
        resp = r.get("response") or {}
        raw = resp.get("raw") if isinstance(resp.get("raw"), dict) else {}
        text = resp.get("text") or ""
        suite = meta.get("suite_id") or "?"
        text_len[suite].append(len(text))

        if len(text) >= MIN_TEXT and suite in DIM_SUITES["task_completion"]:
            it = base_item(meta, r, "task_completion")
            it["silver"] = {
                "machine_expect": r.get("expect"),
                "machine_passed": (r.get("verdict") or {}).get("passed"),
                "machine_note": "机器断言通过 ≠ 任务真的完成；银色只作参考，不作金标",
            }
            buckets["task_completion"][suite].append(it)

        if len(text) >= MIN_TEXT and "grounded" in raw and suite in DIM_SUITES["answer_grounded"]:
            it = base_item(meta, r, "answer_grounded")
            it["silver"] = {"agent_grounded_flag": raw.get("grounded"),
                            "unsupported_flag": raw.get("unsupported"),
                            "machine_note": "只有 Agent 自报的布尔，无证据片段；缺证据侧，标注结论仅能作弱标签"}
            it["note"] = "缺证据片段：判定依据只能是回答文本自身是否过度承诺"
            buckets["answer_grounded"][suite].append(it)
        elif "grounded" in raw:
            skipped["answer_grounded"] += 1

        tc = resp.get("tool_calls") or []
        if tc and suite in DIM_SUITES["tool_call_valid"]:
            it = base_item(meta, r, "tool_call_valid")
            it["silver"] = {"tool_calls": tc}
            buckets["tool_call_valid"][suite].append(it)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    summary = {"generated_at": datetime.now().isoformat(timespec="seconds"),
               "per_dim": per_dim, "seed": seed, "dims": {}}
    # 回答文本的真实形态：这一项决定"能不能对这套件判任务完成"
    summary["text_reality"] = {
        s: {"n": len(v),
            "median_chars": int(sorted(v)[len(v) // 2]),
            "ge_30_chars": sum(1 for x in v if x >= 30)}
        for s, v in sorted(text_len.items())
    }
    summary["text_reality_note"] = (
        "median_chars 很小说明 response.text 是状态码/源 id，不是自然语言回答；"
        "这类套件无法标注‘任务是否完成’，需要适配器先把最终输出落进 text。")

    for dim in ("task_completion", "answer_grounded", "tool_call_valid"):
        suites = buckets.get(dim) or {}
        picked: list[dict] = []
        seen: set[str] = set()
        # 按 suite 轮转取样：避免 900 条的 industrial_sales 淹没 6 条的 travel
        cursors = {s: 0 for s in suites}
        order = sorted(suites)
        while len(picked) < per_dim and any(cursors[s] < len(suites[s]) for s in order):
            for s in order:
                if len(picked) >= per_dim:
                    break
                bucket = suites[s]
                while cursors[s] < len(bucket):
                    it = bucket[cursors[s]]
                    cursors[s] += 1
                    h = hashlib.sha256((it["input"] or "").strip().encode("utf-8")).hexdigest()
                    if h in seen:
                        continue
                    seen.add(h)
                    it["queue_id"] = "%s-%03d" % (dim[:4].upper(), len(picked) + 1)
                    picked.append(it)
                    break
        rng.shuffle(picked)
        for i, it in enumerate(picked, 1):
            it["queue_id"] = "%s-%03d" % (dim[:4].upper(), i)

        paths = OUTDIR / ("%s__v1.jsonl" % dim)
        with paths.open("w", encoding="utf-8") as f:
            for it in picked:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

        avail = sum(len(v) for v in suites.values())
        summary["dims"][dim] = {
            "material_available": avail,
            "material_by_suite": {s: len(v) for s, v in sorted(suites.items())},
            "queued": len(picked),
            "file": str(paths.relative_to(CENTER)).replace("\\", "/"),
            "status": "OK" if picked else "NO_MATERIAL",
            "blocker": None if picked else (
                "全部 record 的 response.tool_calls 为空——需 adapter 先暴露工具调用记录"
                if dim == "tool_call_valid" else
                "无可用材料"),
        }

        if not paths.exists():
            paths.write_text("", encoding="utf-8")

    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    for dim, s in summary["dims"].items():
        print("%-16s %-11s 可标注=%-5d 已入队=%d  %s" % (
            dim, s["status"], s["material_available"], s["queued"], s["blocker"] or ""))
    print("written:", SUMMARY)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-dim", type=int, default=25)
    ap.add_argument("--seed", type=int, default=20261127)
    a = ap.parse_args()
    build(a.per_dim, a.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
