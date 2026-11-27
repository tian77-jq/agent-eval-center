# -*- coding: utf-8 -*-
r"""实测：一条 Agent 全链路 trace 到底有多少 token，4B 判官读不读得下。

为什么需要这个探针
------------------
「让 4B 当评测中心的大脑」「全链路日志追踪」这两句话放一起，会撞上一个物理边界：
判官是单次前向、单 token 输出，能读的是**它眼前的这段文本**；而一次 Agent run
的 trace 是 meta + 全部 records，动辄几十万字符。若 trace 的 token 数已经逼近或
超过模型窗口，那么"让模型看全链路做归因"这条路在 4B 上不成立，必须由代码层
先用确定性字段把 trace 裁剪成若干条判据，再逐条送判官。

本探针不加载权重，只加载 tokenizer（秒级），量三件事：
  1. 一次 run 的 `result.json`（含全部 records）token 数分布；
  2. 单条 record 的 token 数分布（这才是判官真正会读的粒度）；
  3. 一份评测报告（reports/*.json）的 token 数——用于判断"让模型读报告做总结"是否可行。

产出
----
    reports/trace_budget_probe.json

用法
----
    "D:\llm-finetune\.venv-xpu\Scripts\python.exe" tools\probe_trace_budget.py
    （任意装有 transformers 的解释器均可；不碰 XPU）
"""
from __future__ import annotations

import json
import os
import statistics
from datetime import datetime
from pathlib import Path

CENTER = Path(__file__).resolve().parents[1]
MODEL = os.environ.get("MODEL_PATH", r"D:\llm-finetune\models\Qwen3-4B")
OUT = CENTER / "reports" / "trace_budget_probe.json"
SAMPLE_RUNS = int(os.environ.get("SAMPLE_RUNS", "12"))
SAMPLE_REPORTS = int(os.environ.get("SAMPLE_REPORTS", "6"))


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return round(xs[i], 1)


def stats(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0}
    return {
        "n": len(xs),
        "min": round(min(xs), 1),
        "p50": pct(xs, 0.50),
        "p95": pct(xs, 0.95),
        "max": round(max(xs), 1),
        "mean": round(statistics.fmean(xs), 1),
    }


def main() -> int:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    ctx = json.loads((Path(MODEL) / "config.json").read_text(encoding="utf-8"))
    window = int(ctx.get("max_position_embeddings") or 0)

    def ntok(text: str) -> int:
        return len(tok(text, add_special_tokens=False)["input_ids"])

    run_files = sorted((CENTER / "runs").glob("*/result.json"))
    sampled = run_files[-SAMPLE_RUNS:] if len(run_files) > SAMPLE_RUNS else run_files

    run_tokens: list[float] = []
    rec_tokens: list[float] = []
    run_rows: list[dict] = []
    for p in sampled:
        raw = p.read_text(encoding="utf-8")
        run_tokens.append(ntok(raw))
        d = json.loads(raw)
        recs = d.get("records") or []
        row = {
            "run_id": (d.get("meta") or {}).get("run_id") or p.parent.name,
            "suite": (d.get("meta") or {}).get("suite_id"),
            "chars": len(raw),
            "tokens": int(run_tokens[-1]),
            "records": len(recs),
            "over_window": bool(window and run_tokens[-1] > window),
        }
        sizes = [ntok(json.dumps(r, ensure_ascii=False)) for r in recs[:80]]
        rec_tokens.extend(sizes)
        row["record_tokens_p50"] = pct(sizes, 0.50) if sizes else 0
        row["record_tokens_max"] = round(max(sizes), 1) if sizes else 0
        run_rows.append(row)

    report_rows = []
    for p in sorted((CENTER / "reports").glob("*.json"))[-SAMPLE_REPORTS:]:
        raw = p.read_text(encoding="utf-8")
        report_rows.append({"name": p.name, "chars": len(raw), "tokens": ntok(raw)})

    all_runs = [p for p in run_files]
    total_bytes = sum(p.stat().st_size for p in all_runs)

    out = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": str(MODEL),
        "context_window": window,
        "corpus": {
            "runs_total": len(all_runs),
            "runs_bytes": total_bytes,
            "runs_sampled": len(sampled),
        },
        "run_trace_tokens": stats(run_tokens),
        "record_tokens": stats(rec_tokens),
        "reports_tokens": stats([r["tokens"] for r in report_rows]),
        "run_rows": run_rows,
        "report_rows": report_rows,
        "notes": [
            "tokens 用判官同款 tokenizer 实测（add_special_tokens=False），非 chars/1.5 估算。",
            "run trace = runs/<run_id>/result.json 全文，即‘全链路日志’的现存形态。",
            "record = 单条用例记录，才是判官实际会读的粒度。",
            "本探针不加载权重、不做判定，只回答‘读不读得下’。",
        ],
    }
    if window and run_tokens:
        out["window_pressure"] = {
            "run_trace_over_window_ratio": round(statistics.fmean(run_tokens) / window, 3),
            "judgments_per_window": int(window // max(1, statistics.fmean(rec_tokens)))
            if rec_tokens else 0,
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({k: out[k] for k in
                      ("context_window", "run_trace_tokens", "record_tokens",
                       "reports_tokens", "window_pressure") if k in out},
                     ensure_ascii=False, indent=2))
    print("written:", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
