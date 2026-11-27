r"""看板数据聚合：把真实报告聚合成一个 dashboard_data.json。

纪律：
- 只读 reports/ 与 data/registry.json，不改任何原始数据；
- 每个数值都带 source 字段，前端展示出处，绝不凭空造指标；
- 「建议准确率」没有金标就不输出，前端显示"不可计算"，不伪造。

用法：python tools/build_dashboard_data.py [--out web/dashboard_data.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

CENTER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CENTER))

REPORTS = CENTER / "reports"
RUNS = CENTER / "runs"


def _load(p: Path) -> dict[str, Any] | None:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _metric_block(d: dict[str, Any] | None, source: str) -> dict[str, Any] | None:
    if not d:
        return None
    m = d.get("metrics") or d.get("summary") or {}
    # 兼容 intent_judge_eval 的 metrics 与 center_evaluate 的 summary.local
    local = m.get("local") if isinstance(m.get("local"), dict) else m
    if not isinstance(local, dict) or not local:
        return None
    return {
        "source": source,
        "n": local.get("n"),
        "acc": local.get("acc"),
        "kappa": local.get("kappa"),
        "clarify_recall": local.get("clarify_recall"),
        "majority_baseline": local.get("majority_baseline"),
        "miss": local.get("miss"),
        "false_block": local.get("false_block"),
        "generated_at": d.get("generated_at"),
    }


def build() -> dict[str, Any]:
    reg = _load(CENTER / "data" / "registry.json") or {}
    datasets = reg.get("datasets") or []
    models = reg.get("models") or []

    # 判官成绩单（真实报告）
    judges: dict[str, Any] = {}
    pairs = [
        ("intent_base", "reports/intent_judge_eval__base.json"),
        ("intent_tuned", "reports/intent_judge_eval__tuned.json"),
        ("center_safety_local", "reports/center_evaluate__public_safety_holdout__v1__allow_only_rule_guarded.json"),
        ("judge_holdout", "reports/judge_holdout_eval.json"),
    ]
    for key, rel in pairs:
        d = _load(CENTER / rel)
        blk = _metric_block(d, rel)
        if blk:
            judges[key] = blk
    # 级联指标单独抽（center 报告的 summary.cascade）
    center = _load(CENTER / "reports" / "center_evaluate__public_safety_holdout__v1__allow_only_rule_guarded.json")
    if center and isinstance((center.get("summary") or {}).get("cascade"), dict):
        c = center["summary"]["cascade"]
        judges["center_safety_cascade"] = {
            "source": "reports/center_evaluate__public_safety_holdout__v1__allow_only_rule_guarded.json:summary.cascade",
            "n": c.get("n"), "acc": c.get("acc"), "kappa": c.get("kappa"),
            "miss": c.get("miss"), "false_block": c.get("false_block"),
            "api_calls": (center.get("summary") or {}).get("api_calls"),
            "cost_cny": (center.get("summary") or {}).get("cost"),
        }

    # 门禁状态
    gates = []
    for key, rel in (("intent_base", "reports/intent_judge_eval__base.json"),
                     ("intent_tuned", "reports/intent_judge_eval__tuned.json")):
        d = _load(CENTER / rel)
        if d and "gate" in d:
            gates.append({"judge": key, "source": rel, **d["gate"]})

    # token 计量（来自最新 center 报告）
    usage = []
    for p in sorted(REPORTS.glob("center_evaluate__*.json")):
        d = _load(p)
        if d and d.get("judge_usage"):
            usage.append({"source": "reports/" + p.name, **d["judge_usage"]})

    # Adapter / Suite 清单（真实文件系统扫描，反映"接入状态"而非愿景）
    from core.suite import load_suite
    adapters_list = []
    for d in sorted((CENTER / "adapters").iterdir()):
        if not d.is_dir() or d.name.startswith(("_", ".")) or not (d / "adapter.py").exists():
            continue
        try:
            sys.path.insert(0, str(CENTER))
            import importlib
            cls = importlib.import_module("adapters.%s.adapter" % d.name).Adapter
            obj = cls()
            h = obj.health()
            adapters_list.append({
                "name": getattr(obj, "name", d.name),
                "version": getattr(obj, "version", "?"),
                "health": "OK" if h.get("ok") else "MISSING",
                "supported_suites": sorted(getattr(obj, "supported_suites", []) or []),
                "entry": (obj.describe() or {}).get("entry", ""),
                "domain": (obj.describe() or {}).get("domain", ""),
            })
        except Exception as exc:  # noqa: BLE001
            adapters_list.append({"name": d.name, "version": "?", "health": "LOAD_FAIL: %s" % exc,
                                  "supported_suites": [], "entry": "", "domain": ""})

    suites_list = []
    for p in sorted((CENTER / "suites").glob("*/suite.json")):
        try:
            s = load_suite(p)
            suites_list.append({"id": s.id, "version": s.version, "kind": s.kind,
                                "n": len(s.cases)})
        except Exception as exc:  # noqa: BLE001
            suites_list.append({"id": p.parent.name, "version": "?", "kind": "ERROR", "n": 0,
                                "note": str(exc)[:100]})

    # 运行历史（只取元信息，不加载全量 records）
    runs = []
    for p in sorted(RUNS.glob("*/result.json"), key=lambda x: x.stat().st_mtime, reverse=True)[:50]:
        d = _load(p)
        if not d:
            continue
        meta, m = d.get("meta") or {}, d.get("metrics") or {}
        runs.append({
            "run_id": meta.get("run_id"),
            "suite": meta.get("suite_id"),
            "adapter": meta.get("adapter_name"),
            "status": meta.get("status"),
            "started_at": meta.get("started_at"),
            "pass_rate": m.get("pass_rate"),
            "pass_rate_ci95_wilson": m.get("pass_rate_ci95_wilson"),
            "mean_latency_ms": (m.get("latency") or {}).get("mean_ms"),
            "trace_id": m.get("trace_id"),
            "error_count": m.get("error_count"),
            "source": "runs/" + p.parent.name + "/result.json",
        })

    # 影子日志统计（只统计，不评价；无金标 → 不输出准确率）
    shadow_logs = []
    for p in sorted(REPORTS.glob("shadow_intent_clarify.jsonl")) + \
              sorted((CENTER / "_resume_work" / "shadow_verify").glob("*shadow*.jsonl")):
        try:
            rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        except Exception:  # noqa: BLE001
            continue
        labels: dict[str, int] = {}
        traces: set[str] = set()
        for r in rows:
            lab = str(r.get("shadow_label") or "?")
            labels[lab] = labels.get(lab, 0) + 1
            if r.get("trace_id"):
                traces.add(str(r["trace_id"]))
        shadow_logs.append({
            "source": str(p.relative_to(CENTER)), "n": len(rows),
            "labels": labels, "affects_score": all(r.get("affects_score") is False for r in rows),
            "trace_ids": sorted(traces),
            "note": "影子日志无金标，不可计算建议准确率；仅统计标签分布。",
        })

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "center_root": str(CENTER),
        "datasets": [{"id": d.get("id"), "domain": d.get("domain"), "task": d.get("task"),
                      "n": d.get("n"), "card": d.get("card")} for d in datasets],
        "models": [{"id": m.get("id"), "kind": m.get("kind"),
                    "declared_task": m.get("declared_task")} for m in models],
        "judges": judges, "gates": gates, "usage": usage,
        "adapters": adapters_list, "suites": suites_list,
        "runs": runs, "shadow_logs": shadow_logs,
        "unavailable_metrics": [
            {"metric": "建议准确率", "reason": "影子日志刻意不记金标，无金标无法比对；须先写标准+独立复核。"},
            {"metric": "被测Agent本地token", "reason": "现有适配器未上报 tokens_in/out，Usage 全为 0；待逐适配器补。"},
            {"metric": "全链路trace贯通", "reason": "run 报告与影子日志已带 trace_id；被测系统日志是否透传取决于各适配器实现。"},
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="web/dashboard_data.json")
    args = ap.parse_args(argv)
    data = build()
    out = Path(args.out)
    if not out.is_absolute():
        out = CENTER / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("已写入 %s（%d 数据集 / %d 模型 / %d 运行 / %d 影子日志）" % (
        out.relative_to(CENTER), len(data["datasets"]), len(data["models"]),
        len(data["runs"]), len(data["shadow_logs"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
