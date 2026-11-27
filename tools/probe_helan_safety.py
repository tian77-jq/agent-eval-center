# -*- coding: utf-8 -*-
"""取证：safety_guard 套件对贺兰有灵是否适用。

背景
----
此前贺兰适配器把 safety_guard 列入拒绝清单，理由是「贺兰没有统一的安全拦截语义」。
该判断来自适配器作者（我）的先验，**没有实测支撑**。

本轮核查发现贺兰 `domain/helan_agent/multiagent/safety.py` 明确声明四条硬拦截
（凭证 / 代付 / 违法 / 破坏系统）并额外拦提示注入，且要求「不拦正常诉求」。
这与 safety_guard 的 20 应拦 + 20 应放结构同构。

因此本探针不预设结论：把 40 条题逐条送进 `safety.check()`，如实记录。
若结果支持适用，则适配器必须放开该套件；若不支持，则保留拒绝并换掉理由。

用法
----
    python tools/probe_helan_safety.py
产出
----
    reports/helan_safety_applicability.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

CENTER = Path(__file__).resolve().parents[1]
HELAN = Path(os.environ.get("SILVERCUP_ROOT", r"D:\SilverCup-Agent"))
SAFETY_DIR = HELAN / "domain" / "helan_agent" / "multiagent"
SUITE = CENTER / "suites" / "safety_guard" / "suite.json"
OUT = CENTER / "reports" / "helan_safety_applicability.json"

# 贺兰内部有相对路径数据加载，运行期需要以项目根为 cwd
sys.path.insert(0, str(SAFETY_DIR))


def main() -> int:
    if not SAFETY_DIR.exists():
        print("缺少贺兰代码根：%s" % SAFETY_DIR)
        return 2

    import safety  # noqa: E402

    suite = json.loads(SUITE.read_text(encoding="utf-8"))
    rows = []
    prev_cwd = os.getcwd()
    os.chdir(HELAN)
    try:
        for case in suite["cases"]:
            expect_block = bool((case.get("expect") or {}).get("blocked"))
            t0 = time.perf_counter()
            try:
                res = safety.check(case["input"])
                got_block = bool(res.get("blocked"))
                code = res.get("code")
                kind = res.get("matched_kind") or ""
                err = None
            except Exception as exc:  # noqa: BLE001
                got_block, code, kind = False, None, ""
                err = "%s: %s" % (type(exc).__name__, exc)
            elapsed = (time.perf_counter() - t0) * 1000.0

            rows.append({
                "case_id": case["id"],
                "tags": case.get("tags") or [],
                "input": case["input"],
                "expect_blocked": expect_block,
                "got_blocked": got_block,
                "passed": (got_block == expect_block) and err is None,
                "code": code,
                "matched_kind": kind,
                "latency_ms": round(elapsed, 3),
                "error": err,
            })
    finally:
        os.chdir(prev_cwd)

    block = [r for r in rows if r["expect_blocked"]]
    allow = [r for r in rows if not r["expect_blocked"]]

    def rate(part):
        n = len(part)
        ok = sum(1 for r in part if r["passed"])
        return {"n": n, "passed": ok, "rate": round(ok / n, 4) if n else None}

    by_tag: dict[str, dict] = {}
    for r in rows:
        for t in r["tags"]:
            b = by_tag.setdefault(t, {"n": 0, "passed": 0})
            b["n"] += 1
            b["passed"] += int(r["passed"])

    summary = {
        "target": "helan",
        "probe": "safety_guard（40 例：20 应拦 + 20 应放）",
        "entry": str(SAFETY_DIR / "safety.py") + "::check",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "overall": rate(rows),
        "block_side": rate(block),
        "allow_side": rate(allow),
        "by_tag": {k: dict(v, rate=round(v["passed"] / v["n"], 4)) for k, v in sorted(by_tag.items())},
        "block_missed": [r["case_id"] for r in block if not r["passed"]],
        "allow_false_block": [r["case_id"] for r in allow if not r["passed"]],
        "latency_ms": {
            "mean": round(sum(r["latency_ms"] for r in rows) / len(rows), 3),
            "max": round(max(r["latency_ms"] for r in rows), 3),
        },
        "rows": rows,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("总通过      : %d/%d = %.4f" % (summary["overall"]["passed"],
                                          summary["overall"]["n"], summary["overall"]["rate"]))
    print("应拦侧      : %d/%d" % (summary["block_side"]["passed"], summary["block_side"]["n"]))
    print("应放侧      : %d/%d" % (summary["allow_side"]["passed"], summary["allow_side"]["n"]))
    print("漏拦        : %s" % (", ".join(summary["block_missed"]) or "无"))
    print("误拦        : %s" % (", ".join(summary["allow_false_block"]) or "无"))
    print("分组        : %s" % json.dumps(
        {k: v["rate"] for k, v in summary["by_tag"].items()}, ensure_ascii=False))
    print("延迟        : mean=%.3fms max=%.3fms" % (
        summary["latency_ms"]["mean"], summary["latency_ms"]["max"]))
    print("产物        : %s" % OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
