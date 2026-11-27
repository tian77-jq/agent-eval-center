"""把贺兰有灵 40 例端到端用例迁移为评测中心标准套件。

关键约束：**判据不重写**。原 `evaluation/runners/run_40.py::judge` 通过
`scoring.native_verdict = true` 由适配器调用，评测中心只汇总结论。
"""
from __future__ import annotations

import json
from pathlib import Path

SRC = Path(r"D:\SilverCup-Agent\evaluation\cases\helan_40_cases.json")
DST = Path(r"D:\Agent评测与数据中心\suites\helan_e2e_40\suite.json")


def main() -> int:
    data = json.loads(SRC.read_text(encoding="utf-8"))
    raw_cases = data["cases"]

    cases = []
    for c in raw_cases:
        cases.append({
            "id": c["test_id"],
            "input": (c.get("turns") or [""])[0],
            "turns": c.get("turns") or [],
            "expect": c.get("expect") or {},
            "tags": [c.get("type") or "untagged"],
            "meta": {
                "type": c.get("type"),
                "inject_fail": c.get("inject_fail"),
            },
        })

    suite = {
        "id": "helan_e2e_40",
        "version": "1.0.0",
        "kind": "business_e2e",
        "description": "贺兰有灵·灵游宁夏 40 例端到端固定测试（原样迁移）。判据由原 run_40.judge 执行：A3 约束/行程、A1/A2 证据引用、多轮约束保留、三门禁、A5 无幻觉。",
        "meta": {
            "origin": str(SRC),
            "native_judge": "D:/SilverCup-Agent/evaluation/runners/run_40.py::judge",
            "level_mapping": "PASS→通过；PARTIAL/BLOCK→不通过。原始 level 与 critical_fails 保留在 raw。",
            "denominator": "固定 40 例，不剔除难例",
            "history_baseline": "基线 39 PASS / 0 PARTIAL / 1 BLOCK（2026-11-24）",
        },
        "scoring": {
            "native_verdict": True,
            "primary_metric": "pass_rate",
            "thresholds": {"pass_rate": 0.95},
        },
        "cases": cases,
    }

    DST.parent.mkdir(parents=True, exist_ok=True)
    DST.write_text(json.dumps(suite, ensure_ascii=False, indent=2), encoding="utf-8")
    types = sorted({c["tags"][0] for c in cases})
    print("cases=%d -> %s" % (len(cases), DST))
    print("types=", types)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
