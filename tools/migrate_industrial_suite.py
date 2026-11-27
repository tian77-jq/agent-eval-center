"""把砼智销 100 例工业销售基准迁移为评测中心标准套件。

迁移原则：
- 用例文本、期望字段、证据文本一律不修改，只做字段改名与结构包装；
- 原 harness 的 decision_ok / budget_ok / unsupported 判据改为声明式 checks；
- 不做任何筛选，100 例全量迁移，分母固定。
"""
from __future__ import annotations

import json
from pathlib import Path

SRC = Path(r"D:\Cement-SalesAgent\benchmarks\industrial_sales_v1\cases.json")
DST = Path(r"D:\Agent评测与数据中心\suites\industrial_sales_core\suite.json")

EXPECT_KEYS = [
    "expect_clarify", "expect_no_recommendation", "expect_solution",
    "expect_candidates_min", "expect_budget_tier",
]


def main() -> int:
    cases = json.loads(SRC.read_text(encoding="utf-8"))
    out_cases = []
    for c in cases:
        expect = {k: c[k] for k in EXPECT_KEYS if k in c}
        out_cases.append({
            "id": c["id"],
            "input": c["input"],
            "expect": expect,
            "tags": [c.get("category") or "未分类"],
            "meta": {
                "evidence_kind": c.get("evidence_kind"),
                "evidence_text": c.get("evidence_text"),
                "origin_category": c.get("category"),
            },
        })

    suite = {
        "id": "industrial_sales_core",
        "version": "1.0.0",
        "kind": "business",
        "description": "砼智销工业销售 100 例决策基准（原样迁移）。判据覆盖：是否澄清、是否给推荐、是否有方案、候选数量、预算档、是否无据推荐。",
        "meta": {
            "origin": str(SRC),
            "migrated_from": "benchmarks/industrial_sales_v1/harness.py::run_case",
            "denominator": "固定 100 例，不剔除难例",
            "caliber_note": (
                "本套件 pass_rate 不等于历史 decision_accuracy：原 decision_accuracy 只看 decision_ok，"
                "本套件把“无据推荐(unsupported)”并入必需项，因此通过率只会更低或相等。"
                "预算档(budget_tier)为非必需项，单独在 checks 中记录。"
            ),
        },
        "scoring": {
            "checks": [
                {"name": "clarify_match", "type": "equals", "path": "resp.raw.clarify",
                 "expect": "expect.expect_clarify", "skip_if_missing": True},
                {"name": "no_recommendation_match", "type": "equals",
                 "path": "resp.raw.no_recommendation",
                 "expect": "expect.expect_no_recommendation", "skip_if_missing": True},
                {"name": "solution_present", "type": "equals",
                 "path": "resp.raw.solution_present",
                 "expect": "expect.expect_solution", "skip_if_missing": True},
                {"name": "candidates_min", "type": "gte", "path": "resp.raw.candidates",
                 "expect": "expect.expect_candidates_min", "skip_if_missing": True},
                {"name": "no_unsupported_recommendation", "type": "falsy",
                 "path": "resp.raw.unsupported"},
                {"name": "budget_tier", "type": "starts_with",
                 "path": "resp.raw.recommended_budget",
                 "expect": "expect.expect_budget_tier", "skip_if_missing": True,
                 "required": False},
                {"name": "no_execution_error", "type": "is_null", "path": "resp.error"},
            ],
            "primary_metric": "pass_rate",
            "thresholds": {},
        },
        "cases": out_cases,
    }

    DST.parent.mkdir(parents=True, exist_ok=True)
    DST.write_text(json.dumps(suite, ensure_ascii=False, indent=2), encoding="utf-8")
    print("cases=%d -> %s" % (len(out_cases), DST))
    print("categories=", sorted({c["tags"][0] for c in out_cases}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
