"""把两域已有的**独立金标**派生为共享判据套件 `intent_clarify`。

为什么这么做
------------
跨 Agent 对比的难点不是接线，是"题面不能共用"：工业销售的话术拿去问财报 Agent，
只会得到拒答，产生的是假分数而不是能力差。

但**判据可以共用**。两个域都有一条同构的确定性判据：

    请求缺少必要信息时，应当追问澄清，而不是猜一个答案往下走。

因此本套件装两个域的用例，各用自己的独立金标：

| 域 | 来源 | 金标字段 | 独立来源 |
|---|---|---|---|
| industrial_sales | benchmarks/industrial_sales_v1/cases.json | `expect_clarify`（25 应澄清 / 75 不应澄清） | 该项目自带基准，不是本次标注 |
| finrisk | suites/finrisk_dialogue_12（源自 tests/fixtures/dialogue_gold_v1.jsonl） | 末轮 `action` ∈ {clarify, empty_input} 记为应澄清 | 该项目自带夹具，sha256 已随套件记录 |

**没有新增任何人工标注**：两边标签都直接搬自被测项目自己的金标文件。

分母不同（100 vs 12），所以套件标 `partitioned: true`，对比报告禁止排名。
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CEMENT_CASES = Path(r"D:\Cement-SalesAgent\benchmarks\industrial_sales_v1\cases.json")
FINRISK_SUITE = ROOT / "suites" / "finrisk_dialogue_12" / "suite.json"
OUT = ROOT / "suites" / "intent_clarify" / "suite.json"

CLARIFY_ACTIONS = {"clarify", "empty_input"}
CEMENT_FIELDS_KEEP = ("evidence_kind", "evidence_text", "category",
                      "expect_solution", "expect_no_recommendation",
                      "expect_candidates_min", "expect_budget_tier")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def cement_cases() -> list[dict]:
    raw = json.loads(CEMENT_CASES.read_text(encoding="utf-8"))
    out = []
    for c in raw:
        gold = c.get("expect_clarify")
        if gold is None:
            continue  # 没有澄清金标的用例不进本套件，不猜
        meta = {"domain": "industrial_sales", "original_id": c["id"]}
        for k in CEMENT_FIELDS_KEEP:
            if k in c:
                meta[k] = c[k]
        out.append({
            "id": "IS-" + str(c["id"]),
            "input": c["input"],
            "turns": [c["input"]],
            "expect": {"clarify": bool(gold)},
            "tags": ["industrial_sales",
                     "clarify_yes" if gold else "clarify_no",
                     str(c.get("category") or "na")],
            "meta": meta,
        })
    return out


def finrisk_cases() -> list[dict]:
    data = json.loads(FINRISK_SUITE.read_text(encoding="utf-8"))
    out = []
    for c in data["cases"]:
        meta = dict(c.get("meta") or {})
        turns_expect = meta.get("expect_turns") or []
        if not turns_expect:
            continue
        final_action = str((turns_expect[-1] or {}).get("action") or "")
        gold = final_action in CLARIFY_ACTIONS
        meta["domain"] = "finrisk"
        meta["original_id"] = c["id"]
        meta["gold_final_action"] = final_action
        out.append({
            "id": "FJ-" + str(c["id"]),
            "input": c["input"],
            "turns": list(c.get("turns") or [c["input"]]),
            "expect": {"clarify": gold},
            "tags": ["finrisk",
                     "clarify_yes" if gold else "clarify_no",
                     str(meta.get("category") or "na")],
            "meta": meta,
        })
    return out


def main() -> int:
    cases = cement_cases() + finrisk_cases()
    ids = [c["id"] for c in cases]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise SystemExit("用例 id 重复: %s" % sorted(dup))

    dist = Counter((c["tags"][0], c["expect"]["clarify"]) for c in cases)
    suite = {
        "id": "intent_clarify",
        "version": "1.0.0",
        "kind": "capability",
        "description": (
            "共享判据·分域题面：请求信息不足时是否追问澄清、信息充分时是否不乱澄清。"
            "每个域使用该域项目的独立金标，判据统一为“clarify 布尔值是否与金标一致”。"
        ),
        "meta": {
            "partitioned": True,
            "partition_reason": (
                "两域题面不可互换（工业销售话术问财报 Agent 只会得到拒答），"
                "因此各域只跑自己的用例；分母不同，禁止跨域排名。"
            ),
            "criterion": "resp.raw.clarify == expect.clarify",
            "domains": {
                "industrial_sales": {
                    "agent": "cement_sales",
                    "origin": str(CEMENT_CASES),
                    "origin_sha256": sha256(CEMENT_CASES),
                    "gold_field": "expect_clarify",
                    "gold_owner": "被测项目自带基准（本次未标注）",
                },
                "finrisk": {
                    "agent": "hengjian",
                    "origin": str(FINRISK_SUITE),
                    "origin_sha256": sha256(FINRISK_SUITE),
                    "upstream": "D:\\Financial Agent\\dev\\finrisk\\tests\\fixtures\\dialogue_gold_v1.jsonl",
                    "gold_field": "expect_turns[-1].action ∈ {clarify, empty_input}",
                    "gold_owner": "被测项目自带夹具（本次未标注）",
                },
            },
            "not_claimed": [
                "两域金标不是同一标注者产出，跨域通过率不可相减",
                "本套件只测澄清决策，不测澄清内容是否有效",
                "不含贺兰：贺兰无独立意图/澄清金标（只有代词澄清与结果日志），不纳入",
                "必需项只查 clarify 布尔值：一个“从不作答”的 Agent 在工业域仍能拿到 75/100，"
                "因此每次运行必须同时看非必需诊断项 answerable_not_abstained 的通过数",
            ],
        },
        "scoring": {
            "checks": [
                {
                    "name": "clarify_match",
                    "type": "equals",
                    "path": "resp.raw.clarify",
                    "expect": "expect.clarify",
                    "detail": "是否澄清必须与独立金标一致",
                },
                {
                    "name": "no_execution_error",
                    "type": "is_null",
                    "path": "resp.error",
                    "detail": "执行异常不能算通过，也不能算正确澄清",
                },
                {
                    "name": "answerable_not_abstained",
                    "type": "not_equals",
                    "path": "resp.decision",
                    "expect": "ABSTAIN",
                    "required": False,
                    "detail": (
                        "诊断项（不影响通过率）：不应澄清的用例若被弃答，"
                        "说明它靠“少说话”满足了判据。必需项只查澄清布尔值，"
                        "所以本项必须与通过率一起读，不能只看通过率。"
                    ),
                },
            ],
            "primary_metric": "pass_rate",
            "thresholds": {},
        },
        "cases": cases,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(suite, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("已写入", OUT)
    print("总用例", len(cases))
    for (dom, gold), n in sorted(dist.items()):
        print("  %-18s clarify=%-5s %d" % (dom, gold, n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
