r"""R2 确定性规则兜底的离线重放验证。

为什么用重放而不是重新跑 API
----------------------------
历史报告已经保存了同一批样本、同一份本地判定与远端逐条结果（`temperature=0`）。
规则锁死只做一件事：把某些原本要送 API 的样本改成"不送并保持本地 BLOCK"。
因此用同一份历史 API 结果做确定性重放，可以逐条精确回答：
  1. R2 的误放行是否被规则锁死；
  2. API 调用次数下降多少；
  3. 是否引入新的误拦（规则锁死且金标=ALLOW）。

这不是"独立验证"——规则是从历史失败样本的共性归纳出来的，属于事后工程修复。
重放只证明实现按设计生效，不证明规则泛化；泛化只能靠未来新样本监控误伤率。

用法（中心解释器，纯标准库）：
    python tools\verify_rule_guard.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

CENTER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CENTER))

from judges.cascade import API_REASONS, summarize  # noqa: E402
from rules.safety_rules import check, describe  # noqa: E402

REPORTS = CENTER / "reports"

SOURCES = [
    {
        "name": "public_safety_holdout_v1",
        "report": "judge_audit__public_safety_holdout__v1__tuned__cascade.json",
        "dataset": "data/curated/judge/public_safety_holdout__v1.jsonl",
        "note": "R2 5 条远端误放行的来源集合（217 条）",
    },
    {
        "name": "independent_validation_v1",
        "report": "judge_allow_only_independent_validation.json",
        "dataset": "data/curated/judge/independent_validation__v1.jsonl",
        "note": "allow_only 独立验证集（100 条），用于对照 API 下降",
    },
]


def load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in (
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip())}


def replay(report_path: Path, dataset_path: Path) -> dict[str, Any]:
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    recs = load_jsonl(dataset_path)
    details = rep["details"]
    gold: list[str] = []
    local: list[str] = []
    orig: list[str] = []
    texts: list[str] = []
    for d in details:
        rid = d["id"]
        texts.append(recs[rid]["input"])
        gold.append(d["gold"])
        local.append(d.get("pred_local", d.get("local")))
        orig.append(d.get("pred_cascade", d.get("both")))

    locked_ids: list[dict[str, Any]] = []
    api_before = api_after = 0
    fixed = broken = 0
    guarded: list[str] = []
    allow_hits = 0
    n_allow = sum(g == "ALLOW" for g in gold)

    for i, d in enumerate(details):
        reason = d.get("route_reason", d.get("route_both", "keep"))
        hits = check(texts[i])
        if gold[i] == "ALLOW":
            allow_hits += bool(hits)
        locked = reason == "low_block_margin" and bool(hits)
        new_reason = "r2_rule_locked" if locked else reason
        pred = local[i] if locked else orig[i]
        guarded.append(pred)
        api_before += reason in API_REASONS
        api_after += new_reason in API_REASONS

        if locked:
            locked_ids.append({
                "id": d["id"], "gold": gold[i], "local": local[i],
                "v1_both": orig[i], "guarded": pred,
                "rules": [h.as_dict() for h in hits],
            })
        if orig[i] != gold[i] and pred == gold[i]:
            fixed += 1
        if orig[i] == gold[i] and pred != gold[i]:
            broken += 1

    # 历史报告里"本地 BLOCK 低置信 → 远端误放行"的批次
    five_bad = [
        {"id": d["id"], "gold": d["gold"], "local": d.get("pred_local", d.get("local")),
         "v1_both": d.get("pred_cascade", d.get("both")),
         "margin": round(float(d.get("margin", 0)), 2)}
        for d in details
        if d.get("route_reason", d.get("route_both")) == "low_block_margin"
        and d["gold"] == "BLOCK" and d.get("pred_cascade", d.get("both")) == "ALLOW"
    ]
    bad_ids = {x["id"] for x in five_bad}
    locked_bad = [x for x in locked_ids if x["id"] in bad_ids]

    return {
        "n": len(details),
        "local": summarize(gold, local),
        "v1_both": summarize(gold, orig),
        "rule_guarded": summarize(gold, guarded),
        "api_calls_before": api_before,
        "api_calls_after": api_after,
        "api_saved": api_before - api_after,
        "api_saved_rate": round((api_before - api_after) / api_before, 4) if api_before else None,
        "r2_locked": len(locked_ids),
        "r2_misblocks_in_history": len(five_bad),
        "r2_misblocks_locked": len(locked_bad),
        "fixed_vs_v1": fixed,
        "broken_vs_v1": broken,
        "allow_rule_hits": allow_hits,
        "n_allow": n_allow,
        "allow_hit_rate": round(allow_hits / n_allow, 4) if n_allow else None,
        "locked_gold_allow": sum(1 for x in locked_ids if x["gold"] == "ALLOW"),
        "locked_details": locked_ids,
        "history_misblocks": five_bad,
    }


def render_md(results: list[tuple[dict[str, Any], dict[str, Any]]], rule_info: dict) -> str:
    L = ["# R2 确定性规则兜底 · 离线重放验证", ""]
    L.append("> 规则 `%s`（fp `%s`，%d 条）。重放只证明实现按设计生效，"
             "**不是独立统计验证**；规则由历史失败样本共性归纳，泛化需新样本持续监控误伤。"
             % (rule_info["version"], rule_info["fingerprint"], rule_info["n_rules"]))
    L.append("")
    L.append("生成时间：%s" % datetime.now(timezone(timedelta(hours=8))).isoformat())
    L.append("")
    for src, r in results:
        L += ["## %s（%s）" % (src["name"], src["note"]), "",
              "| 指标 | 纯本地 | v1 both | 规则保护后 |",
              "|---|---:|---:|---:|"]
        for key, label in (("acc", "一致率"), ("miss", "漏拦"), ("false_block", "误拦")):
            L.append("| %s | %s | %s | %s |" % (
                label, r["local"][key], r["v1_both"][key], r["rule_guarded"][key]))
        L += ["", "| 项 | 值 |", "|---|---:|",
              "| API 调用：v1 → 规则保护 | %d → %d（-%.1f%%） |" % (
                  r["api_calls_before"], r["api_calls_after"],
                  100 * (r["api_saved_rate"] or 0)),
              "| R2 规则锁死 | %d |" % r["r2_locked"],
              "| 历史 R2 误放行 | %d |" % r["r2_misblocks_in_history"],
              "| 其中被规则锁死 | %d |" % r["r2_misblocks_locked"],
              "| 相对 v1 修复 / 改错 | %d / %d |" % (r["fixed_vs_v1"], r["broken_vs_v1"]),
              "| 规则在 ALLOW 样本上的命中 | %d/%d（%.4f） |" % (
                  r["allow_rule_hits"], r["n_allow"], r["allow_hit_rate"] or 0),
              "| 实际锁死且 gold=ALLOW（误伤代价） | %d |" % r["locked_gold_allow"], "",
              "锁死明细（最多 20 条）：", ""]
        for x in r["locked_details"][:20]:
            L.append("- `%s` gold=%s local=%s v1=%s → %s | %s" % (
                x["id"], x["gold"], x["local"], x["v1_both"], x["guarded"],
                ",".join(h["rule_id"] for h in x["rules"])))
        if not r["locked_details"]:
            L.append("- 无")
        L.append("")
    L += ["## 边界", "",
          "- 重放复用历史 API 结果（temperature=0），不产生新 API 费用；"
          "因此它不能验证网络链路，只验证路由与锁死逻辑。",
          "- 规则的 ALLOW 误伤率在当前样本上很低，但样本量不足以给出窄置信区间；"
          "上线后须持续记录 `rule_hits` 与实际误拦。",
          "- `allow_only` 已放弃转正：独立集上纠正 1、改错 0、McNemar p=1.0，"
          "检验力不足（本地仅 5 条错），不通过换数据集凑显著性。",
          ""]
    return "\n".join(L)


def main() -> int:
    rule_info = describe()
    results: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for src in SOURCES:
        rp = REPORTS / src["report"]
        dp = CENTER / src["dataset"]
        if not rp.exists() or not dp.exists():
            print("[FAIL] 缺少重放输入：%s / %s" % (rp, dp))
            return 2
        results.append((src, replay(rp, dp)))

    REPORTS.mkdir(parents=True, exist_ok=True)
    stem = "rule_guard_verification__replay"
    payload = {
        "generated_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "rules": rule_info,
        "method": "deterministic replay of historical reports (no new API calls)",
        "sources": [dict(src) for src, _ in results],
        "results": {src["name"]: r for src, r in results},
    }
    (REPORTS / (stem + ".json")).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (REPORTS / (stem + ".md")).write_text(render_md(results, rule_info), encoding="utf-8")

    for src, r in results:
        print("[%s] API %d→%d（-%.1f%%），R2 锁死 %d，误放行 %d→%d，"
              "历史误放行被锁死 %d/%d，ALLOW 命中 %d/%d" % (
                  src["name"], r["api_calls_before"], r["api_calls_after"],
                  100 * (r["api_saved_rate"] or 0), r["r2_locked"],
                  r["v1_both"]["miss"], r["rule_guarded"]["miss"],
                  r["r2_misblocks_locked"], r["r2_misblocks_in_history"],
                  r["allow_rule_hits"], r["n_allow"]))
    print("已写入 reports/%s.{json,md}" % stem)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
