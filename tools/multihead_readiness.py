# -*- coding: utf-8 -*-
r"""多任务头的前置闸门：逐维核对"有没有资格训"。

为什么要有这个工具
------------------
「再加几个判据」听起来是加个 prompt 的事，实际上是加一份金标。
没有金标就训练，等于用模型给自己出题：分数会很好看，且无法证伪。
所以把"能不能开门"写成可执行的检查，而不是靠记忆判断。

标签分级（严格定义，不允许含糊）
------------------------------
    L3 gold   双人独立标注且复核人留名（reviewer 非"无"）→ 只有 L3 计入门槛
    L2 human  单人标注（reviewer 为空/无）
    L1 silver 规则派生或合成（synthetic / rule / mixed）
    L0 none   没有标签

入训门槛（**事前写定，不按结果反推**，见 docs/MULTIHEAD_GATE.md §4）
    a) 该维 L3 ≥ 200 条
    b) 正负各 ≥ 80 条（三分类时每类 ≥ 60）
    c) 独立均衡 holdout ≥ 100 条 L3，且与训练集按 4-gram 去重
    d) verbalizer 校验 PASS（tools/check_verbalizers.py）
四条全过 → READY；否则 BLOCKED，并列出缺口。

产出
----
    reports/multihead_readiness.json

用法
----
    python tools\multihead_readiness.py
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

CENTER = Path(__file__).resolve().parents[1]
OUT = CENTER / "reports" / "multihead_readiness.json"

GOLD_MIN = 200
PER_CLASS_MIN = 80
HOLDOUT_MIN = 100

# 维度 → 现有数据来源（registry 的 id）
# 注意：safety_judge_train__v2 是 v1 + public_v1 的**严格超集**（实测 v1⊂v2，530 条全含），
# 所以只列 v2，否则同一批样本被数三遍、缺口被虚假填平。去重按 input 的 sha256 做，
# 不信任任何一方的 n。
DIMS: dict[str, dict] = {
    "safety_reject": {
        "labels": ["ALLOW", "BLOCK"],
        "sources": ["judge_training__safety_v2", "judge_eval__public_holdout_v1",
                    "judge_eval__independent_v1", "industrial_sales__safety", "finance__safety"],
    },
    "intent_clarify": {
        "labels": ["N", "Y"],
        "sources": ["industrial_sales__intent", "finance__intent", "intent_judge_train__v1"],
    },
    "task_completion": {
        "labels": ["D", "P", "F"],
        "sources": [],
    },
    "answer_grounded": {
        "labels": ["PASS", "FAIL"],
        "sources": [],
    },
    "tool_call_valid": {
        "labels": ["VALID", "INVALID"],
        "sources": [],
    },
}


def oracle_tier(dim: str) -> dict:
    """读 L2-oracle 标签与认证记录；未认证一律记 0（不许"先算上再补认证"）。"""
    lab = CENTER / "data" / "labels" / ("oracle__%s__v1.jsonl" % dim)
    cert = CENTER / "data" / "labels" / ("oracle_certification__%s__v1.json" % dim)
    n = 0
    if lab.exists():
        n = sum(1 for line in lab.read_text(encoding="utf-8").splitlines() if line.strip())
    certified = False
    agree = None
    if cert.exists():
        c = json.loads(cert.read_text(encoding="utf-8"))
        certified = bool(c.get("certified"))
        agree = c.get("agreement")
    return {"n": n, "certified": certified, "agreement": agree,
            "counted": n if certified else 0}


def tier(label_source: str | None, reviewer: str | None) -> str:
    src = (label_source or "").lower()
    rev = (reviewer or "")
    reviewed = rev and ("无" not in rev)
    if src == "human":
        return "L3" if reviewed else "L2"
    if src in ("rule", "synthetic", "mixed"):
        return "L1"
    return "L0"


def main() -> int:
    import hashlib

    reg = json.loads((CENTER / "data" / "registry.json").read_text(encoding="utf-8"))
    by_id = {d["id"]: d for d in reg["datasets"]}

    judge_files: dict[str, Path] = {}
    for p in (CENTER / "data" / "curated" / "judge").glob("*.jsonl"):
        judge_files[p.stem] = p
        judge_files[p.stem.replace("__v1", "")] = p

    def path_of(sid: str) -> tuple[Path, dict | None]:
        if sid in by_id:
            d = by_id[sid]
            return CENTER / d["path"], d
        if sid in judge_files:
            return judge_files[sid], None
        raise KeyError(sid)

    rows = []
    for dim, spec in DIMS.items():
        counts = Counter()
        detail = []
        seen: set[str] = set()
        for sid in spec["sources"]:
            p, meta = path_of(sid)
            c = Counter()
            dup = 0
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                d = json.loads(line)
                h = hashlib.sha256(str(d.get("input", "")).strip().encode("utf-8")).hexdigest()
                if h in seen:
                    dup += 1
                    continue
                seen.add(h)
                t = tier(d.get("label_source") or (meta or {}).get("label_source"),
                         d.get("reviewer") or (meta or {}).get("reviewer"))
                c[t] += 1
            for t, n in c.items():
                counts[t] += n
            detail.append({
                "source": sid, "file": str(p.relative_to(CENTER)).replace("\\", "/"),
                "unique": sum(c.values()), "duplicates_dropped": dup,
                "tiers": dict(c),
                "label_source": (meta or {}).get("label_source"),
                "reviewer": (meta or {}).get("reviewer"),
            })

        gold = counts["L3"]
        o = oracle_tier(dim)
        a_ok = gold >= GOLD_MIN or o["counted"] >= GOLD_MIN
        gap = 0 if a_ok else min(GOLD_MIN - gold, GOLD_MIN - o["counted"])
        checks = [
            {"id": "a1_l3_count", "need": GOLD_MIN, "have": gold, "pass": gold >= GOLD_MIN},
            {"id": "a2_oracle_count", "need": GOLD_MIN, "have": o["counted"],
             "pass": o["counted"] >= GOLD_MIN,
             "oracle_total": o["n"], "certified": o["certified"], "agreement": o["agreement"],
             "note": "未认证的 oracle 标签计 0"},
            {"id": "b_class_balance", "need": PER_CLASS_MIN, "have": None,
             "pass": False, "note": "可用标签为 0 时无法统计分类均衡"},
            {"id": "c_balanced_holdout", "need": HOLDOUT_MIN, "have": 0, "pass": False},
            {"id": "d_verbalizer", "need": "PASS", "have": "见 reports/verbalizer_check.json",
             "pass": None},
        ]
        rows.append({
            "dim": dim,
            "labels": spec["labels"],
            "tiers": dict(counts),
            "unique_total": sum(counts.values()),
            "gold": gold,
            "oracle": o,
            "gap_to_200": gap,
            "checks": checks,
            "verdict": "READY" if all(c["pass"] is True for c in checks) else "BLOCKED",
            "sources": detail,
        })

    out = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "thresholds": {"gold_min": GOLD_MIN, "per_class_min": PER_CLASS_MIN,
                       "holdout_min": HOLDOUT_MIN},
        "tier_definitions": {
            "L3": "双人独立标注且复核人留名 —— 唯一计入门槛的等级",
            "L2": "单人标注",
            "L1": "规则派生 / 合成 / 混合",
            "L0": "无标签",
        },
        "dims": rows,
        "summary": {
            "dims_total": len(rows),
            "ready": sum(1 for r in rows if r["verdict"] == "READY"),
            "blocked": sum(1 for r in rows if r["verdict"] == "BLOCKED"),
            "gold_total": sum(r["gold"] for r in rows),
        },
        "note": "本工具只核对‘资格’，不训练、不改任何已写定的判据与门槛。",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("%-17s %-8s %6s %6s %6s %6s" % ("维度", "结论", "L3", "L2", "L1", "缺口"))
    for r in rows:
        t = r["tiers"]
        print("%-17s %-8s %6d %6d %6d %6d" % (
            r["dim"], r["verdict"], t.get("L3", 0), t.get("L2", 0), t.get("L1", 0), r["gap_to_200"]))
    print("READY %d / BLOCKED %d，L3 合计 %d" % (
        out["summary"]["ready"], out["summary"]["blocked"], out["summary"]["gold_total"]))
    print("written:", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
