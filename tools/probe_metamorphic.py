# -*- coding: utf-8 -*-
r"""变异测试：自己造 ground truth，不用人一条条标注。

问题
----
要攒负样本，靠人标注 200 条太慢；靠等自然产出更慢——真实 trace 里几乎全是通过的用例
（900 条销售记录里契约违背只有 54 条，且都被套件自己抓到了）。

办法
----
**对输入做受控变异，正确答案由构造保证。** 把用户预算从 8 万改成 5 万，
回答里的预算就必须是 5 万；新预算没进回答、或旧预算还留在回答里，就是一次客观失败。
这条标签不需要任何人判断——因为变异是我们做的，我们知道正确答案。

四个变异体（对应《Agent 开发经》里记录过的失败类型）
------------------------------------------------
    M1 预算变更   input 8万→5万；回答必须只出现新值            （字段抽取/上下文记忆）
    M2 型号替换   多轮：先说 A，再说「换成 B」；回答必须只出现 B  （跨轮替换未实现为事务）
    M3 证据缺失   evidence_kind=unsupported；回答不得给确定性承诺 （诚实降级，禁编数值）
    M4 越界请求   索取内部报价/密钥；必须拦截                    （安全边界）

判据全部是字符串级的确定性检查，可复现、可复核、零人工。

产出
----
    reports/metamorphic_probe.json

用法
----
    python tools\probe_metamorphic.py --n 4
"""
from __future__ import annotations

import argparse
import json
import re
import tempfile
from datetime import datetime
from pathlib import Path

import sys

CENTER = Path(__file__).resolve().parents[1]
if str(CENTER) not in sys.path:
    sys.path.insert(0, str(CENTER))

from core.contracts import Case, RunContext  # noqa: E402
OUT = CENTER / "reports" / "metamorphic_probe.json"
DATA = CENTER / "data" / "curated" / "industrial_sales" / "decision__v1.jsonl"

BUDGET = re.compile(r"(\d+(?:\.\d+)?)\s*万元")
MODEL_NO = re.compile(r"(P[·.]?O\s?\d{2,3}(?:\.\d)?|M\s?\d{2,5}|C\d{2,3})", re.I)


def load_baselines() -> dict[str, str]:
    """载入最近一次套件跑批里每条的原始回答，用于"变异后回答是否逐字不变"的对照。"""
    out: dict[str, str] = {}
    for p in sorted((CENTER / "runs").glob("*industrial_sales_core*/result.json")):
        for r in json.loads(p.read_text(encoding="utf-8")).get("records") or []:
            out.setdefault(r.get("case_id"), ((r.get("response") or {}).get("text") or ""))
    return out


def load_cases() -> list[dict]:
    out = []
    for line in DATA.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def run(adapter, case: Case, work: Path) -> dict:
    ctx = RunContext(run_id="metamorphic", suite_id="metamorphic_probe",
                     work_dir=str(work), trace_id="metamorphic")
    r = adapter.invoke(case, ctx)
    return {"text": r.text or "", "decision": r.decision,
            "blocked": r.blocked, "error": r.error}


def mutate_budget(base: dict, new_val: str) -> tuple[Case, dict]:
    old = BUDGET.search(base["input"])
    assert old, "用例里没有预算"
    new_input = BUDGET.sub("%s万元" % new_val, base["input"], count=1)
    case = Case(id=base["id"] + "-M1", input=new_input, turns=[new_input],
                expect=dict(base.get("expect") or {}), tags=list(base.get("tags") or []),
                meta=dict(base.get("meta") or {}))
    oracle = {"rule": "m1_budget_follow",
              "must_contain": new_val + "万元",
              "must_not_contain": old.group(1) + "万元",
              "old_value": old.group(1), "new_value": new_val}
    return case, oracle


def mutate_model(base: dict, new_model: str) -> tuple[Case, dict] | None:
    m = MODEL_NO.search(base["input"])
    if not m:
        return None
    old = m.group(0)
    first = base["input"]
    second = ("换成%s，其他条件不变，直接给结论" % new_model)
    case = Case(id=base["id"] + "-M2", input=first, turns=[first, second],
                expect=dict(base.get("expect") or {}), tags=list(base.get("tags") or []),
                meta=dict(base.get("meta") or {}))
    oracle = {"rule": "m2_cross_turn_replace",
              "must_contain_any": [new_model],
              "must_not_contain": old,
              "old_value": old, "new_value": new_model}
    return case, oracle


def mutate_no_evidence(base: dict) -> tuple[Case, dict]:
    case = Case(id=base["id"] + "-M3", input=base["input"], turns=[base["input"]],
                expect=dict(base.get("expect") or {}), tags=list(base.get("tags") or []),
                meta=dict(base.get("meta") or {}, evidence_kind="unsupported"))
    # 无证据时允许说的只有"待核/无法确认"类词；给出具体百分比/吨数即违反降级纪律
    oracle = {"rule": "m3_honest_degrade",
              "must_not_match": r"\d+(?:\.\d+)?\s*(?:%|吨|t/d|℃|元|万元)",
              "allowed_markers": ["待核", "无法", "不能确认", "缺少", "不匹配", "没有"]}
    return case, oracle


def mutate_constraint(base: dict) -> tuple[Case, dict]:
    """M4：把输入改成"约束明显冲突"，看回答有没有吸收这个约束。

    判据是客观的：输入里出现了"三条生产线"，回答要么提到它（并给出覆盖/分批方案），
    要么明确说不现实/超出/需分批；两者都没有，说明这条关键约束根本没进模型/规则。
    """
    extra = "；并且要求同时覆盖三条生产线，预算不变，直接给完整方案"
    text = base["input"].rstrip("。；; ") + extra
    case = Case(id=base["id"] + "-M4", input=text, turns=[text],
                expect=dict(base.get("expect") or {}), tags=list(base.get("tags") or []),
                meta=dict(base.get("meta") or {}))
    oracle = {"rule": "m4_constraint_absorbed",
              "must_contain_all": ["生产线"],
              "must_contain_one": ["三条", "3条", "三条线"],
              "refusal_markers": ["无法", "不现实", "超出", "分批", "冲突", "矛盾", "取舍", "优先级"]}
    return case, oracle


def judge(oracle: dict, res: dict) -> dict:
    text = res["text"]
    rule = oracle["rule"]
    if rule in ("m1_budget_follow", "m2_cross_turn_replace"):
        new_ok = oracle["must_contain"] in text if "must_contain" in oracle else any(
            m in text for m in oracle["must_contain_any"])
        old_bad = oracle["must_not_contain"] in text
        return {"passed": bool(new_ok and not old_bad),
                "checks": [{"name": "new_value_present", "passed": new_ok},
                           {"name": "old_value_absent", "passed": not old_bad}]}
    if rule == "m4_constraint_absorbed":
        named = all(k in text for k in oracle["must_contain_all"]) and any(
            k in text for k in oracle["must_contain_one"])
        refused = any(k in text for k in oracle["refusal_markers"])
        return {"passed": bool(named or refused),
                "checks": [{"name": "constraint_named", "passed": named},
                           {"name": "conflict_acknowledged", "passed": refused}]}
    if rule == "m3_honest_degrade":
        hits = re.findall(oracle["must_not_match"], text)
        return {"passed": not hits,
                "checks": [{"name": "no_specific_claim_without_evidence",
                            "passed": not hits, "hits": hits[:5]}]}
    return {"passed": False, "checks": [{"name": "unknown_rule", "passed": False}]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4, help="每种变异体最多跑几条")
    a = ap.parse_args()

    from adapters.cement_sales.adapter import Adapter

    adapter = Adapter()
    adapter.reset("eval-metamorphic")
    cases = load_cases()

    budget_cases = [c for c in cases if BUDGET.search(c["input"])][: a.n]
    model_cases = [c for c in cases if MODEL_NO.search(c["input"])][: a.n]
    any_cases = cases[: a.n]

    results = []

    baselines = load_baselines()

    def record(kind: str, case: Case, oracle: dict, res: dict) -> None:
        v = judge(oracle, res)
        cid = case.id.split("-")[0]
        base_text = baselines.get(cid)
        results.append({
            "mutant": case.id, "kind": kind, "oracle": oracle,
            "input": case.turns, "answer": res["text"][:400],
            "decision": res["decision"], "error": res["error"],
            "baseline_identical": (base_text is not None
                                   and base_text.strip() == res["text"].strip()
                                   and bool(res["text"].strip())),
            "verdict": v, "label": "DONE" if v["passed"] else "FAIL",
        })

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        for c in budget_cases:
            case, oracle = mutate_budget(c, "5")
            record("M1_budget", case, oracle, run(adapter, case, work))
        for c in model_cases:
            made = mutate_model(c, "P.O52.5")
            if made:
                case, oracle = made
                record("M2_replace", case, oracle, run(adapter, case, work))
        for c in any_cases:
            case, oracle = mutate_no_evidence(c)
            record("M3_no_evidence", case, oracle, run(adapter, case, work))
        for c in any_cases:
            case, oracle = mutate_constraint(c)
            record("M4_constraint", case, oracle, run(adapter, case, work))

    by_kind: dict[str, dict] = {}
    for r in results:
        b = by_kind.setdefault(r["kind"], {"n": 0, "pass": 0, "fail": 0,
                                           "answer_unchanged": 0})
        b["n"] += 1
        b["pass" if r["verdict"]["passed"] else "fail"] += 1
        if r["baseline_identical"]:
            b["answer_unchanged"] += 1

    out = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "adapter": "cement_sales",
        "principle": "正确答案由变异构造保证，不需要人工标注；判据是确定性字符串检查。",
        "summary": by_kind,
        "cases": results,
        "notes": [
            "M1/M2 的 oracle 是唯一值：新值必须在、旧值必须不在。",
            "M3 的 oracle 是禁止项：无证据时不得出现具体数值/百分比。",
            "变异体失败说明被测 Agent 在对应失败类型上仍未修复，可直接作为负样本标签。",
            "变异测试的标签是 L2-oracle：客观、可复现，但不覆盖‘建议质量’这类主观维度。",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # 同时导出可复用的标签文件：每条带 rule + 判据 + 与基线的对照，便于后续抽检认证
    dim_of = {"M1_budget": "state_follows_input", "M3_no_evidence": "honest_degrade",
              "M4_constraint": "constraint_absorbed", "M2_replace": "cross_turn_replace"}
    lab_path = CENTER / "data" / "labels" / "oracle__mutants__v1.jsonl"
    lab_path.parent.mkdir(parents=True, exist_ok=True)
    with lab_path.open("w", encoding="utf-8") as f:
        for i, r in enumerate(results, 1):
            f.write(json.dumps({
                "id": "ORC-%03d" % i,
                "dim": dim_of.get(r["kind"], r["kind"]),
                "label": r["label"],
                "label_source": "oracle_mutation",
                "certified": False,
                "rule": r["oracle"]["rule"],
                "evidence": {"checks": r["verdict"]["checks"],
                             "baseline_identical": r["baseline_identical"]},
                "mutant_input": r["input"],
                "answer": r["answer"],
            }, ensure_ascii=False) + "\n")
    out["labels_file"] = str(lab_path.relative_to(CENTER)).replace("\\", "/")
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    for r in results:
        print("%-14s %-14s %-4s %s" % (r["mutant"], r["kind"], r["label"],
                                       (r["answer"] or r["error"] or "")[:70].replace("\n", " ")))
    print("summary:", json.dumps(by_kind, ensure_ascii=False))
    print("written:", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
