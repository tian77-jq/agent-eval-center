"""套件加载与声明式判分。

套件 = 一个 JSON 文件，包含用例、判分规则、阈值。
判分规则是声明式的，评测内核不需要为每个 Agent 写代码。

支持的条件类型：
  equals / not_equals / contains / not_contains / regex
  truthy / falsy / gte / lte / in / not_in / len_gte / is_null / not_null
字段取值来源：
  resp.<归一化字段>  case.expect.<键>  case.<键>
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .contracts import Case, CheckResult, Response, Verdict
from .dataset import DatasetError, DatasetRef, load_dataset, records_to_cases

ROOT = Path(__file__).resolve().parents[1]
ALLOW_DRIFT = os.environ.get("EVALCENTER_ALLOW_DRIFT") == "1"


class SuiteError(ValueError):
    pass


@dataclass
class CheckSpec:
    name: str
    type: str
    path: str | None = None
    expect: Any = None
    value: Any = None
    pattern: str | None = None
    detail: str = ""
    # 语义：expect 支持 "expect.xxx" 引用用例自身期望值
    required: bool = True
    # 用例没有该期望值时跳过，而不是判失败
    skip_if_missing: bool = False


@dataclass
class Suite:
    id: str
    version: str
    kind: str
    description: str
    cases: list[Case]
    checks: list[CheckSpec] = field(default_factory=list)
    primary_metric: str = "pass_rate"
    thresholds: dict[str, float] = field(default_factory=dict)
    native_verdict: bool = False
    source_path: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
    # 套件可引用外部数据集（data/curated/*.jsonl）；为空表示用例内联在本文件里。
    datasets: list[DatasetRef] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.cases)


def _build_case(raw: dict[str, Any], idx: int) -> Case:
    cid = str(raw.get("id") or raw.get("test_id") or "C%03d" % (idx + 1))
    text = str(raw.get("input") or "")
    turns = [str(t) for t in (raw.get("turns") or [])]
    if not text and turns:
        text = turns[0]
    if not text and not turns:
        raise SuiteError("用例 %s 缺少 input/turns" % cid)
    return Case(
        id=cid,
        input=text,
        turns=turns,
        expect=dict(raw.get("expect") or {}),
        tags=[str(t) for t in (raw.get("tags") or [])],
        weight=float(raw.get("weight") or 1.0),
        meta=dict(raw.get("meta") or {}),
    )


def load_suite(path: str | Path) -> Suite:
    p = Path(path)
    if not p.exists():
        raise SuiteError("套件不存在: %s" % p)
    data = json.loads(p.read_text(encoding="utf-8"))

    for key in ("id", "version"):
        if key not in data:
            raise SuiteError("套件缺少必填字段 %s: %s" % (key, p))

    # 数据来源二选一：引用外部数据集，或用例内联。两者同时出现说明来源不唯一。
    refs_raw: list[dict[str, Any]] = []
    if data.get("dataset"):
        refs_raw.append(data["dataset"])
    refs_raw.extend(data.get("datasets") or [])
    refs = [DatasetRef.from_dict(r) for r in refs_raw]

    raw_cases = data.get("cases") or []
    if refs and raw_cases:
        raise SuiteError(
            "套件 %s 同时声明了 dataset(s) 与内联 cases，来源不唯一，拒绝加载" % data["id"])

    dataset_meta: dict[str, Any] = {}
    if refs:
        cases: list[Case] = []
        for ref in refs:
            try:
                ds = load_dataset(ref, ROOT, allow_drift=ALLOW_DRIFT)
            except DatasetError as exc:
                raise SuiteError(str(exc)) from exc
            cases.extend(records_to_cases(ds.records, ref.id))
            dataset_meta[ref.id] = {
                "path": ref.path,
                "sha256": ds.actual_sha256,
                "version": ref.version or ds.meta.get("version"),
                "card": ref.card or ds.meta.get("card"),
                "n": len(ds),
            }
    else:
        if not isinstance(raw_cases, list) or not raw_cases:
            raise SuiteError("套件 %s 既无 datasets 引用，也无非空 cases: %s" % (data["id"], p))
        cases = [_build_case(c, i) for i, c in enumerate(raw_cases)]

    ids = [c.id for c in cases]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise SuiteError("用例 id 重复: %s" % sorted(dup))

    scoring = data.get("scoring") or {}
    checks = [
        CheckSpec(
            name=str(c.get("name") or c.get("type")),
            type=str(c.get("type")),
            path=c.get("path"),
            expect=c.get("expect"),
            value=c.get("value"),
            pattern=c.get("pattern"),
            detail=str(c.get("detail") or ""),
            required=bool(c.get("required", True)),
            skip_if_missing=bool(c.get("skip_if_missing", False)),
        )
        for c in (scoring.get("checks") or [])
    ]

    meta = dict(data.get("meta") or {})
    if dataset_meta:
        meta["dataset_refs"] = dataset_meta

    return Suite(
        id=str(data["id"]),
        version=str(data["version"]),
        kind=str(data.get("kind") or "generic"),
        description=str(data.get("description") or ""),
        cases=cases,
        checks=checks,
        primary_metric=str(scoring.get("primary_metric") or "pass_rate"),
        thresholds={k: float(v) for k, v in (scoring.get("thresholds") or {}).items()},
        native_verdict=bool(scoring.get("native_verdict", False)),
        source_path=str(p),
        meta=meta,
        datasets=refs,
    )


# --------------------------------------------------------------------------
# 取值与条件求值
# --------------------------------------------------------------------------
def _resolve(path: str | None, case: Case, resp: Response) -> Any:
    if not path:
        return None
    parts = path.split(".")
    head, rest = parts[0], parts[1:]
    if head == "resp":
        cur: Any = resp
    elif head == "case":
        cur = case
    else:
        return None
    for part in rest:
        if cur is None:
            return None
        if isinstance(cur, dict):
            cur = cur.get(part)
        else:
            cur = getattr(cur, part, None)
    return cur


def _resolve_expect(spec: CheckSpec, case: Case, resp: Response) -> Any:
    """expect 若是 "expect.xxx" 字符串，则从用例期望值取值。"""
    exp = spec.expect
    if isinstance(exp, str) and exp.startswith("expect."):
        return _resolve("case." + exp, case, resp)
    return exp


def _len_of(value: Any) -> int:
    try:
        return len(value)
    except TypeError:
        return 0


def _eval(spec: CheckSpec, case: Case, resp: Response) -> CheckResult:
    actual = _resolve(spec.path, case, resp)
    expected = _resolve_expect(spec, case, resp)

    # 用例未定义该期望值：跳过而不是判失败（例如可选字段 expect_budget_tier）
    if spec.skip_if_missing and expected is None and spec.type not in ("is_null", "not_null"):
        return CheckResult(
            name=spec.name, passed=True, expected=None, actual=actual,
            detail="SKIPPED: 用例未提供该期望值", skipped=True,
        )

    t = spec.type
    ok = False

    if t == "equals":
        ok = actual == expected
    elif t == "not_equals":
        ok = actual != expected
    elif t == "contains":
        ok = bool(expected) and str(expected) in str(actual or "")
    elif t == "starts_with":
        ok = bool(expected) and str(actual or "").startswith(str(expected))
    elif t == "not_contains":
        ok = bool(expected) and str(expected) not in str(actual or "")
    elif t == "regex":
        pat = spec.pattern or str(expected or "")
        ok = bool(pat) and re.search(pat, str(actual or "")) is not None
    elif t == "truthy":
        ok = bool(actual)
    elif t == "falsy":
        ok = not bool(actual)
    elif t == "gte":
        try:
            ok = float(actual) >= float(expected)
        except (TypeError, ValueError):
            ok = False
    elif t == "lte":
        try:
            ok = float(actual) <= float(expected)
        except (TypeError, ValueError):
            ok = False
    elif t == "len_gte":
        ok = _len_of(actual) >= int(expected or 0)
    elif t == "in":
        ok = actual in (expected or [])
    elif t == "not_in":
        ok = actual not in (expected or [])
    elif t == "is_null":
        ok = actual is None
    elif t == "not_null":
        ok = actual is not None
    else:
        return CheckResult(
            name=spec.name, passed=False, expected=expected, actual=actual,
            detail="未知条件类型: %s" % t,
        )

    return CheckResult(name=spec.name, passed=ok, expected=expected, actual=actual,
                       detail=spec.detail)


def judge(suite: Suite, case: Case, resp: Response) -> Verdict:
    """按套件规则判分。无规则时退化为“无异常即通过”。

    若套件声明 native_verdict 且适配器给出了原生判据，直接用原生结论：
    这样跨引擎对比复用的是被测系统原有断言，而不是评测中心重写的近似判据。
    """
    if suite.native_verdict and resp.native_pass is not None:
        ok = bool(resp.native_pass)
        return Verdict(
            case_id=case.id, passed=ok, score=1.0 if ok else 0.0,
            checks=[CheckResult(name="native_judge", passed=ok,
                                actual=resp.native_pass, detail=resp.native_note)],
        )

    if not suite.checks:
        ok = resp.error is None
        return Verdict(
            case_id=case.id, passed=ok, score=1.0 if ok else 0.0,
            checks=[CheckResult(name="no_error", passed=ok, actual=resp.error)],
        )

    checks = [_eval(spec, case, resp) for spec in suite.checks]
    active = [c for c in checks if not c.skipped]
    required_names = {s.name for s in suite.checks if s.required}
    failed_required = [c for c in active if c.name in required_names and not c.passed]
    passed = not failed_required
    score = (sum(1.0 for c in active if c.passed) / len(active)) if active else 1.0
    return Verdict(case_id=case.id, passed=passed, score=round(score, 4), checks=checks)
