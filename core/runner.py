"""统一执行器。

职责边界：
- 只负责调度、隔离、计时、异常捕获、结果收集；
- 不解释业务语义，判定交给 suite.judge；
- 任何用例异常都不中断整轮，落成 ERROR 记录并计入 error_rate。
"""
from __future__ import annotations

import concurrent.futures as futures
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Iterable

from .contracts import (
    Case, CaseRecord, Response, RunContext, RunMeta, RunResult, Usage,
)
from .metrics import aggregate, repeat_block
from .suite import Suite, judge


class AdapterLoadError(RuntimeError):
    pass


def load_adapter(spec: str):
    """spec 形如 'adapters.cement_sales.adapter:CementSalesAdapter'。

    也支持只用 'cement_sales'，此时按约定找 adapters/<name>/adapter.py:Adapter。
    """
    if ":" in spec:
        module_path, cls_name = spec.split(":", 1)
    else:
        module_path, cls_name = "adapters.%s.adapter" % spec, "Adapter"

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    import importlib

    try:
        mod = importlib.import_module(module_path)
    except Exception as exc:  # noqa: BLE001
        raise AdapterLoadError("无法导入适配器模块 %s: %r" % (module_path, exc)) from exc

    cls = getattr(mod, cls_name, None)
    if cls is None:
        raise AdapterLoadError("模块 %s 没有类 %s" % (module_path, cls_name))
    return cls


def _env_snapshot() -> dict[str, Any]:
    snap = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cwd": os.getcwd(),
    }
    try:
        snap["git_head"] = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip() or None
    except Exception:  # noqa: BLE001
        snap["git_head"] = None
    return snap


def _coerce_response(obj: Any) -> Response:
    if isinstance(obj, Response):
        return obj
    if isinstance(obj, dict):
        return Response(**{k: v for k, v in obj.items() if k in Response.__dataclass_fields__})
    raise TypeError("适配器必须返回 Response 或等价 dict，实际为 %r" % type(obj))


def run_suite(
    suite: Suite,
    adapter_spec: str,
    *,
    out_dir: str | Path,
    timeout_s: float = 180.0,
    case_ids: Iterable[str] | None = None,
    tags: Iterable[str] | None = None,
    limit: int | None = None,
    seed: int = 2027,
    quiet: bool = False,
    repeat: int = 1,
) -> RunResult:
    adapter_cls = load_adapter(adapter_spec)
    adapter = adapter_cls()

    adapter_name = getattr(adapter, "name", adapter_spec)
    adapter_version = str(getattr(adapter, "version", "unknown"))
    meta = RunMeta.new(suite.id, suite.version, adapter_name, adapter_version)
    meta.env = _env_snapshot()
    if repeat < 1:
        raise ValueError("repeat 必须 >= 1")
    if repeat > 1:
        meta.notes.append(
            "重复运行 k=%d：每条用例执行 %d 次，按 pass@1 / pass^k 双口径报告。" % (repeat, repeat)
        )
    try:
        meta.adapter_describe = adapter.describe()
    except Exception as exc:  # noqa: BLE001
        meta.adapter_describe = {"describe_error": repr(exc)}
        meta.notes.append("适配器 describe() 失败: %r" % (exc,))

    # 适配器声明了 supported_suites 就必须显式匹配，避免"能跑但无意义"
    supported = getattr(adapter, "supported_suites", None)
    if supported and suite.id not in set(supported):
        meta.status = "FAILED"
        meta.finished_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        meta.notes.append(
            "适配器 %s 不支持套件 %s（仅支持 %s），已拒绝执行以免产生无意义分数。"
            % (adapter_name, suite.id, sorted(supported))
        )
        return RunResult(meta=meta, records=[],
                         metrics={"n": 0, "status": "UNSUPPORTED_SUITE"})

    cases: list[Case] = list(suite.cases)

    # 数据来源随运行落库：报告里必须能回答「这批题是哪份数据的哪一版」
    refs = suite.meta.get("dataset_refs") or {}
    if refs:
        meta.notes.append("数据来源：" + "；".join(
            "%s %s，%d 条，sha256=%s…" % (
                k, v.get("version") or "?", v.get("n") or 0, (v.get("sha256") or "")[:12])
            for k, v in refs.items()
        ))

    # 用例级域过滤 ------------------------------------------------------
    # 同一个套件可以装多个业务域的用例，各 Agent 只承接自己域的子集。
    # 理由：判据可以共享（"信息不足时是否澄清"），题面不能共享（工业销售的话术
    # 拿去问文旅 Agent 只会得到拒答，产生的是假分数）。代价是各 Agent 的分母不同，
    # 因此这类套件必须在 meta 里标 partitioned=true，对比报告不得据此排名。
    adapter_domains = getattr(adapter, "domains", None)
    if adapter_domains:
        allowed = {str(d) for d in adapter_domains}
        total = len(cases)
        # 无域标记的用例对任何适配器都执行（如通用安全探针）；
        # 只有显式标了别的域的用例才被挡掉。
        cases = [
            c for c in cases
            if not c.meta.get("domain") or str(c.meta["domain"]) in allowed
        ]
        meta.notes.append(
            "域过滤：套件共 %d 条，本适配器域 %s 承接 %d 条（其余域不执行，不计入分母）。"
            % (total, sorted(allowed), len(cases))
        )
        if not cases:
            meta.status = "FAILED"
            meta.notes.append(
                "该适配器声明的域 %s 与套件内任何用例都不匹配，拒绝执行以免产生空分母。"
                % sorted(allowed)
            )
            meta.finished_at = time.strftime("%Y-%m-%dT%H:%M:%S")
            return RunResult(meta=meta, records=[],
                             metrics={"n": 0, "status": "NO_CASE_FOR_DOMAIN"})

    if case_ids:
        wanted = set(case_ids)
        cases = [c for c in cases if c.id in wanted]
    if tags:
        wanted_tags = set(tags)
        cases = [c for c in cases if wanted_tags & set(c.tags)]
    if limit:
        cases = cases[:limit]

    if not cases:
        meta.status = "FAILED"
        meta.notes.append("过滤后无用例可执行")
        meta.finished_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        return RunResult(meta=meta, records=[], metrics={"n": 0, "status": "NO_CASE"})

    run_dir = Path(out_dir) / meta.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    ctx = RunContext(
        run_id=meta.run_id, suite_id=suite.id, work_dir=str(run_dir), seed=seed,
        extra={"suite_kind": suite.kind},
    )

    records: list[CaseRecord] = []
    journal = (run_dir / "records.jsonl").open("w", encoding="utf-8")

    try:
        for idx, case in enumerate(cases, 1):
            for attempt in range(1, repeat + 1):
                t0 = time.perf_counter()
                resp: Response
                try:
                    adapter.reset("eval-%s-%s-%d" % (meta.run_id, case.id, attempt))
                except Exception:  # noqa: BLE001
                    pass

                try:
                    with futures.ThreadPoolExecutor(max_workers=1) as pool:
                        fut = pool.submit(adapter.invoke, case, ctx)
                        resp = _coerce_response(fut.result(timeout=timeout_s))
                    if resp.latency_ms <= 0:
                        resp.latency_ms = (time.perf_counter() - t0) * 1000.0
                except futures.TimeoutError:
                    resp = Response(
                        text="", decision="ERROR",
                        error="TIMEOUT after %.1fs" % timeout_s,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                except Exception as exc:  # noqa: BLE001
                    resp = Response(
                        text="", decision="ERROR",
                        error="%s: %s" % (type(exc).__name__, exc),
                        raw={"traceback": traceback.format_exc(limit=12)},
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )

                if not isinstance(resp.usage, Usage):
                    resp.usage = Usage()

                verdict = judge(suite, case, resp)
                rec = CaseRecord(
                    case=case, response=resp, verdict=verdict, attempt=attempt,
                    wall_ms=(time.perf_counter() - t0) * 1000.0,
                )
                records.append(rec)
                journal.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
                journal.flush()

                if not quiet:
                    flag = "PASS" if verdict.passed else "FAIL"
                    tag = "%3d/%3d" % (idx, len(cases)) if repeat == 1 else \
                        "%3d/%3d·%d" % (idx, len(cases), attempt)
                    sys.stdout.write(
                        "[%-9s] %-6s %-10s %8.1fms  %s\n"
                        % (tag, flag, case.id, rec.wall_ms, resp.decision)
                    )
                    sys.stdout.flush()
    finally:
        journal.close()
        try:
            adapter.close()  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass

    meta.finished_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    errors = sum(1 for r in records if r.response.error)
    meta.status = "DONE" if errors == 0 else ("PARTIAL" if errors < len(records) else "FAILED")

    metrics = aggregate(records, suite.thresholds)
    metrics["n_cases"] = len(cases)
    metrics["n_attempts"] = len(records)
    # 全链路追踪 id：run 报告、被测 Agent 日志、判官影子日志按此字段串联。
    metrics["trace_id"] = ctx.trace_id
    if repeat > 1:
        rep = repeat_block(records, repeat)
        # aggregate 的 pass_rate 在 k>1 时是「尝试级」口径，容易被读成通过率。
        # 把两个口径同时摆出来，并明确哪个是决策指标。
        rep["attempt_level_pass_rate"] = metrics.get("pass_rate")
        metrics["repeat"] = rep
    if refs:
        metrics["dataset_refs"] = refs
    metrics["judge_spec"] = {
        "primary_metric": suite.primary_metric,
        "n_checks": len(suite.checks),
        "checks": [c.name for c in suite.checks],
    }
    # 域信息随运行落库：对比报告靠它判断"这份分数能不能横着读"
    metrics["partitioned"] = bool(suite.meta.get("partitioned"))
    metrics["domains"] = sorted({
        str(r.case.meta.get("domain")) for r in records if r.case.meta.get("domain")
    })
    metrics["adapter_domains"] = sorted(str(d) for d in adapter_domains) if adapter_domains else []
    result = RunResult(meta=meta, records=records, metrics=metrics)

    (run_dir / "result.json").write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (run_dir / "meta.json").write_text(
        json.dumps(
            {"meta": meta.__dict__, "metrics": metrics, "suite": {
                "id": suite.id, "version": suite.version, "path": suite.source_path,
                "n_cases": len(suite.cases),
            }},
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )
    return result
