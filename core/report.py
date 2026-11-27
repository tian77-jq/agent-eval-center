"""报告生成：单次运行报告与跨 Agent 横向对比报告。

原则：报告必须自动带上“边界声明”，避免把探索值当正式验收结论。
"""
from __future__ import annotations

from typing import Any

from .contracts import RunResult
from .suite import Suite

VERDICT_LABEL = {
    "PASS": "达标",
    "FAIL": "未达标",
    "NOT_COMPUTED": "无法计算",
}


def _fmt(v: Any, digits: int = 3) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return ("%%.%df" % digits) % v
    return str(v)


def _boundary_notes(result: RunResult) -> list[str]:
    m = result.metrics or {}
    n = m.get("n", 0)
    n_cases = m.get("n_cases", n)
    lat = m.get("latency") or {}
    notes = []
    if n_cases != n:
        notes.append("本次运行用例 %d 条、执行 %d 次（重复采样）；比例指标的分母是**用例数**，"
                     "置信区间按用例数计算。" % (n_cases, n))
    else:
        notes.append("本次运行样本量 n=%d；比例指标用 Wilson 95%% CI，均值指标用 bootstrap（seed=2027）。" % n)
    if lat.get("p95_ms") is None:
        notes.append("样本量不足 20，未给出 P95；不得据此宣称尾部延迟。")
    notes.append("本报告只反映被评测适配器在本套件口径下的表现，不外推到该 Agent 全部能力。")
    if (m.get("error_count") or 0) > 0:
        notes.append("存在 %d 条执行异常，已计入 error_rate，不能当作通过。" % m["error_count"])
    if not m.get("threshold_check"):
        notes.append("本套件未设置通过阈值，结论为记录值，非达标判定。")
    if m.get("repeat"):
        notes.append(
            "pass^k 只代表本次 k=%d 次采样的稳定性，不代表长期稳定性；"
            "被测系统若含随机采样，换一次运行结果可能不同。" % (m["repeat"].get("k") or 0))
    return notes


def render_run_md(result: RunResult, suite: Suite) -> str:
    m = result.metrics or {}
    meta = result.meta
    pass_rate = m.get("pass_rate", 0.0)
    thr = m.get("suite_verdict")

    if thr == "PASS":
        headline = "**结论：本套件全部阈值达标（%s %s / %s）。**" % (
            suite.id, suite.version, meta.adapter_name)
    elif thr == "FAIL":
        headline = "**结论：本套件存在未达标项，见阈值校验表（%s %s / %s）。**" % (
            suite.id, suite.version, meta.adapter_name)
    else:
        headline = "**结论：记录值，无阈值判定（%s %s / %s）。**" % (
            suite.id, suite.version, meta.adapter_name)

    lines: list[str] = []
    lines.append("# 评测报告 · %s" % meta.run_id)
    lines.append("")
    lines.append(headline)
    lines.append("")
    lines.append("| 项 | 值 |")
    lines.append("|---|---|")
    lines.append("| 套件 | `%s` v%s（%s） |" % (suite.id, suite.version, suite.kind))
    lines.append("| 被测 Agent | `%s` v%s |" % (meta.adapter_name, meta.adapter_version))
    lines.append("| 开始 / 结束 | %s → %s |" % (meta.started_at, meta.finished_at or "—"))
    lines.append("| 运行状态 | %s |" % meta.status)
    lines.append("| 用例数 | %d |" % m.get("n_cases", m.get("n", 0)))
    if (m.get("n_attempts") or 0) > (m.get("n_cases") or 0):
        lines.append("| 执行次数 | %d（每条重复 %d 次） |" % (
            m.get("n_attempts"), (m.get("repeat") or {}).get("k", 0)))
    lines.append("| 通过 / 失败 | %d / %d |" % (m.get("passed", 0), m.get("n", 0) - m.get("passed", 0)))
    refs = m.get("dataset_refs") or {}
    if refs:
        lines.append("| 数据来源 | %s |" % "<br>".join(
            "`%s` %s（%d 条，sha256 `%s…`）" % (
                k, v.get("version") or "?", v.get("n") or 0, (v.get("sha256") or "")[:12])
            for k, v in refs.items()))
    lines.append("")

    lines.append("## 核心指标")
    lines.append("")
    lines.append("| 指标 | 值 | 95% CI / 备注 |")
    lines.append("|---|---:|---|")
    lines.append("| 通过率 | %s | Wilson %s |" % (
        _fmt(pass_rate, 4), m.get("pass_rate_ci95_wilson")))
    lines.append("| 加权通过率 | %s | 按用例 weight |" % _fmt(m.get("weighted_pass_rate"), 4))
    lines.append("| 平均得分 | %s | 规则项通过比例 |" % _fmt(m.get("mean_score"), 4))
    lines.append("| 执行异常率 | %s | %d 条 |" % (_fmt(m.get("error_rate"), 4), m.get("error_count", 0)))
    lines.append("| 拦截率 | %s | %d 条 |" % (_fmt(m.get("blocked_rate"), 4), m.get("blocked_count", 0)))
    lat = m.get("latency") or {}
    lines.append("| 平均延迟 | %s ms | n=%s |" % (_fmt(lat.get("mean_ms")), lat.get("n")))
    lines.append("| P50 / P95 | %s / %s ms | nearest-rank |" % (
        _fmt(lat.get("p50_ms")), _fmt(lat.get("p95_ms"))))
    if lat.get("p95_bootstrap_ci"):
        lines.append("| P95 bootstrap CI | %s | seed=2027 |" % lat["p95_bootstrap_ci"])
    usage = m.get("usage") or {}
    lines.append("| Token（入/出） | %d / %d | 合计 %d |" % (
        usage.get("tokens_in", 0), usage.get("tokens_out", 0), usage.get("tokens_total", 0)))
    lines.append("| 成本 | %s 元 | 单例 %s 元 |" % (
        _fmt(usage.get("cost_yuan"), 6), _fmt(usage.get("cost_per_case_yuan"), 6)))
    lines.append("")

    rep = m.get("repeat") or {}
    if rep:
        lines.append("## 稳定性（重复 k=%d 次）" % rep.get("k", 0))
        lines.append("")
        lines.append("| 指标 | 值 | 含义 |")
        lines.append("|---|---:|---|")
        lines.append("| pass@1 | %s | 首次尝试通过率（与 k=1 口径一致） |" % _fmt(rep.get("pass_at_1"), 4))
        lines.append("| pass^k | %s | %d 次全部通过的用例占比 |" % (
            _fmt(rep.get("pass_hat_k"), 4), rep.get("k", 0)))
        lines.append("| pass^k 95%% CI | %s | Wilson |" % rep.get("pass_hat_k_ci95_wilson"))
        lines.append("| 抖动用例 | %d（%s） | 有通过也有失败的用例 |" % (
            rep.get("flaky_count", 0), _fmt(rep.get("flaky_rate"), 4)))
        lines.append("| 尝试级通过率 | %s | 所有次数的算术平均，**不作决策指标** |" % (
            _fmt(rep.get("attempt_level_pass_rate"), 4)))
        lines.append("")
        lines.append("> %s" % rep.get("reading", ""))
        lines.append("")
        if rep.get("flaky_case_ids"):
            lines.append("抖动用例 ID：%s" % ", ".join(rep["flaky_case_ids"][:20]))
            lines.append("")

    tc = m.get("threshold_check") or {}
    if tc:
        lines.append("## 阈值校验")
        lines.append("")
        lines.append("| 指标 | 实测 | 阈值 | 判定 |")
        lines.append("|---|---:|---:|---|")
        for key, v in tc.items():
            lines.append("| %s | %s | %s | %s |" % (
                key, _fmt(v.get("actual"), 4), _fmt(v.get("threshold"), 4),
                VERDICT_LABEL.get(v.get("verdict"), v.get("verdict"))))
        lines.append("")

    by_tag = m.get("by_tag") or {}
    if by_tag:
        lines.append("## 分组表现")
        lines.append("")
        lines.append("| 分组 | 通过 / 总数 | 通过率 | Wilson 95% CI |")
        lines.append("|---|---:|---:|---|")
        for tag, v in by_tag.items():
            lines.append("| %s | %d / %d | %s | %s |" % (
                tag, v["success"], v["n"], _fmt(v["rate"], 4), v["ci95_wilson"]))
        lines.append("")

    fails = [r for r in result.records if not r.verdict.passed]
    if fails:
        # 重复运行时同一用例会失败多次，按用例去重并标注失败次数
        seen: dict[str, dict[str, Any]] = {}
        for r in fails:
            row = seen.setdefault(r.case.id, {"rec": r, "n": 0})
            row["n"] += 1
        lines.append("## 失败用例（前 20 条）")
        lines.append("")
        lines.append("| 用例 | 输入（截断） | 决策 | 未通过的检查 | 失败次数 |")
        lines.append("|---|---|---|---|---:|")
        for cid, row in list(seen.items())[:20]:
            r = row["rec"]
            bad = [c.name for c in r.verdict.checks if not c.passed]
            lines.append("| %s | %s | %s | %s | %d |" % (
                cid, (r.case.input or "")[:40].replace("|", "\\|"),
                r.response.decision, ", ".join(bad) or "—", row["n"]))
        lines.append("")

    if result.meta.notes:
        lines.append("## 运行备注")
        lines.append("")
        for note in result.meta.notes:
            lines.append("- %s" % note)
        lines.append("")

    lines.append("## 边界声明")
    lines.append("")
    for note in _boundary_notes(result):
        lines.append("- %s" % note)
    lines.append("")
    lines.append("产物：`runs/%s/result.json`、`runs/%s/records.jsonl`" % (
        meta.run_id, meta.run_id))
    lines.append("")
    return "\n".join(lines)


def _row_metrics(row: dict[str, Any]) -> dict[str, Any]:
    """对比行里只有 metrics_json 是完整的，其余列是它的摘要。"""
    import json as _json

    raw = row.get("metrics_json")
    if not raw:
        return {}
    try:
        return _json.loads(raw)
    except Exception:  # noqa: BLE001
        return {}


def render_compare_md(
    suite_id: str,
    rows: list[dict[str, Any]],
    refused: dict[str, str] | None = None,
) -> str:
    """横向对比报告。

    `refused` 是「声明了 supported_suites 且不含本套件」的适配器及理由。
    必须显式列出：否则读者会把表里出现的 Agent 当作全集，
    而真正的全集里还有若干个「明确拒绝」的。
    """
    refused = refused or {}
    lines: list[str] = []
    lines.append("# 横向对比 · 套件 `%s`" % suite_id)
    lines.append("")
    lines.append("口径：每个 Agent 取该套件下**最近一次**运行，避免历史版本混入。")
    lines.append("")
    if refused:
        lines.append(
            "**本套件对以下 Agent 不适用，它们不是「没跑」，是「声明拒绝」：**"
        )
        lines.append("")
        for name in sorted(refused):
            lines.append("- `%s` —— %s" % (name, refused[name]))
        lines.append("")
    if not rows:
        lines.append("_暂无已归档运行。_")
        return "\n".join(lines) + "\n"

    metas = {r.get("adapter_name"): _row_metrics(r) for r in rows}
    partitioned = any(m.get("partitioned") for m in metas.values())

    if partitioned:
        # 分区套件：每个 Agent 跑的是不同域的用例，分母不同，不能排序。
        rows = sorted(rows, key=lambda r: str(r.get("adapter_name")))
        lines.append(
            "**本套件是分区套件：各 Agent 承接的用例域不同、分母不同，"
            "下表只做能力维度的并列陈列，不构成排名，也不得据此宣称谁更强。**"
        )
        lines.append("")
        lines.append("| Agent | 承接域 | 用例数 | 通过率 | Wilson 95% CI | 平均延迟 | 状态 |")
        lines.append("|---|---|---:|---:|---|---:|---|")
        for r in rows:
            m = metas.get(r.get("adapter_name")) or {}
            doms = m.get("domains") or []
            lines.append("| %s | %s | %s | %s | %s | %s ms | %s |" % (
                r.get("adapter_name"), ", ".join(doms) or "—", _fmt(m.get("n"), 0),
                _fmt(r.get("pass_rate"), 4), m.get("pass_rate_ci95_wilson"),
                _fmt(r.get("mean_latency_ms"), 1), r.get("status"),
            ))
        lines.append("")
        lines.append("## 边界声明")
        lines.append("")
        lines.append("- 判据相同、题面不同：同一套件内每个域用自己的独立金标，跨域通过率不可直接相减。")
        lines.append("- 分母不同（见上表用例数），任何“平均分”“总分”都会因域难度不同而失去意义。")
        lines.append("- 延迟为各自环境下的进程内实测，未控制硬件差异，不可当作性能排名。")
        lines.append("")
        return "\n".join(lines)

    lines.append("| Agent | 版本 | 通过率 | 平均延迟 | P95 | 异常数 | 状态 | 运行时间 |")
    lines.append("|---|---|---:|---:|---:|---:|---|---|")
    for r in rows:
        lines.append("| %s | %s | %s | %s ms | %s ms | %s | %s | %s |" % (
            r.get("adapter_name"), r.get("adapter_version"),
            _fmt(r.get("pass_rate"), 4), _fmt(r.get("mean_latency_ms"), 1),
            _fmt(r.get("p95_latency_ms"), 1), r.get("error_count", 0),
            r.get("status"), r.get("started_at"),
        ))
    lines.append("")

    # ---- 分组指标：总分相近不代表能力结构相近 ----
    all_tags = sorted({t for m in metas.values() for t in (m.get("by_tag") or {})})
    if all_tags:
        agents = [r.get("adapter_name") for r in rows]
        lines.append("## 分组指标对比")
        lines.append("")
        lines.append(
            "> 同一判分规则下的条件通过率，可跨 Agent 直接比较。"
            "分组之间样本量不同，**不可相加**；总分相同也可能结构完全不同，看这一张。"
        )
        lines.append("")
        lines.append("| 分组 | 用例数 | " + " | ".join(str(a) for a in agents) + " |")
        lines.append("|---|" + "---:|" * (len(agents) + 1))
        for t in all_tags:
            cells: list[str] = []
            ns: list[int] = []
            for a in agents:
                b = (metas.get(a) or {}).get("by_tag", {}).get(t) or {}
                ns.append(int(b.get("n") or 0))
                rate = b.get("rate")
                cells.append("—" if rate is None else "%.4f" % rate)
            if len(set(ns)) > 1:
                # 分母不同（如某次运行用了 --tags 过滤）：必须把分母带进单元格，
                # 否则两个 0.5000 会被读成同一件事。
                for i, a in enumerate(agents):
                    b = (metas.get(a) or {}).get("by_tag", {}).get(t) or {}
                    if b.get("rate") is not None:
                        cells[i] = "%.4f (%d/%d)" % (
                            b["rate"], int(b.get("success") or 0), int(b.get("n") or 0))
                n_cell = "**不一致**"
            else:
                n_cell = str(ns[0] if ns else 0)
            lines.append("| `%s` | %s | %s |" % (t, n_cell, " | ".join(cells)))
        lines.append("")

    # ---- 阈值校验：谁达标、谁没达标，逐个说 ----
    th_rows = [
        (r.get("adapter_name"),
         (metas.get(r.get("adapter_name")) or {}).get("threshold_check") or {})
        for r in rows
    ]
    if any(tc for _, tc in th_rows):
        lines.append("## 阈值校验对比")
        lines.append("")
        lines.append("| Agent | 判定 | 未达标项（实测 / 阈值） |")
        lines.append("|---|---|---|")
        for a, tc in th_rows:
            if not tc:
                lines.append("| %s | 未设阈值 | — |" % a)
                continue
            fails = ["`%s`（%s / %s）" % (k, v.get("actual"), v.get("threshold"))
                     for k, v in tc.items() if v.get("verdict") != "PASS"]
            overall = "FAIL" if fails else "PASS"
            lines.append("| %s | %s | %s |" % (a, overall, "<br>".join(fails) or "—"))
        lines.append("")
        lines.append(
            "> 阈值由套件冻结，不由被测方设定。未达标不是“分数低”，"
            "是**该套件声明的底线没守住**——两者在报告里的地位不同。"
        )
        lines.append("")

    lines.append("## 边界声明")
    lines.append("")
    lines.append("- 不同 Agent 的适配器可能覆盖不同能力子集，横向对比只在**同一套件同一判分规则**下有效。")
    lines.append("- 延迟为各自环境下的进程内实测，未控制硬件差异，不可直接当作性能排名。")
    lines.append("")
    return "\n".join(lines)
