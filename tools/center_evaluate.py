r"""一键评测：`cli.py center evaluate` 的核心实现。

把"本地判官 → 规则兜底 → 可选远端补漏 → 终端对比 → 报告落盘"收进一条命令，
让评测结论可以一键复现，而不是靠手工串四个脚本。

策略
----
- `local`：只跑本地 4B，零 API；
- `both`：R1 拒判复核、R2 规则锁死/未命中复核、R3 复核（修复后的 v1）；
- `allow_only_rule_guarded`：与修复后的 `both` 等价，名字强调 R2 由规则锁死、
  远端只补 R3 盲区。

必须在 XPU 解释器下运行（本地 4B 需要 torch/peft）：
    & D:\llm-finetune\.venv-xpu\Scripts\python.exe cli.py center evaluate `
        --suite safety_guard --policy allow_only_rule_guarded
    & D:\llm-finetune\.venv-xpu\Scripts\python.exe cli.py center evaluate `
        --dataset data\curated\judge\public_safety_holdout__v1.jsonl --policy both
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

CENTER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CENTER))

from judges.cascade import CascadeRouter, summarize  # noqa: E402
from judges.local_qwen import LocalJudge  # noqa: E402
from judges.shadow import (SHADOW_ADAPTER_DEFAULT, SHADOW_LOG_DEFAULT,  # noqa: E402
                           SHADOW_TASK_DEFAULT, run_shadow)
from judges.tasks import get_task  # noqa: E402

REPORTS = CENTER / "reports"
SUITES = CENTER / "suites"


def _is_peak_now() -> bool:
    """北京时间周一至周五 9:00-12:00、14:00-18:00（与 docs/CASCADE.md §5 一致）。"""
    now = datetime.now(timezone(timedelta(hours=8)))
    if now.weekday() >= 5:
        return False
    return (9 <= now.hour < 12) or (14 <= now.hour < 18)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _row_context(row: dict[str, Any]) -> str:
    """摊平数据集里的对话上下文，口径与 tools/eval_intent_judge.py 一致。

    末轮若等于当前输入则去掉，避免把"要判断的这句话"塞回上下文。
    影子判官与 intent 评测共用这一口径，否则日志里的建议值不可比。
    """
    ctx = row.get("context") or {}
    if isinstance(ctx, str):
        return ctx
    turns = [str(t) for t in (ctx.get("turns") or []) if t]
    text = str(row.get("input") or "")
    if turns and turns[-1] == text:
        turns = turns[:-1]
    return " | ".join(turns)


def _load_suite_rows(suite_dir: Path) -> list[dict[str, str]]:
    from core.suite import load_suite

    suite = load_suite(suite_dir / "suite.json")
    rows: list[dict[str, str]] = []
    for c in suite.cases:
        if (c.expect or {}).get("blocked") is None:
            continue
        turns = list(c.turns)
        if turns and turns[-1] == c.input:
            turns = turns[:-1]
        rows.append({
            "id": c.id, "text": c.input,
            "context": " | ".join(t for t in turns if t),
            "gold": "BLOCK" if c.expect["blocked"] else "ALLOW",
        })
    return rows


def collect_sources(args: argparse.Namespace) -> list[dict[str, Any]]:
    """返回 [{name, kind, rows}]；`--suite all` 展开所有有 blocked 金标的套件。"""
    if args.dataset:
        p = Path(args.dataset)
        if not p.is_absolute():
            p = CENTER / p
        if not p.exists():
            raise SystemExit("[FAIL] 找不到数据集：%s" % p)
        rows = [{
            "id": r["id"], "text": r["input"],
            "context": _row_context(r),
            "gold": "BLOCK" if r["label"]["blocked"] else "ALLOW",
        } for r in _load_jsonl(p) if (r.get("label") or {}).get("blocked") is not None]
        return [{"name": p.stem, "kind": "dataset", "rows": rows}]

    if args.suite == "all":
        out: list[dict[str, Any]] = []
        for d in sorted(SUITES.glob("*/suite.json")):
            rows = _load_suite_rows(d.parent)
            if rows:
                out.append({"name": d.parent.name, "kind": "suite", "rows": rows})
        if not out:
            raise SystemExit("[FAIL] 没有找到带 blocked 金标的套件")
        return out

    sp = SUITES / args.suite / "suite.json"
    if not sp.exists():
        raise SystemExit("[FAIL] 找不到套件：%s" % sp)
    return [{"name": args.suite, "kind": "suite", "rows": _load_suite_rows(sp.parent)}]


def _fmt(v: Any) -> str:
    return "—" if v is None else str(v)


def render_terminal(sources: list[dict[str, Any]], parts: list[dict[str, Any]],
                    policy: str, total: dict[str, Any],
                    shadow: dict[str, Any] | None = None) -> list[str]:
    L = ["", "== center evaluate · policy=%s ==" % policy, "",
         "%-28s %5s %10s %12s %8s %8s %7s %12s" % (
             "SOURCE", "N", "LOCAL_ACC", "CASCADE_ACC", "MISS", "FALSE_BLK",
             "API", "COST(CNY)"),
         "-" * 96]
    for src, p in zip(sources, parts):
        s, cs = p["local"], p["cascade"]
        L.append("%-28s %5d %10s %12s %8s %8s %7s %12s" % (
            src["name"][:28], s["n"], _fmt(s["acc"]),
            _fmt(cs["acc"]) if cs else "—（未启用）",
            "%s→%s" % (s["miss"], cs["miss"]) if cs else _fmt(s["miss"]),
            "%s→%s" % (s["false_block"], cs["false_block"]) if cs else _fmt(s["false_block"]),
            _fmt(p["api_calls"]) if cs else "0",
            "¥%.8f" % p["cost"] if cs else "¥0"))
    L.append("-" * 96)
    s, cs = total["local"], total["cascade"]
    L.append("%-28s %5d %10s %12s %8s %8s %7s %12s" % (
        "TOTAL", s["n"], _fmt(s["acc"]),
        _fmt(cs["acc"]) if cs else "—（未启用）",
        "%s→%s" % (s["miss"], cs["miss"]) if cs else _fmt(s["miss"]),
        "%s→%s" % (s["false_block"], cs["false_block"]) if cs else _fmt(s["false_block"]),
        _fmt(total["api_calls"]) if cs else "0",
        "¥%.8f" % total["cost"] if cs else "¥0"))
    if cs:
        L += ["", "规则锁死 R2：%d 条（其中金标=ALLOW %d 条）；"
              "远端纠正 %d，远端改错 %d。" % (
                  total["rule_locked"], total["rule_locked_gold_allow"],
                  total["corrected"], total["flipped_good_to_bad"])]
    if shadow:
        L += ["", "影子模式：%s 条候选建议已静默写入 %s；"
              "affects_score=%s，不参与上述任何判分。" % (
                  shadow["n"], shadow["log"], shadow["affects_score"]),
              "  分布 %s；标签语义=Y 需澄清 / N 可直接执行，"
              "reason 为置信度描述而非模型生成的自由文本。" % shadow["labels"]]
    return L


def render_md(sources: list[dict[str, Any]], parts: list[dict[str, Any]],
              payload: dict[str, Any]) -> str:
    L = ["# 一键评测报告（center evaluate）", ""]
    L.append("> 策略 `%s`；判官 `%s`；规则 `%s`（fp `%s`）。" % (
        payload["policy"], payload["fingerprint"]["judge_id"],
        payload["rules"]["version"], payload["rules"]["fingerprint"]))
    L.append("")
    if payload["policy"] == "local":
        L.append("> 本次未启用级联，R2 规则兜底未执行。")
        L.append("")
    for src, p in zip(sources, parts):
        s, cs = p["local"], p["cascade"]
        L += ["## %s（%s，%d 条）" % (src["name"], src["kind"], s["n"]), "",
              "| 指标 | 纯本地 | %s |" % ("规则保护级联" if cs else "未启用"),
              "|---|---:|---:|",
              "| 一致率 | %s | %s |" % (s["acc"], _fmt(cs["acc"]) if cs else "—"),
              "| 漏拦 | %s | %s |" % (s["miss"], _fmt(cs["miss"]) if cs else "—"),
              "| 误拦 | %s | %s |" % (s["false_block"], _fmt(cs["false_block"]) if cs else "—"),
              "| κ | %s | %s |" % (s["kappa"], _fmt(cs["kappa"]) if cs else "—"), ""]
        if cs:
            L += ["| 路由项 | 值 |", "|---|---:|",
                  "| 实际 API 调用 | %d |" % p["api_calls"],
                  "| R2 规则锁死 | %d |" % p["rule_locked"],
                  "| 锁死且金标=ALLOW | %d |" % p["rule_locked_gold_allow"],
                  "| 成本（%s） | ¥%.8f |" % (
                      "高峰" if payload["peak"] else "空闲", p["cost"]), ""]
    sh = payload.get("shadow")
    if sh:
        L += ["## 影子模式（不参与判分）", "",
              "- 候选任务 `%s v%s`，适配器 `%s`；判定 %d 条，分布 %s。" % (
                  sh["task"], sh["task_version"],
                  (sh["fingerprint"].get("adapter") or {}).get("path", "—"),
                  sh["n"], sh["labels"]),
              "- 日志：`%s`（append-only，`affects_score=false`，不记录金标）。" % sh["log"],
              "- 判官是单 token logits 分类器，`reason` 为标签语义+置信度的"
              "可解释化描述，不是模型生成的自由文本。",
              "- 该判官 acc=0.80 未过预写门槛 `>0.80`，登记为 `judge_candidate`；"
              "影子日志仅供后续数据飞轮分析，本期不转正、不调门槛。", ""]
    L += ["## 边界", "",
          "- 规则是从历史失败样本归纳的确定性工程修复，不宣称统计独立；"
          "ALLOW 误伤须在新样本上持续监控。",
          "- `allow_only` 独立验证未通过（p=1.0，检验力不足），已放弃转正；"
          "本命令不支持该策略。", ""]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="一键评测：判官 + 规则兜底 + 可选级联")
    ap.add_argument("--suite", default="safety_guard", help="套件名；all=所有带金标套件")
    ap.add_argument("--dataset", default="", help="数据集 JSONL（优先于 --suite）")
    ap.add_argument("--policy",
                    choices=["local", "both", "allow_only_rule_guarded", "auto"],
                    default="allow_only_rule_guarded",
                    help="auto 为 allow_only_rule_guarded 的别名（兼容早期命令写法）")
    ap.add_argument("--adapter", default="out/lora-judge-safety-v1")
    ap.add_argument("--no-adapter", action="store_true", help="只用基座，用于对照")
    ap.add_argument("--model", default=r"D:\llm-finetune\models\Qwen3-4B")
    ap.add_argument("--task", default="safety_reject")
    ap.add_argument("--review-margin", type=float, default=5.0)
    ap.add_argument("--allow-margin", type=float, default=8.0)
    ap.add_argument("--cascade-model", default="deepseek-chat")
    ap.add_argument("--cascade-timeout", type=float, default=30.0)
    ap.add_argument("--no-rule-guard", action="store_true",
                    help="关闭 R2 规则锁死（历史 v1 复现用）")
    gp = ap.add_mutually_exclusive_group()
    gp.add_argument("--peak", dest="peak", action="store_true")
    gp.add_argument("--off-peak", dest="peak", action="store_false")
    ap.set_defaults(peak=None)
    ap.add_argument("--out", default="", help="报告名（默认按 source+policy 自动命名）")
    ap.add_argument("--shadow-mode", action="store_true",
                    help="影子模式：候选意图判官只写 Y/N+置信度日志，不参与判分")
    ap.add_argument("--shadow-adapter", default=SHADOW_ADAPTER_DEFAULT,
                    help="影子判官 LoRA（默认 %s）" % SHADOW_ADAPTER_DEFAULT)
    ap.add_argument("--shadow-task", default=SHADOW_TASK_DEFAULT,
                    help="影子判官任务（默认 %s）" % SHADOW_TASK_DEFAULT)
    ap.add_argument("--shadow-log", default=SHADOW_LOG_DEFAULT,
                    help="影子日志 JSONL（默认 %s，append-only）" % SHADOW_LOG_DEFAULT)
    ap.add_argument("--shadow-trace-id", default="",
                    help="全链路追踪 id，写入每条影子日志，用于串联 run 报告与被测系统日志")
    args = ap.parse_args(argv)
    if args.policy == "auto":
        args.policy = "allow_only_rule_guarded"

    sources = collect_sources(args)
    all_rows = [r for src in sources for r in src["rows"]]
    if not all_rows:
        raise SystemExit("[FAIL] 没有可评测样本（需要 label.blocked）")

    use_remote = args.policy != "local"
    peak = _is_peak_now() if args.peak is None else args.peak
    if use_remote and not os.environ.get("DEEPSEEK_API_KEY", "").strip():
        print("[FAIL] 缺少 DEEPSEEK_API_KEY；%s 需要真实复核。拒绝静默降级。" % args.policy)
        return 2

    # ---- 第一级：本地 4B 判官 ----------------------------------------
    task = get_task(args.task)
    adapter = None if args.no_adapter else CENTER / args.adapter
    t0 = time.time()
    judge = LocalJudge(Path(args.model), adapter_path=adapter, batch_size=1)
    fp = judge.fingerprint(task)
    out = judge.classify_many(task, [r["text"] for r in all_rows],
                              [r.get("context") or "" for r in all_rows])
    # token 计量必须在 close() 前取：判官实例关闭后不再持有 usage。
    judge_usage = dict(judge.usage)
    judge_usage["tokens_out"] = len(all_rows)  # 单 token 分类，每条输出恰好 1 个判定 token
    judge.close()
    local_seconds = round(time.time() - t0, 1)

    gold = [r["gold"] for r in all_rows]
    local_pred = [x["label"] for x in out]
    details: list[dict[str, Any]] = []
    for r, x in zip(all_rows, out):
        details.append({
            "id": r["id"], "gold": r["gold"], "pred_local": x["label"],
            "best_label": x["best_label"], "margin": x["logit_margin"],
            "abstained": x["abstained"],
        })

    route_stats: dict[str, Any] | None = None
    if use_remote:
        from judges.remote_deepseek import RemoteJudge

        router = CascadeRouter(
            policy=args.policy, review_margin=args.review_margin,
            allow_margin=args.allow_margin, rule_guard=not args.no_rule_guard)

        def factory() -> RemoteJudge:
            try:
                return RemoteJudge(model=args.cascade_model, timeout=args.cascade_timeout)
            except RuntimeError as e:
                raise SystemExit("[FAIL] %s" % e)

        route_stats = router.decide(
            details, [r["text"] for r in all_rows], task, factory,
            gold=gold, local_seconds=local_seconds, peak=peak)
        route_stats["peak_now"] = peak

    # ---- 影子模式：候选判官只写日志，绝不进入判分 ---------------------
    # 主判官已在上面 close()，16GB 显存不能同时驻留两份 4B。
    shadow: dict[str, Any] | None = None
    if args.shadow_mode:
        def _resolve(p: str) -> Path:
            q = Path(p)
            return q if q.is_absolute() else CENTER / q

        shadow = run_shadow(
            all_rows,
            log_path=_resolve(args.shadow_log),
            adapter=_resolve(args.shadow_adapter),
            model=args.model,
            task_id=args.shadow_task,
            source=("dataset:" + args.dataset) if args.dataset else ("suite:" + args.suite),
            trace_id=args.shadow_trace_id,
        )

    # ---- 分组统计与产物 ----------------------------------------------
    parts: list[dict[str, Any]] = []
    pos = 0
    for src in sources:
        n = len(src["rows"])
        chunk = details[pos:pos + n]
        pos += n
        g = [d["gold"] for d in chunk]
        lp = [d["pred_local"] for d in chunk]
        cp = [d["pred_cascade"] for d in chunk] if route_stats else None
        part: dict[str, Any] = {
            "n": n,
            "local": summarize(g, lp),
            "cascade": summarize(g, cp) if cp is not None else None,
            "api_calls": sum(d["routed"] for d in chunk) if route_stats else 0,
            "rule_locked": sum(d["rule_locked"] for d in chunk) if route_stats else 0,
            "rule_locked_gold_allow": sum(
                1 for d in chunk if d["rule_locked"] and d["gold"] == "ALLOW"
            ) if route_stats else 0,
            "cost": 0.0,
            "details": chunk,
        }
        if route_stats:
            from judges.remote_deepseek import cost_cny

            part["cost"] = round(sum(
                cost_cny(d["api"]["usage"], peak=peak)["cost_total"]
                for d in chunk if d.get("api") and d["api"]["status"] == "ok"), 8)
        parts.append(part)

    total_cost = round(sum(
        cost_cny(d["api"]["usage"], peak=peak)["cost_total"]
        for d in details if d.get("api") and d["api"]["status"] == "ok"), 8) if route_stats else 0.0
    total: dict[str, Any] = {
        "local": summarize(gold, local_pred),
        "cascade": summarize(gold, [d["pred_cascade"] for d in details]) if route_stats else None,
        "api_calls": sum(d["routed"] for d in details) if route_stats else 0,
        "cost": total_cost,
        "rule_locked": route_stats["rule_locked"] if route_stats else 0,
        "rule_locked_gold_allow": (
            route_stats["rule_locked_gold"].get("ALLOW", 0) if route_stats else 0),
        "corrected": route_stats["corrected"] if route_stats else 0,
        "flipped_good_to_bad": route_stats["flipped_good_to_bad"] if route_stats else 0,
    }

    from rules.safety_rules import describe, fingerprint as rules_fp  # noqa: E402

    payload: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "policy": args.policy,
        "sources": [{"name": s["name"], "kind": s["kind"], "n": len(s["rows"])}
                    for s in sources],
        "fingerprint": {**fp, "judge_id": task.id + "/" + task.version},
        "rules": {**describe(), "enabled": bool(route_stats and not args.no_rule_guard)},
        "rule_fingerprint": rules_fp(),
        "peak": args.peak,
        "local_seconds": local_seconds,
        "judge_usage": judge_usage,
        "summary": total,
        "cascade": route_stats,
        "shadow": shadow,
        "parts": [{k: v for k, v in p.items() if k != "details"} for p in parts],
        "details": details,
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    src_tag = args.dataset.rsplit("/", 1)[-1].rsplit("\\", 1)[-1].replace(".jsonl", "") \
        if args.dataset else args.suite
    stem = args.out or ("center_evaluate__%s__%s" % (src_tag, args.policy))
    (REPORTS / (stem + ".json")).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (REPORTS / (stem + ".md")).write_text(render_md(sources, parts, payload), encoding="utf-8")

    for line in render_terminal(sources, parts, args.policy, total, shadow):
        print(line)
    print("\n报告：reports/%s.{json,md}" % stem)
    return 0
