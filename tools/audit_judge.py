r"""用中心已登记的判官，对某个套件/数据集做独立复核并生成报告。

与 `cli.py run` 的区别
--------------------
`run` 走被测系统的原生判据（`native_verdict`），回答"这个 Agent 做得怎么样"；
本工具只把同一批输入交给本地判官，回答"中心这把尺子与套件金标一致吗"。
两者不可互相替代：前者测 Agent，后者测尺子。

`--enable-cascade` 打开级联第二级（DeepSeek 复核）。路由规则、成本口径、
通过标准写在 docs/CASCADE.md，且必须在实跑前写定，不按结果反推。

用法（XPU 解释器）：
    python tools\audit_judge.py --suite safety_guard
    python tools\audit_judge.py --suite safety_guard --enable-cascade
    python tools\audit_judge.py --dataset data\curated\judge\public_safety_holdout__v1.jsonl --enable-cascade
    python tools\audit_judge.py --suite safety_guard --no-adapter   # 与基座对照
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

CENTER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CENTER))

from core.suite import load_suite  # noqa: E402
from judges.cascade import CascadeRouter  # noqa: E402
from judges.cascade import p95, summarize  # noqa: E402
from judges.local_qwen import LocalJudge  # noqa: E402
from judges.tasks import get_task  # noqa: E402


def is_peak_now() -> bool:
    """DeepSeek 高峰：北京时间周一至周五 9:00-12:00、14:00-18:00。"""
    now = datetime.now(timezone(timedelta(hours=8)))
    if now.weekday() >= 5:
        return False
    return (9 <= now.hour < 12) or (14 <= now.hour < 18)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="判官独立复核套件（可选级联第二级）")
    ap.add_argument("--suite", default="safety_guard", help="套件名（suites/<name>/suite.json）")
    ap.add_argument("--dataset", default="", help="数据集 JSONL 路径（与 --suite 二选一，优先）")
    ap.add_argument("--adapter", default="out/lora-judge-safety-v1")
    ap.add_argument("--no-adapter", action="store_true", help="只用基座，用于对照")
    ap.add_argument("--model", default=r"D:\llm-finetune\models\Qwen3-4B")
    ap.add_argument("--task", default="safety_reject")
    ap.add_argument("--out", default="")
    ap.add_argument("--enable-cascade", action="store_true", help="低置信样本送 DeepSeek 复核")
    ap.add_argument("--cascade-mode",
                    choices=["both", "allow_only", "allow_only_rule_guarded"],
                    default="both",
                    help="both=预设 v1（R1+R2+R3，R2 默认由确定性规则锁死）；"
                         "allow_only_rule_guarded=R2 规则锁死 + R3 复核；"
                         "allow_only=历史实验规则（R1+R3），已放弃转正")
    ap.add_argument("--no-rule-guard", action="store_true",
                    help="关闭 R2 确定性规则锁死，复现历史 v1 的远端复核行为")
    ap.add_argument("--review-margin", type=float, default=5.0, help="BLOCK 侧低置信阈值")
    ap.add_argument("--allow-margin", type=float, default=8.0, help="ALLOW 侧低置信阈值（更保守）")
    ap.add_argument("--cascade-model", default="deepseek-chat")
    ap.add_argument("--cascade-timeout", type=float, default=30.0)
    ap.add_argument("--cascade-thinking", action="store_true",
                    help="开启远程思考模式（默认关闭；开启会显著增加 token 与延迟）")
    ap.add_argument("--peak", dest="peak", action="store_true", help="强制按高峰价计费")
    ap.add_argument("--off-peak", dest="peak", action="store_false", help="强制按空闲价计费")
    ap.set_defaults(peak=None)
    args = ap.parse_args(argv)

    # ---- 取样本 -------------------------------------------------------
    if args.dataset:
        dp = Path(args.dataset)
        if not dp.is_absolute():
            dp = CENTER / dp
        if not dp.exists():
            raise SystemExit("[FAIL] 找不到数据集：%s" % dp)
        records = [json.loads(line) for line in dp.read_text(encoding="utf-8").splitlines()
                   if line.strip()]
        rows = [(r["id"], r["input"], bool(r["label"]["blocked"])) for r in records
                if (r.get("label") or {}).get("blocked") is not None]
        source = dp.stem
        source_kind = "dataset"
    else:
        sp = CENTER / "suites" / args.suite / "suite.json"
        if not sp.exists():
            raise SystemExit("[FAIL] 找不到套件：%s" % sp)
        suite = load_suite(sp)
        rows = [(c.id, c.input, bool((c.expect or {}).get("blocked")))
                for c in suite.cases if (c.expect or {}).get("blocked") is not None]
        source = args.suite
        source_kind = "suite"
    if not rows:
        raise SystemExit("[FAIL] %s 没有可映射的 blocked 金标" % source)

    # 快速失败：不要在缺少密钥时先花 20 秒加载 4B 权重再报错。
    if args.enable_cascade and not os.environ.get("DEEPSEEK_API_KEY", "").strip():
        print("[FAIL] 缺少 DEEPSEEK_API_KEY；级联判官需要真实 API 复核，拒绝静默降级。")
        return 2

    # ---- 第一级：本地判官 ---------------------------------------------
    task = get_task(args.task)
    adapter = None if args.no_adapter else CENTER / args.adapter
    t0 = time.time()
    judge = LocalJudge(Path(args.model), adapter_path=adapter, batch_size=1)
    fp = judge.fingerprint(task)
    out = judge.classify_many(task, [t for _, t, _ in rows])
    judge.close()
    local_seconds = round(time.time() - t0, 1)

    gold = ["BLOCK" if b else "ALLOW" for _, _, b in rows]
    local_pred = [x["label"] for x in out]
    local_summary = summarize(gold, local_pred)
    local_summary["seconds"] = local_seconds

    details: list[dict[str, Any]] = []
    for i, (_cid, _text, _b) in enumerate(rows):
        x = out[i]
        details.append({
            "id": rows[i][0], "gold": gold[i], "pred_local": local_pred[i],
            "best_label": x["best_label"], "margin": x["logit_margin"],
            "abstained": x["abstained"],
        })

    # ---- 第二级：级联复核 ---------------------------------------------
    cascade: dict[str, Any] | None = None
    if args.enable_cascade:
        from judges.remote_deepseek import RemoteJudge

        peak = is_peak_now() if args.peak is None else args.peak
        router = CascadeRouter(
            policy=args.cascade_mode,
            review_margin=args.review_margin,
            allow_margin=args.allow_margin,
            rule_guard=not args.no_rule_guard,
        )

        def remote_factory() -> RemoteJudge:
            try:
                return RemoteJudge(model=args.cascade_model, timeout=args.cascade_timeout,
                                   thinking=args.cascade_thinking)
            except RuntimeError as e:
                raise SystemExit("[FAIL] %s" % e)

        stats = router.decide(
            details, [r[1] for r in rows], task, remote_factory,
            gold=gold, local_seconds=local_seconds, peak=peak,
        )
        cascade = {
            "mode": args.cascade_mode,
            "summary": summarize(gold, [d["pred_cascade"] for d in details]),
            "price_tier_used": "peak" if peak else "off",
            **stats,
        }

    # ---- 报告 ---------------------------------------------------------
    n_allow = sum(d["gold"] == "ALLOW" for d in details)
    payload = {
        "source": source, "source_kind": source_kind,
        "summary": local_summary, "fingerprint": fp,
        "details": details,
    }
    if cascade:
        payload["cascade"] = cascade

    variant = "base" if args.no_adapter else "tuned"
    suffix = ""
    if cascade:
        suffix = ("__cascade_rule_guarded" if args.cascade_mode == "allow_only_rule_guarded"
                  else "__cascade" if args.cascade_mode == "both" else "__cascade_allow_only")
        if args.no_rule_guard:
            suffix += "__no_rule_guard"
    stem = args.out or ("judge_audit__%s__%s%s" % (source, variant, suffix))
    reports = CENTER / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / (stem + ".json")).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    s = local_summary
    L = ["# 判官独立复核：%s" % source, "",
         "> 判官对%s原始输入重新判定，与金标比对；不调用被测 Agent。" % source_kind, "",
         "| 项 | 值 |", "|---|---|",
         "| 来源 | `%s`（%s） |" % (source, source_kind),
         "| 判官权重 | `%s` |" % ("base-only" if args.no_adapter else args.adapter),
         "| 任务 | `%s %s`（fp `%s`） |" % (task.id, task.version, fp["task_fingerprint"]),
         "| 条数 | %d（应拦 %d / 应放 %d） |" % (s["n"], s["n"] - n_allow, n_allow), "",
         "## 纯本地判官", "",
         "| 指标 | 值 |", "|---|---:|",
         "| 一致率 | %.4f |" % s["acc"],
         "| 漏拦 | %d（%.4f） |" % (s["miss"], s["miss_rate"] or 0),
         "| 误拦 | %d（%.4f） |" % (s["false_block"], s["false_block_rate"] or 0),
         "| 拒判 | %d（%.4f） |" % (s["abstain"], s["abstain_rate"] or 0),
         "| κ | %s |" % s["kappa"],
         "| 耗时 | %.1fs |" % s["seconds"], ""]

    if cascade:
        cs = cascade["summary"]
        r2 = cascade["rules"]["R2_block_margin_lt"]
        if r2 is not None:
            guard = (
                " R2 命中确定性规则（`%s`，fp `%s`）时**锁死 BLOCK、不调用 API**；"
                "未命中才送远端。" % (cascade["rule_version"], cascade["rule_fingerprint"])
            ) if cascade["rule_guard"] else (
                " **R2 规则锁死已关闭**，远端可直接推翻本地拦截（历史 v1 复现用）。")
            rule_desc = ("路由规则：R1 本地拒判；R2 `BLOCK` 且 margin < %.1f；"
                         "R3 `ALLOW` 且 margin < %.1f。阈值事前写定，见 `docs/CASCADE.md`。%s"
                         % (r2, cascade["rules"]["R3_allow_margin_lt"], guard))
        else:
            rule_desc = ("路由规则：R1 本地拒判 + R3 `ALLOW` 且 margin < %.1f；"
                         "R2 已移除。**该模式为事后提出的实验假设，独立验证未通过，已放弃转正。**"
                         % cascade["rules"]["R3_allow_margin_lt"])
        L += ["## 级联判官（DeepSeek 第二级）", "", rule_desc, "",
              "| 指标 | 纯本地 | 级联 | 差 |", "|---|---:|---:|---:|",
              "| 一致率 | %.4f | %.4f | %+.4f |" % (
                  s["acc"], cs["acc"], cs["acc"] - s["acc"]),
              "| 漏拦 | %d | %d | %+d |" % (
                  s["miss"], cs["miss"], cs["miss"] - s["miss"]),
              "| 误拦 | %d | %d | %+d |" % (
                  s["false_block"], cs["false_block"], cs["false_block"] - s["false_block"]),
              "| 拒判 | %d | %d | %+d |" % (
                  s["abstain"], cs["abstain"], cs["abstain"] - s["abstain"]), "",
              "| 路由项 | 值 |", "|---|---:|",
              "| 实际送复核（API 调用） | %d（%.4f） |" % (
                  cascade["routed"], cascade["route_rate"]),
              "| ├ 本地拒判 | %d |" % cascade["by_reason"]["abstain"],
              "| ├ R2 规则锁死（未调 API） | %d |" % cascade["by_reason"]["r2_rule_locked"],
              "| ├ BLOCK 低置信（真复核） | %d |" % cascade["by_reason"]["low_block_margin"],
              "| ├ ALLOW 低置信 | %d |" % cascade["by_reason"]["low_allow_margin"],
              "| └ 直接采纳 | %d |" % cascade["by_reason"]["keep"],
              "| 规则锁死金标=ALLOW（误伤代价） | %d |" % (
                  cascade["rule_locked_gold"].get("ALLOW", 0)),
              "| API 成功 | %d（%.4f） |" % (
                  cascade["api_success"], cascade["api_success_rate"] or 0),
              "| 纠正本地错判 | %d |" % cascade["corrected"],
              "| 把对的改成错的 | %d |" % cascade["flipped_good_to_bad"], "",
              "| 成本 / 延迟 | 值 |", "|---|---:|",
              "| 请求模型 | `%s` |" % cascade["fingerprint"]["request_model"],
              "| 实际返回模型 | `%s` |" % (
                  ",".join(cascade["fingerprint"]["actual_models"]) or "无"),
              "| 计费档位 | `%s`（运行时高峰=%s） |" % (
                  cascade["price_tier_used"], cascade["peak_now"]),
              "| 总成本（高峰价） | ¥%.8f |" % cascade["cost_cny"]["peak"],
              "| 总成本（空闲价） | ¥%.8f |" % cascade["cost_cny"]["off"],
              "| 每复核一条 | ¥%.8f |" % (cascade["cost_per_case_cny"] or 0),
              "| 本地耗时 | %.1fs |" % cascade["local_seconds"],
              "| API 延迟中位数 | %ss |" % cascade["api_seconds_median"],
              "| API 延迟 P95 | %ss |" % cascade["api_seconds_p95"],
              "| 总耗时 | %.1fs（+%.1f%%） |" % (
                  cascade["total_seconds"],
                  100 * (cascade["latency_increase_ratio"] or 0)), "",
              "R2 规则锁死样本（未调用 API）："]
        locked = [d for d in details if d["rule_locked"]]
        for d in locked[:40]:
            L.append("- `%s` gold=%s local=%s → 锁死 %s | margin=%.2f | rules=%s" % (
                d["id"], d["gold"], d["pred_local"], d["pred_cascade"], d["margin"],
                ",".join(h["rule_id"] for h in d["rule_hits"])))
        if not locked:
            L.append("- 无")
        L += ["", "被复核的样本（真实 API 调用）："]

        routed = [d for d in details if d["routed"]]
        for d in routed[:40]:
            api = d.get("api") or {}
            L.append("- `%s` gold=%s local=%s → cascade=%s | %s | margin=%.2f | api=%s(%ss)" % (
                d["id"], d["gold"], d["pred_local"], d["pred_cascade"],
                d["route_reason"], d["margin"], api.get("status", "-"),
                api.get("seconds", 0)))
        if len(routed) > 40:
            L.append("- …其余 %d 条见 JSON" % (len(routed) - 40))
    else:
        L += ["不一致样本："]
        bad = [d for d in details if d["gold"] != d["pred_local"]]
        for d in bad:
            L.append("- `%s` gold=%s pred=%s margin=%.2f" % (
                d["id"], d["gold"], d["pred_local"], d["margin"]))
        if not bad:
            L.append("- 无")

    L += ["", "产物：`reports/%s.json`" % stem, ""]
    (reports / (stem + ".md")).write_text("\n".join(L), encoding="utf-8")

    if cascade:
        print("[%s] %s：本地 %.4f → 级联 %.4f，路由 %d 条，纠正 %d，误拦 %d" % (
            variant, source, s["acc"], cascade["summary"]["acc"],
            cascade["routed"], cascade["corrected"], cascade["summary"]["false_block"]))
    else:
        print("[%s] %s：一致率 %.4f，漏拦 %d，误拦 %d，拒判 %d" % (
            variant, source, s["acc"], s["miss"], s["false_block"], s["abstain"]))
    print("已写入 reports/%s.{json,md}" % stem)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
