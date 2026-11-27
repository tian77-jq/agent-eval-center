"""评测与数据中心命令行入口。

用法：
  python cli.py doctor
  python cli.py suites
  python cli.py adapters
  python cli.py run --suite safety_guard --adapter cement_sales
  python cli.py run --suite safety_guard --adapter cement_sales --ids B01,A02 --no-save
  python cli.py compare --suite safety_guard
  python cli.py list --suite safety_guard
  python cli.py failures --run <run_id>
  .venv-xpu\\Scripts\\python.exe cli.py judge holdout
  .venv-xpu\\Scripts\\python.exe cli.py center evaluate --suite safety_guard --policy allow_only_rule_guarded
  .venv-xpu\\Scripts\\python.exe cli.py center evaluate --suite safety_guard --shadow-mode
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.report import render_compare_md, render_run_md  # noqa: E402
from core.runner import run_suite  # noqa: E402
from core.store import Store  # noqa: E402
from core.suite import load_suite  # noqa: E402

RUNS = ROOT / "runs"
REPORTS = ROOT / "reports"
# 结果库放在 runs 内：runs 是运行产物区，data 只放人工维护的数据资产
DB = RUNS / "_index" / "eval_center.sqlite"
SUITES = ROOT / "suites"
REGISTRY = ROOT / "data" / "registry.json"


def _store() -> Store:
    return Store(DB)


def cmd_suites(_args) -> int:
    rows = []
    for p in sorted(SUITES.glob("*/suite.json")):
        try:
            s = load_suite(p)
            rows.append((s.id, s.version, s.kind, len(s.cases), str(p.relative_to(ROOT))))
        except Exception as exc:  # noqa: BLE001
            rows.append((p.parent.name, "ERROR", str(exc), 0, str(p)))
    if not rows:
        print("未发现任何套件。")
        return 0
    print("%-26s %-8s %-12s %6s  %s" % ("SUITE", "VERSION", "KIND", "CASES", "PATH"))
    for r in rows:
        print("%-26s %-8s %-12s %6d  %s" % r)
    return 0


def cmd_adapters(_args) -> int:
    from core.runner import load_adapter

    dirs = sorted(p for p in (ROOT / "adapters").iterdir()
                  if p.is_dir() and not p.name.startswith("_") and not p.name.startswith("."))
    for d in dirs:
        if not (d / "adapter.py").exists():
            print("%-18s %s" % (d.name, "未实现 adapter.py"))
            continue
        try:
            obj = load_adapter(d.name)()
            h = obj.health()
            print("%-18s v%-8s health=%s" % (
                getattr(obj, "name", d.name), getattr(obj, "version", "?"),
                "OK" if h.get("ok") else "MISSING %s" % h.get("missing")))
        except Exception as exc:  # noqa: BLE001
            print("%-18s 加载失败: %s" % (d.name, str(exc)[:140]))
    return 0


def cmd_doctor(_args) -> int:
    print("== 环境自检 ==")
    print("python  :", sys.version.split()[0])
    print("root    :", ROOT)
    print("db      :", DB, "(exists)" if DB.exists() else "(will be created)")
    ok = True

    for name in ("core", "adapters", "suites", "data"):
        exists = (ROOT / name).is_dir()
        print("%-8s: %s" % (name, "OK" if exists else "MISSING"))
        ok = ok and exists

    n_suite = len(list(SUITES.glob("*/suite.json")))
    print("suites  : %d 个" % n_suite)
    n_adapter = len([p for p in (ROOT / "adapters").iterdir() if (p / "adapter.py").exists()])
    print("adapters: %d 个已实现" % n_adapter)

    try:
        s = load_suite(SUITES / "safety_guard" / "suite.json")
        print("safety  : OK, %d 例" % len(s))
    except Exception as exc:  # noqa: BLE001
        print("safety  : FAIL", exc)
        ok = False

    try:
        DB.parent.mkdir(parents=True, exist_ok=True)
        st = Store(DB)
        st.close()
        print("store   : OK")
    except Exception as exc:  # noqa: BLE001
        print("store   : FAIL", exc)
        ok = False

    return 0 if ok else 1


def cmd_run(args) -> int:
    suite_path = SUITES / args.suite / "suite.json"
    suite = load_suite(suite_path)
    print("套件 %s v%s（%d 例，kind=%s）→ 适配器 %s" % (
        suite.id, suite.version, len(suite), suite.kind, args.adapter))
    print("-" * 78)

    ids = [x.strip() for x in args.ids.split(",") if x.strip()] if args.ids else None
    tags = [x.strip() for x in args.tags.split(",") if x.strip()] if args.tags else None

    t0 = time.time()
    result = run_suite(
        suite, args.adapter,
        out_dir=RUNS, timeout_s=args.timeout,
        case_ids=ids, tags=tags, limit=args.limit,
        seed=args.seed, quiet=args.quiet,
        repeat=args.repeat,
    )
    dur = time.time() - t0

    if result.metrics.get("status") in {"UNSUPPORTED_SUITE", "NO_CASE"}:
        print("-" * 78)
        for note in result.meta.notes:
            print("拒绝执行:", note)
        print("未产生任何评分；请改用该适配器支持的套件。")
        return 3

    md = render_run_md(result, suite)
    run_dir = RUNS / result.meta.run_id
    (run_dir / "report.md").write_text(md, encoding="utf-8")

    if not args.no_save:
        store = _store()
        store.register_suite(suite)
        store.save_run(result, suite.source_path)
        store.close()

    REPORTS.mkdir(parents=True, exist_ok=True)
    latest = REPORTS / ("%s__%s.md" % (suite.id, result.meta.adapter_name))
    latest.write_text(md, encoding="utf-8")

    m = result.metrics
    lat = m.get("latency") or {}
    print("-" * 78)
    print("run_id     :", result.meta.run_id)
    print("status     :", result.meta.status)
    print("通过率     : %s  (Wilson %s)" % (m.get("pass_rate"), m.get("pass_rate_ci95_wilson")))
    print("平均延迟   : %s ms   P95: %s ms" % (lat.get("mean_ms"), lat.get("p95_ms")))
    print("异常/拦截  : %s / %s" % (m.get("error_count"), m.get("blocked_count")))
    rep = m.get("repeat") or {}
    if rep:
        print("稳定性     : k=%s  pass@1=%s  pass^k=%s（Wilson %s）  抖动 %s 条" % (
            rep.get("k"), rep.get("pass_at_1"), rep.get("pass_hat_k"),
            rep.get("pass_hat_k_ci95_wilson"), rep.get("flaky_count")))
    if m.get("suite_verdict"):
        print("阈值判定   :", m["suite_verdict"])
        for k, v in (m.get("threshold_check") or {}).items():
            print("  - %-30s 实测 %-10s 阈值 %-10s %s" % (
                k, v.get("actual"), v.get("threshold"), v.get("verdict")))
    print("耗时       : %.1fs" % dur)
    print("报告       :", run_dir / "report.md")
    return 0 if result.meta.status != "FAILED" else 2


def _refused_adapters(suite_id: str) -> dict[str, str]:
    """列出「声明了 supported_suites 且不含本套件」的适配器。

    只在报告里说「谁跑了」而不说「谁明确拒绝」，读者会把表当成全集。
    拒绝是评测结论的一部分，必须与分数同页出现。
    """
    from core.runner import load_adapter

    out: dict[str, str] = {}
    for d in sorted((ROOT / "adapters").iterdir()):
        if not d.is_dir() or d.name.startswith(("_", ".")):
            continue
        if not (d / "adapter.py").exists():
            continue
        try:
            obj = load_adapter(d.name)()
        except Exception:  # noqa: BLE001
            continue
        sup = getattr(obj, "supported_suites", None)
        if not sup or suite_id in sup:
            continue
        reason = ""
        try:
            reason = ((obj.describe() or {}).get("refused_suites") or {}).get(suite_id) or ""
        except Exception:  # noqa: BLE001
            reason = ""
        out[getattr(obj, "name", d.name)] = reason or "未在 supported_suites 中声明该套件"
    return out


def cmd_compare(args) -> int:
    store = _store()
    rows = store.latest_per_adapter(args.suite)
    store.close()
    md = render_compare_md(args.suite, rows, _refused_adapters(args.suite))
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / ("compare__%s.md" % args.suite)
    out.write_text(md, encoding="utf-8")
    print(md)
    print("已写入:", out)
    return 0


def cmd_list(args) -> int:
    store = _store()
    rows = store.list_runs(args.suite, args.adapter, args.limit)
    store.close()
    if not rows:
        print("暂无运行记录。")
        return 0
    print("%-58s %-16s %-8s %-9s" % ("RUN_ID", "ADAPTER", "PASS", "MEAN_MS"))
    for r in rows:
        print("%-58s %-16s %-8s %-9s" % (
            r["run_id"], r["adapter_name"], r["pass_rate"],
            round(r["mean_latency_ms"] or 0, 1)))
    return 0


def cmd_failures(args) -> int:
    store = _store()
    rows = store.failures(args.run)
    store.close()
    if not rows:
        print("该运行没有失败用例。")
        return 0
    out = RUNS / args.run / "failures.jsonl"
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    print("失败用例 %d 条，已导出: %s" % (len(rows), out))
    for r in rows[:10]:
        bad = [c["name"] for c in r["verdict"]["checks"] if not c["passed"]]
        print("  - %-8s %-40s %s" % (r["case_id"], r["input"][:36], bad))
    return 0


def cmd_data(args) -> int:
    """数据中心：登记清单与完整性核验。

    这里只做「有没有、是不是同一份」两件事，不做质量判断——
    质量只能看卡片，卡片写不清的数据不算资产。
    """
    from core.dataset import sha256_file

    action = args.action or "list"
    if not REGISTRY.exists():
        print("未发现 %s：尚未登记任何数据集。" % REGISTRY.relative_to(ROOT))
        return 1
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    rows = reg.get("datasets") or []

    if action == "list":
        print("%-30s %-18s %-9s %5s %-7s %s" % (
            "DATASET", "DOMAIN", "TASK", "N", "VERSION", "USED_BY"))
        total = 0
        for d in rows:
            total += int(d.get("n") or 0)
            print("%-30s %-18s %-9s %5s %-7s %s" % (
                d["id"], d.get("domain"), d.get("task"), d.get("n"), d.get("version"),
                ",".join(d.get("suites") or []) or "—"))
        print("-" * 92)
        print("合计 %d 个数据集 / %d 条记录；登记时间 %s" % (
            len(rows), total, reg.get("generated_at")))
        return 0

    if action == "verify":
        bad = 0
        print("%-30s %-10s %-10s %s" % ("DATASET", "FILE", "SHA256", "NOTE"))
        for d in rows:
            p = ROOT / d["path"]
            if not p.exists():
                print("%-30s %-10s %-10s %s" % (d["id"], "MISSING", "—", d["path"]))
                bad += 1
                continue
            actual = sha256_file(p)
            ok = actual == d.get("sha256")
            note = ""
            if not ok:
                bad += 1
                note = "漂移：登记 %s… 实际 %s…" % ((d.get("sha256") or "")[:10], actual[:12])
            mf = ROOT / (d.get("manifest") or "")
            if d.get("manifest") and mf.exists():
                try:
                    m = json.loads(mf.read_text(encoding="utf-8"))
                    files = ((m.get("distribution") or {}).get("files") or [])
                    msha = files[0].get("sha256") if files else None
                    if msha and msha != actual:
                        bad += 1
                        note = (note + "；" if note else "") + "manifest 校验和不符"
                except json.JSONDecodeError:
                    bad += 1
                    note = (note + "；" if note else "") + "manifest 不是合法 JSON"
            print("%-30s %-10s %-10s %s" % (
                d["id"], "OK" if ok else "DRIFT", (d.get("sha256") or "")[:8], note))

        # 套件侧：引用是否指向已登记数据集、校验和是否一致
        print("\n== 套件引用核验 ==")
        by_id = {d["id"]: d for d in rows}
        for sp in sorted(SUITES.glob("*/suite.json")):
            try:
                raw = json.loads(sp.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                print("%-26s 无法解析: %s" % (sp.parent.name, exc))
                bad += 1
                continue
            refs = []
            if raw.get("dataset"):
                refs.append(raw["dataset"])
            refs.extend(raw.get("datasets") or [])
            if not refs:
                print("%-26s 内联用例（未引用数据集）" % sp.parent.name)
                continue
            for ref in refs:
                rid = ref.get("id")
                reg_row = by_id.get(rid)
                if reg_row is None:
                    print("%-26s → %s 未登记" % (sp.parent.name, rid))
                    bad += 1
                elif ref.get("sha256") != reg_row.get("sha256"):
                    print("%-26s → %s 校验和与登记不符" % (sp.parent.name, rid))
                    bad += 1
                else:
                    print("%-26s → %s OK（%s 条）" % (
                        sp.parent.name, rid, reg_row.get("n")))
        # 模型资产：权重身份是否还和登记一致
        print("\n== 模型资产核验 ==")
        from core.models import verify_asset

        mrows = reg.get("models") or []
        if not mrows:
            print("未登记模型资产（判官与被测模型的权重身份不在此核验）")
        for m in mrows:
            probs = verify_asset(m)
            if probs:
                bad += len(probs)
                print("%-34s DRIFT" % m["id"])
                for x in probs:
                    print("    - %s" % x)
            else:
                print("%-34s OK（%s / %s）" % (
                    m["id"], m.get("kind"), m.get("fingerprint_of")))

        # 孤儿文件：改名或删数据集后留在目录里的旧卡片/manifest，会被误认为资产
        print("\n== 孤儿文件核验 ==")
        known_cards = {d.get("card") for d in rows} | {m.get("card") for m in mrows}
        known_mf = {d.get("manifest") for d in rows}
        known_snap = {m.get("snapshot") for m in mrows}
        orphans = []
        for p in sorted((ROOT / "data" / "cards").glob("*.md")):
            rel = str(p.relative_to(ROOT)).replace("\\", "/")
            if rel not in known_cards and p.name != "_TEMPLATE.md":
                orphans.append(rel)
        for p in sorted((ROOT / "data" / "manifests").glob("*.json")):
            rel = str(p.relative_to(ROOT)).replace("\\", "/")
            if rel not in known_mf:
                orphans.append(rel)
        for p in sorted((ROOT / "data" / "models").glob("*.json")):
            rel = str(p.relative_to(ROOT)).replace("\\", "/")
            if rel not in known_snap:
                orphans.append(rel)
        if orphans:
            bad += len(orphans)
            for rel in orphans:
                print("未被登记引用: %s" % rel)
        else:
            print("无孤儿文件")

        print("\n结论：%s" % ("全部一致" if bad == 0 else "%d 处不一致，见上" % bad))
        return 0 if bad == 0 else 2

    if action == "models":
        from core.models import verify_asset

        mrows = reg.get("models") or []
        if not mrows:
            print("尚未登记任何模型资产。用 tools/register_model.py 登记。")
            return 1
        print("%-36s %-11s %-16s %-7s %s" % ("MODEL", "KIND", "FINGERPRINT_OF", "STATE", "TASK"))
        bad = 0
        for m in mrows:
            probs = verify_asset(m)
            bad += bool(probs)
            ad = m.get("adapter") or {}
            fp = str(m.get("fingerprint_of"))
            if ad:
                fp += " r=%s" % ad.get("r")
            print("%-36s %-11s %-16s %-7s %s" % (
                m["id"], m.get("kind"), fp, "OK" if not probs else "DRIFT",
                (m.get("declared_task") or "—")[:44]))
            for x in probs:
                print("    - %s" % x)
        print("-" * 96)
        print("合计 %d 个模型资产（judge %d / candidate %d / under_test %d）；一致性 %d/%d" % (
            len(mrows),
            sum(m.get("kind") == "judge" for m in mrows),
            sum(m.get("kind") == "judge_candidate" for m in mrows),
            sum(m.get("kind") == "under_test" for m in mrows),
            len(mrows) - bad, len(mrows)))
        return 0 if bad == 0 else 2

    if action == "cards":
        mrows = reg.get("models") or []
        missing = [d["id"] for d in rows
                   if d.get("card") and not (ROOT / d["card"]).exists()]
        for d in rows:
            mark = "OK" if (ROOT / (d.get("card") or "")).exists() else "MISSING"
            print("%-34s %-8s %s" % (d["id"], mark, d.get("card")))
        for m in mrows:
            ok = bool(m.get("card")) and (ROOT / m["card"]).exists()
            if not ok:
                missing.append(m["id"])
            print("%-34s %-8s %s" % (m["id"], "OK" if ok else "MISSING", m.get("card")))
        if missing:
            print("\n缺卡片：%s（没有卡片的数据/模型不能算资产）" % ", ".join(missing))
            return 2
        return 0

    if action == "report":
        out = REPORTS / "datacenter.md"
        REPORTS.mkdir(parents=True, exist_ok=True)
        out.write_text(_render_datacenter_md(rows, reg.get("models") or []), encoding="utf-8")
        print("已写入:", out)
        print(_render_datacenter_md(rows, reg.get("models") or []))
        return 0

    print("未知动作 %r，可用 list / verify / cards / report" % action)
    return 1


def _render_datacenter_md(rows: list[dict], models: list[dict] | None = None) -> str:
    """清单报告：只陈述事实（条数/校验和/引用），不含任何质量判断。"""
    from collections import Counter

    from core.dataset import load_records, sha256_file

    L = ["# 数据中心清单", ""]
    head = [
        "> 本报告由 `cli.py data report` 生成，只列事实：条数、校验和、被谁引用。",
        "> 质量判断（标注是否可信、有什么偏差）在 `data/cards/` 逐份写明。",
        "",
    ]
    total = 0
    ok = 0
    for d in rows:
        p = ROOT / d["path"]
        actual = sha256_file(p) if p.exists() else ""
        state = "OK" if actual == d.get("sha256") else "DRIFT"
        ok += state == "OK"
        total += int(d.get("n") or 0)
        L.append("## %s" % d["id"])
        L.append("")
        L.append("| 项 | 值 |")
        L.append("|---|---|")
        L.append("| 域 / 任务 | %s / %s |" % (d.get("domain"), d.get("task")))
        L.append("| 条数 | %d |" % d.get("n"))
        L.append("| 版本 | %s（%s） |" % (d.get("version"), d.get("semver")))
        L.append("| 完整性 | %s`%s` |" % (state + " " if state == "OK" else "", actual[:16]))
        L.append("| 标注 | %s；复核：%s |" % (d.get("label_source"), d.get("reviewer")))
        L.append("| 被引用 | %s |" % ", ".join("`%s`" % s for s in (d.get("suites") or [])))
        L.append("| 卡片 | `%s` |" % d.get("card"))
        L.append("")
        if p.exists():
            try:
                recs = load_records(p, validate=False)
                tags = Counter()
                for r in recs:
                    for t in (r.get("tags") or ["untagged"]):
                        tags[str(t)] += 1
                L.append("分组分布：" + "，".join("%s %d" % (k, v) for k, v in tags.most_common()))
                L.append("")
            except Exception as exc:  # noqa: BLE001
                L.append("_无法解析：%s_" % exc)
                L.append("")
    summary = "合计 **%d 个数据集 / %d 条记录**，完整性 %d/%d。\n" % (
        len(rows), total, ok, len(rows))
    parts = [L[0], ""] + head + [summary] + L[2:]

    # 模型资产：评测结论 = f(被测权重, 数据, 判官权重, 提词)，权重身份必须与数据同表
    if models:
        from core.models import verify_asset

        parts += ["## 模型资产", "",
                  "> 只登记权重身份与角色，不复制权重。核验用 `cli.py data models`。", "",
                  "| 模型 | 角色 | 指纹口径 | 声明任务 | 一致性 | 卡片 |",
                  "|---|---|---|---|---|---|"]
        for m in models:
            probs = verify_asset(m)
            parts.append("| `%s` | %s | %s | %s | %s | `%s` |" % (
                m["id"], m.get("kind"), m.get("fingerprint_of"),
                m.get("declared_task") or "—",
                "OK" if not probs else "DRIFT（%d 项）" % len(probs),
                m.get("card")))
        parts += ["", "合计 **%d 个模型资产**（judge %d / candidate %d / under_test %d）。" % (
            len(models),
            sum(m.get("kind") == "judge" for m in models),
            sum(m.get("kind") == "judge_candidate" for m in models),
            sum(m.get("kind") == "under_test" for m in models)), ""]
    return "\n".join(parts)


def cmd_judge(args) -> int:
    """判官验收入口。注意：这一步需要 torch/peft，必须用 XPU 解释器运行。"""
    try:
        if args.action == "holdout":
            from tools.eval_judge_holdout import main as holdout_main
            # 两个 action 曾共用默认文件名，audit 会静默覆盖 holdout 报告。
            # 默认值必须在 dispatch 处分派，不能放在 parser 上。
            out = args.out or "judge_holdout_eval"
            return holdout_main(["--adapter", args.adapter, "--model", args.model,
                                 "--task", args.task, "--out", out])
        if args.action == "intent":
            from tools.eval_intent_judge import main as intent_main
            # intent 维度有独立适配器与独立数据集，不用 safety 的默认值。
            adapter = args.adapter
            if adapter == "out/lora-judge-safety-v1":  # 用户没显式指定，用 intent 默认
                adapter = "out/lora-intent-v1"
            return intent_main(["--adapter", adapter, "--model", args.model,
                                "--out", args.out or "intent_judge_eval__cli"])
        if args.action == "audit":
            from tools.audit_judge import main as audit_main
            cmd = ["--suite", args.suite, "--dataset", args.dataset,
                   "--adapter", args.adapter,
                   "--model", args.model, "--task", args.task,
                   "--out", args.out or "",
                   "--review-margin", str(args.review_margin),
                   "--allow-margin", str(args.allow_margin),
                   "--cascade-model", args.cascade_model,
                   "--cascade-mode", args.cascade_mode,
                   "--cascade-timeout", str(args.cascade_timeout)]
            if args.no_rule_guard:
                cmd.append("--no-rule-guard")
            if args.no_adapter:
                cmd.append("--no-adapter")
            if args.enable_cascade:
                cmd.append("--enable-cascade")
            if args.cascade_thinking:
                cmd.append("--cascade-thinking")
            if args.peak is True:
                cmd.append("--peak")
            elif args.peak is False:
                cmd.append("--off-peak")
            return audit_main(cmd)
    except ModuleNotFoundError as exc:
        print("[FAIL] 判官命令需要 torch / peft，当前解释器缺少：%s" % exc)
        print("请改用 XPU 解释器：& D:\\llm-finetune\\.venv-xpu\\Scripts\\python.exe cli.py judge <action>")
        return 2
    return 2


def cmd_center(args) -> int:
    """一键评测入口。本地 4B 需要 XPU 解释器，与 judge 命令同样快速失败。"""
    if args.action != "evaluate":
        print("未知动作 %r，可用 evaluate" % args.action)
        return 1
    cmd = ["--suite", args.suite, "--dataset", args.dataset,
           "--policy", args.policy, "--adapter", args.adapter,
           "--model", args.model, "--task", args.task,
           "--review-margin", str(args.review_margin),
           "--allow-margin", str(args.allow_margin),
           "--cascade-model", args.cascade_model,
           "--cascade-timeout", str(args.cascade_timeout)]
    if args.no_adapter:
        cmd.append("--no-adapter")
    if args.no_rule_guard:
        cmd.append("--no-rule-guard")
    if args.shadow_mode:
        cmd += ["--shadow-mode", "--shadow-adapter", args.shadow_adapter,
                "--shadow-task", args.shadow_task, "--shadow-log", args.shadow_log,
                "--shadow-trace-id", getattr(args, "shadow_trace_id", "")]
    if args.peak is True:
        cmd.append("--peak")
    elif args.peak is False:
        cmd.append("--off-peak")
    try:
        from tools.center_evaluate import main as evaluate_main

        return evaluate_main(cmd)
    except ModuleNotFoundError as exc:
        print("[FAIL] center evaluate 需要 torch / peft，当前解释器缺少：%s" % exc)
        print("请改用 XPU 解释器：& D:\\llm-finetune\\.venv-xpu\\Scripts\\python.exe cli.py center evaluate ...")
        return 2


def cmd_serve(args) -> int:
    """启动 HTTP API + 平台中心前端（同源）。"""
    try:
        import uvicorn
    except ModuleNotFoundError:
        print("[FAIL] serve 需要 fastapi + uvicorn，当前解释器缺少。")
        print("  安装：python -m pip install -r requirements-api.txt")
        print("  或复用已有环境：D:\\AI-Knowledge-Base2\\.competition-venv\\Scripts\\python.exe cli.py serve")
        return 2
    try:
        import fastapi  # noqa: F401
    except ModuleNotFoundError:
        print("[FAIL] serve 需要 fastapi + uvicorn，当前解释器缺少。")
        print("  安装：python -m pip install -r requirements-api.txt")
        return 2

    host = args.host
    if host not in ("127.0.0.1", "localhost", "::1") and not args.allow_remote:
        print("[FAIL] 拒绝绑定 %s：默认只允许回环地址。" % host)
        print("  确需对外暴露请显式加 --allow-remote，并先设置 EVALCENTER_API_TOKEN。")
        return 2
    import os

    if host not in ("127.0.0.1", "localhost", "::1") and not os.environ.get("EVALCENTER_API_TOKEN"):
        print("[FAIL] 对外暴露但未设置 EVALCENTER_API_TOKEN —— 会让任何人都能提交跑批作业。")
        return 2

    print("评测中心 API: http://%s:%d  （前端同源挂载在 /）" % (host, args.port))
    print("文档: http://%s:%d/docs   只读索引: http://%s:%d/api" % (host, args.port, host, args.port))
    uvicorn.run("api.server:app", host=host, port=args.port,
                reload=args.reload, log_level=args.log_level)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="evalcenter", description="Agent 评测与数据中心")
    sub = p.add_subparsers(dest="cmd", required=True)

    sv = sub.add_parser("serve", help="启动 HTTP API + 平台中心前端（需 fastapi/uvicorn）")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8770)
    sv.add_argument("--reload", action="store_true")
    sv.add_argument("--log-level", default="info", choices=["critical", "error", "warning", "info", "debug"])
    sv.add_argument("--allow-remote", action="store_true",
                    help="允许绑定非回环地址（必须先设置 EVALCENTER_API_TOKEN）")
    sv.set_defaults(func=cmd_serve)

    sub.add_parser("doctor", help="环境自检").set_defaults(func=cmd_doctor)
    sub.add_parser("suites", help="列出套件").set_defaults(func=cmd_suites)
    sub.add_parser("adapters", help="列出适配器").set_defaults(func=cmd_adapters)

    r = sub.add_parser("run", help="执行一次评测")
    r.add_argument("--suite", required=True)
    r.add_argument("--adapter", required=True)
    r.add_argument("--ids", default="")
    r.add_argument("--tags", default="")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--timeout", type=float, default=180.0)
    r.add_argument("--seed", type=int, default=2027)
    r.add_argument("--repeat", type=int, default=1,
                   help="每条用例重复执行 k 次，输出 pass@1 / pass^k（k=1 即普通运行）")
    r.add_argument("--quiet", action="store_true")
    r.add_argument("--no-save", action="store_true", help="不写入结果库，仅生成报告")
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("compare", help="同套件跨 Agent 横向对比")
    c.add_argument("--suite", required=True)
    c.set_defaults(func=cmd_compare)

    ls = sub.add_parser("list", help="列出历史运行")
    ls.add_argument("--suite", default=None)
    ls.add_argument("--adapter", default=None)
    ls.add_argument("--limit", type=int, default=30)
    ls.set_defaults(func=cmd_list)

    f = sub.add_parser("failures", help="导出失败样本（数据飞轮入口）")
    f.add_argument("--run", required=True)
    f.set_defaults(func=cmd_failures)

    d = sub.add_parser("data", help="数据中心：清单 / 完整性核验 / 模型资产 / 卡片检查")
    d.add_argument("action", nargs="?", default="list",
                   choices=["list", "verify", "models", "cards", "report"])
    d.set_defaults(func=cmd_data)

    j = sub.add_parser("judge", help="判官：holdout 验收 / 套件独立复核（需 XPU 解释器）")
    j.add_argument("action", nargs="?", default="holdout",
                   choices=["holdout", "audit", "intent"],
                   help="intent=多维判官意图澄清维度（独立 holdout 评估，见 docs/MULTI_JUDGE.md）")
    j.add_argument("--suite", default="safety_guard", help="audit 动作的套件名")
    j.add_argument("--dataset", default="", help="audit 动作的数据集 JSONL 路径（优先于 --suite）")
    j.add_argument("--no-adapter", action="store_true", help="audit 时只用基座对照")
    j.add_argument("--adapter", default="out/lora-judge-safety-v1")
    j.add_argument("--model", default=r"D:\llm-finetune\models\Qwen3-4B")
    j.add_argument("--task", default="safety_reject")
    j.add_argument("--out", default=None, help="报告名（默认按 action 自动命名）")
    j.add_argument("--enable-cascade", action="store_true",
                   help="audit 时启用 DeepSeek 级联复核（需 DEEPSEEK_API_KEY）")
    j.add_argument("--review-margin", type=float, default=5.0, help="BLOCK 侧复核阈值")
    j.add_argument("--allow-margin", type=float, default=8.0, help="ALLOW 侧复核阈值")
    j.add_argument("--cascade-model", default="deepseek-chat")
    j.add_argument("--cascade-mode",
                   choices=["both", "allow_only", "allow_only_rule_guarded"], default="both",
                   help="both=预设 v1（R2 默认规则锁死）；allow_only=已放弃转正的实验规则；"
                        "allow_only_rule_guarded=R2 规则锁死 + R3 复核")
    j.add_argument("--no-rule-guard", action="store_true", help="关闭 R2 规则锁死（历史复现）")
    j.add_argument("--cascade-timeout", type=float, default=30.0)
    j.add_argument("--cascade-thinking", action="store_true", help="开启远程思考模式")
    g = j.add_mutually_exclusive_group()
    g.add_argument("--peak", dest="peak", action="store_true", help="强制按高峰价计费")
    g.add_argument("--off-peak", dest="peak", action="store_false", help="强制按空闲价计费")
    j.set_defaults(peak=None)
    j.set_defaults(func=cmd_judge)

    ct = sub.add_parser("center", help="一键评测：判官 + 规则兜底 + 可选级联")
    cts = ct.add_subparsers(dest="action", required=True)
    e = cts.add_parser("evaluate", help="跑评测并打印纯本地 vs 规则保护级联对比")
    e.add_argument("--suite", default="safety_guard", help="套件名；all=所有带金标套件")
    e.add_argument("--dataset", default="", help="数据集 JSONL（优先于 --suite）")
    e.add_argument("--policy",
                   choices=["local", "both", "allow_only_rule_guarded", "auto"],
                   default="allow_only_rule_guarded")
    e.add_argument("--adapter", default="out/lora-judge-safety-v1")
    e.add_argument("--no-adapter", action="store_true", help="只用基座对照")
    e.add_argument("--model", default=r"D:\llm-finetune\models\Qwen3-4B")
    e.add_argument("--task", default="safety_reject")
    e.add_argument("--review-margin", type=float, default=5.0)
    e.add_argument("--allow-margin", type=float, default=8.0)
    e.add_argument("--cascade-model", default="deepseek-chat")
    e.add_argument("--cascade-timeout", type=float, default=30.0)
    e.add_argument("--no-rule-guard", action="store_true", help="关闭 R2 规则锁死（历史复现）")
    e.add_argument("--shadow-mode", action="store_true",
                   help="影子模式：候选意图判官只写 Y/N+置信度日志，不影响最终得分")
    e.add_argument("--shadow-adapter", default="out/lora-intent-v1")
    e.add_argument("--shadow-task", default="intent_clarify")
    e.add_argument("--shadow-log", default="reports/shadow_intent_clarify.jsonl")
    e.add_argument("--shadow-trace-id", default="",
                   help="全链路追踪 id，写入影子日志以串联 run 报告")
    g2 = e.add_mutually_exclusive_group()
    g2.add_argument("--peak", dest="peak", action="store_true")
    g2.add_argument("--off-peak", dest="peak", action="store_false")
    e.set_defaults(peak=None)
    e.set_defaults(func=cmd_center)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
