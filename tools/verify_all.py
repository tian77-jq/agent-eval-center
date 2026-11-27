"""评测中心一键自检（宿主机版，不依赖 Docker）。

覆盖：
  1. py_compile 关键模块（含 API 层）
  2. cli.py doctor
  3. cli.py data verify
  4. tools/verify_shadow_mode.py（影子模式非侵入）
  5. 四个能力套件真实跑批（medical_vision / travel_planning / rag / researchos）
  6. 看板数据重建
  7. tools/verify_api.py（HTTP API 冒烟；缺 fastapi 时记为 SKIP，不算失败）

设计说明：
  - 只调用已有 CLI 与脚本，不重复实现判分逻辑；
  - 任一环节非零退出即 FAIL，最后打印一张汇总表；
  - 不修改任何门槛、判据或数据。

用法：python tools/verify_all.py [--skip-suites]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

CENTER = Path(__file__).resolve().parents[1]
PY = sys.executable

SUITES = [
    ("medical_vision_route", "medical_vision", 12),
    ("travel_planning_route", "helan_planner", 6),
    ("rag_pipeline_deterministic", "rag_knowledge", 12),
    ("researchos_governance", "researchos", 12),
]


def _run(cmd: list[str], label: str) -> dict:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(CENTER), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    el = time.perf_counter() - t0
    out = (proc.stdout or "") + (proc.stderr or "")
    tail = out.strip().splitlines()
    skipped = "[SKIP]" in out
    return {
        "label": label,
        "ok": proc.returncode == 0 and not skipped,
        "skipped": skipped and proc.returncode == 0,
        "seconds": round(el, 1),
        "tail": tail[-1] if tail else "",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-suites", action="store_true", help="只跑静态检查与环境核验")
    args = ap.parse_args(argv)

    files = [
        "cli.py", "core/contracts.py", "core/runner.py", "core/suite.py",
        "judges/local_qwen.py", "judges/shadow.py", "judges/cascade.py",
        "tools/center_evaluate.py", "tools/verify_shadow_mode.py",
        "tools/build_dashboard_data.py", "tools/verify_api.py",
        "api/__init__.py", "api/jobs.py", "api/server.py",
        "adapters/researchos/adapter.py", "adapters/researchos_runner.py",
        "adapters/rag_knowledge/adapter.py", "adapters/aikb_runner.py",
        "adapters/medical_vision/adapter.py", "adapters/helan_planner/adapter.py",
    ]
    results = [_run([PY, "-m", "py_compile", *files], "py_compile")]
    results.append(_run([PY, "cli.py", "doctor"], "cli.py doctor"))
    results.append(_run([PY, "cli.py", "data", "verify"], "cli.py data verify"))
    results.append(_run([PY, "tools/verify_shadow_mode.py"], "shadow 非侵入验证"))

    if not args.skip_suites:
        for suite, adapter, n in SUITES:
            results.append(_run(
                [PY, "cli.py", "run", "--suite", suite, "--adapter", adapter, "--no-save"],
                "suite %s (%d例)" % (suite, n),
            ))

    results.append(_run([PY, "tools/build_dashboard_data.py"], "看板数据重建"))
    results.append(_run([PY, "tools/verify_api.py"], "HTTP API 冒烟"))

    print("=" * 74)
    print("%-38s %-6s %8s  %s" % ("检查项", "结果", "耗时(s)", "末行输出"))
    print("-" * 74)
    failed = skipped = 0
    for r in results:
        if r["skipped"]:
            skipped += 1
            flag = "SKIP"
        elif not r["ok"]:
            failed += 1
            flag = "FAIL"
        else:
            flag = "PASS"
        print("%-38s %-6s %8s  %s" % (
            r["label"], flag, r["seconds"], r["tail"][:60]))
    print("=" * 74)
    print("%d/%d 通过%s" % (
        len(results) - failed - skipped, len(results),
        "（%d 项跳过：缺可选依赖）" % skipped if skipped else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
