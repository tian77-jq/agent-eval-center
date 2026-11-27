"""HTTP API 冒烟自检（独立可跑，供 tools/verify_all.py 调用）。

做法：起一个真实 uvicorn 子进程（随机空闲端口）→ 逐个请求关键端点 →
断言 JSON 结构与安全边界 → 关掉子进程。不依赖 httpx / TestClient，
只用标准库 urllib，所以只要有 fastapi+uvicorn 就能验。

缺依赖时打印 `[SKIP]` 并以 0 退出（由上层区分「跳过」与「通过」）。

用法：python tools/verify_api.py [--port 8779]
"""
from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

CENTER = Path(__file__).resolve().parents[1]
PY = sys.executable


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _get(base: str, path: str, token: str | None = None, timeout: float = 20.0):
    req = urllib.request.Request(base + path)
    if token:
        req.add_header("X-API-Token", token)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read()
        try:
            return e.code, json.loads(body)
        except Exception:  # noqa: BLE001
            return e.code, {"raw": body[:120].decode("utf-8", "replace")}


def _wait_ready(base: str, proc: subprocess.Popen, deadline_s: float = 30.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(base + "/api", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:  # noqa: BLE001
            time.sleep(0.4)
    return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=0, help="0 = 随机空闲端口")
    args = ap.parse_args(argv)

    try:
        import fastapi  # noqa: F401
    except ModuleNotFoundError:
        print("[SKIP] fastapi 未安装，跳过 HTTP API 冒烟"
              "（安装：python -m pip install -r requirements-api.txt）")
        return 0

    port = args.port or _free_port()
    base = "http://127.0.0.1:%d" % port
    proc = subprocess.Popen(
        [PY, "cli.py", "serve", "--port", str(port), "--log-level", "warning"],
        cwd=str(CENTER), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )

    checks: list[tuple[str, bool, str]] = []
    try:
        if not _wait_ready(base, proc):
            out = ""
            if proc.poll() is not None and proc.stdout:
                out = proc.stdout.read()[-500:]
            print("[FAIL] 服务未就绪；子进程输出尾部：\n%s" % out)
            return 1

        # --- 只读端点 ---------------------------------------------------
        code, d = _get(base, "/health")
        checks.append(("GET /health", code == 200 and d.get("status") == "ok",
                       "status=%s suites=%s adapters=%s" % (
                           d.get("status"),
                           (d.get("checks") or {}).get("suites", {}).get("n"),
                           (d.get("checks") or {}).get("adapters", {}).get("n"))))

        code, d = _get(base, "/api")
        checks.append(("GET /api", code == 200 and d.get("service") == "evalcenter-api",
                       "%s v%s" % (d.get("service"), d.get("version"))))

        code, d = _get(base, "/api/datasets")
        checks.append(("GET /api/datasets", code == 200 and d.get("n", 0) > 0,
                       "n=%s records=%s" % (d.get("n"), d.get("total_records"))))

        code, d = _get(base, "/api/suites")
        checks.append(("GET /api/suites", code == 200 and d.get("n", 0) > 0, "n=%s" % d.get("n")))

        code, d = _get(base, "/api/adapters")
        checks.append(("GET /api/adapters", code == 200 and d.get("n", 0) > 0, "n=%s" % d.get("n")))

        code, d = _get(base, "/api/runs?limit=1")
        checks.append(("GET /api/runs", code == 200 and isinstance(d.get("runs"), list),
                       "latest=%s" % ((d.get("runs") or [{}])[0].get("status"))))

        code, d = _get(base, "/api/shadow?tail=0")
        logs = d.get("logs") or []
        no_acc = all(x.get("accuracy") is None for x in logs)
        checks.append(("GET /api/shadow", code == 200 and no_acc,
                       "logs=%d accuracy 全为 null=%s" % (len(logs), no_acc)))

        code, d = _get(base, "/api/gates")
        checks.append(("GET /api/gates", code == 200, "n=%s" % d.get("n")))

        code, d = _get(base, "/api/overview")
        checks.append(("GET /api/overview", code == 200 and "datasets" in d,
                       "cached=%s datasets=%s" % (d.get("_cached"), len(d.get("datasets") or []))))

        # --- 静态挂载（前端同源）-----------------------------------------
        try:
            with urllib.request.urlopen(base + "/", timeout=10) as r:
                html = r.read().decode("utf-8", "replace")
            checks.append(("GET / (前端挂载)", "评测平台中心" in html, "index.html %d bytes" % len(html)))
        except Exception as exc:  # noqa: BLE001
            checks.append(("GET / (前端挂载)", False, str(exc)[:60]))

        # --- 安全边界 ---------------------------------------------------
        code, _ = _get(base, "/api/reports/..%2Fdata%2Fregistry.json")
        checks.append(("路径穿越被拦", code in (400, 404), "HTTP %d" % code))

        code, _ = _get(base, "/api/reports/D%3A%5Cdata")
        checks.append(("绝对路径被拦", code == 400, "HTTP %d" % code))

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()

    failed = [c for c in checks if not c[1]]
    print("=" * 74)
    print("%-26s %-6s %s" % ("API 检查项", "结果", "摘要"))
    print("-" * 74)
    for label, ok, note in checks:
        print("%-26s %-6s %s" % (label, "PASS" if ok else "FAIL", note[:62]))
    print("=" * 74)
    print("%d/%d 通过（port=%d）" % (len(checks) - len(failed), len(checks), port))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
