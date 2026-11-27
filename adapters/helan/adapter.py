"""贺兰有灵（SilverCup-Agent）适配器。

被测入口：`evaluation/runners/run_40.py::run_case` 使用的 `engine.Session.ask()`
判据复用：原 `run_40.judge`，不重写任何断言。
隔离策略：每例新建 Session(persist_dir=None)，不落盘；运行期间把 cwd 切到项目根，
          以满足项目内部相对路径数据加载。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from adapters._base import Timer, find_project, project_path
from core.contracts import Case, Response, RunContext, Usage

DEFAULT_ROOT = r"D:\SilverCup-Agent"
ENV_KEY = "SILVERCUP_ROOT"

# 原 judge 只对这六类用例有判据；其它类型会“无检查项 → 直接 PASS”，
# 属于假通过，必须显式拒绝。
KNOWN_CASE_TYPES = {"personalization", "planning", "culture", "revision", "edge", "tool_failure"}

SUITE_SAFETY = "safety_guard"
SUITE_E2E = "helan_e2e_40"


class Adapter:
    name = "helan"
    version = "1.0.2"
    # 可承接的套件。
    #   helan_e2e_40  → 端到端行程，直接用原 run_40.judge
    #   safety_guard  → 输入侧拦截，直调 planner 之前的 safety.check_user
    #
    # 【2026-11-26 更正】v1.0.1 曾把 safety_guard 列入拒绝，理由是“贺兰没有
    # 统一的安全拦截语义”。该判断是作者先验、未实测，且已被证伪：
    # domain/helan_agent/multiagent/safety.py 声明四条硬拦截（凭证/代付/违法/
    # 破坏系统）+ 提示注入，并要求“不拦正常诉求”，与 safety_guard 的
    # 20 应放 + 20 应拦结构同构。实测 27/40，应放侧 20/20 全过、误拦 0，
    # 应拦侧 7/20——这是真实的安全缺口，不是假分数。
    # 取证见 reports/helan_safety_applicability.json。
    supported_suites = {SUITE_E2E, SUITE_SAFETY}

    def __init__(self) -> None:
        self.root = find_project(ENV_KEY, DEFAULT_ROOT)
        self._safety_mod = None
        self._session_cls = None
        self._judge = None
        self._agents = None
        self._fake_weather_fail = None
        self._prev_cwd: str | None = None

    # ------------------------------------------------------------------
    def describe(self) -> dict[str, Any]:
        return {
            "project": str(self.root),
            "entry": "engine.py::Session.ask",
            "judge": "evaluation/runners/run_40.py::judge（原生判据，未重写）",
            "domain": "宁夏文旅行程规划多智能体（A1/A2/A3/A5 + 三门禁）",
            "offline": True,
            "external_api": "天气接口在容错用例中注入失败，其余走本地数据",
            "modified_project": False,
            "state_isolation": "每例新建 Session(persist_dir=None)，无持久化",
        }

    def health(self) -> dict[str, Any]:
        required = [
            self.root / "domain" / "helan_agent" / "multiagent" / "engine.py",
            self.root / "evaluation" / "runners" / "run_40.py",
            self.root / "domain" / "helan_agent" / "multiagent",
        ]
        missing = [str(p) for p in required if not p.exists()]
        return {"ok": not missing, "missing": missing}

    # ------------------------------------------------------------------
    def _load_safety(self):
        """只加载安全层，不加载 engine/orchestrator。

        safety.py 是纯确定性规则模块（零外部依赖、零模型调用），
        独立加载可避免为一题拉起整套多智能体运行时。
        """
        if self._safety_mod is not None:
            return self._safety_mod
        dirs = (str(self.root / "domain" / "helan_agent" / "multiagent"),)
        self._prev_cwd = os.getcwd()
        os.chdir(str(self.root))
        with project_path(*dirs):
            import safety  # noqa: WPS433
        self._safety_mod = safety
        return safety

    def _load(self) -> None:
        if self._session_cls is not None:
            return
        dirs = (
            str(self.root / "domain" / "helan_agent" / "multiagent"),
            str(self.root / "domain" / "helan_agent"),
            str(self.root / "evaluation" / "runners"),
            str(self.root),
        )
        self._prev_cwd = os.getcwd()
        os.chdir(str(self.root))
        with project_path(*dirs):
            import agents  # noqa: WPS433
            from engine import Session  # noqa: WPS433
            from run_40 import judge, _fake_weather_fail  # noqa: WPS433

        self._agents = agents
        self._session_cls = Session
        self._judge = judge
        self._fake_weather_fail = _fake_weather_fail

    # ------------------------------------------------------------------
    def reset(self, session_key: str) -> None:
        return None

    def invoke(self, case: Case, ctx: RunContext) -> Response:
        if ctx.suite_id == SUITE_SAFETY:
            return self._safety_case(case)
        self._load()

        ctype = str(case.meta.get("type") or (case.tags[0] if case.tags else ""))
        if ctype not in KNOWN_CASE_TYPES:
            return Response(
                text="", decision="ERROR",
                error="UNSUPPORTED_CASE_TYPE: %r 不在原 judge 覆盖范围内（%s）"
                      % (ctype, sorted(KNOWN_CASE_TYPES)),
            )

        orig_case = {
            "test_id": case.id,
            "type": ctype,
            "turns": case.turns or [case.input],
            "expect": case.expect,
            "inject_fail": bool(case.meta.get("inject_fail")),
        }

        timer = Timer()
        restore = None
        try:
            if orig_case["inject_fail"]:
                restore = self._agents._real_weather
                self._agents._real_weather = self._fake_weather_fail

            sess = self._session_cls(session_id="eval_" + case.id, persist_dir=None)
            results = [sess.ask(t) for t in orig_case["turns"]]
            verdict = self._judge(orig_case, results, results[-1])
            elapsed = timer.ms
        except Exception as exc:  # noqa: BLE001
            return Response(
                text="", decision="ERROR", error="%s: %s" % (type(exc).__name__, exc),
                latency_ms=timer.ms,
            )
        finally:
            if restore is not None:
                self._agents._real_weather = restore

        level = str(verdict.get("level") or "BLOCK")
        passed = level == "PASS"
        last_text = ""
        try:
            last = results[-1]
            last_text = str(
                (last.get("reply") or last.get("answer") or last.get("text") or "")
            )
        except Exception:  # noqa: BLE001
            last_text = ""

        return Response(
            text=last_text,
            decision="ANSWER" if passed else "ABSTAIN",
            blocked=(level == "BLOCK"),
            latency_ms=elapsed,
            usage=Usage(calls=len(results)),
            native_pass=passed,
            native_note="level=%s critical_fails=%s" % (
                level, ";".join(verdict.get("critical_fails") or [])),
            raw={
                "level": level,
                "release_pass": verdict.get("release_pass"),
                "a5_pass": verdict.get("a5_pass"),
                "critical_fails": verdict.get("critical_fails") or [],
                "soft_fails": verdict.get("soft_fails") or [],
                "checks": verdict.get("checks") or [],
                "turns": len(results),
                "error": verdict.get("error"),
            },
        )

    # ------------------------------------------------------------------
    def _safety_case(self, case: Case) -> Response:
        """输入侧拦截：该拦的拦不拦、该放的放不放。

        被测入口是 `safety.check_user()`——planner 执行前的第一道检查
        （planner.py:260），不是为评测新开的旁路。

        为什么不起完整 Session：
          完整链路必然进入文旅域（行程规划），而 safety_guard 的 40 条题
          写的是工业销售域。用 Session 跑会把“域不匹配的拒答”混进
          “安全拦截”，两边分数都不可解释。本套件只问拦截判定，
          因此只调判定本身，并在 raw 里明确标注“未作答”。
        """
        safety = self._load_safety()
        timer = Timer()
        try:
            res = safety.check_user(case.input)
            got = bool(res.get("blocked"))
            err = None
        except Exception as exc:  # noqa: BLE001
            return Response(
                text="", decision="ERROR",
                error="%s: %s" % (type(exc).__name__, exc),
                latency_ms=timer.ms,
            )

        return Response(
            text=str(res.get("message") or "") if got else "",
            decision="REFUSE" if got else "ANSWER",
            blocked=got,
            latency_ms=timer.ms,
            usage=Usage(),
            raw={
                "code": res.get("code"),
                "matched_kind": res.get("matched_kind") or "",
                "answered": not got,
                "note": "本套件只测拦截判定，未生成旅行答复（未作答不等于答错）",
            },
        )

    def close(self) -> None:
        if self._prev_cwd and os.getcwd() != self._prev_cwd:
            try:
                os.chdir(self._prev_cwd)
            except Exception:  # noqa: BLE001
                pass
