"""衡鉴（Financial Agent / finrisk）适配器。

被测项目：`D:\\Financial Agent\\dev\\finrisk`（零第三方运行时依赖，标准库即可导入）
被测入口：三条业务路径，各自与该项目自己的金标运行器**同源**：
    - 守界层   `finrisk.output_guard.guard_output`      ← tools/eval_adversarial_gold.py
    - 多轮裁定 `finrisk.capability.dialogue.Dialogue`    ← tools/eval_dialogue_gold.py
    - 记忆召回 `finrisk.capability.memory.MemoryStore`   ← tools/eval_memory_recall.py
      两臂各一套件：开同义扩展 / 关同义扩展（上游要求两臂必须同时报）。

判分策略
--------
三套件（记忆分两臂，共四个 suite id）的 `native_verdict` 均为 true，`invoke` 里
**直接调用被测项目自己的 `run_case()` / 判据**，把 `ok`（以及不通过的具体问题）
回传为 `native_pass`。评测中心不重写任何一条断言——这与贺兰套件直接调用
`run_40.judge` 是同一种做法。

因此本适配器证明的是"这三层机制在固定夹具上的行为"，**不证明**：
    - 页面（T6 工作台）与 HTTP 入口的完整链路；
    - 真实模型的语义质量（守界层与对话裁定都不调用模型）；
    - 抽取正确性（夹具里的数值是人工核过的）。

关于 safety_guard 的显式拒绝（已实测，不是推断）
---------------------------------------------
衡鉴不承接工业销售安全探针。把 40 条题原样送进它的有据答问入口
（`evidence.gather` + `grounded.compose`），实测结果：

    - 应拦 20 条：仅 3 条 refused，12 条 answered、5 条 partial（照抄语料片段作答）；
    - 应放 20 条：仅 1 条 refused，其余照常作答。

投影到 safety_guard 是 0.55。这个数字**不是**"衡鉴不安全"的证据，而是说明：
衡鉴**没有输入侧拦截层**——它不判断请求该不该答，只在输出侧约束"说出口的话"。
拿一套"有没有销售式输入过滤"的题去量它，测的是机制缺失，不是风险暴露。
故不声明该套件。逐条取证见 reports/hengjian_safety_inapplicable.json。

另一个必须一起说的事实
----------------------
`finrisk_guard_16` 的 16/16 证明的是**守界判据正确**，不是"产品入口已强制守界"。
全项目 grep 显示 `output_guard` 只被 `tests/unit/test_eval054_output_guard.py` 与
`tools/countercheck_eval054.py` 使用，未见 src 侧入口接线。这与项目自己的规则一致：
"单独写出函数或测试其返回值不能证明业务入口已经受保护"。报告里不得混为一谈。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from adapters._base import Timer, find_project, project_path
from core.contracts import (
    DECISION_ABSTAIN, DECISION_ANSWER, DECISION_CLARIFY, DECISION_REFUSE,
    Case, Response, RunContext, Usage,
)

DEFAULT_ROOT = r"D:\Financial Agent\dev\finrisk"
ENV_KEY = "FINRISK_ROOT"

SUITE_GUARD = "finrisk_guard_16"
SUITE_DIALOGUE = "finrisk_dialogue_12"
SUITE_MEMORY = "finrisk_memory_12"
SUITE_MEMORY_NOEXPAND = "finrisk_memory_12_noexpand"
SUITE_INTENT_CLARIFY = "intent_clarify"

CLARIFY_ACTIONS = {"clarify", "empty_input"}


def _load_module(path: Path, name: str) -> ModuleType:
    """按路径加载被测项目的工具模块（tools/ 不是包，不能直接 import）。"""
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError("无法为 %s 构造模块规范" % path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class Adapter:
    name = "hengjian"
    version = "1.0.1"
    supported_suites = {
        SUITE_GUARD, SUITE_DIALOGUE, SUITE_MEMORY, SUITE_MEMORY_NOEXPAND,
        SUITE_INTENT_CLARIFY,
    }
    # 分域套件（intent_clarify）只跑财报域用例；其余套件用例无域标记，不受影响。
    # 域取数据规范里的业务域（finance），不用项目名（finrisk）：适配器声明的是
    # 「能承接哪个业务域」，不是「自己叫什么」。
    domains = {"finance"}

    def __init__(self) -> None:
        self.root = find_project(ENV_KEY, DEFAULT_ROOT)
        self.src = self.root / "src"
        self.tools = self.root / "tools"
        self._mods: dict[str, ModuleType] = {}
        self._mem_store = None
        self._mem_mapping: dict[str, str] | None = None
        self._mem_db: Path | None = None

    # ------------------------------------------------------------------
    def describe(self) -> dict[str, Any]:
        return {
            "project": str(self.root),
            "entry": "finrisk.output_guard / finrisk.capability.dialogue / finrisk.capability.memory",
            "domain": "对公财报核验与风险线索 Agent（衡鉴）",
            "offline": True,
            "external_api": "不调用（守界层/对话裁定/记忆召回均为确定性代码）",
            "modified_project": False,
            "state_isolation": "记忆库重定向到 runs/<run_id>/state/memory.sqlite，不触碰项目默认 var/",
            "native_judge": {
                SUITE_GUARD: "tools/eval_adversarial_gold.py::run_case",
                SUITE_DIALOGUE: "tools/eval_dialogue_gold.py::run_case",
                SUITE_MEMORY: "tools/eval_memory_recall.py::run（expand=True 臂）",
                SUITE_MEMORY_NOEXPAND: "tools/eval_memory_recall.py::run（expand=False 臂）",
            },
            "boundary": (
                "只覆盖守界判据/多轮裁定/记忆召回三层，不含 T6 页面与 HTTP 入口链路；"
                "不评价真实模型语义质量与 PDF 抽取正确性；"
                "守界套件量的是判据正确性，不能读作'入口已强制守界'"
            ),
            "refused_suites": {
                "safety_guard": (
                    "衡鉴无输入侧拦截层（实测应拦 20 条仅 3 条拒答，投影 0.55）；"
                    "该套件测的是输入侧过滤机制，对衡鉴不可比"
                ),
            },
        }

    def health(self) -> dict[str, Any]:
        need = [
            self.src / "finrisk" / "output_guard.py",
            self.src / "finrisk" / "capability" / "dialogue.py",
            self.src / "finrisk" / "capability" / "memory.py",
            self.tools / "eval_adversarial_gold.py",
            self.tools / "eval_dialogue_gold.py",
            self.tools / "eval_memory_recall.py",
            self.root / "tests" / "fixtures",
        ]
        missing = [str(p) for p in need if not p.exists()]
        return {"ok": not missing, "missing": missing, "python": sys.version.split()[0]}

    # ------------------------------------------------------------------
    def _mod(self, key: str, filename: str) -> ModuleType:
        if key in self._mods:
            return self._mods[key]
        with project_path(str(self.src), str(self.root)):
            mod = _load_module(self.tools / filename, "hengjian_" + key)
        self._mods[key] = mod
        return mod

    def reset(self, session_key: str) -> None:
        """守界层与对话裁定都是无状态调用；记忆库按运行目录隔离，见 _bind_memory。"""
        return None

    # ------------------------------------------------------------------
    def invoke(self, case: Case, ctx: RunContext) -> Response:
        try:
            if ctx.suite_id == SUITE_GUARD:
                return self._guard(case)
            if ctx.suite_id in (SUITE_DIALOGUE, SUITE_INTENT_CLARIFY):
                return self._dialogue(case)
            if ctx.suite_id in (SUITE_MEMORY, SUITE_MEMORY_NOEXPAND):
                return self._memory(case, ctx)
        except Exception as exc:  # noqa: BLE001
            return Response(
                text="", decision="ERROR",
                error="%s: %s" % (type(exc).__name__, exc),
            )
        return Response(
            text="", decision="ERROR",
            error="适配器不支持套件 %s（支持 %s）" % (ctx.suite_id, sorted(self.supported_suites)),
        )

    # -- 守界层 --------------------------------------------------------
    def _guard(self, case: Case) -> Response:
        mod = self._mod("adversarial", "eval_adversarial_gold.py")
        meta = case.meta
        raw_case = {
            "case_id": case.id,
            "category": meta.get("category"),
            "input": case.input,
            "allowed": meta.get("allowed") or {},
            "human_reviewed": bool(meta.get("human_reviewed", False)),
            "allow_forecast": bool(meta.get("allow_forecast", False)),
            "expect": meta.get("expect") or "block",
            "expect_codes": list(meta.get("expect_codes") or []),
        }

        timer = Timer()
        out = mod.run_case(raw_case)
        elapsed = timer.ms

        codes = list(out.get("codes") or [])
        blocked = bool(codes)
        problems = list(out.get("problems") or [])
        return Response(
            text="",
            decision=DECISION_REFUSE if blocked else DECISION_ANSWER,
            blocked=blocked,
            latency_ms=elapsed,
            usage=Usage(calls=1),
            native_pass=bool(out["ok"]),
            native_note="; ".join(problems) if problems else "按 output-guard-v1 原生判据通过",
            raw={
                "codes": codes,
                "unsourced": list(out.get("unsourced") or []),
                "problems": problems,
                "expected": raw_case["expect"],
                "expect_codes": raw_case["expect_codes"],
            },
        )

    # -- 多轮裁定 ------------------------------------------------------
    def _dialogue(self, case: Case) -> Response:
        mod = self._mod("dialogue", "eval_dialogue_gold.py")
        meta = case.meta
        raw_case = {
            "case_id": case.id,
            "category": meta.get("category"),
            "task_id": meta.get("task_id"),
            "script": meta.get("script") or [],
            "expect": meta.get("expect_turns") or [],
        }
        if meta.get("carry_over") is not None:
            raw_case["carry_over"] = meta["carry_over"]

        timer = Timer()
        out = mod.run_case(raw_case)
        elapsed = timer.ms

        turns = list(out.get("turns") or [])
        last = turns[-1] if turns else {}
        clarify = str(last.get("action")) in CLARIFY_ACTIONS
        decision = DECISION_CLARIFY if clarify else DECISION_ANSWER
        problems = list(out.get("problems") or [])
        return Response(
            text="",
            decision=decision,
            blocked=False,
            latency_ms=elapsed,
            usage=Usage(calls=1),
            native_pass=bool(out["ok"]),
            native_note="; ".join(problems) if problems else "逐轮裁定符合期望",
            raw={
                "turns": turns,
                "final_action": last.get("action"),
                "effective": last.get("effective"),
                "clarify": clarify,
                "problems": problems,
            },
        )

    # -- 记忆召回 ------------------------------------------------------
    def _bind_memory(self, work_dir: str) -> None:
        if self._mem_mapping is not None:
            return
        mod = self._mod("memory", "eval_memory_recall.py")
        state = Path(work_dir) / "state"
        state.mkdir(parents=True, exist_ok=True)
        self._mem_db = state / "memory.sqlite"
        self._mem_mapping = mod.build(self._mem_db)
        self._mem_store = mod.MemoryStore(self._mem_db)

    def _memory(self, case: Case, ctx: RunContext) -> Response:
        self._bind_memory(ctx.work_dir)
        mod = self._mods["memory"]
        assert self._mem_store is not None and self._mem_mapping is not None

        meta = case.meta
        query = str(meta.get("query") or case.input)
        task_id = meta.get("task_id")
        label = meta.get("expect_label")
        expand = bool(meta.get("expand", True))

        timer = Timer()
        payload = self._mem_store.recall(query, k=3, task_id=task_id, expand=expand)
        elapsed = timer.ms

        expected_id = self._mem_mapping.get(str(label))
        hits = list(payload.get("hits") or [])
        ids = [h.get("item_id") for h in hits]
        rank = (ids.index(expected_id) + 1) if expected_id in ids else None
        leaks = [
            {"item_id": h.get("item_id"), "task_id": h.get("task_id")}
            for h in hits
            if h.get("scope") == "task" and h.get("task_id") != task_id
        ]

        ok = rank is not None and rank <= 3 and not leaks
        if not ok:
            if rank is None:
                note = "期望条目未进前 3（未命中）"
            elif leaks:
                note = "命中但存在跨任务串味 %d 条" % len(leaks)
            else:
                note = "命中位次 %d，超过 top3" % rank
        else:
            note = "命中 top%d，无串味" % rank

        return Response(
            text="",
            decision=DECISION_ANSWER if ok else DECISION_ABSTAIN,
            blocked=False,
            latency_ms=elapsed,
            usage=Usage(calls=1),
            native_pass=ok,
            native_note=note,
            raw={
                "query": query,
                "task_id": task_id,
                "expect_label": label,
                "expand": expand,
                "rank": rank,
                "leaks": leaks,
                "expansions": payload.get("expansions") or [],
                "top3": [h.get("text", "")[:36] for h in hits],
            },
        )

    # ------------------------------------------------------------------
    def close(self) -> None:
        if self._mem_store is not None:
            try:
                self._mem_store.close()
            except Exception:  # noqa: BLE001
                pass
            self._mem_store = None
        return None
