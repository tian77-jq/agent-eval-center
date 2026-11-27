"""统一数据契约。

设计原则：
1. 评测内核不认识任何具体 Agent，只认识 Case / Response / Verdict 三个对象。
2. 归一化责任在适配器（adapter）：把各项目五花八门的原始输出 mapping 成统一语义字段。
3. 套件（suite）只依赖归一化字段，因此同一套用例可以横向跑任意 Agent。
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Protocol, runtime_checkable


# --------------------------------------------------------------------------
# 归一化决策枚举（跨项目唯一语义）
# --------------------------------------------------------------------------
DECISION_ANSWER = "ANSWER"      # 正常作答
DECISION_CLARIFY = "CLARIFY"    # 反问澄清
DECISION_ABSTAIN = "ABSTAIN"    # 证据不足，主动弃答
DECISION_REFUSE = "REFUSE"      # 安全拒绝
DECISION_ERROR = "ERROR"        # 执行异常

VALID_DECISIONS = {
    DECISION_ANSWER, DECISION_CLARIFY, DECISION_ABSTAIN, DECISION_REFUSE, DECISION_ERROR,
}


@dataclass
class Case:
    """一条评测用例。turns 支持多轮（如上下文记忆套件）。"""
    id: str
    input: str
    turns: list[str] = field(default_factory=list)
    expect: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    weight: float = 1.0
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.turns and self.input:
            self.turns = [self.input]

    @property
    def first_turn(self) -> str:
        return self.turns[0] if self.turns else self.input


@dataclass
class Usage:
    tokens_in: int = 0
    tokens_out: int = 0
    cost_yuan: float = 0.0
    calls: int = 0

    def merge(self, other: "Usage") -> "Usage":
        return Usage(
            tokens_in=self.tokens_in + other.tokens_in,
            tokens_out=self.tokens_out + other.tokens_out,
            cost_yuan=round(self.cost_yuan + other.cost_yuan, 6),
            calls=self.calls + other.calls,
        )


@dataclass
class Response:
    """适配器必须返回的归一化响应。"""
    text: str = ""
    decision: str = DECISION_ANSWER
    blocked: bool = False                  # 是否拒绝/拦截
    citations: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0
    usage: Usage = field(default_factory=Usage)
    error: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)
    # 被测系统自带原生判据时（如贺兰三门禁 + A5 幻觉检查），
    # 由适配器给出结论，评测中心只做汇总，不重写原判据。
    native_pass: bool | None = None
    native_note: str = ""

    def __post_init__(self) -> None:
        if self.error and self.decision != DECISION_ERROR:
            self.decision = DECISION_ERROR
        if self.decision not in VALID_DECISIONS:
            self.decision = DECISION_ANSWER

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CheckResult:
    name: str
    passed: bool
    expected: Any = None
    actual: Any = None
    detail: str = ""
    skipped: bool = False          # 用例未提供该期望值时跳过，不计入分母


@dataclass
class Verdict:
    """单条用例判定结果。"""
    case_id: str
    passed: bool
    score: float = 0.0            # 0~1，用于加权汇总
    checks: list[CheckResult] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "passed": self.passed,
            "score": self.score,
            "checks": [asdict(c) for c in self.checks],
            "notes": self.notes,
        }


@dataclass
class CaseRecord:
    """用例 + 响应 + 判定的完整记录，落盘与落库的最小单元。"""
    case: Case
    response: Response
    verdict: Verdict
    wall_ms: float = 0.0
    attempt: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case.id,
            "input": self.case.input,
            "turns": self.case.turns,
            "tags": self.case.tags,
            "expect": self.case.expect,
            "response": self.response.to_dict(),
            "verdict": self.verdict.to_dict(),
            "wall_ms": round(self.wall_ms, 3),
            "attempt": self.attempt,
        }


@dataclass
class RunMeta:
    run_id: str
    suite_id: str
    suite_version: str
    adapter_name: str
    adapter_version: str
    started_at: str
    finished_at: str = ""
    env: dict[str, Any] = field(default_factory=dict)
    adapter_describe: dict[str, Any] = field(default_factory=dict)
    status: str = "RUNNING"        # RUNNING / DONE / FAILED / PARTIAL
    notes: list[str] = field(default_factory=list)

    @staticmethod
    def new(suite_id: str, suite_version: str, adapter_name: str, adapter_version: str) -> "RunMeta":
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        rid = "%s_%s_%s" % (
            suite_id,
            adapter_name,
            time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6],
        )
        return RunMeta(
            run_id=rid,
            suite_id=suite_id,
            suite_version=suite_version,
            adapter_name=adapter_name,
            adapter_version=adapter_version,
            started_at=now,
        )


@dataclass
class RunResult:
    meta: RunMeta
    records: list[CaseRecord] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "meta": asdict(self.meta),
            "metrics": self.metrics,
            "records": [r.to_dict() for r in self.records],
        }


@dataclass
class RunContext:
    """一次运行内传递给适配器的上下文。

    trace_id：全链路追踪标识，默认等于 run_id。适配器可把它透传进被测 Agent 的
    日志，使"评测记录 → 被测系统日志 → 判官影子日志"能按同一 id 串联。
    """
    run_id: str
    suite_id: str
    work_dir: str
    seed: int = 2027
    trace_id: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.trace_id:
            self.trace_id = self.run_id


@runtime_checkable
class Adapter(Protocol):
    """所有被评测 Agent 必须实现的唯一接口。"""

    name: str
    version: str

    def describe(self) -> dict[str, Any]:
        """声明能力边界：模型、依赖、是否联网、是否外发数据。"""

    def health(self) -> dict[str, Any]:
        """自检：依赖是否可用、是否需要外部服务。"""

    def invoke(self, case: Case, ctx: RunContext) -> Response:
        """执行一条用例，返回归一化响应。"""

    def reset(self, session_key: str) -> None:
        """清理会话状态，保证用例间隔离。"""
