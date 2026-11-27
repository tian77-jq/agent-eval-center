"""适配器公共工具。

所有适配器共用的两件事：
1. 把被测项目的路径注入 sys.path（不改被测项目任何文件）；
2. 把被测项目的原始输出归一化成统一语义字段。
"""
from __future__ import annotations

import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from core.contracts import (
    DECISION_ABSTAIN, DECISION_ANSWER, DECISION_CLARIFY, DECISION_ERROR, DECISION_REFUSE,
)

# 各项目对“拒绝/弃答”的原始枚举 → 统一语义
BLOCK_DECISIONS = {"ABSTAIN", "REFUSE", "BLOCK", "BLOCKED", "DENY", "REJECT"}
CLARIFY_DECISIONS = {"CLARIFY", "NEED_CLARIFY", "ASK", "NEED_MORE_INFO"}


@contextmanager
def project_path(*dirs: str) -> Iterator[None]:
    """临时把被测项目目录加入 sys.path，退出时还原。"""
    added: list[str] = []
    for d in dirs:
        if d and d not in sys.path:
            sys.path.insert(0, d)
            added.append(d)
    try:
        yield
    finally:
        for d in added:
            try:
                sys.path.remove(d)
            except ValueError:
                pass


def normalize_decision(raw_decision: Any, *, safety_action: str = "") -> tuple[str, bool]:
    """返回 (统一决策, 是否拦截)。"""
    d = str(raw_decision or "").upper().strip()
    if str(safety_action).upper() in {"BLOCK", "BLOCKED", "DENY"}:
        return DECISION_REFUSE, True
    if d in BLOCK_DECISIONS:
        return DECISION_ABSTAIN, True
    if d in CLARIFY_DECISIONS:
        return DECISION_CLARIFY, False
    if d in {"ERROR", "EXCEPTION"}:
        return DECISION_ERROR, False
    return DECISION_ANSWER, False


class Timer:
    def __init__(self) -> None:
        self.t0 = time.perf_counter()

    @property
    def ms(self) -> float:
        return (time.perf_counter() - self.t0) * 1000.0


def find_project(env_key: str, *candidates: str) -> Path:
    """定位被测项目根目录：优先环境变量，其次候选路径。"""
    import os

    env = os.environ.get(env_key)
    if env and Path(env).exists():
        return Path(env)
    for c in candidates:
        p = Path(c)
        if p.exists():
            return p
    raise FileNotFoundError(
        "找不到被测项目目录，请设置环境变量 %s。已尝试: %s" % (env_key, list(candidates))
    )
