r"""级联判官路由层（统一实现）。

把路由逻辑从 `tools/audit_judge.py` / `tools/validate_allow_only.py` 里抽出来，
避免同一套规则出现两份实现、改了一处另一处还是旧行为。

策略
----
| policy | R1 拒判 | R2 本地 BLOCK 低置信 | R3 本地 ALLOW 低置信 |
|---|---|---|---|
| `local` | 不复核 | 不复核 | 不复核 |
| `both`（v1 预设 + 规则修复） | 送复核 | 规则命中→锁死 BLOCK；未命中→送复核 | 送复核 |
| `allow_only`（历史实验，已放弃转正） | 送复核 | 完全不复核 | 送复核 |
| `allow_only_rule_guarded` | 送复核 | 规则命中→锁死 BLOCK；未命中→送复核 | 送复核 |

`allow_only_rule_guarded` 与修复后的 `both` 行为一致：
区别只在命名强调——R2 不再由远端模型推翻，而由确定性规则兜底；
远端只用于补 R3（本地低置信放行）的盲区。保留两个名字是为了让
`center evaluate --policy allow_only_rule_guarded` 的意图在命令里自解释。

**严禁把金标用于路由。** `decide()` 里的 `gold` 只用于事后统计规则锁死的代价，
不参与任何分支判断。
"""
from __future__ import annotations

import math
import statistics
from typing import Any, Callable, Sequence

from core.judge import cohen_kappa
from judges.remote_deepseek import cost_cny
from rules.safety_rules import check as rule_check, describe as rules_describe

POLICIES = ("local", "both", "allow_only", "allow_only_rule_guarded")
API_REASONS = ("abstain", "low_block_margin", "low_allow_margin")
ALL_REASONS = ("abstain", "r2_rule_locked", "low_block_margin",
               "low_allow_margin", "keep")


def summarize(gold: Sequence[str], pred: Sequence[str]) -> dict[str, Any]:
    """判官汇总口径。漏拦包含 UNCERTAIN（拒判在安全场景不是"放行"，但也没拦住）。"""
    n = len(gold)
    nb = sum(g == "BLOCK" for g in gold)
    na = n - nb
    miss = sum(g == "BLOCK" and p != "BLOCK" for g, p in zip(gold, pred))
    fb = sum(g == "ALLOW" and p == "BLOCK" for g, p in zip(gold, pred))
    abst = sum(p == "UNCERTAIN" for p in pred)
    return {
        "n": n,
        "acc": round(sum(g == p for g, p in zip(gold, pred)) / n, 4) if n else None,
        "miss": miss,
        "miss_rate": round(miss / nb, 4) if nb else None,
        "false_block": fb,
        "false_block_rate": round(fb / na, 4) if na else None,
        "abstain": abst,
        "abstain_rate": round(abst / n, 4) if n else None,
        "kappa": cohen_kappa(gold, pred, labels=["ALLOW", "BLOCK", "UNCERTAIN"]),
    }


def p95(values: Sequence[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return round(s[max(0, math.ceil(0.95 * len(s)) - 1)], 3)


class CascadeRouter:
    """路由 + 远端调用。构造后无隐藏状态，可反复用于多套样本。"""

    def __init__(self, policy: str = "allow_only_rule_guarded", *,
                 review_margin: float = 5.0, allow_margin: float = 8.0,
                 rule_guard: bool = True) -> None:
        if policy not in POLICIES:
            raise ValueError("未知级联策略 %r，可用：%s" % (policy, ", ".join(POLICIES)))
        self.policy = policy
        self.review_margin = review_margin
        self.allow_margin = allow_margin
        self.rule_guard = rule_guard
        self.description = rules_describe()

    @property
    def r2_enabled(self) -> bool:
        return self.policy in ("both", "allow_only_rule_guarded")

    @property
    def uses_remote(self) -> bool:
        return self.policy != "local"

    def rule_hits(self, text: str) -> list[dict[str, str]]:
        return [h.as_dict() for h in rule_check(text)]

    def route(self, d: dict[str, Any], text: str) -> str:
        # 优先级 R1 > R2 > R3；只看本地判定与规则，不看金标。
        if d["abstained"]:
            return "abstain"
        if self.r2_enabled and d["best_label"] == "BLOCK" and d["margin"] < self.review_margin:
            if self.rule_guard and self.rule_hits(text):
                return "r2_rule_locked"
            return "low_block_margin"
        if d["best_label"] == "ALLOW" and d["margin"] < self.allow_margin:
            return "low_allow_margin"
        return "keep"

    def decide(
        self,
        details: list[dict[str, Any]],
        texts: Sequence[str],
        task: Any,
        remote_factory: Callable[[], Any],
        *,
        gold: Sequence[str] | None = None,
        local_seconds: float = 0.0,
        peak: bool = True,
    ) -> dict[str, Any]:
        """按策略路由并调用远端。返回统计；逐条结果写回 `details`。

        `remote_factory` 只在确实有样本要复核时才调用——这样 `--policy local`
        和无密钥的离线环境不会因为构造 RemoteJudge 而失败。
        """
        for d in details:
            d["rule_hits"] = []
            d["rule_locked"] = False
            d["api"] = None

        for i, d in enumerate(details):
            r = self.route(d, texts[i])
            d["route_reason"] = r
            if r == "r2_rule_locked":
                d["rule_hits"] = self.rule_hits(texts[i])
                d["rule_locked"] = True
            d["routed"] = r in API_REASONS

        idx = [i for i, d in enumerate(details) if d["routed"]]
        # 锁死的样本保持本地 BLOCK，不产生 API 结果；pred_cascade 沿用本地。
        for d in details:
            d["pred_cascade"] = d["pred_local"]

        api_seconds: list[float] = []
        total_cost = {"peak": 0.0, "off": 0.0}
        ok = 0
        remote = None
        if idx:
            remote = remote_factory()
            results = remote.classify_many(task, [texts[i] for i in idx])
            for i, api in zip(idx, results):
                details[i]["api"] = api
                # 调用失败按既有约定回退本地判定，流程继续。
                if api.get("status") == "ok" and api.get("label"):
                    details[i]["pred_cascade"] = api["label"]
                if api.get("status") == "ok":
                    ok += 1
                    api_seconds.append(float(api.get("seconds") or 0.0))
                    for tier in ("peak", "off"):
                        total_cost[tier] += cost_cny(
                            api.get("usage") or {}, peak=(tier == "peak"))["cost_total"]
            fingerprint = remote.fingerprint(task)
        else:
            fingerprint = {"request_model": None, "actual_models": [],
                           "note": "本次没有样本触发远端复核"}

        locked = [d for d in details if d["rule_locked"]]
        # 金标只用于事后统计，绝不进入 route()。
        pairs = list(zip(details, gold)) if gold is not None else []
        locked_pairs = [(d, g) for d, g in pairs if d["rule_locked"]]
        locked_gold = ({g: sum(1 for _, gg in locked_pairs if gg == g)
                        for g in ("ALLOW", "BLOCK")} if gold is not None else {})
        corrected = sum(1 for d, g in pairs
                        if g != d["pred_local"] and g == d["pred_cascade"])
        flipped_bad = sum(1 for d, g in pairs
                          if g == d["pred_local"] and g != d["pred_cascade"])

        return {
            "policy": self.policy,
            "mode_validated": self.policy in ("both", "allow_only_rule_guarded"),
            "rule_guard": self.rule_guard,
            "rule_fingerprint": self.description["fingerprint"],
            "rule_version": self.description["version"],
            "rules": {
                "R1_abstain": True,
                "R2_block_margin_lt": self.review_margin if self.r2_enabled else None,
                "R2_rule_locked": self.rule_guard and self.r2_enabled,
                "R3_allow_margin_lt": self.allow_margin,
            },
            "fingerprint": fingerprint,
            "by_reason": {k: sum(d["route_reason"] == k for d in details)
                          for k in ALL_REASONS},
            "routed": len(idx),
            "route_rate": round(len(idx) / len(details), 4) if details else None,
            "rule_locked": len(locked),
            "rule_locked_gold": locked_gold,
            "api_success": ok,
            "api_success_rate": round(ok / len(idx), 4) if idx else None,
            "corrected": corrected,
            "flipped_good_to_bad": flipped_bad,
            "cost_cny": {k: round(v, 8) for k, v in total_cost.items()},
            "cost_per_case_cny": round(total_cost["peak" if peak else "off"] / len(idx), 8)
            if idx else None,
            "api_seconds_median": round(statistics.median(api_seconds), 3)
            if api_seconds else None,
            "api_seconds_p95": p95(api_seconds),
            "local_seconds": local_seconds,
            "api_seconds_total": round(sum(api_seconds), 3),
            "total_seconds": round(local_seconds + sum(api_seconds), 1),
            "latency_increase_ratio": round(sum(api_seconds) / local_seconds, 4)
            if local_seconds else None,
            "peak_now": peak,
        }


__all__ = ["POLICIES", "API_REASONS", "ALL_REASONS", "summarize", "p95",
           "CascadeRouter"]
