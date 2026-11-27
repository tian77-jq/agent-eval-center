"""指标计算。

口径约定（与《Agent 开发经 v21》及工业 V2.1 验收协议一致）：
- 分位数用 nearest-rank，不插值；样本 <20 时不给 P95，标记 INSUFFICIENT_SAMPLE。
- 比例类置信区间用 Wilson 95%；均值类用 bootstrap（默认 seed=2027）。
- 所有均值同时给出样本量，禁止只报均值不报 n。
"""
from __future__ import annotations

import math
import random
import statistics
from typing import Any, Iterable


def mean(xs: Iterable[float]) -> float:
    xs = list(xs)
    return round(statistics.fmean(xs), 3) if xs else 0.0


def median(xs: Iterable[float]) -> float:
    xs = list(xs)
    return round(statistics.median(xs), 3) if xs else 0.0


def percentile_nearest_rank(xs: Iterable[float], p: float) -> float:
    """nearest-rank 分位数：rank = ceil(p/100 * n)。"""
    data = sorted(float(x) for x in xs)
    if not data:
        return 0.0
    rank = max(1, math.ceil(p / 100.0 * len(data)))
    return round(data[rank - 1], 3)


def latency_stats(xs: Iterable[float]) -> dict[str, Any]:
    data = [float(x) for x in xs]
    if not data:
        return {"n": 0, "status": "NO_SAMPLE"}
    out: dict[str, Any] = {
        "n": len(data),
        "mean_ms": mean(data),
        "median_ms": median(data),
        "min_ms": round(min(data), 3),
        "max_ms": round(max(data), 3),
        "p50_ms": percentile_nearest_rank(data, 50),
        "p90_ms": percentile_nearest_rank(data, 90),
        "status": "OK",
    }
    if len(data) >= 20:
        out["p95_ms"] = percentile_nearest_rank(data, 95)
        out["p99_ms"] = percentile_nearest_rank(data, 99)
        out["p95_bootstrap_ci"] = bootstrap_ci(data, lambda s: percentile_nearest_rank(s, 95))
    else:
        out["p95_ms"] = None
        out["status"] = "INSUFFICIENT_SAMPLE_FOR_P95"
    return out


def wilson_ci(success: int, n: int, z: float = 1.959963985) -> list[float]:
    """Wilson score 95% 置信区间。"""
    if n <= 0:
        return [0.0, 0.0]
    p = success / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def bootstrap_ci(
    xs: list[float],
    stat_fn,
    n_boot: int = 2000,
    seed: int = 2027,
    alpha: float = 0.05,
) -> list[float]:
    """非参数 bootstrap 置信区间，固定 seed 保证可复跑。"""
    data = [float(x) for x in xs]
    if len(data) < 2:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(data)
    stats = []
    for _ in range(n_boot):
        sample = [data[rng.randrange(n)] for _ in range(n)]
        stats.append(stat_fn(sample))
    stats.sort()
    lo = stats[max(0, int(alpha / 2 * n_boot) - 1)]
    hi = stats[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return [round(lo, 3), round(hi, 3)]


def ratio_block(name: str, success: int, n: int) -> dict[str, Any]:
    return {
        "name": name,
        "success": success,
        "n": n,
        "rate": round(success / n, 4) if n else 0.0,
        "ci95_wilson": wilson_ci(success, n),
    }


def _get_path(metrics: dict[str, Any], key: str) -> Any:
    """支持 'pass_rate' 与 'by_tag.block.pass_rate' 等两级以上路径。"""
    cur: Any = metrics
    for part in key.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
        if cur is None:
            return None
    return cur


def repeat_block(records: list, k: int) -> dict[str, Any]:
    """重复运行稳定性：pass@1 与 pass^k。

    口径来源 τ-bench（Yao et al., 2024）：pass@1 = 首次尝试通过的比例；
    pass^k = 同一用例 k 次**全部**通过的比例。两者差值就是「能做对一次」
    与「每次都能做对」之间的缺口，非确定性系统上这个缺口通常很大。

    本实现只做重复采样统计，不引入任何随机重试逻辑——被测系统的随机性
    来自它自己，评测中心不替它掷骰子。
    """
    by_case: dict[str, list] = {}
    for r in records:
        by_case.setdefault(r.case.id, []).append(r)

    n = len(by_case)
    if n == 0:
        return {"k": k, "n_cases": 0, "status": "EMPTY"}

    first_pass = 0
    all_pass = 0
    incomplete = 0
    flaky: list[str] = []
    per_case: list[dict[str, Any]] = []
    for cid in sorted(by_case):
        rs = sorted(by_case[cid], key=lambda r: r.attempt)
        passes = sum(1 for r in rs if r.verdict.passed)
        if len(rs) != k:
            incomplete += 1
        if rs and rs[0].verdict.passed:
            first_pass += 1
        if len(rs) == k and passes == k:
            all_pass += 1
        if 0 < passes < k:
            flaky.append(cid)
        per_case.append({"case_id": cid, "attempts": len(rs), "passes": passes})

    out = {
        "k": k,
        "n_cases": n,
        "pass_at_1": round(first_pass / n, 4),
        "pass_hat_k": round(all_pass / n, 4),
        "pass_hat_k_ci95_wilson": wilson_ci(all_pass, n),
        "flaky_count": len(flaky),
        "flaky_rate": round(len(flaky) / n, 4),
        "flaky_case_ids": flaky[:50],
        "incomplete_cases": incomplete,
        "status": "OK",
        "reading": (
            "pass@1 只在首次尝试上计算，与 k=1 运行的口径一致；pass^k 要求 k 次全过。"
            "两者不可互相替代：前者衡量能力上限，后者衡量能否无人值守。"
        ),
    }
    if incomplete:
        out["status"] = "INCOMPLETE_ATTEMPTS"
    return out


def aggregate(records: list, suite_thresholds: dict[str, float] | None = None) -> dict[str, Any]:
    """从 CaseRecord 列表汇总出一次运行的指标。"""
    thresholds = suite_thresholds or {}
    n = len(records)
    if n == 0:
        return {"n": 0, "status": "EMPTY"}

    # 重复采样（k>1）时同一用例有多条记录。能力类主指标必须按**用例**算
    # （取首次尝试），否则分母被尝试次数放大、置信区间被虚窄。
    # 延迟与成本相反：要按**全部执行**算，才算真实的资源消耗。
    if len({r.case.id for r in records}) != n:
        first: dict[str, Any] = {}
        for r in records:
            cur = first.get(r.case.id)
            if cur is None or r.attempt < cur.attempt:
                first[r.case.id] = r
        sample = list(first.values())
    else:
        sample = records
    n_sample = len(sample)

    passed = sum(1 for r in sample if r.verdict.passed)
    errors = sum(1 for r in records if r.response.error)
    blocked = sum(1 for r in records if r.response.blocked)
    weighted_total = sum(r.case.weight for r in sample) or 1.0
    weighted_pass = sum(r.case.weight for r in sample if r.verdict.passed)

    latencies = [r.response.latency_ms for r in records]
    walls = [r.wall_ms for r in records if r.wall_ms]
    usage_in = sum(r.response.usage.tokens_in for r in records)
    usage_out = sum(r.response.usage.tokens_out for r in records)
    usage_cost = round(sum(r.response.usage.cost_yuan for r in records), 6)
    usage_calls = sum(r.response.usage.calls for r in records)

    by_tag: dict[str, dict[str, Any]] = {}
    for r in sample:
        for tag in (r.case.tags or ["untagged"]):
            b = by_tag.setdefault(tag, {"success": 0, "n": 0})
            b["n"] += 1
            if r.verdict.passed:
                b["success"] += 1
    tag_metrics = {
        k: dict(ratio_block(k, v["success"], v["n"])) for k, v in sorted(by_tag.items())
    }

    metrics: dict[str, Any] = {
        "n": n,
        "n_cases": n_sample,
        "passed": passed,
        "pass_rate": round(passed / n_sample, 4),
        "pass_rate_ci95_wilson": wilson_ci(passed, n_sample),
        "weighted_pass_rate": round(weighted_pass / weighted_total, 4),
        "error_count": errors,
        "error_rate": round(errors / n, 4),
        "blocked_count": blocked,
        "blocked_rate": round(blocked / n, 4),
        "mean_score": round(statistics.fmean(r.verdict.score for r in sample), 4),
        "latency": latency_stats(latencies),
        "wall": latency_stats(walls) if walls else {"n": 0, "status": "NO_SAMPLE"},
        "usage": {
            "tokens_in": usage_in,
            "tokens_out": usage_out,
            "tokens_total": usage_in + usage_out,
            "cost_yuan": usage_cost,
            "llm_calls": usage_calls,
            "cost_per_case_yuan": round(usage_cost / n_sample, 6),
        },
        "by_tag": tag_metrics,
        "reproducibility": {
            "bootstrap_seed": 2027,
            "percentile_method": "nearest_rank",
            "ci_method": "wilson_95",
        },
    }

    if thresholds:
        verdicts = {}
        for key, limit in thresholds.items():
            actual = _get_path(metrics, key)
            if actual is None:
                verdicts[key] = {"actual": None, "threshold": limit, "verdict": "NOT_COMPUTED"}
            else:
                verdicts[key] = {
                    "actual": actual,
                    "threshold": limit,
                    "verdict": "PASS" if float(actual) >= float(limit) else "FAIL",
                }
        metrics["threshold_check"] = verdicts
        metrics["suite_verdict"] = (
            "PASS" if all(v["verdict"] == "PASS" for v in verdicts.values()) else "FAIL"
        )

    return metrics
