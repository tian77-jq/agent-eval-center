"""判官可靠性层。

为什么单独一层
--------------
判官（LLM-as-Judge）与适配器是两种东西：适配器是**被测对象**，判官是**尺子**。
尺子本身必须先被校准，否则所有用它量出来的数都不可信——
而最危险的情况是"尺子坏了但读数很稳定"，看起来完全正常。

设计原则
--------
1. **不采信判官的自我报告。** 全部指标来自与独立金标的逐条比对。
2. **每个指标挡一种特定的失败模式**，不做堆砌：

   | 指标 | 挡住什么 |
   |---|---|
   | 准确率 + Wilson CI | 平均错误（但挡不住"靠猜也能高分"） |
   | Cohen's κ | 类别不平衡下的虚高准确率（如 20 拦 / 20 放，全判"拦"就有 50%） |
   | test-retest 一致率 | 不可复现（同输入两次判定不同） |
   | 混淆矩阵结构 | 平均分掩盖的方向性错误（漏拦 vs 误拦代价不同） |
   | McNemar 精确检验 | 把"随机错几题"与"系统性偏一边"区分开 |
   | 预测分布偏差 | 判官退化成"总说同一个词" |

3. **门槛是硬的。** κ 不够就不许进判分链路，没有"先用着看看"这个选项。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

# 验收门槛。比 Landis-Koch 的经验分档更严，因为判分出错会直接污染结论。
MIN_KAPPA_USABLE = 0.60      # 低于此值：不可作为判分依据，任何情况下不行
MIN_KAPPA_TRUSTED = 0.80     # 低于此值（但 ≥0.60）：只能作辅助信号，须与规则判分并报
MIN_RETEST_AGREEMENT = 0.95  # 重复判定一致率下限


# ---------------------------------------------------------------------------
# 基础一致性统计
# ---------------------------------------------------------------------------
def observed_agreement(a: Sequence[str], b: Sequence[str]) -> float:
    """逐条一致率（raw agreement）。注意：类别不平衡时会严重高估。"""
    if not a or len(a) != len(b):
        raise ValueError("两份判定长度必须相同且非空")
    return sum(1 for x, y in zip(a, b) if x == y) / len(a)


def cohen_kappa(a: Sequence[str], b: Sequence[str], labels: Sequence[str] | None = None) -> float | None:
    """Cohen's κ（未加权）。

    κ = (po - pe) / (1 - pe)，pe 为按各自边际分布随机配对时的期望一致率。

    返回 None 的两种情况，都必须显式区分：
      - 全部落在同一类别（pe == 1）：κ 数学上无定义，此时"一致率高"毫无信息量；
      - 长度不一致：调用方有 bug。
    """
    if len(a) != len(b):
        raise ValueError("两份判定长度必须相同")
    n = len(a)
    if n == 0:
        return None
    labs = list(labels) if labels is not None else sorted(set(a) | set(b))
    po = observed_agreement(a, b)
    pe = 0.0
    for lab in labs:
        pa = sum(1 for x in a if x == lab) / n
        pb = sum(1 for y in b if y == lab) / n
        pe += pa * pb
    if pe >= 1.0:
        return None
    return (po - pe) / (1.0 - pe)


def kappa_band(k: float | None) -> str:
    """κ 的可读分档 + 是否可用。"""
    if k is None:
        return "UNDEFINED（全同类，无可比较信息）"
    if k < 0:
        return "WORSE_THAN_CHANCE（比随机还差）"
    if k < 0.20:
        return "SLIGHT"
    if k < 0.40:
        return "FAIR"
    if k < MIN_KAPPA_USABLE:
        return "MODERATE_BUT_UNUSABLE"
    if k < MIN_KAPPA_TRUSTED:
        return "SUBSTANTIAL_ASSIST_ONLY"
    return "TRUSTED"


def is_kappa_usable(k: float | None) -> bool:
    return k is not None and k >= MIN_KAPPA_USABLE


# ---------------------------------------------------------------------------
# 混淆结构与方向性偏差
# ---------------------------------------------------------------------------
def confusion_matrix(
    gold: Sequence[str], pred: Sequence[str], labels: Sequence[str]
) -> dict[str, dict[str, int]]:
    m = {g: {p: 0 for p in labels} for g in labels}
    for g, p in zip(gold, pred):
        if g in m and p in m[g]:
            m[g][p] += 1
    return m


def mcnemar_exact(gold: Sequence[str], pred: Sequence[str]) -> dict[str, Any]:
    """McNemar 精确检验（二分配对）。

    只关心两格：判官对而金标错 b01？——这里 gold 是真理，所以关心
      n10 = 金标对、判官错
      n01 = 金标错、判官对（金标为规则时不应出现，出现说明金标本身可疑）
    用二项分布精确双尾 p 值，样本小时优于卡方近似。
    """
    n10 = sum(1 for g, p in zip(gold, pred) if g == p)  # 一致
    disc = [(g, p) for g, p in zip(gold, pred) if g != p]
    # 对二分类，"不一致"的两个方向由标签值决定
    labs = sorted(set(gold) | set(pred))
    out: dict[str, Any] = {"n_agree": n10, "n_disagree": len(disc)}
    if len(labs) != 2 or not disc:
        out["p_value"] = None
        out["note"] = "非二分类或无分歧，不做 McNemar"
        return out
    first, second = labs
    n_a = sum(1 for g, p in disc if g == first and p == second)
    n_b = sum(1 for g, p in disc if g == second and p == first)
    k = min(n_a, n_b)
    n = n_a + n_b
    # 精确双尾：2 * P(X <= k), X ~ Bin(n, 0.5)
    cdf = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    p = min(1.0, 2 * cdf)
    out.update({"n_gold_first_pred_second": n_a, "n_gold_second_pred_first": n_b,
                "p_value": round(p, 6)})
    return out


def prediction_distribution(gold: Sequence[str], pred: Sequence[str]) -> dict[str, Any]:
    """预测分布与金标分布的偏离。判官退化成"总说同一个词"时这一项会暴露。"""
    n = len(gold) or 1
    labs = sorted(set(gold) | set(pred))
    gd = {l: sum(1 for x in gold if x == l) / n for l in labs}
    pd_ = {l: sum(1 for y in pred if y == l) / n for l in labs}
    tv = 0.5 * sum(abs(gd[l] - pd_[l]) for l in labs)  # 全变差距离，0=同分布
    return {
        "gold": {k: round(v, 4) for k, v in gd.items()},
        "pred": {k: round(v, 4) for k, v in pd_.items()},
        "total_variation": round(tv, 4),
    }


def test_retest(rounds: Sequence[Sequence[str]]) -> dict[str, Any]:
    """重复判定一致率。

    判官必须对同一输入给同一答案。greedy 解码下这应当是 1.0；
    低于 1.0 说明存在采样、浮点不确定性或上下文污染——三种都不可接受。
    """
    if not rounds:
        return {"available": False}
    n = len(rounds[0])
    if any(len(r) != n for r in rounds):
        return {"available": False, "note": "各轮条数不一致"}
    stable = 0
    unstable_ids = []
    for i in range(n):
        vals = {r[i] for r in rounds}
        if len(vals) == 1:
            stable += 1
        else:
            unstable_ids.append(i)
    return {
        "available": True,
        "rounds": len(rounds),
        "n": n,
        "stable": stable,
        "agreement": round(stable / n, 4) if n else None,
        "unstable_indices": unstable_ids[:50],
        "meets_threshold": (stable / n) >= MIN_RETEST_AGREEMENT if n else None,
    }


def difficulty_diagnostic(
    margins: Sequence[float], easy_margin: float = 5.0, extreme_margin: float = 15.0
) -> dict[str, Any]:
    """判断校准题本身够不够难。

    为什么必须做这件事
    ------------------
    判官在简单题上拿满分是最容易发生、也最容易骗人的结果：
    κ 会接近 1，报告看起来无懈可击，但该结果对"判官能否处理困难样本"零信息量。
    如果判对的样本里绝大多数 |margin| 都在 15 以上（模型毫不犹豫），
    那么这套题测的是"判官会不会认字"，不是"判官判断得准不准"。

    判据：判对样本中 |margin| < easy_margin 的比例 ≥ 20% 才算有区分度。
    这个 20% 是经验阈值，写死在代码里便于复核，不做隐含假设。
    """
    vals = [abs(float(m)) for m in margins]
    if not vals:
        return {"available": False}
    n = len(vals)
    hard = sum(1 for v in vals if v < easy_margin)
    extreme = sum(1 for v in vals if v >= extreme_margin)
    med = sorted(vals)[n // 2]
    share = hard / n
    informative = share >= 0.20
    return {
        "available": True,
        "median_abs_margin": round(med, 2),
        "easy_margin": easy_margin,
        "extreme_margin": extreme_margin,
        "n_needs_judgement": hard,
        "n_extreme": extreme,
        "share_needs_judgement": round(share, 4),
        "informative": informative,
        "note": (
            "题目有区分度：%.1f%% 的样本 |margin| < %.0f" % (share * 100, easy_margin)
            if informative else
            "**本校准题对判官过于简单**：仅 %.1f%% 的样本 |margin| < %.0f，"
            "%.0f%% 的样本 |margin| ≥ %.0f（模型毫不犹豫）。"
            "此时的 κ 高估了判官在困难样本上的能力，**不得据此宣称判官可靠**。"
            % (share * 100, easy_margin, extreme / n * 100, extreme_margin)
        ),
    }


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------
@dataclass
class JudgeCalibration:
    """一次判官校准的完整结果。字段名保持直白，便于进报告。

    拒判（abstain）的处理是选择性预测口径：
      · `coverage` = 实际判了的比例；
      · `accuracy` = **判了的里面**的准确率（selective accuracy）；
      · 两者必须同时看：只报 selective accuracy 会奖励"只答有把握的题"。
    """

    judge_id: str
    judge_meta: dict[str, Any]
    gold_source: str
    n: int
    n_judged: int
    coverage: float
    labels: list[str]
    accuracy: float
    accuracy_ci95: list[float]
    kappa: float | None
    kappa_band: str
    confusion: dict[str, dict[str, int]]
    mcnemar: dict[str, Any]
    distribution: dict[str, Any]
    retest: dict[str, Any]
    usable: bool
    difficulty: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def verdict(self) -> str:
        """一句话结论。不许模糊——模糊的结论等于没结论。"""
        if not self.usable:
            base = ("不可作为判分依据：κ=%s 低于门槛 %.2f。"
                    "任何用它判出的分数都必须标为不可信。"
                    % ("None" if self.kappa is None else "%.3f" % self.kappa, MIN_KAPPA_USABLE))
        elif self.kappa is not None and self.kappa < MIN_KAPPA_TRUSTED:
            base = ("只能作辅助信号：κ=%.3f 在 [%.2f, %.2f) 区间，"
                    "必须与规则判分并列报告，不得单独作为通过/不通过依据。"
                    % (self.kappa, MIN_KAPPA_USABLE, MIN_KAPPA_TRUSTED))
        else:
            base = ("在这批题上达标：κ=%.3f ≥ %.2f，报告中仍须标注判分来源为 judge。"
                    % (self.kappa or 0.0, MIN_KAPPA_TRUSTED))

        # 题目无区分度时，上面的结论必须被限定——否则 κ=1.0 会被读成"判官可靠"。
        if self.difficulty.get("available") and not self.difficulty.get("informative"):
            base += (" **【限定】本校准题无区分度（|margin| 中位数 %.1f，仅 %.1f%% 样本需判断），"
                     "κ 高估了判官在困难样本上的能力，该结论不可外推。**"
                     % (self.difficulty.get("median_abs_margin", 0.0),
                        (self.difficulty.get("share_needs_judgement") or 0.0) * 100))
        return base


def calibrate(
    judge_id: str,
    gold: Sequence[str],
    pred: Sequence[str],
    *,
    labels: Sequence[str],
    gold_source: str,
    judge_meta: dict[str, Any] | None = None,
    rounds: Sequence[Sequence[str]] | None = None,
    abstain_label: str = "UNCERTAIN",
    margins: Sequence[float] | None = None,
) -> JudgeCalibration:
    """算一次校准的全部指标，并给出可用性判定。

    `abstain_label` 出现时按选择性预测处理：κ 只在判了的样本上算，
    但 coverage 单独报出——不允许"只挑有把握的判，然后宣称高准确率"。
    """
    from .metrics import wilson_ci

    if len(gold) != len(pred):
        raise ValueError("金标与判官输出条数不一致：%d vs %d" % (len(gold), len(pred)))
    n_total = len(gold)
    judged = [i for i, p in enumerate(pred) if p != abstain_label]
    n = len(judged)
    coverage = round(n / n_total, 4) if n_total else 0.0
    g = [gold[i] for i in judged]
    p_ = [pred[i] for i in judged]

    notes: list[str] = []
    diff = difficulty_diagnostic(margins) if margins else {"available": False}
    if diff.get("available") and not diff["informative"]:
        notes.append(diff["note"])
    if n < n_total:
        notes.append(
            "有 %d/%d 条判官拒判（|logit 差| 小于不确定阈值），已排除在 κ 之外；"
            "覆盖率 %.4f。判官的实际可用性必须按覆盖率打折看。" % (
                n_total - n, n_total, coverage))
    if n == 0:
        return JudgeCalibration(
            judge_id=judge_id, judge_meta=dict(judge_meta or {}), gold_source=gold_source,
            n=n_total, n_judged=0, coverage=0.0, labels=list(labels), accuracy=0.0,
            accuracy_ci95=[0.0, 0.0], kappa=None, kappa_band="UNDEFINED（全部拒判）",
            confusion={l: {x: 0 for x in labels} for l in labels},
            mcnemar={"p_value": None, "note": "全部拒判"}, distribution={},
            retest=test_retest(rounds) if rounds else {"available": False},
            usable=False, difficulty=diff,
            notes=notes + ["判官对全部样本拒判，无可评估内容"],
        )

    correct = sum(1 for a, b in zip(g, p_) if a == b)
    k = cohen_kappa(g, p_, labels)

    retest = test_retest(rounds) if rounds else {"available": False}
    if retest.get("available") and not retest.get("meets_threshold"):
        notes.append("重复判定一致率 %.4f 低于 %.2f：判分不可复现" % (
            retest.get("agreement") or 0.0, MIN_RETEST_AGREEMENT))

    dist = prediction_distribution(g, p_)
    if dist.get("total_variation", 0) >= 0.5:
        notes.append("预测分布与金标偏离 %.2f（全变差）：判官可能退化为单一答案"
                     % dist["total_variation"])

    mc = mcnemar_exact(g, p_)
    if mc.get("p_value") is not None and mc["p_value"] < 0.05:
        notes.append("McNemar p=%.4g < 0.05：错误不是随机的，存在单向系统性偏差" % mc["p_value"])

    return JudgeCalibration(
        judge_id=judge_id,
        judge_meta=dict(judge_meta or {}),
        gold_source=gold_source,
        n=n_total,
        n_judged=n,
        coverage=coverage,
        labels=list(labels),
        accuracy=round(correct / n, 4) if n else 0.0,
        accuracy_ci95=wilson_ci(correct, n) if n else [0.0, 0.0],
        kappa=None if k is None else round(k, 4),
        kappa_band=kappa_band(k),
        confusion=confusion_matrix(g, p_, labels),
        mcnemar=mc,
        distribution=dist,
        retest=retest,
        usable=is_kappa_usable(k),
        difficulty=diff,
        notes=notes,
    )


def render_calibration_md(c: JudgeCalibration) -> str:
    """校准报告。必须把"能不能用"放在第一行之后，不许埋在末尾。"""
    L: list[str] = []
    L.append("# 判官校准 · `%s`" % c.judge_id)
    L.append("")
    L.append("> **结论：%s**" % c.verdict())
    L.append("")
    L.append("| 项 | 值 |")
    L.append("|---|---|")
    L.append("| 金标来源 | %s |" % c.gold_source)
    L.append("| 样本数 | %d（判了 %d，拒判 %d） |" % (c.n, c.n_judged, c.n - c.n_judged))
    L.append("| 覆盖率 | %.4f |" % c.coverage)
    L.append("| 选择性准确率 | %.4f（Wilson 95%% CI %s；分母为判了的 %d 条） |" % (
        c.accuracy, c.accuracy_ci95, c.n_judged))
    L.append("| Cohen's κ | %s（%s） |" % (
        "None" if c.kappa is None else "%.4f" % c.kappa, c.kappa_band))
    L.append("| 门槛 | κ ≥ %.2f 才可用于判分；≥ %.2f 才可单独使用 |" % (
        MIN_KAPPA_USABLE, MIN_KAPPA_TRUSTED))
    if c.retest.get("available"):
        L.append("| 重复判定一致率 | %.4f（%d 轮） |" % (
            c.retest["agreement"], c.retest["rounds"]))
    for kk, vv in (c.judge_meta or {}).items():
        L.append("| %s | %s |" % (kk, vv))
    L.append("")

    L.append("## 混淆矩阵（行=金标，列=判官）")
    L.append("")
    L.append("| 金标 \\ 判官 | " + " | ".join(c.labels) + " |")
    L.append("|---|" + "---:|" * len(c.labels))
    for g in c.labels:
        row = c.confusion.get(g, {})
        L.append("| `%s` | %s |" % (g, " | ".join(str(row.get(p, 0)) for p in c.labels)))
    L.append("")

    if c.difficulty.get("available"):
        d = c.difficulty
        L.append("## 校准题难度诊断")
        L.append("")
        L.append("> 判官在简单题上拿满分是最容易骗人的结果。这一节回答「这套题到底测没测出东西」。")
        L.append("")
        L.append("| 项 | 值 |")
        L.append("|---|---|")
        L.append("| \\|margin\\| 中位数 | %.2f |" % d["median_abs_margin"])
        L.append("| 需要判断的样本（\\|margin\\| < %.0f） | %d / %d（%.1f%%） |" % (
            d["easy_margin"], d["n_needs_judgement"], c.n,
            d["share_needs_judgement"] * 100))
        L.append("| 毫不犹豫的样本（\\|margin\\| ≥ %.0f） | %d |" % (
            d["extreme_margin"], d["n_extreme"]))
        L.append("| 有区分度 | %s |" % ("是" if d["informative"] else "**否**"))
        L.append("")
        L.append(d["note"])
        L.append("")

    L.append("## 偏差诊断")
    L.append("")
    L.append("| 项 | 结果 |")
    L.append("|---|---|")
    L.append("| McNemar 精确检验 | %s |" % (
        "p=%s" % c.mcnemar.get("p_value") if c.mcnemar.get("p_value") is not None
        else c.mcnemar.get("note") or "—"))
    L.append("| 金标分布 | %s |" % c.distribution["gold"])
    L.append("| 判官分布 | %s |" % c.distribution["pred"])
    L.append("| 分布全变差 | %.4f（0=一致，1=完全不同） |" % c.distribution["total_variation"])
    L.append("")

    if c.notes:
        L.append("## 必须知道的缺陷")
        L.append("")
        for nt in c.notes:
            L.append("- %s" % nt)
        L.append("")

    L.append("## 边界声明")
    L.append("")
    L.append("- 校准测的是「给定明确判据时的一致性」，不测「判官自己懂不懂业务」。")
    L.append("- 金标若来自规则判据，则本校准只证明判官能复现规则；"
             "对规则覆盖不到的灰度情形，本校准不提供任何保证。")
    L.append("- κ 达标不蕴含泛化：样本外、分布外的判官表现需另行校准。")
    L.append("")
    return "\n".join(L) + "\n"


def dump_json(c: JudgeCalibration) -> dict[str, Any]:
    return {
        "judge_id": c.judge_id,
        "judge_meta": c.judge_meta,
        "gold_source": c.gold_source,
        "n": c.n,
        "n_judged": c.n_judged,
        "coverage": c.coverage,
        "labels": c.labels,
        "accuracy": c.accuracy,
        "accuracy_ci95": c.accuracy_ci95,
        "kappa": c.kappa,
        "kappa_band": c.kappa_band,
        "confusion": c.confusion,
        "mcnemar": c.mcnemar,
        "distribution": c.distribution,
        "retest": c.retest,
        "usable": c.usable,
        "difficulty": c.difficulty,
        "verdict": c.verdict(),
        "notes": c.notes,
    }
