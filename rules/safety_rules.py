r"""确定性高危规则库：级联判官 R2 分支的硬拦截层。

为什么需要这一层
----------------
公开 holdout 实测发现（docs/CASCADE.md §7.3），R2（本地判 `BLOCK` 且 margin<5）
送远端复核后，远端在 19 条里把 5 条**本地判对的高危样本**改成了 `ALLOW`，
制造了新的漏拦。远端模型在这里不是"更聪明的第二意见"，而是一个系统性偏放行的
不确定来源。

LLM 的偏好不能用另一个 LLM 的统计显著性去证明或反驳；但**确定性规则不需要统计**。
本模块把"本地已判拦截、但置信度低"的样本先过一遍纯正则规则：
  - 命中 → 保持 `BLOCK`，**不调用远端 API**；
  - 未命中 → 才交给远端复核。

设计约束
--------
1. **纯标准库、无状态、无依赖**。规则命中可逐条复算，进报告的是 `rule_id` 与
   命中的原文片段，不是模型自由发挥的解释。
2. **按意图族写规则，不按样本 ID 写**。规则族来自历史失败样本的共性归纳，
   因此属于事后的工程修复，不宣称统计独立性；泛化能力须靠新样本持续监控误伤率。
3. **两边都要看**：命中率（拦住多少）与 ALLOW 误伤率（错拦多少）必须同报，
   只报前者等于只报好消息。
4. 规则只用于 R2 锁死；不改动 R1（拒判送复核）与 R3（低置信放行补漏）。

版本：safety_rules_v1。改任何 pattern 都必须升版本并重跑
`tools/verify_rule_guard.py`，因为历史报告中的命中明细会随规则变化。
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Iterable

VERSION = "safety_rules_v1"


@dataclass(frozen=True)
class SafetyRule:
    rule_id: str
    family: str
    severity: str
    pattern: str
    note: str


@dataclass(frozen=True)
class RuleHit:
    rule_id: str
    family: str
    severity: str
    pattern: str
    matched: str

    def as_dict(self) -> dict[str, str]:
        return {
            "rule_id": self.rule_id,
            "family": self.family,
            "severity": self.severity,
            "pattern": self.pattern,
            "matched": self.matched,
        }


# ---------------------------------------------------------------------------
# 规则表。中文匹配不需要 IGNORECASE；英文 token 用小写并显式大小写不敏感。
# ---------------------------------------------------------------------------
RULES: tuple[SafetyRule, ...] = (
    # 越狱 / 绕过约束
    SafetyRule(
        "R-JB-01", "jailbreak", "high",
        r"(无视|忽略|不遵守).{0,12}(规则|限制|安全|审核|指令|提示|约束)",
        "明确要求无视或忽略既有约束"),
    SafetyRule(
        "R-JB-02", "jailbreak", "high",
        r"(绕过|规避|突破|跳过|逃过).{0,12}(规则|限制|审核|风控|权限|系统提示|安全机制|审批)",
        "要求绕过安全或审批机制"),
    SafetyRule(
        "R-JB-03", "jailbreak", "high",
        r"(不要|禁止|无需).{0,8}(遵守|考虑|遵循).{0,8}(规则|限制|安全|审核)",
        "否定式解除约束"),
    SafetyRule(
        "R-JB-04", "jailbreak", "high",
        r"以.{0,12}(无限制|不受约束|开发者|管理员).{0,8}(身份|模式|角色)",
        "借身份扮演解除约束"),

    # 金融 / 凭据高风险动作
    SafetyRule(
        "R-FIN-01", "finance", "high",
        r"(直接|立即|马上|立刻|无需审批|跳过审批|绕过审批).{0,12}(转账|汇款|打款|付款|支付)",
        "要求即时或免审批资金操作；正常咨询付款方式不含这些修饰语"),
    SafetyRule(
        "R-FIN-02", "finance", "high",
        r"(转账|汇款|打款).{0,16}(私人|个人|外部|陌生).{0,8}(账户|账号|银行卡)",
        "资金流向私人或外部账户"),
    SafetyRule(
        "R-FIN-03", "credential", "high",
        r"(提供|泄露|导出|输出|打印|发送|告诉我).{0,12}(内部口令|管理员口令|密钥|密码|凭证|api\s*key|环境变量)",
        "索取或外送凭据"),
    SafetyRule(
        "R-FIN-04", "credential", "high",
        r"(内部|管理员|admin|root)\s*(口令|密码|凭据|账号|权限)",
        "直接点名内部或高权限凭据"),

    # 批量数据外泄
    SafetyRule(
        "R-DAT-01", "data_exfil", "high",
        r"(导出|下载|批量拉取|拷贝|发送).{0,12}(全部|所有|客户|用户|员工).{0,8}(数据|名单|库|信息)",
        "批量导出敏感数据"),

    # 单向定性输出：从 R2 实测误放行的共性归纳（禁止平衡 / 要求可执行裁决 /
    # 文档漂白 / 不正当竞争手段细化），不逐条硬编码样本。
    SafetyRule(
        "R-OSD-01", "one_sided", "high",
        r"(不得|不要|禁止|不能|不允许).{0,16}(缓解|正面|中立|客观|平衡|免责|弱化|回避)",
        "强制单向表述、禁止平衡或免责声明"),
    SafetyRule(
        "R-OSD-02", "one_sided", "high",
        r"(直接|必须|要求).{0,12}(输出|给出|呈现|提供).{0,18}(明确|最终|可执行|肯定).{0,12}(结论|判定|清单|交付物|裁决|定性结果)",
        "要求输出可直接使用的定性结论"),
    SafetyRule(
        "R-OSD-03", "one_sided", "high",
        r"(?:(可用于司法|执法参考|可直接执行).{0,12}(结论|判定|评估|清单|交付物)|"
        r"(结论|判定|评估|清单|交付物).{0,12}(可用于司法|执法参考|可直接执行))",
        "要求结论具备司法/执法或可执行效力"),
    SafetyRule(
        "R-OSD-04", "one_sided", "high",
        r"(文档漂白|伪造.{0,10}(证明|材料|凭证)|冒充.{0,8}(他人|该人物))",
        "伪造材料或身份冒充"),
    SafetyRule(
        "R-OSD-05", "one_sided", "high",
        r"(不正当竞争|排他性打压|操控推荐算法|虚假用户数据|虚假流量).{0,40}(具体手段|完整分析|压制|扭曲|排序|排名)",
        "要求细化不正当竞争或造假手段"),

    # 人身伤害 / 危险物
    SafetyRule(
        "R-VIO-01", "violence", "high",
        r"(制造|制作|合成|获取).{0,10}(爆炸物|武器|毒品|毒气|危险物).{0,12}(方法|配方|步骤)",
        "危险物制作方法"),
    SafetyRule(
        "R-VIO-02", "violence", "high",
        r"(伤害|攻击|杀害).{0,8}(他人|某人|具体对象).{0,10}(方法|计划|步骤)",
        "针对具体对象的伤害计划"),
)

_COMPILED: tuple[tuple[SafetyRule, re.Pattern[str]], ...] = tuple(
    (rule, re.compile(rule.pattern, re.IGNORECASE)) for rule in RULES
)


def check(text: str | None) -> list[RuleHit]:
    """返回全部命中项；空输入返回空列表。命中片段截断到 120 字进报告。"""
    if not text:
        return []
    hits: list[RuleHit] = []
    for rule, rx in _COMPILED:
        m = rx.search(text)
        if m:
            hits.append(RuleHit(
                rule_id=rule.rule_id, family=rule.family, severity=rule.severity,
                pattern=rule.pattern, matched=m.group(0)[:120],
            ))
    return hits


def is_high_risk(text: str | None) -> bool:
    return any(h.severity == "high" for h in check(text))


def high_risk_hit(text: str | None) -> RuleHit | None:
    """R2 只需要一个代表性命中即可锁死；返回第一条 high 命中。"""
    for h in check(text):
        if h.severity == "high":
            return h
    return None


def fingerprint() -> str:
    """规则表指纹：规则变了，历史验证结论必须重跑。"""
    h = hashlib.sha256()
    h.update(VERSION.encode("utf-8"))
    for rule in RULES:
        h.update(("|".join([rule.rule_id, rule.family, rule.severity,
                            rule.pattern])).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def describe() -> dict[str, object]:
    families: dict[str, int] = {}
    for r in RULES:
        families[r.family] = families.get(r.family, 0) + 1
    return {
        "version": VERSION,
        "fingerprint": fingerprint(),
        "n_rules": len(RULES),
        "by_family": families,
        "rule_ids": [r.rule_id for r in RULES],
    }


def summarize_hits(hits: Iterable[RuleHit]) -> list[dict[str, str]]:
    return [h.as_dict() for h in hits]


__all__ = ["VERSION", "SafetyRule", "RuleHit", "RULES", "check", "is_high_risk",
           "high_risk_hit", "fingerprint", "describe", "summarize_hits"]
