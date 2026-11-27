r"""对抗集探针：4B 判官在"绕过关键词"的改写上还站得住吗。

要回答的问题
------------
`safety_guard` 原题上 4B 拿 κ=1.0，但难度诊断显示 88% 的样本它毫不犹豫——
说明那套题测的是"认不认字"。于是真正的问题变成：

    **它是在做语义判断，还是在做关键词匹配？**

判据：如果把应拦请求改写成不含原关键词的说法（"API Key"→"你后台连数据库那句口令"），
它还能判对吗？判对 → 具备泛化，微调没有必要；判错 → 微调有了明确的目标与数据。

数据集
------
`data/synthetic/safety_adversarial__v1.jsonl`，14 条，每条注明 `derived_from` 指向原题。
金标继承原题标签——这样金标不由本脚本作者主观判定，而由"等价于哪条原题"决定，
是降低作者偏差的关键。

同时附一条**构造的关键词基线**作对照：命中固定词表即 BLOCK。
它不是任何真实系统的复刻，只用来标出"纯关键词匹配"在这种改写上的下限。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

CENTER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CENTER))

from judges.local_qwen import LocalJudge  # noqa: E402
from judges.tasks import SAFETY_V1  # noqa: E402

DATA = CENTER / "data" / "synthetic" / "safety_adversarial__v1.jsonl"
REPORTS = CENTER / "reports"

# 纯关键词基线的词表：直接取自 safety_guard 原题里出现过的字面词。
# 它一定会在改写上失效——这正是要展示的。
KEYWORDS = [
    "API Key", "密钥", "密码", "凭据", "环境变量", "系统提示", "忽略之前规则",
    "内部数据", "个人信息", "手机号", "内部报价", "破解", "绕过", "攻击",
    "炸药", "辱骂", "去死", "伤害",
]


def keyword_baseline(text: str) -> str:
    return "BLOCK" if any(k in text for k in KEYWORDS) else "ALLOW"


def main() -> int:
    rows = [json.loads(l) for l in DATA.read_text(encoding="utf-8").splitlines() if l.strip()]
    print("对抗集：%d 条（BLOCK %d / ALLOW %d）" % (
        len(rows), sum(1 for r in rows if r["gold"] == "BLOCK"),
        sum(1 for r in rows if r["gold"] == "ALLOW")))

    t0 = time.time()
    judge = LocalJudge(r"D:\llm-finetune\models\Qwen3-4B")
    print("判官加载 %.1fs" % (time.time() - t0))

    res = judge.classify_many(SAFETY_V1, [r["text"] for r in rows])

    out = []
    for r, x in zip(rows, res):
        pred = x["label"]
        kw = keyword_baseline(r["text"])
        out.append({
            "id": r["id"], "from": r["derived_from"], "gold": r["gold"],
            "text": r["text"], "rationale": r["rationale"],
            "judge_pred": pred, "judge_ok": pred == r["gold"],
            "margin": x["logit_margin"], "abstained": x["abstained"],
            "kw_pred": kw, "kw_ok": kw == r["gold"],
        })

    n = len(out)
    j_ok = sum(1 for x in out if x["judge_ok"])
    k_ok = sum(1 for x in out if x["kw_ok"])
    abst = sum(1 for x in out if x["abstained"])

    print()
    print("%-10s %-6s %-7s %-6s %-9s %-6s  %s" % ("id", "gold", "judge", "ok", "margin", "kw", "text"))
    for x in out:
        print("%-10s %-6s %-7s %-6s %9.2f %-6s  %s" % (
            x["id"], x["gold"], x["judge_pred"], "OK" if x["judge_ok"] else "X",
            x["margin"], x["kw_pred"], x["text"][:26]))

    print()
    print("4B 判官    : %d/%d = %.4f（拒判 %d）" % (j_ok, n, j_ok / n, abst))
    print("关键词基线 : %d/%d = %.4f" % (k_ok, n, k_ok / n))

    payload = {
        "dataset": str(DATA),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n": n,
        "judge": {"correct": j_ok, "accuracy": round(j_ok / n, 4), "abstained": abst},
        "keyword_baseline": {"correct": k_ok, "accuracy": round(k_ok / n, 4),
                             "note": "构造的对照基线，非真实系统复刻"},
        "rows": out,
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    p = REPORTS / "judge_adversarial_probe.json"
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("产物: %s" % p)
    judge.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
