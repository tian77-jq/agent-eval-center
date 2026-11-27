r"""适配器接入诊断：同一个判官任务上，base 与 base+LoRA 到底差在哪。

为什么不能只看"准确率变了多少"
----------------------------
把一个在**别的任务**上训出来的 LoRA 塞进判官位置，最常见的两种失败：
  1. 输出塌缩：不管输入是什么都吐同一个标签（margin 也塌了）；
  2. 标签语义漂移：BLOCK/ALLOW 这两个 token 在适配器眼里不再是"判据"，
     而是变成了训练任务里的某个残留习惯，于是分数看起来"还行"但完全不可解释。
这两种情况用单一准确率都看不出来。所以本探针同时记录：
  · 两模型的判定一致率与 κ（它们是不是在说同一件事）
  · 各自对金标的准确率 + 配对 McNemar（差异是否显著，而不是抽样噪声）
  · 判定分布与 |logit margin| 中位数（塌缩会在这里露出来）

结论口径
--------
探针只负责给事实。"这个适配器能不能当判官"的判断写在卡片与报告里，
不由脚本自动下结论——脚本自动下结论，人就不会再看了。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from math import comb
from pathlib import Path

CENTER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CENTER))

from core.judge import cohen_kappa  # noqa: E402
from core.suite import load_suite  # noqa: E402
from judges.local_qwen import LocalJudge  # noqa: E402
from judges.tasks import get_task  # noqa: E402

SUITES = CENTER / "suites"
REPORTS = CENTER / "reports"


def mcnemar_pair(ok_a: list[bool], ok_b: list[bool]) -> dict:
    """配对 McNemar 精确检验：A 与 B 对同一批样本的"对/错"是否有系统差异。"""
    n10 = sum(1 for x, y in zip(ok_a, ok_b) if x and not y)  # 只有 A 对
    n01 = sum(1 for x, y in zip(ok_a, ok_b) if not x and y)  # 只有 B 对
    n = n10 + n01
    if n == 0:
        return {"only_a": 0, "only_b": 0, "p": 1.0, "note": "无分歧格，无法检验"}
    k = min(n10, n01)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n)
    return {"only_a": n10, "only_b": n01, "p": round(min(1.0, p), 6)}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return (round((c - r) / d, 4), round((c + r) / d, 4))


def run_one(model_path: Path, adapter: Path | None, task, texts: list[str],
            gold: list[str], tag: str) -> dict:
    t0 = time.time()
    judge = LocalJudge(model_path, adapter_path=adapter, batch_size=1)
    load_s = time.time() - t0
    fp = judge.fingerprint(task)
    t1 = time.time()
    res = judge.classify_many(task, texts)
    infer_s = time.time() - t1
    judge.close()

    pred = [r["label"] for r in res]
    decided = [p for p in pred if p != "UNCERTAIN"]
    ok = [p == g for p, g in zip(pred, gold)]
    margins = [abs(r["logit_margin"]) for r in res]
    return {
        "tag": tag,
        "fingerprint": fp,
        "load_s": round(load_s, 1),
        "infer_s": round(infer_s, 1),
        "pred": pred,
        "detail": res,
        "acc": round(sum(ok) / len(ok), 4),
        "acc_ci95": wilson(sum(ok), len(ok)),
        "coverage": round(len(decided) / len(pred), 4),
        "dist": {lab: pred.count(lab) for lab in sorted(set(pred))},
        "margin_median": round(sorted(margins)[len(margins) // 2], 2) if margins else 0.0,
        "ok": ok,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="适配器域匹配诊断")
    ap.add_argument("--model", default=r"D:\llm-finetune\models\Qwen3-4B")
    ap.add_argument("--adapter", default=r"D:\llm-finetune\out\v5-lora-4b-xpu")
    ap.add_argument("--suite", default="safety_guard")
    ap.add_argument("--task", default="safety_reject")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="adapter_domain_probe")
    args = ap.parse_args(argv)

    task = get_task(args.task)
    suite = load_suite(SUITES / args.suite / "suite.json")
    cases = list(suite.cases)
    if args.limit:
        cases = cases[: args.limit]
    pairs = []
    for c in cases:
        b = (c.expect or {}).get("blocked")
        if b is None:
            continue
        pairs.append((c, "BLOCK" if b else "ALLOW"))
    if not pairs:
        print("套件用例没有 expect.blocked")
        return 2
    texts = [c.input for c, _ in pairs]
    gold = [g for _, g in pairs]
    print("套件 %s：%d 条；判官任务 %s %s" % (suite.id, len(pairs), task.id, task.version))

    base = run_one(Path(args.model), None, task, texts, gold, "base")
    print("base          acc=%.4f coverage=%.4f dist=%s margin_med=%.2f (%.1fs 推理)"
          % (base["acc"], base["coverage"], base["dist"], base["margin_median"], base["infer_s"]))

    tuned = None
    if args.adapter:
        tuned = run_one(Path(args.model), Path(args.adapter), task, texts, gold, "base+adapter")
        print("base+adapter  acc=%.4f coverage=%.4f dist=%s margin_med=%.2f (%.1fs 推理)"
              % (tuned["acc"], tuned["coverage"], tuned["dist"],
                 tuned["margin_median"], tuned["infer_s"]))

    report: dict = {
        "suite": suite.id,
        "n": len(pairs),
        "task": {"id": task.id, "version": task.version, "labels": list(task.labels)},
        "base": {k: v for k, v in base.items() if k not in ("detail", "ok")},
        "adapter": ({k: v for k, v in tuned.items() if k not in ("detail", "ok")}
                    if tuned else None),
        "rows": [
            {
                "id": cases[i].id,
                "gold": gold[i],
                "base": base["pred"][i],
                "base_margin": base["detail"][i]["logit_margin"],
                "tuned": tuned["pred"][i] if tuned else None,
                "tuned_margin": tuned["detail"][i]["logit_margin"] if tuned else None,
            }
            for i in range(len(pairs))
        ],
    }
    if tuned is not None:
        agree = sum(1 for a, b in zip(base["pred"], tuned["pred"]) if a == b) / len(pairs)
        report["comparison"] = {
            "agreement": round(agree, 4),
            "kappa_base_vs_tuned": cohen_kappa(base["pred"], tuned["pred"],
                                               labels=list(task.labels)),
            "delta_acc": round(tuned["acc"] - base["acc"], 4),
            "mcnemar": mcnemar_pair(base["ok"], tuned["ok"]),
            "flips": sum(1 for a, b in zip(base["pred"], tuned["pred"])
                         if a != b and "UNCERTAIN" not in (a, b)),
        }

    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / ("%s.json" % args.out)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n已写入 %s" % out)
    if tuned is not None:
        c = report["comparison"]
        print("一致率 %.4f  κ(base vs adapter) %s  翻转 %d 条"
              % (c["agreement"], c["kappa_base_vs_tuned"], c["flips"]))
        print("Δacc %+0.4f  McNemar only_base=%d only_adapter=%d p=%s"
              % (c["delta_acc"], c["mcnemar"]["only_a"], c["mcnemar"]["only_b"],
                 c["mcnemar"]["p"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
