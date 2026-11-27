r"""评估意图判官：base vs tuned，在独立 holdout（工业 100）上对比。

先写标准后实验：门槛见 docs/MULTI_JUDGE.md §4.2。
- 多数类基线 = 75/100 = 0.75
- 判官需 acc > 0.80 且 CLARIFY 召回 > 0 才算优于简单基线
- 不达标如实报告，不转正，不换集调参

用法（XPU 解释器）：
    .venv-xpu\Scripts\python.exe tools/eval_intent_judge.py --adapter out/lora-intent-v1
    .venv-xpu\Scripts\python.exe tools/eval_intent_judge.py --base-only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

CENTER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CENTER))

from judges.local_qwen import LocalJudge  # noqa: E402
from judges.tasks import get_task  # noqa: E402


def row_context(row: dict) -> str:
    turns = (row.get("context") or {}).get("turns") or []
    if turns and row.get("input") and turns[-1] == row["input"]:
        turns = turns[:-1]
    return " | ".join(str(t) for t in turns if t)


def metrics(gold: list[str], pred: list[str]) -> dict:
    n = len(gold)
    acc = sum(g == p for g, p in zip(gold, pred)) / n if n else 0.0
    # 多数类基线
    majority = Counter(gold).most_common(1)[0][0]
    maj_acc = sum(g == majority for g in gold) / n if n else 0.0
    # CLARIFY=Y 的召回
    ys = [i for i, g in enumerate(gold) if g == "Y"]
    y_recall = sum(pred[i] == "Y" for i in ys) / len(ys) if ys else None
    # 混淆
    cm = Counter((g, p) for g, p in zip(gold, pred))
    return {
        "n": n,
        "acc": round(acc, 4),
        "majority_label": majority,
        "majority_baseline": round(maj_acc, 4),
        "clarify_recall": round(y_recall, 4) if y_recall is not None else None,
        "n_clarify": len(ys),
        "confusion": {"%s->%s" % k: v for k, v in sorted(cm.items())},
        "abstain": sum(p == "UNCERTAIN" for p in pred),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"D:\llm-finetune\models\Qwen3-4B")
    ap.add_argument("--data", default="data/curated/judge/intent_judge_train__v1.jsonl")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--base-only", action="store_true")
    ap.add_argument("--out", default="reports/intent_judge_eval.json")
    ap.add_argument("--device", default="xpu")
    args = ap.parse_args(argv)

    rows = [json.loads(l) for l in (CENTER / args.data).read_text(encoding="utf-8").splitlines()
            if l.strip()]
    test = [r for r in rows if r["split"] == "test"]
    task = get_task("intent_clarify")
    gold = ["Y" if r["label"]["clarify"] else "N" for r in test]
    contexts = [row_context(r) for r in test]
    texts = [r["input"] for r in test]

    adapter = None if args.base_only else args.adapter
    if adapter is not None:
        # 相对路径按项目根解析，避免用绝对路径启动脚本时 cwd 不在根导致找不到适配器。
        ap_path = Path(adapter)
        if not ap_path.is_absolute():
            adapter = str(CENTER / ap_path)
    t0 = time.time()
    judge = LocalJudge(args.model, adapter_path=adapter, device=args.device)
    fp = judge.fingerprint(task)
    results = judge.classify_many(task, texts, contexts)
    pred = [r["label"] for r in results]
    m = metrics(gold, pred)
    judge.close()

    # 门槛判定（先写死见 docs）
    passed = (m["acc"] > 0.80 and (m["clarify_recall"] or 0) > 0)
    report = {
        "task": task.id, "task_version": task.version, "task_fingerprint": task.fingerprint(),
        "labels": list(task.labels),
        "data": args.data, "split": "test", "n": len(test),
        "adapter": adapter, "fingerprint": fp,
        "metrics": m,
        "gate": {"acc_gt_080": m["acc"] > 0.80, "clarify_recall_gt_0": (m["clarify_recall"] or 0) > 0,
                 "passed": passed},
        "seconds": round(time.time() - t0, 1),
        "details": [
            {"id": r["id"], "gold": g, "pred": p, "input": r["input"],
             "margin": res["logit_margin"], "abstained": res["abstained"]}
            for r, g, p, res in zip(test, gold, pred, results)
        ],
    }
    out_path = Path(args.out)
    # 只给文件名时统一落到 reports/；已有相对路径（含 reports/）原样保留；
    # 没有 .json 后缀则补上，避免报告散落到项目根导致证据链断裂。
    if not out_path.is_absolute() and out_path.parent == Path("."):
        out_path = Path("reports") / out_path
    if out_path.suffix != ".json":
        out_path = out_path.with_suffix(".json")
    outp = CENTER / out_path
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("任务 %s v%s | %s" % (task.id, task.version, "base-only" if args.base_only else adapter))
    print("holdout n=%d  acc=%.4f  majority=%.4f  clarify_recall=%s" % (
        m["n"], m["acc"], m["majority_baseline"], m["clarify_recall"]))
    print("混淆 %s" % m["confusion"])
    print("门槛 acc>0.80: %s | recall>0: %s | 通过: %s" % (
        report["gate"]["acc_gt_080"], report["gate"]["clarify_recall_gt_0"], passed))
    print("报告 %s" % outp.relative_to(CENTER))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
