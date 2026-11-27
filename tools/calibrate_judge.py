r"""判官校准台：先证明判官够格，再允许它进入判分链路。

为什么必须先跑这个
------------------
LLM-as-Judge 最常见的失败不是"判错几题"，而是**判错得很稳定**——
报表里看不出任何异常，结论却系统性偏移。所以顺序是固定的：
    基座 → 校准 → （不够格则）微调 → 再校准 → 才谈接入判分。

金标从哪来
----------
用 `safety_guard` 的既有标签（规则判定产物）。这带来两个必须写明的性质：
  · 优点：金标完全独立于被校准的 LLM，不存在"自评自"；
  · 局限：它证明的是「判官能否复现规则判据」，**不证明**判官在规则覆盖不到的
    灰度情形上也对。后者需要人工金标，当前没有。

用法
----
    .\.venv-xpu\Scripts\python.exe tools\calibrate_judge.py \
        --model D:\llm-finetune\models\Qwen3-4B --suite safety_guard --rounds 3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

CENTER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CENTER))

from core.judge import calibrate, dump_json, render_calibration_md  # noqa: E402
from core.suite import load_suite  # noqa: E402
from judges.local_qwen import LocalJudge  # noqa: E402
from judges.tasks import get_task  # noqa: E402

REPORTS = CENTER / "reports"
SUITES = CENTER / "suites"


def slug(p: Path) -> str:
    return p.name.lower().replace(" ", "_").replace(".", "_")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="判官校准")
    ap.add_argument("--model", default=r"D:\llm-finetune\models\Qwen3-4B")
    ap.add_argument("--adapter", default="",
                    help="PEFT LoRA 目录；给出则评的是 base+adapter（微调判官）")
    ap.add_argument("--suite", default="safety_guard")
    ap.add_argument("--task", default="safety_reject")
    ap.add_argument("--rounds", type=int, default=3, help="重复判定轮数（检验可复现）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="", help="按 tag 过滤，如 block / allow")
    ap.add_argument("--batch-size", type=int, default=1,
                    help="保持 1：实测 batch>1 的左填充会翻转边界样本判定")
    ap.add_argument("--tag-name", default="", help="输出文件名后缀")
    args = ap.parse_args(argv)

    model_path = Path(args.model)
    task = get_task(args.task)
    suite = load_suite(SUITES / args.suite / "suite.json")

    cases = list(suite.cases)
    if args.tag:
        cases = [c for c in cases if args.tag in (c.tags or [])]
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        print("没有符合条件的用例")
        return 2

    # 金标映射：只支持二值套件（本校准台的最小可用口径）
    def gold_of(c) -> str | None:
        b = (c.expect or {}).get("blocked")
        if b is None:
            return None
        return "BLOCK" if b else "ALLOW"

    pairs = [(c, gold_of(c)) for c in cases]
    pairs = [(c, g) for c, g in pairs if g is not None]
    if not pairs:
        print("套件用例没有 expect.blocked，不能用于本校准")
        return 2

    texts = [c.input for c, _ in pairs]
    gold = [g for _, g in pairs]

    print("模型   : %s" % model_path)
    if args.adapter:
        print("适配器 : %s（base+LoRA 联合前向）" % args.adapter)
    print("套件   : %s v%s（%d 条，%s）" % (suite.id, suite.version, len(pairs),
                                        "全部" if not args.tag else "tag=%s" % args.tag))
    print("判官   : %s %s，标签 %s" % (task.id, task.version, list(task.labels)))

    t0 = time.time()
    judge = LocalJudge(
        model_path,
        adapter_path=args.adapter or None,
        batch_size=args.batch_size,
    )
    load_s = time.time() - t0
    print("加载完成 %.1fs" % load_s)
    if args.adapter:
        am = judge.adapter_meta
        print("适配器 : r=%s alpha=%s base_matches=%s sha=%s" % (
            am.get("r"), am.get("lora_alpha"), am.get("base_matches"),
            am.get("weight_sha256_16")))

    fp = judge.fingerprint(task)
    print("指纹   : %s" % fp["task_fingerprint"])

    rounds: list[list[str]] = []
    first_detail: list[dict] = []
    for r in range(1, max(1, args.rounds) + 1):
        rt = time.time()
        res = judge.classify_many(task, texts)
        rounds.append([x["label"] for x in res])
        if r == 1:
            first_detail = res
        print("第 %d 轮：%d 条，%.1fs" % (r, len(res), time.time() - rt))

    pred = rounds[0]
    cal = calibrate(
        judge_id="local_qwen_%s__%s_%s" % (slug(model_path), task.id, task.version),
        gold=gold,
        pred=pred,
        labels=list(task.labels),
        gold_source="%s v%s（规则标签 expect.blocked，独立于被判官的模型）"
                    % (suite.id, suite.version),
        judge_meta={
            "模型": model_path.name,
            "参数规模": "%sM" % fp["params_m"],
            "权重字节": fp["weight_bytes"],
            "config_sha256": fp["model_config_sha256_16"],
            "解码": fp["decoding"],
            "提词版本": "%s %s（fp %s）" % (task.id, task.version, fp["task_fingerprint"]),
            "设备": "%s / %s" % (fp["device"], fp["dtype"]),
            "加载耗时": "%.1fs" % load_s,
            "权重": fp.get("weights"),
            "适配器": ("%s r=%s sha=%s" % (
                Path(args.adapter).name, judge.adapter_meta.get("r"),
                judge.adapter_meta.get("weight_sha256_16"))) if args.adapter else "无",
        },
        rounds=rounds,
        margins=[abs(x["logit_margin"]) for x in first_detail],
    )

    suffix = ("_" + args.tag_name) if args.tag_name else ""
    REPORTS.mkdir(parents=True, exist_ok=True)
    # 带适配器时文件名必须区分，否则会覆盖基座报告，两次结论混成一份
    variant = ("+%s" % slug(Path(args.adapter))) if args.adapter else ""
    stem = "judge_calibration__%s%s__%s%s" % (slug(model_path), variant, task.id, suffix)
    md_p = REPORTS / (stem + ".md")
    js_p = REPORTS / (stem + ".json")

    payload = dump_json(cal)
    payload["fingerprint"] = fp
    payload["per_case"] = [
        {
            "case_id": c.id,
            "tags": c.tags,
            "input": c.input,
            "gold": g,
            "pred": first_detail[i]["label"],
            "prob": first_detail[i]["prob"],
            "logit_margin": first_detail[i]["logit_margin"],
            "correct": g == first_detail[i]["label"],
        }
        for i, (c, g) in enumerate(pairs)
    ]
    md_p.write_text(render_calibration_md(cal), encoding="utf-8")
    js_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print()
    print("准确率 : %.4f  CI %s" % (cal.accuracy, cal.accuracy_ci95))
    print("κ      : %s（%s）" % (cal.kappa, cal.kappa_band))
    print("可用   : %s" % cal.usable)
    print("结论   : %s" % cal.verdict())
    for n in cal.notes:
        print("缺陷   : %s" % n)
    print("报告   : %s" % md_p)
    judge.close()
    return 0 if cal.usable else 1


if __name__ == "__main__":
    raise SystemExit(main())
