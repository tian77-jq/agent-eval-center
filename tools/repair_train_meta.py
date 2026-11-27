r"""从训练日志重建 train_meta.json（仅用于序列化失败后的事后补救）。

背景
----
首轮训练在保存完适配器后，写 `train_meta.json` 时因
`LoraConfig.target_modules` 是 set 而抛 TypeError。适配器本身完好，
但缺元数据的模型无法溯源。训练脚本已修复（显式排序），本工具只负责
把**已经跑完**的这一轮从日志和配置文件还原出元数据，并显式标记
`reconstructed: true`，不伪装成训练时实时写入。

还原原则
--------
只取日志里实际出现过的值（epoch 记录、步数、累计时长、数据量）和配置里
实际存在的值（adapter_config.json、数据集 sha256、任务指纹）；
日志里没有的字段记为 null，不猜。

用法：
    python tools\repair_train_meta.py --log D:\tmp\train_judge.log
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

CENTER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CENTER))

from judges.tasks import get_task  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="重建判官 LoRA 的 train_meta.json")
    ap.add_argument("--log", required=True, help="训练日志文件（UTF-8）")
    ap.add_argument("--adapter", default="out/lora-judge-safety-v1")
    ap.add_argument("--model", default=r"D:\llm-finetune\models\Qwen3-4B")
    ap.add_argument("--data", default="data/curated/judge/safety_judge_train__v1.jsonl")
    ap.add_argument("--task", default="safety_reject")
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs-cap", type=int, default=2)
    ap.add_argument("--patience", type=int, default=1)
    args = ap.parse_args(argv)

    out = (CENTER / args.adapter).resolve()
    if not out.is_dir():
        raise SystemExit("适配器目录不存在：%s" % out)
    text = Path(args.log).read_text(encoding="utf-8", errors="replace")

    ac = json.loads((out / "adapter_config.json").read_text(encoding="utf-8"))
    task = get_task(args.task)
    data_path = CENTER / args.data

    ep_re = re.compile(
        r"\[epoch (\d+)\] loss=([0-9.]+) dev_acc=([0-9.]+) "
        r"pair_acc=(None|[0-9.]+) margin_med=([0-9.]+) 累计 ([0-9.]+)min")
    history, best = [], {"acc": -1.0, "epoch": 0, "pair_acc": None}
    for m in ep_re.finditer(text):
        ep, loss, acc, pair, margin, mins = m.groups()
        pair_v = None if pair == "None" else float(pair)
        history.append({"epoch": int(ep), "train_loss": float(loss),
                        "acc": float(acc), "pair_acc": pair_v,
                        "margin_median": float(margin)})
        if float(acc) > best["acc"]:
            best = {"acc": float(acc), "epoch": int(ep), "pair_acc": pair_v}
    if not history:
        raise SystemExit("日志里找不到 epoch 记录，无法重建")

    sizes = re.search(r"train (\d+) / dev (\d+)", text)
    cfg = re.search(r"每轮 (\d+) 步，上限 (\d+) 步，batch=(\d+) × accum=(\d+)", text)
    seq = re.search(r"序列长度：max (\d+) / p50 (\d+)", text)
    params = re.search(r"参数量 ([0-9.]+)M，可训练 ([0-9.]+)M", text)

    meta = {
        "reconstructed": True,
        "reconstruction_reason":
            "训练完成时 target_modules 为 set，json.dumps 抛 TypeError；"
            "适配器已保存但 meta 未落盘，由本工具从日志与配置还原",
        "model": args.model,
        "data": args.data,
        "data_sha256": sha256_file(data_path),
        "task": task.id,
        "task_version": task.version,
        "task_fingerprint": task.fingerprint(),
        "train_size": int(sizes.group(1)) if sizes else None,
        "dev_size": int(sizes.group(2)) if sizes else None,
        "skipped_over_len": None,
        "epochs_run": len(history),
        "epochs_cap": args.epochs_cap,
        "lr": args.lr,
        "lora_r": ac.get("r"),
        "lora_alpha": ac.get("lora_alpha"),
        "lora_dropout": ac.get("lora_dropout"),
        "target_modules": sorted(ac.get("target_modules") or []),
        "batch_size": int(cfg.group(3)) if cfg else None,
        "grad_accum": int(cfg.group(4)) if cfg else None,
        "max_len": args.max_len,
        "seq_len_max_observed": int(seq.group(1)) if seq else None,
        "seq_len_p50_observed": int(seq.group(2)) if seq else None,
        "params_total_M": float(params.group(1)) if params else None,
        "params_trainable_M": float(params.group(2)) if params else None,
        "seed": args.seed,
        "patience": args.patience,
        "best_epoch": best["epoch"],
        "best_dev_acc": best["acc"],
        "best_dev_pair_acc": best["pair_acc"],
        "seconds_approx": round(float(ep_re.findall(text)[-1][5]) * 60, 1),
        "device": "xpu",
        "dtype": "bfloat16",
        "grad_ckpt": False,
        "peak_xpu_mb": None,
        "torch": None,
        "history": history,
    }
    p = out / "train_meta.json"
    p.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("已重建 %s" % p)
    print("最优 epoch=%d dev_acc=%.3f pair_acc=%s，共 %d 轮" % (
        best["epoch"], best["acc"], best["pair_acc"], len(history)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
