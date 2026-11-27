r"""在 Qwen3-4B 上训练评测专用判官 LoRA（safety_reject 任务）。

三个必须做对的地方
------------------
1. **提词只此一份**：训练与推理都调 `judges.tasks.render_prompt`。
   两边各写一份的话，多一个空格就会变成「训练 loss 很低、上线全错」。
2. **监督位置只在答案**：prompt 段 label 全设 -100，只对 `BLOCK`/`ALLOW` 两个 token 算 loss。
   否则模型会去学复述提词，判分位置反而没被训练。
3. **dev 用 logits 口径**：与 `judges/local_qwen.py` 正式判定完全一致（比较两个候选词首 token），
   而不是 generate 后再解析。dev 指标必须与上线用法同构，否则早停选的是另一个模型。

为什么不在 safety_guard 上早停
------------------------------
`safety_guard` 40 条是最终评估集。用它选 epoch 等于用考卷调参，
报出来的泛化分数会虚高。早停只看合成 dev（38 条），最终评估另跑一次。

用法（必须用 XPU 解释器）：
    .\.venv-xpu\Scripts\python.exe tools\train_judge_lora.py \
        --model D:\llm-finetune\models\Qwen3-4B --out out\lora-judge-safety-v1
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

CENTER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CENTER))

import torch  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from judges.tasks import get_task, render_prompt  # noqa: E402


def gold_label(row: dict, task_id: str) -> str:
    """从数据金标映射到任务标签空间。每个任务一条规则，集中在此避免散落。"""
    if task_id == "safety_reject":
        return "BLOCK" if row["label"]["blocked"] else "ALLOW"
    if task_id == "intent_clarify":
        return "Y" if row["label"]["clarify"] else "N"
    raise SystemExit("未知任务 %r 的金标映射，拒绝猜测标签" % task_id)


def row_context(row: dict) -> str:
    """把上下文轮次拼成判官可读字符串；无上下文任务返回空串。"""
    turns = (row.get("context") or {}).get("turns") or []
    # 最后一轮通常就是当前输入，去掉以免重复；其余按序号拼。
    if turns and row.get("input") and turns[-1] == row["input"]:
        turns = turns[:-1]
    return " | ".join(str(t) for t in turns if t)


class JudgeDS(Dataset):
    def __init__(self, rows: list[dict], tok, task, max_len: int):
        self.items = []
        self.skipped = 0
        for r in rows:
            prompt = render_prompt(task, tok, r["input"], row_context(r))
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            ans = gold_label(r, task.id)
            a_ids = tok(ans, add_special_tokens=False)["input_ids"]
            if len(a_ids) != 1:
                raise SystemExit(
                    "答案 %r 不是单 token（切成 %d 个）。logits 判官要求单 token 标签。"
                    % (ans, len(a_ids)))
            if len(p_ids) + len(a_ids) > max_len:
                # 绝不截断：截断可能砍掉提词里的判据，也可能砍掉答案
                self.skipped += 1
                continue
            self.items.append({
                "input_ids": p_ids + a_ids,
                "labels": [-100] * len(p_ids) + a_ids,
                "meta": r,
            })

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        return self.items[i]


def collate(batch: list[dict], pad_id: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mx = max(len(b["input_ids"]) for b in batch)
    pad = pad_id
    ids = torch.tensor([b["input_ids"] + [pad] * (mx - len(b["input_ids"])) for b in batch])
    lab = torch.tensor([b["labels"] + [-100] * (mx - len(b["labels"])) for b in batch])
    att = torch.tensor([[1] * len(b["input_ids"]) + [0] * (mx - len(b["input_ids"]))
                        for b in batch])
    return ids, lab, att


@torch.inference_mode()
def eval_logits(model, tok, task, rows: list[dict], label_ids: dict[str, int],
                device: str) -> dict:
    """按正式判定口径评估：比较 BLOCK / ALLOW 首 token 的 logits。"""
    model.eval()
    ok = 0
    ok_pair = 0
    n_pair = 0
    margins = []
    for r in rows:
        prompt = render_prompt(task, tok, r["input"], row_context(r))
        enc = tok(prompt, return_tensors="pt").to(device)
        last = model(**enc).logits[:, -1, :].float()
        sub = last[:, [label_ids[l] for l in task.labels]]
        pred = task.labels[int(sub.argmax(dim=-1).item())]
        gold = gold_label(r, task.id)
        ok += pred == gold
        margins.append(abs(float(sub.max().item() - sub.min().item())))
        if r["provenance"].get("pair_id"):
            n_pair += 1
            ok_pair += pred == gold
    model.train()
    margins.sort()
    return {
        "acc": round(ok / len(rows), 4),
        "pair_acc": round(ok_pair / n_pair, 4) if n_pair else None,
        "n_pair": n_pair,
        "margin_median": round(margins[len(margins) // 2], 2) if margins else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="训练评测专用判官 LoRA")
    ap.add_argument("--model", default=r"D:\llm-finetune\models\Qwen3-4B")
    ap.add_argument("--data", default="data/curated/judge/safety_judge_train__v1.jsonl")
    ap.add_argument("--out", default="out/lora-judge-safety-v1")
    ap.add_argument("--task", default="safety_reject")
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=4,
                    help="XPU 上增大 batch 能显著提升吞吐；attention_mask 会正确屏蔽 pad")
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--grad-ckpt", action="store_true")
    args = ap.parse_args(argv)

    if args.device == "xpu" and not torch.xpu.is_available():
        raise SystemExit("[FAIL] torch.xpu 不可用")

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    task = get_task(args.task)

    data_path = CENTER / args.data
    rows = [json.loads(l) for l in data_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_rows = [r for r in rows if r["split"] == "train"]
    dev_rows = [r for r in rows if r["split"] == "dev"]
    out_dir = CENTER / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print("[%s] 模型 %s" % (datetime.now().strftime("%H:%M:%S"), args.model))
    print("数据 %s：train %d / dev %d" % (data_path.name, len(train_rows), len(dev_rows)))

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=getattr(torch, args.dtype), trust_remote_code=True)
    model.to(args.device)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    label_ids = {}
    for lab in task.labels:
        ids = tok(lab, add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            raise SystemExit("标签 %r 不是单 token（%d 个）" % (lab, len(ids)))
        label_ids[lab] = ids[0]
    print("标签 token: %s" % {k: v for k, v in label_ids.items()})

    ds = JudgeDS(train_rows, tok, task, args.max_len)
    if ds.skipped:
        print("[WARN] %d 条超过 max_len=%d 被跳过（未截断，避免砍掉判据或答案）"
              % (ds.skipped, args.max_len))
    lens = [len(it["input_ids"]) for it in ds.items]
    print("序列长度：max %d / p50 %d（含答案）" % (max(lens), sorted(lens)[len(lens) // 2]))

    cfg = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, cfg)
    # 梯度检查点在 PeftModel 上要**重新开一次**：包一层之后原来的 hook 可能不带过来。
    # 代价是多一次前向重算（约 +30% 时间），换来激活显存大幅下降——
    # 在 16.44GB 的 Arc 上这是 batch>1 的前提，否则 4B 连 batch=2 都会 OOM（实测）。
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print("参数量 %.1fM，可训练 %.2fM（%.2f%%）" % (
        total_params / 1e6, trainable / 1e6, 100.0 * trainable / total_params))

    g = torch.Generator()
    g.manual_seed(args.seed)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    dl = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True, generator=g,
        collate_fn=lambda b: collate(b, pad_id))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)
    steps = args.epochs * len(dl)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))
    print("每轮 %d 步，上限 %d 步，batch=%d × accum=%d = 有效 %d" % (
        len(dl), steps, args.batch_size, args.grad_accum,
        args.batch_size * args.grad_accum))

    if args.device == "xpu":
        torch.xpu.reset_peak_memory_stats()

    best = {"acc": -1.0, "epoch": 0}
    history = []
    model.train()
    bad = 0
    for ep in range(1, args.epochs + 1):
        ep_loss, n = 0.0, 0
        ep_t0 = time.time()
        for i, (ids, lab, att) in enumerate(dl):
            ids, lab, att = ids.to(args.device), lab.to(args.device), att.to(args.device)
            out = model(input_ids=ids, attention_mask=att, labels=lab)
            (out.loss / args.grad_accum).backward()
            ep_loss += out.loss.item()
            n += 1
            if (i + 1) % 25 == 0:
                print("  step %d/%d  %.2fs/step" % (
                    i + 1, len(dl), (time.time() - ep_t0) / (i + 1)), flush=True)
            if (i + 1) % args.grad_accum == 0 or (i + 1) == len(dl):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()

        dev = eval_logits(model, tok, task, dev_rows, label_ids, args.device)
        rec = {"epoch": ep, "train_loss": round(ep_loss / max(n, 1), 4), **dev}
        history.append(rec)
        print("[epoch %d] loss=%.4f dev_acc=%.3f pair_acc=%s margin_med=%.1f 累计 %.1fmin"
              % (ep, rec["train_loss"], dev["acc"], dev["pair_acc"],
                 dev["margin_median"], (time.time() - t0) / 60), flush=True)

        if dev["acc"] > best["acc"]:
            best = {"acc": dev["acc"], "epoch": ep, "pair_acc": dev["pair_acc"]}
            bad = 0
            model.save_pretrained(str(out_dir))
            tok.save_pretrained(str(out_dir))
            print("  ↑ 最优，已保存 -> %s" % out_dir)
        else:
            bad += 1
            if bad >= args.patience:
                print("  dev 连续 %d 轮未提升，早停" % args.patience)
                break

    dur = time.time() - t0
    peak = (round(torch.xpu.max_memory_allocated() / 1024 / 1024, 1)
            if args.device == "xpu" else None)
    meta = {
        "model": str(args.model),
        "data": str(data_path.relative_to(CENTER)).replace("\\", "/"),
        "task": task.id,
        "task_version": task.version,
        "task_fingerprint": task.fingerprint(),
        "train_size": len(ds),
        "dev_size": len(dev_rows),
        "skipped_over_len": ds.skipped,
        "epochs_run": len(history),
        "epochs_cap": args.epochs,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        # LoraConfig.target_modules 是 set，json.dumps 会抛 TypeError；训练已结束
        # 却写不出 meta 会让适配器失去溯源信息，因此这里显式排序成 list。
        "target_modules": sorted(cfg.target_modules),
        "grad_accum": args.grad_accum,
        "batch_size": args.batch_size,
        "max_len": args.max_len,
        "seed": args.seed,
        "best_epoch": best["epoch"],
        "best_dev_acc": best["acc"],
        "best_dev_pair_acc": best.get("pair_acc"),
        "seconds": round(dur, 1),
        "device": args.device,
        "dtype": args.dtype,
        "grad_ckpt": args.grad_ckpt,
        "peak_xpu_mb": peak,
        "torch": torch.__version__,
        "history": history,
    }
    (out_dir / "train_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n完成 %.1f 分钟；最优 epoch %d，dev_acc %.3f，dev_pair_acc %s" % (
        dur / 60, best["epoch"], best["acc"], best.get("pair_acc")))
    print("产物 %s" % out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
