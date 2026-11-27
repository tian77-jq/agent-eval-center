# -*- coding: utf-8 -*-
r"""实测：Intel Arc 130T（16GB）能否承载 Qwen3-4B 的 bf16 LoRA 训练。

为什么必须先测
--------------
XPU 上没有成熟的 QLoRA（bitsandbytes 以 CUDA 为主），所以 4B 只能走 bf16 LoRA。
按参数估算：权重 4.0B × 2B = 8.0GB，加激活与 LoRA 约 9–10GB，16GB 理论够用。
但"理论够用"在 XPU 上不可靠——显存碎片、算子临时缓冲、驱动预留都可能吃掉 2–3GB。
所以本探针不改任何训练代码，只做一件事：**真跑一次前向+反向+优化器步进，报真实峰值**。

判据
----
    peak < 14.5GB           → 可行，可开正式训练
    14.5GB ≤ peak < 16GB    → 勉强可行，必须开梯度检查点并降 MAX_LEN
    OOM                     → 不可行，需换 4bit 量化或改小模型

产出
----
    reports/xpu_4b_memory_probe.json

用法
----
    .\.venv-xpu\Scripts\python.exe tools\probe_xpu_4b_memory.py
"""
from __future__ import annotations

import json
import os
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch

CENTER = Path(__file__).resolve().parents[1]
MODEL = os.environ.get("MODEL_PATH", r"D:\llm-finetune\models\Qwen3-4B")
OUT = CENTER / "reports" / "xpu_4b_memory_probe.json"

# 与 D:\llm-finetune\train_lora_v2.py 完全一致的训练形态，否则数字不可迁移
MAX_LEN = int(os.environ.get("MAX_LEN", "320"))
LORA_R = int(os.environ.get("LORA_R", "8"))
LORA_ALPHA = int(os.environ.get("LORA_ALPHA", "16"))
STEPS_TIMED = int(os.environ.get("STEPS", "4"))

GB = 1024 ** 3


def gb(x: float) -> float:
    return round(x / GB, 2)


def mem(tag: str, rec: dict) -> None:
    alloc = torch.xpu.memory_allocated()
    peak = torch.xpu.max_memory_allocated()
    reserved = torch.xpu.memory_reserved()
    rec["stages"][tag] = {"allocated_gb": gb(alloc), "peak_gb": gb(peak), "reserved_gb": gb(reserved)}
    print("%-22s alloc=%5.2fGB peak=%5.2fGB reserved=%5.2fGB" % (tag, alloc / GB, peak / GB, reserved / GB))


def main() -> int:
    rec: dict = {
        "generated_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "model_path": MODEL,
        "device": None,
        "torch": torch.__version__,
        "max_len": MAX_LEN,
        "lora": {"r": LORA_R, "alpha": LORA_ALPHA},
        "stages": {},
        "verdict": None,
    }

    if not torch.xpu.is_available():
        print("[FAIL] torch.xpu 不可用")
        rec["verdict"] = "XPU_UNAVAILABLE"
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        return 2

    props = torch.xpu.get_device_properties(0)
    rec["device"] = torch.xpu.get_device_name(0)
    rec["total_vram_gb"] = round(props.total_memory / GB, 2)
    print("设备: %s  显存 %.2fGB  torch %s" % (rec["device"], rec["total_vram_gb"], torch.__version__))

    torch.xpu.reset_peak_memory_stats()
    t0 = time.time()
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, dtype=torch.bfloat16, trust_remote_code=True)
        load_s = time.time() - t0
        rec["stages"]["load_cpu"] = {"seconds": round(load_s, 1)}
        mem("加载后(仍在CPU)", rec)

        model.to("xpu")
        mem("搬上XPU", rec)
        rec["params_m"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)

        from peft import LoraConfig, get_peft_model

        cfg = LoraConfig(
            r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05, bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, cfg)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        rec["trainable_m"] = round(trainable / 1e6, 2)
        rec["trainable_pct"] = round(trainable / sum(p.numel() for p in model.parameters()) * 100, 3)
        mem("挂LoRA后", rec)

        # 一条与真实数据同形的样本：prompt 较长 + 8 token 答案
        ids = torch.randint(100, 150000, (1, MAX_LEN), dtype=torch.long, device="xpu")
        labels = ids.clone()
        labels[:, : MAX_LEN - 8] = -100

        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=2e-4)
        model.train()

        torch.xpu.reset_peak_memory_stats()
        times = []
        for i in range(STEPS_TIMED):
            ts = time.time()
            out = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels)
            (out.loss / 4).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad()
            times.append(round(time.time() - ts, 3))
            if i == 0:
                mem("首个step后(峰值刷新)", rec)
        mem("训练峰值", rec)

        rec["steps_seconds"] = times
        rec["sec_per_step_median"] = sorted(times)[len(times) // 2]
        peak_gb = rec["stages"]["训练峰值"]["peak_gb"]
        rec["headroom_gb"] = round(rec["total_vram_gb"] - peak_gb, 2)

        if peak_gb < 14.5:
            rec["verdict"] = "FEASIBLE"
        elif peak_gb < rec["total_vram_gb"]:
            rec["verdict"] = "TIGHT_NEED_GRAD_CKPT"
        else:
            rec["verdict"] = "OOM"

        # 按 2000 条样本 × 3 epoch 估算训练时长（batch=1, grad_accum=4）
        sps = rec["sec_per_step_median"]
        rec["estimate_2000x3_epoch_hours"] = round(2000 * 3 * sps / 3600, 2)
        print("\n每步 %.3fs → 2000 条 × 3 epoch 约 %.1f 小时"
              % (sps, rec["estimate_2000x3_epoch_hours"]))
        print("结论: %s（峰值 %.2fGB / 总 %.2fGB，余量 %.2fGB）"
              % (rec["verdict"], peak_gb, rec["total_vram_gb"], rec["headroom_gb"]))
    except Exception as exc:  # noqa: BLE001
        rec["verdict"] = "OOM" if "memory" in str(exc).lower() else "ERROR"
        rec["error"] = "%s: %s" % (type(exc).__name__, exc)
        rec["traceback"] = traceback.format_exc(limit=8)
        print("[FAIL] %s" % rec["error"])
    finally:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        print("产物: %s" % OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
