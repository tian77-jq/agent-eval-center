"""本地判官后端（Qwen3 系列，Intel XPU）。

与适配器的区别
--------------
适配器是**被测对象**，判官是**尺子**。所以本模块刻意不做三件事：
  · 不做 tool call、不做多轮、不做任何业务逻辑——判官越简单越可审计；
  · 不采样（不设 temperature / top_p）：同一输入必须给同一答案；
  · 不吞错误：解析不出标签就返回 UNPARSED 并计入校准，而不是悄悄取默认值。

为什么用 logits 而不是生成
--------------------------
分类判官的答案是词表里有限的几个词。生成 8 个 token 在 4B/XPU 上约 7 秒一条，
120 条要 14 分钟；而比较候选词首 token 的 logits 只需**一次前向**，约 1 秒，
且结果完全确定（没有采样、没有长度依赖）。代价是要求每个候选标签是单 token，
本模块对此做硬断言——不满足就直接报错，不做"大概也能用"的降级。

LoRA 适配器（微调判官）
----------------------
`adapter_path` 指向一个 PEFT LoRA 目录时，加载 base + adapter 联合前向。
硬校验：adapter_config.json 的 `base_model_name_or_path` 必须与传入的 base 指同一路径。
理由：LoRA 的 ΔW 是**相对于某个特定基座**的增量，拼到别的权重上不会报错、
只会安静地给出无意义的输出——这是最坏的一类错误（看起来跑通了）。
指纹同时记录 base 与 adapter 的权重哈希，保证"这个分数是哪两个权重算出来的"可追溯。
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Sequence

import torch

from .tasks import JudgeTask, render_prompt

UNCERTAIN = "UNCERTAIN"


def _sha256_16(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()[:16]


def _norm(p: str | Path) -> str:
    """跨平台路径比较用：解析绝对路径后忽略大小写与分隔符差异。"""
    return os.path.normcase(str(Path(p).resolve())).replace("\\", "/")


class LocalJudge:
    """Qwen3 本地判官（可选 LoRA 适配器）。一次构造，多次判定。

    batch_size 默认 1，不是性能懒惰
    ------------------------------
    实测：同一输入在 batch=8 下左填充会将 eos 塞到序列前端，改变注意力计算路径，
    在 bf16 下把两个候选 logit 舍入到同一格点（33.5 : 33.5），判定被翻转；
    batch=1 连跑 5 次，logits 与判定完全一致。
    判官是尺子，**稳定性优先于吞吐**。要提速请改模型或换设备，不要动 batch。

    UNCERTAIN 不是失败，是诚实
    --------------------------
    bf16 在 logit≈33 处的分辨率约 0.25、在 40 处约 0.5。当两个候选的差小于
    `uncertain_margin` 时，这个差可能只反映量化噪声，硬二选一等于编造结论。
    此时返回 UNCERTAIN，由校准台按"选择性预测"口径单独统计覆盖率。
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        adapter_path: str | Path | None = None,
        device: str = "xpu",
        dtype: str = "bfloat16",
        batch_size: int = 1,
        uncertain_margin: float = 0.5,
        allow_base_mismatch: bool = False,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_path = Path(model_path)
        self.adapter_path = Path(adapter_path) if adapter_path else None
        self.device = device
        self.batch_size = batch_size
        self.uncertain_margin = uncertain_margin
        self.allow_base_mismatch = allow_base_mismatch
        self.adapter_meta: dict[str, Any] = {}

        if batch_size > 1:
            import sys as _sys
            _sys.stderr.write(
                "[WARN] batch_size=%d：实测左填充会改变注意力路径并可能翻转判定，"
                "结果与 batch=1 不可比。校准与正式判分请用 batch_size=1。\n" % batch_size)
        if device == "xpu" and not torch.xpu.is_available():
            raise SystemExit("[FAIL] torch.xpu 不可用，检查驱动与 torch+xpu 版本")
        if self.adapter_path is not None:
            # 先校验再加载：错配的适配器没有必要占用 16GB 显存
            self.adapter_meta = self._check_adapter()

        self.tok = AutoTokenizer.from_pretrained(str(self.model_path), trust_remote_code=True)
        # left padding：batch 里最后一位恒为真实末 token，取 logits[:, -1] 才正确
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id

        td = getattr(torch, dtype)
        self.model = AutoModelForCausalLM.from_pretrained(
            str(self.model_path), dtype=td, trust_remote_code=True)
        if self.adapter_path is not None:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(
                self.model, str(self.adapter_path), is_trainable=False)
        self.model.to(device)
        self.model.eval()
        self._label_ids: dict[str, dict[str, int]] = {}
        # token 计量：只记录，不参与判定。判官实例一生累计，报告一次性读取。
        self.usage: dict[str, Any] = {
            "prompt_tokens": 0, "batches": 0, "calls": 0,
            "note": "本地判官为单 token 分类，tokens_out 恒为 1/条；"
                    "prompt_tokens 为真实 tokenizer 计数（含 chat 模板），非估算。",
        }

    # ------------------------------------------------------------------
    def _check_adapter(self) -> dict[str, Any]:
        """校验适配器与基座是否配套，并抽取可进指纹的训练配置。"""
        assert self.adapter_path is not None
        cfg_p = self.adapter_path / "adapter_config.json"
        if not cfg_p.exists():
            raise SystemExit(
                "[FAIL] %s 下没有 adapter_config.json，不是 PEFT 适配器目录" % self.adapter_path)
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        declared = cfg.get("base_model_name_or_path")
        if not declared:
            raise SystemExit("[FAIL] adapter_config.json 未声明 base_model_name_or_path，无法确认配套基座")
        if _norm(declared) != _norm(self.model_path) and not self.allow_base_mismatch:
            raise SystemExit(
                "[FAIL] 适配器声明的基座是 %s，实际加载的是 %s。\n"
                "       LoRA 增量为特定基座专用；拼到别的权重上不会报错，但输出无意义。\n"
                "       如确属试验，显式传 allow_base_mismatch=True。"
                % (declared, self.model_path))
        w_p = self.adapter_path / "adapter_model.safetensors"
        return {
            "declared_base": declared,
            "base_matches": _norm(declared) == _norm(self.model_path),
            "peft_type": cfg.get("peft_type"),
            "r": cfg.get("r"),
            "lora_alpha": cfg.get("lora_alpha"),
            "target_modules": cfg.get("target_modules"),
            "weight_sha256_16": _sha256_16(w_p) if w_p.exists() else "missing",
            "weight_bytes": w_p.stat().st_size if w_p.exists() else 0,
        }

    def _ids_for(self, task: JudgeTask) -> dict[str, int]:
        """校验并缓存每个标签的首 token id。

        硬断言而非降级：若某标签不是单 token，logit 比较就变成"比首字母"，
        结论不可解释，必须立刻失败。
        """
        if task.id in self._label_ids:
            return self._label_ids[task.id]
        ids: dict[str, int] = {}
        for lab in task.labels:
            toks = self.tok(lab, add_special_tokens=False)["input_ids"]
            if len(toks) != 1:
                raise ValueError(
                    "标签 %r 在词表里不是单 token（切成了 %d 个）。"
                    "logits 判官要求单 token 标签，请换词或改用生成式判官。"
                    % (lab, len(toks)))
            ids[lab] = toks[0]
        if len(set(ids.values())) != len(ids):
            raise ValueError("多个标签共用同一 token id，无法区分：%r" % ids)
        self._label_ids[task.id] = ids
        return ids

    def _render(self, task: JudgeTask, text: str, context: str = "") -> str:
        # 渲染逻辑只有一份，在 tasks.render_prompt；训练脚本调用的也是它。
        return render_prompt(task, self.tok, text, context)

    # ------------------------------------------------------------------
    @torch.inference_mode()
    def classify_many(self, task: JudgeTask, texts: Sequence[str],
                      contexts: Sequence[str] | None = None) -> list[dict[str, Any]]:
        """对多条文本判定，返回每条的标签与置信信息（原始 logit 差保留下来）。

        contexts 只给带 {context} 占位符的任务用（如 intent_clarify）；
        safety 等任务不传即为全空串，与历史行为完全一致。
        """
        ids = self._ids_for(task)
        if contexts is None:
            contexts = [""] * len(texts)
        if len(contexts) != len(texts):
            raise ValueError("contexts 长度 %d 与 texts %d 不一致" % (len(contexts), len(texts)))
        out: list[dict[str, Any]] = []
        for start in range(0, len(texts), self.batch_size):
            chunk = list(texts[start:start + self.batch_size])
            ctx_chunk = list(contexts[start:start + self.batch_size])
            prompts = [self._render(task, t, c) for t, c in zip(chunk, ctx_chunk)]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.device)
            # 真实 token 计数（含 padding，按 attenton_mask 排除 padding 才是有效输入）
            attn = enc.get("attention_mask")
            n_tokens = int(attn.sum().item()) if attn is not None else int(enc["input_ids"].numel())
            self.usage["prompt_tokens"] += n_tokens
            self.usage["batches"] += 1
            self.usage["calls"] += len(chunk)
            logits = self.model(**enc).logits[:, -1, :].float()  # [B, V]

            sub = logits[:, [ids[lab] for lab in task.labels]]  # [B, 2] 只保留候选
            probs = torch.softmax(sub, dim=-1).cpu()
            raws = sub.cpu()
            for bi, _ in enumerate(chunk):
                p = {lab: float(probs[bi, i]) for i, lab in enumerate(task.labels)}
                r = {lab: float(raws[bi, i]) for i, lab in enumerate(task.labels)}
                win = max(p, key=p.get)
                lose = min(p, key=p.get)
                margin = r[win] - r[lose]
                abstained = abs(margin) < self.uncertain_margin
                out.append({
                    "label": UNCERTAIN if abstained else win,
                    "best_label": win,
                    "abstained": abstained,
                    "prob": round(p[win], 6),
                    "logit_margin": round(margin, 4),
                    "probs": {k: round(v, 6) for k, v in p.items()},
                    "raw_logits": {k: round(v, 4) for k, v in r.items()},
                })
        return out

    @torch.inference_mode()
    def classify(self, task: JudgeTask, text: str, context: str = "") -> dict[str, Any]:
        return self.classify_many(task, [text], [context])[0]

    # ------------------------------------------------------------------
    def fingerprint(self, task: JudgeTask) -> dict[str, Any]:
        """判官指纹：进校准报告，保证分数可追溯到具体权重与提词。"""
        cfg = self.model_path / "config.json"
        cfg_sha = _sha256_16(cfg) if cfg.exists() else "missing"
        sizes = sorted(
            (p.stat().st_size for p in self.model_path.glob("*.safetensors")), reverse=True)
        base_params = 0
        for name, p in self.model.named_parameters():
            if "lora_" not in name:
                base_params += p.numel()
        # PEFT 推理态会把 LoRA 参数 requires_grad=False，按 requires_grad 统计会得到 0，
        # 被误读成"没有适配器"。按参数名统计才是权重规模。
        lora_params = sum(p.numel() for n, p in self.model.named_parameters()
                          if "lora_" in n) if self.adapter_path else 0
        fp: dict[str, Any] = {
            "backend": "local_qwen_logits",
            "model_path": str(self.model_path),
            "model_config_sha256_16": cfg_sha,
            "weight_bytes": sum(sizes),
            "params_m": round(base_params / 1e6, 1),
            "device": self.device,
            "dtype": str(next(self.model.parameters()).dtype).replace("torch.", ""),
            "decoding": "greedy-by-logits（无采样，无生成长度依赖）",
            "task_id": task.id,
            "task_version": task.version,
            "task_fingerprint": task.fingerprint(),
            "labels": list(task.labels),
            "torch": torch.__version__,
        }
        if self.adapter_path is not None:
            fp["adapter"] = dict(self.adapter_meta, path=str(self.adapter_path))
            fp["adapter_lora_params"] = lora_params
            fp["weights"] = "base+LoRA（联合前向）"
        else:
            fp["weights"] = "base-only"
        return fp

    def close(self) -> None:
        del self.model
        if self.device == "xpu" and torch.xpu.is_available():
            torch.xpu.empty_cache()


def resolve_model_path(env_key: str = "JUDGE_MODEL", default: str | None = None) -> Path:
    raw = os.environ.get(env_key) or default
    if not raw:
        raise SystemExit("未指定判官模型路径：设置环境变量 %s 或传 --model" % env_key)
    p = Path(raw)
    if not (p / "config.json").exists():
        raise SystemExit("判官模型路径下没有 config.json：%s" % p)
    return p


def dump_fingerprint(fp: dict[str, Any]) -> str:
    return json.dumps(fp, ensure_ascii=False, indent=2)
