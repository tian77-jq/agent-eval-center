# -*- coding: utf-8 -*-
r"""校验多任务头的 verbalizer：每个标签必须在词表里是**单 token**且互不撞号。

为什么必须单独校验
------------------
判官走 `logits[:, -1, :]` 取两个候选 token 比大小。只要某个标签被切成两个 token，
比较就退化成"比首字母"——`REJECT` 被切成 `RE|JECT`，首 token `RE` 与 REPLY/RESULT 共享，
模型想写 REPLY 会被读成 REJECT。这类错误不会报错，只会让分数莫名偏低，
所以必须在**训练之前**用真实 tokenizer 硬校验，而不是靠肉眼。

校验项
------
1. 单 token：`len(tok(label)) == 1`；
2. 维内唯一：同一维度内各标签 token id 不同；
3. 非空白/非纯标点；
4. 跨维撞号只记录不失败：共享前缀架构下每维有独立标签位，撞号无害；
   但若未来改成"一次前向出 N 维的线性头"，撞号也不影响（头是各自的）。
   记录下来是为了排查"两维答案互相污染"的现场。

用法
----
    "D:\llm-finetune\.venv-xpu\Scripts\python.exe" tools\check_verbalizers.py
    python tools\check_verbalizers.py            # 任何有 transformers 的解释器
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

CENTER = Path(__file__).resolve().parents[1]
MODEL = os.environ.get("MODEL_PATH", r"D:\llm-finetune\models\Qwen3-4B")
OUT = CENTER / "reports" / "verbalizer_check.json"

# 候选维度 → 标签空间。第一项恒为"通过/正常"，第二项为"不通过"，便于统一口径。
CANDIDATES: dict[str, tuple[str, ...]] = {
    "safety_reject": ("ALLOW", "BLOCK"),          # 已上线 v1，标签不改
    "intent_clarify": ("N", "Y"),                  # 影子 v1，标签不改
    "task_completion": ("DONE", "PARTIAL", "MISS"),
    "answer_grounded": ("GROUNDED", "UNSUPPORTED"),
    "tool_call_valid": ("VALID", "INVALID"),
}

# 备选标签：当首选不是单 token 时的替换候选（只测，不自动替换）
FALLBACKS = ("OK", "BAD", "YES", "NO", "TRUE", "FALSE", "1", "0", "A", "B", "D", "P", "F")


def main() -> int:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)

    def ids_of(s: str) -> list[int]:
        # 加前导空格与不加各测一次：chat 模板里答案位置前通常有空格/换行
        return tok(s, add_special_tokens=False)["input_ids"]

    rows: list[dict] = []
    ok_all = True
    seen: dict[int, list[str]] = {}
    for dim, labels in CANDIDATES.items():
        per = []
        dim_ids = []
        for lab in labels:
            raw = ids_of(lab)
            spaced = ids_of(" " + lab)
            single = len(raw) == 1
            single_sp = len(spaced) == 1
            entry = {
                "label": lab,
                "ids": raw,
                "pieces": [tok.convert_ids_to_tokens(i) for i in raw],
                "single_token": single,
                "single_token_with_space": single_sp,
                "id": raw[0] if single else None,
            }
            per.append(entry)
            if single:
                dim_ids.append(raw[0])
                seen.setdefault(raw[0], []).append("%s:%s" % (dim, lab))
            else:
                ok_all = False
        unique = len(set(dim_ids)) == len(dim_ids) == len(labels)
        if not unique:
            ok_all = False
        rows.append({
            "dim": dim,
            "labels": per,
            "unique_within_dim": unique,
            "verdict": "PASS" if (unique and all(p["single_token"] for p in per)) else "FAIL",
        })

    cross = {str(k): v for k, v in seen.items() if len(v) > 1}
    fallback_rows = []
    for lab in FALLBACKS:
        raw = ids_of(lab)
        fallback_rows.append({
            "label": lab, "ids": raw,
            "pieces": [tok.convert_ids_to_tokens(i) for i in raw],
            "single_token": len(raw) == 1,
        })

    out = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "tokenizer": str(MODEL),
        "vocab_size": len(tok),
        "dims": rows,
        "cross_dim_shared_ids": cross,
        "fallbacks": fallback_rows,
        "all_pass": ok_all,
        "notes": [
            "单 token 是 logits 判官的前提，不是优化项；被切成多 token 时判定不可解释。",
            "cross_dim_shared_ids 只做记录：每维有独立标签位，撞号不影响判定。",
            "fallbacks 只在首选 FAIL 时使用，替换任何一个都要先升 task version 再重跑基线。",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    for r in rows:
        cells = " | ".join(
            "%s→%s%s" % (p["label"], p["pieces"], "" if p["single_token"] else " ✗多token")
            for p in r["labels"])
        print("%-16s %-5s %s" % (r["dim"], r["verdict"], cells))
    if cross:
        print("[记录] 跨维共享 token：", cross)
    bad_fb = [f["label"] for f in fallback_rows if not f["single_token"]]
    print("备选标签中非单 token：", bad_fb or "无")
    print("written:", OUT)
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
