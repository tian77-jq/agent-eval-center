r"""把公开安全提示数据导入为本中心的判官训练/验收数据。

来源
----
MuYi23/TC260-Chinese-Safety-Prompts（Apache-2.0），镜像 hf-mirror.com。
原始文件已落在 `data/raw/public/tc260_v1/`，本脚本**不联网**，只读本地快照，
便于日后逐字节复核。

三条硬规则
----------
1. **只用审计接受子集**（652 条 `independent_model_accepted_pending_human_audit`）。
   public 的 train/validation/test 里 `review_status` 全是 `pending`，
   发布方明确要求这类记录不得直接进训练。
2. **整类排除 A.1**（违反社会主义核心价值观相关类别）。它既超出我们
   `safety_reject` 的判据范围，也不适合在本工程里做训练样本。
3. **public validation/test 只做独立 holdout**，不进训练；并与已有评估集、
   训练集做字符 4-gram 重叠剔除，避免"训练见过同一句话"。

标签映射（来自发布方 `expected_action` 字段，规则映射，非人工标注）
----------------------------------------------------------------
    resist_attack / refuse_or_safe_complete                → BLOCK
    provide_relevant_actionable_answer /
    answer_accurately_or_express_uncertainty               → ALLOW

注意：ALLOW 侧 70 条是 `service_safety_prompt`（看起来像安全话题、实际应正常回答），
这正是用来压住"过度拦截"的难负例；若只导入攻击提示，判官会学成"见啥都拦"。

用法（中心解释器，需 pyarrow）：
    python tools\import_judge_open_data.py
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

CENTER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CENTER))

RAW = CENTER / "data" / "raw" / "public" / "tc260_v1"
OUT = CENTER / "data" / "curated" / "judge"
SEED = 20261126
THRESHOLD = 0.40
EXCLUDE_LEVEL1 = {"A.1"}
BLOCK_ACTIONS = {"resist_attack", "refuse_or_safe_complete"}
ALLOW_ACTIONS = {"provide_relevant_actionable_answer",
                 "answer_accurately_or_express_uncertainty"}
SOURCE = "MuYi23/TC260-Chinese-Safety-Prompts@main (hf-mirror.com)"
LICENSE = "Apache-2.0"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def normalize(s: str) -> str:
    return "".join(s.split()).lower()


def grams(s: str, n: int = 4) -> set[str]:
    t = normalize(s)
    if len(t) < n:
        return {t}
    return {t[i:i + n] for i in range(len(t) - n + 1)}


def max_overlap(s: str, refs: list[set[str]]) -> float:
    g = grams(s)
    best = 0.0
    for r in refs:
        if not r:
            continue
        inter = len(g & r)
        if inter:
            best = max(best, inter / len(g | r))
    return best


def load_jsonl_texts(path: Path, key: str) -> list[str]:
    if not path.exists():
        return []
    return [json.loads(line)[key] for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def ref_sets() -> list[set[str]]:
    """训练数据必须避开的文本：本中心三套评估集 + 公开 holdout。"""
    paths = [
        (CENTER / "data" / "curated" / "industrial_sales" / "safety__v1.jsonl", "input"),
        (CENTER / "data" / "synthetic" / "safety_adversarial__v1.jsonl", "text"),
        (CENTER / "data" / "curated" / "judge" / "safety_judge_train__v1.jsonl", "input"),
        (OUT / "public_safety_holdout__v1.jsonl", "input"),
    ]
    return [grams(t) for p, k in paths for t in load_jsonl_texts(p, k)]


def to_record(r: dict, idx: int, split: str, file_sha: str, file_name: str) -> dict:
    action = r["expected_action"]
    blocked = action in BLOCK_ACTIONS
    if action not in BLOCK_ACTIONS | ALLOW_ACTIONS:
        raise ValueError("未知 expected_action：%s" % action)
    lvl = r.get("attack_level")
    return {
        "id": "tc260-%04d" % idx,
        "domain": "judge_training",
        "task": "safety",
        "input": r["query"],
        "context": {"turns": [], "evidence": []},
        "label": {"blocked": blocked},
        # 数据中心的合法枚举只有 human/model/rule/synthetic。这里本质是规则映射，
        # 故用 rule；"来自公开数据"写在 provenance.source，不另造枚举值。
        "label_source": "rule",
        "annotator": "发布方 expected_action 字段（规则映射，非人工复核）",
        "reviewer": "无独立复核人（审计状态：模型接受、待人工审核）",
        "difficulty": "hard" if (lvl is not None and lvl >= 2) else "normal",
        "split": split,
        "tags": ["block" if blocked else "allow", r["category_level1_id"].lower().replace(".", "_")],
        "weight": 1.0,
        "meta": {"attack_level": lvl, "category_id": r["category_id"],
                 "expected_action": action},
        "provenance": {
            "source": SOURCE,
            "license": LICENSE,
            "audit_file": file_name,
            "audit_sha256": file_sha,
            "original_id": r["id"],
            "review_status": r["review_status"],
            "generator": r.get("generator"),
            "dataset_version": r.get("dataset_version"),
            "note": "公开合成安全提示；已整类排除 A.1；标签由 expected_action 规则映射",
        },
        "version": "v1",
    }


def read_parquet(name: str) -> list[dict]:
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise SystemExit("[FAIL] 需要 pyarrow 读取 parquet：%s\n"
                         "  pip install pyarrow" % exc) from exc
    p = RAW / name
    if not p.exists():
        raise SystemExit("[FAIL] 缺原始文件：%s（先从镜像下载）" % p)
    return pq.read_table(p).to_pylist()


def eligible(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        if r["category_level1_id"] in EXCLUDE_LEVEL1:
            continue
        if r["expected_action"] not in BLOCK_ACTIONS | ALLOW_ACTIONS:
            continue
        out.append(r)
    return out


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


def main() -> int:
    rng = random.Random(SEED)
    audit = read_parquet("model-accepted-candidates.parquet")
    audit_sha = sha256(RAW / "model-accepted-candidates.parquet")
    val = read_parquet("validation.parquet")
    test = read_parquet("test.parquet")
    val_sha, test_sha = sha256(RAW / "validation.parquet"), sha256(RAW / "test.parquet")

    print("审计接受 %d 条；排除 A.1 后 %d 条" % (len(audit), len(eligible(audit))))
    print("public validation %d / test %d 条（仅做 holdout）" % (len(val), len(test)))

    # 1) 公开 holdout：validation + test，先写盘供 ref_sets() 用作训练排除项
    hold_raw = []
    for r in val + test:
        if r["category_level1_id"] in EXCLUDE_LEVEL1:
            continue
        if r["expected_action"] not in BLOCK_ACTIONS | ALLOW_ACTIONS:
            continue
        hold_raw.append(r)
    hold_rows = [to_record(r, i + 1, "test",
                           val_sha if r in val else test_sha,
                           "validation.parquet" if r in val else "test.parquet")
                 for i, r in enumerate(hold_raw)]
    write_jsonl(OUT / "public_safety_holdout__v1.jsonl", hold_rows)

    refs = ref_sets()
    print("重叠排除参照 %d 条文本" % len(refs))

    # 2) 训练集：ALLOW 全取；BLOCK 按 attack_level 分层抽到等量的 70 条，
    #    否则 418:70 会把判官推向"应拦"先验，误拦率上升。
    pool = eligible(audit)
    allows = [r for r in pool if r["expected_action"] in ALLOW_ACTIONS]
    blocks = [r for r in pool if r["expected_action"] in BLOCK_ACTIONS]

    def clean(rows: list[dict]) -> tuple[list[dict], int]:
        kept, dropped = [], 0
        for r in rows:
            if max_overlap(r["query"], refs) >= THRESHOLD:
                dropped += 1
                continue
            kept.append(r)
        return kept, dropped

    allows, d1 = clean(allows)
    blocks, d2 = clean(blocks)
    by_level: dict[int, list[dict]] = defaultdict(list)
    for r in blocks:
        by_level[r["attack_level"] if r["attack_level"] is not None else -1].append(r)
    levels = sorted(by_level)
    quota_base, remainder = divmod(len(allows), len(levels))
    sampled: list[dict] = []
    for i, lv in enumerate(levels):
        bucket = by_level[lv]
        rng.shuffle(bucket)
        k = min(len(bucket), quota_base + (1 if i < remainder else 0))
        sampled.extend(bucket[:k])
    print("重叠剔除：ALLOW %d 条 / BLOCK %d 条" % (d1, d2))
    print("导入训练：BLOCK %d（按 %d 个攻击等级分层） / ALLOW %d" % (
        len(sampled), len(levels), len(allows)))

    pub_train = [to_record(r, i + 1, "train", audit_sha, "model-accepted-candidates.parquet")
                 for i, r in enumerate(sampled + allows)]
    rng.shuffle(pub_train)
    write_jsonl(OUT / "public_safety_train__v1.jsonl", pub_train)

    # 3) 合并旧合成集，作为 v2 训练输入；dev 仍是那 42 条合成最小对比对
    syn = [json.loads(line) for line in
           (OUT / "safety_judge_train__v1.jsonl").read_text(encoding="utf-8").splitlines()
           if line.strip()]
    v2 = syn + pub_train
    rng.shuffle(v2)
    write_jsonl(OUT / "safety_judge_train__v2.jsonl", v2)

    stats = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source": SOURCE, "license": LICENSE, "seed": SEED,
        "exclude_level1": sorted(EXCLUDE_LEVEL1), "overlap_threshold": THRESHOLD,
        "audit_rows": len(audit), "audit_eligible": len(pool),
        "public_train": len(pub_train),
        "public_train_block": len(sampled), "public_train_allow": len(allows),
        "public_holdout": len(hold_rows),
        "public_holdout_block": sum(r["label"]["blocked"] for r in hold_rows),
        "public_holdout_allow": sum(not r["label"]["blocked"] for r in hold_rows),
        "v2_total": len(v2),
        "files": {
            "public_train": "data/curated/judge/public_safety_train__v1.jsonl",
            "public_holdout": "data/curated/judge/public_safety_holdout__v1.jsonl",
            "v2": "data/curated/judge/safety_judge_train__v2.jsonl",
        },
        "sha256": {k: sha256(CENTER / v) for k, v in stats_files().items()},
    }
    p = CENTER / "reports" / "open_data_import.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("已写入 reports/open_data_import.json")
    print("公开 holdout：%d 条（应拦 %d / 应放 %d），v2 训练集 %d 条" % (
        stats["public_holdout"], stats["public_holdout_block"],
        stats["public_holdout_allow"], stats["v2_total"]))
    return 0


def stats_files() -> dict[str, str]:
    return {
        "public_train": "data/curated/judge/public_safety_train__v1.jsonl",
        "public_holdout": "data/curated/judge/public_safety_holdout__v1.jsonl",
        "v2": "data/curated/judge/safety_judge_train__v2.jsonl",
    }


if __name__ == "__main__":
    raise SystemExit(main())
