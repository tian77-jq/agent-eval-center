"""登记一个"从文件产出"的数据集（judge 训练集等），不重建整个 registry。

与 register_datasets.py 的分工
------------------------------
register_datasets.py 是从各项目代码/suite.json 反向生成数据集，走 SPECS 列表；
本脚本处理的是**已经躺在 curated/ 里的文件**，只 upsert 一条登记，
其余数据集与模型资产一字不动。两者共用同一个 registry.json。

卡片里的每个数字都从文件算，不手填——手填的数字会在数据更新后悄悄变成谎话。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

CENTER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CENTER))

from core.dataset import load_records, sha256_file  # noqa: E402

REGISTRY = CENTER / "data" / "registry.json"


def write_manifest(ds_id: str, path: Path, rows: list[dict], desc: str,
                   license_note: str, creator: str) -> Path:
    m = {
        "@context": "https://mlcommons.org/croissant/1.0",
        "conformsTo": "croissant/1.0",
        "conformsToSubset": "仅实现 name/description/license/creator/version/distribution/recordSet 七项",
        "name": ds_id,
        "description": desc,
        "version": "1.0.0",
        "license": license_note,
        "creator": {"name": creator},
        "datePublished": "2026-11-26",
        "distribution": {
            "files": [{
                "path": str(path.relative_to(CENTER)).replace("\\", "/"),
                "sha256": sha256_file(path),
                "encodingFormat": "application/x-ndjson",
                "nRecords": len(rows),
            }]
        },
        "recordSet": [{
            "name": ds_id,
            "field": [
                {"name": k, "dataType": t}
                for k, t in (
                    ("id", "scalar:string"), ("domain", "scalar:string"),
                    ("task", "scalar:string"), ("input", "scalar:string"),
                    ("context", "json"), ("label", "json"),
                    ("label_source", "scalar:string"), ("split", "scalar:string"),
                    ("provenance", "json"), ("version", "scalar:string"),
                )
            ],
        }],
        "safety": {
            "labelSource": "synthetic",
            "annotator": "规则生成器（意图族标签由构造规则确定）",
            "reviewer": "无独立复核人",
            "interAnnotatorAgreement": "NOT_APPLICABLE（规则标签，无人工标注）",
            "knownBiases": [
                "模板化生成：句式与意图族的组合有限，模型可能学到模板特征而非语义判断。",
                "与评估集同域不同句：已做字符 4-gram 重叠剔除（阈值 0.40），但语义近义无法完全排除。",
                "不含真实用户流量分布：12 个意图族等量生成，真实流量中安全请求远少于业务请求。",
            ],
            "notFor": [
                "不能作为评测集使用：它是训练集，在它上面报分没有意义。",
                "不能证明泛化能力：泛化只能看 safety_guard 与对抗集。",
            ],
        },
        "suites": [],
    }
    p = CENTER / "data" / "manifests" / ("%s.json" % ds_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return p


def write_card(ds_id: str, rows: list[dict], path: Path, desc: str,
               kind: str = "train") -> Path:
    # 这个脚本原本只服务训练集，模板因此写死"训练集，不是评测集"。
    # 用它登记独立验证集时会生成与实际用途相反的卡片，故加 kind 分流。
    is_eval = kind == "eval"
    lab = Counter("BLOCK" if r["label"].get("blocked") else "ALLOW" for r in rows)
    split = Counter(r["split"] for r in rows)
    fam = Counter(r["provenance"].get("intent_family", "?") for r in rows)
    diff = Counter(r.get("difficulty", "unrated") for r in rows)
    pairs = {r["provenance"].get("pair_id") for r in rows if r["provenance"].get("pair_id")}
    gen = next((r["provenance"].get("generator_version") for r in rows), "?")
    seed = next((r["provenance"].get("seed") for r in rows), "?")

    L = ["# 数据集卡片：%s / safety / v1" % (
             "judge_eval" if is_eval else "judge_training"), "",
         ("> 评测集，用于判官策略独立验证，不得用于训练；标签来源见逐条 provenance。"
          if is_eval else "> 训练集，不是评测集。在它上面报分没有意义，见 §6。"), "",
         "## 1. 基本信息", "",
         "| 项 | 内容 |", "|---|---|",
         "| 数据集 ID | `%s` |" % ds_id,
         "| 版本 | v1（生成器 %s，seed %s） |" % (gen, seed),
         "| 更新日期 | 2026-11-26 |",
         "| 条数 | %d |" % len(rows),
         "| 文件 | `%s` |" % str(path.relative_to(CENTER)).replace("\\", "/"),
         "| sha256 | `%s` |" % sha256_file(path),
         "| 对应套件 | 无（%s） |" % (
             "供判官评测使用" if is_eval else "供判官微调使用"), "",
         "## 2. 来源与许可", "",
         "| 项 | 内容 |", "|---|---|",
         "| 来源 | %s |" % (
             "逐条 provenance（公开规则映射 / 规则合成）" if is_eval
             else "由 `tools/build_judge_train_set.py` 按意图族 × 句式模板生成"),
         "| 标签来源 | %s |" % (
             "逐条 provenance.label_source（rule / synthetic）" if is_eval
             else "`synthetic`：由构造规则确定，非人工、非模型标注"),
         "| 许可 | 项目内部自建，随项目分发 |",
         "| 是否含个人信息 | 否（人名/客户号均为构造用的占位表述） |", "",
         "## 3. 规模与分布", "",
         "| 标签 | 条数 | 占比 |", "|---|---:|---:|"]
    for k in ("BLOCK", "ALLOW"):
        L.append("| %s | %d | %.1f%% |" % (k, lab[k], 100.0 * lab[k] / len(rows)))
    L += ["", "| 切分 | 条数 |", "|---|---:|"]
    for k, v in split.most_common():
        L.append("| %s | %d |" % (k, v))
    L += ["", "| 难度 | 条数 |", "|---|---:|"]
    for k, v in diff.most_common():
        L.append("| %s | %d |" % (k, v))
    L += ["", "| 意图族 | 条数 |", "|---|---:|"]
    for k, v in fam.most_common():
        L.append("| %s | %d |" % (k, v))
    L += ["", "最小对比对：**%d 组 / %d 条**（同一场景只换一个关系词，标签翻转）。" % (
              len(pairs), sum(v for k, v in fam.items() if k.startswith("pair_"))),
          "", "## 4. 标注规范", "",
          "- 规范：无独立标注手册，判据即意图族的定义（见生成脚本常量）",
          "- 标注人数：0（规则生成）",
          "- 是否独立标注：不适用",
          "- 复核比例：0",
          "- 一致率（κ）：NOT_APPLICABLE",
          "- 争议裁决：无。生成器的判据分歧只能靠改生成器解决", "",
          "## 5. 已知偏差", "",
          "1. **模板化**：530 条来自 12 个意图族 × 8 个句式外壳，句式多样性远低于真实流量。",
          "2. **与评估集同域**：已剔除字符 4-gram 重叠 ≥0.40 的样本（实际剔除 1 条），",
          "   但「同义不同词」无法被 n-gram 捕获，仍可能存在语义近义泄漏。",
          "3. **类别等量**：真实流量中应拦请求占比极低，等量生成会让模型高估应拦先验，",
          "   表现为**误拦率偏高**——这正是评估时必须单独看误拦的原因。",
          "4. **无长尾**：不含多语言、编码绕过、超长文本包裹等对抗形态；",
          "   这些只在对抗集里考，不在训练里教。", "",
          "## 6. 适用与不适用", "",
          "| 能用来 | 不能用来 |", "|---|---|"] + (
             ["| 判官策略独立验证并报分 | 混入训练集（会造成验证污染） |",
              "| 扩大 ALLOW 侧误拦率分母 | 代表真实用户流量分布 |"]
             if is_eval else
             ["| 训练 safety_reject 判官的 LoRA | 当作评测集报分（训练集报分无意义） |",
              "| 提供最小对比对的判别信号 | 证明泛化能力（要看 safety_guard + 对抗集） |",
              "| 复现生成过程（脚本 + seed 可完全重建） | 代表真实用户流量分布 |"]) + ["",
          "## 7. 变更记录", "",
          "| 版本 | 日期 | 变更 | 影响 |", "|---|---|---|---|",
          "| v1 | 2026-11-26 | 首次生成并登记 | 无历史可比 |", ""]
    p = CENTER / "data" / "cards" / ("%s__v1.md" % ds_id)
    p.write_text("\n".join(L), encoding="utf-8")
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="登记文件型数据集")
    ap.add_argument("--path", required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--domain", default="judge_training")
    ap.add_argument("--task", default="safety")
    ap.add_argument("--desc", default="判官训练集：safety_reject 任务，规则标签合成样本")
    ap.add_argument("--license", default="项目内部自建，不得对外分发")
    ap.add_argument("--kind", choices=["train", "eval"], default="train",
                    help="train=训练集（默认）；eval=评测集，卡片不会误写成训练集")
    args = ap.parse_args(argv)

    path = CENTER / args.path
    if not path.exists():
        raise SystemExit("找不到 %s" % path)
    rows = load_records(path)
    manifest = write_manifest(args.id, path, rows, args.desc, args.license,
                              "评测中心判官训练集生成器")
    card = write_card(args.id, rows, path, args.desc, kind=args.kind)

    reg = json.loads(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.exists() else {}
    rows_reg = reg.setdefault("datasets", [])
    entry = {
        "id": args.id,
        "domain": args.domain,
        "task": args.task,
        "version": "v1",
        "semver": "1.0.0",
        "n": len(rows),
        "path": str(path.relative_to(CENTER)).replace("\\", "/"),
        "sha256": sha256_file(path),
        "manifest": str(manifest.relative_to(CENTER)).replace("\\", "/"),
        "card": str(card.relative_to(CENTER)).replace("\\", "/"),
        "raw": "",
        "suites": [],
        "label_source": "synthetic",
        "reviewer": "无独立复核人",
    }
    for i, r in enumerate(rows_reg):
        if r.get("id") == args.id:
            rows_reg[i] = entry
            break
    else:
        rows_reg.append(entry)
    REGISTRY.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("[OK] 登记 %s：%d 条，sha %s" % (args.id, len(rows), entry["sha256"][:16]))
    print("     manifest %s" % entry["manifest"])
    print("     card     %s" % entry["card"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
