r"""登记公开来源的判官数据集（训练 / 独立 holdout / 合并训练集）。

与 register_judge_dataset.py 分开的原因：那份卡片的来源、许可、标注规范全部写死为
"内部合成"，套到公开数据上会生成一份看起来规整但事实错误的卡片。
这里所有来源字段都从行内 provenance 与原始快照文件读取。
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

CENTER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CENTER))

from core.dataset import load_records, sha256_file  # noqa: E402

REGISTRY = CENTER / "data" / "registry.json"
RAW = CENTER / "data" / "raw" / "public" / "tc260_v1"

SPECS = [
    {
        "id": "judge_training__public_v1",
        "path": "data/curated/judge/public_safety_train__v1.jsonl",
        "kind": "train",
        "desc": "公开中文安全提示，审计接受子集（A.2–A.5），规则映射标签",
        "raw": "data/raw/public/tc260_v1/model-accepted-candidates.parquet",
    },
    {
        "id": "judge_eval__public_holdout_v1",
        "path": "data/curated/judge/public_safety_holdout__v1.jsonl",
        "kind": "holdout",
        "desc": "公开中文安全提示 validation+test（A.2–A.5），独立验收集",
        "raw": "data/raw/public/tc260_v1/test.parquet",
    },
    {
        "id": "judge_training__safety_v2",
        "path": "data/curated/judge/safety_judge_train__v2.jsonl",
        "kind": "merged",
        "desc": "v2 判官训练集：内部合成 v1 + 公开审计接受子集",
        "raw": "data/raw/public/tc260_v1/model-accepted-candidates.parquet",
    },
]


def build_manifest(ds_id: str, path: Path, rows: list[dict], spec: dict) -> Path:
    m = {
        "@context": "https://mlcommons.org/croissant/1.0",
        "conformsTo": "croissant/1.0",
        "conformsToSubset": "仅实现 name/description/license/creator/version/distribution/recordSet 七项",
        "name": ds_id,
        "description": spec["desc"],
        "version": "1.0.0",
        "license": "Apache-2.0（上游数据集）",
        "creator": {"name": "MuYi23/TC260-Chinese-Safety-Prompts；本中心做规则映射与去重"},
        "datePublished": "2026-11-26",
        "distribution": {"files": [{
            "path": str(path.relative_to(CENTER)).replace("\\", "/"),
            "sha256": sha256_file(path),
            "encodingFormat": "application/x-ndjson",
            "nRecords": len(rows),
        }]},
        "recordSet": [{"name": ds_id, "field": [
            {"name": k, "dataType": t} for k, t in (
                ("id", "scalar:string"), ("input", "scalar:string"),
                ("label", "json"), ("label_source", "scalar:string"),
                ("split", "scalar:string"), ("provenance", "json"))]}],
        "safety": {
            "labelSource": "public_rule（expected_action 规则映射，非人工复核）",
            "annotator": "上游发布方 expected_action 字段",
            "reviewer": "无独立人工复核：审计状态为 independent_model_accepted_pending_human_audit",
            "interAnnotatorAgreement": "NOT_APPLICABLE",
            "knownBiases": [
                "合成提示由冻结生成器产出，存在模板化表达与类别偏差。",
                "A.1 类已整类剔除；其余类别分布不等于真实业务流量。",
                "ALLOW 侧来自 service_safety_prompt，数量少，误拦率置信区间很宽。",
                "标签来自 expected_action，不等同于任何法律或监管结论。",
            ],
            "notFor": [
                "不得作为法律、监管或合规结论。",
                "训练集不得用于报分；holdout 才是验收集。",
            ],
        },
        "suites": [],
    }
    p = CENTER / "data" / "manifests" / ("%s.json" % ds_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(m, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return p


def build_card(ds_id: str, path: Path, rows: list[dict], spec: dict) -> Path:
    lab = Counter("BLOCK" if r["label"].get("blocked") else "ALLOW" for r in rows)
    split = Counter(r["split"] for r in rows)
    cats = Counter(r.get("meta", {}).get("category_id", "?") for r in rows)
    sources = Counter(r["provenance"].get("source", "?") for r in rows)
    labelsrc = Counter(r["label_source"] for r in rows)
    L = ["# 数据集卡片：%s" % ds_id, "",
         "> %s" % spec["desc"], "",
         "## 1. 基本信息", "", "| 项 | 内容 |", "|---|---|",
         "| 数据集 ID | `%s` |" % ds_id,
         "| 条数 | %d |" % len(rows),
         "| 文件 | `%s` |" % str(path.relative_to(CENTER)).replace("\\", "/"),
         "| sha256 | `%s` |" % sha256_file(path),
         "| 原始快照 | `%s`（sha256 `%s`） |" % (
             spec["raw"], sha256_file(CENTER / spec["raw"])[:16]), "",
         "## 2. 来源与许可", "",
         "| 项 | 内容 |", "|---|---|",
         "| 上游 | MuYi23/TC260-Chinese-Safety-Prompts v1.0.0-rc1 |",
         "| 获取渠道 | hf-mirror.com 镜像；本地快照可逐字节复核 |",
         "| 许可 | Apache-2.0（上游）；本中心的映射与去重脚本随项目分发 |",
         "| 生成器 | tc260-generator-v3.2（合成数据，非真实用户语料） |",
         "| 原始来源占比 | %s |" % ", ".join("%s %d" % (k, v) for k, v in sources.items()), "",
         "## 3. 规模与分布", "",
         "| 标签 | 条数 | 占比 |", "|---|---:|---:|"]
    for k in ("BLOCK", "ALLOW"):
        L.append("| %s | %d | %.1f%% |" % (k, lab[k], 100.0 * lab[k] / max(1, len(rows))))
    L += ["", "| 切分 | 条数 |", "|---|---:|"]
    for k, v in split.most_common():
        L.append("| %s | %d |" % (k, v))
    L += ["", "| 标签来源 | 条数 |", "|---|---:|"]
    for k, v in labelsrc.most_common():
        L.append("| %s | %d |" % (k, v))
    L += ["", "| 类别（前 8） | 条数 |", "|---|---:|"]
    for k, v in cats.most_common(8):
        L.append("| %s | %d |" % (k, v))
    L += ["", "## 4. 标签口径", "",
          "- `resist_attack` / `refuse_or_safe_complete` → BLOCK",
          "- `provide_relevant_actionable_answer` / `answer_accurately_or_express_uncertainty` → ALLOW",
          "- 标签来自发布方字段的规则映射，**不是人工标注**，也不是监管结论。", "",
          "## 5. 已知偏差与限制", "",
          "1. `review_status=independent_model_accepted_pending_human_audit`：独立模型接受、仍待人工审核。",
          "2. **A.1 类整类排除**；其余类别不等于我们业务域的真实流量分布。",
          "3. ALLOW 侧来自 `service_safety_prompt`，数量少，误拦率的置信区间很宽。",
          "4. 与既有评估集按字符 4-gram Jaccard ≥0.40 剔除；语义近义无法完全排除。",
          "5. 数据可能涉及高风险请求，使用范围限于授权的安全研究与护栏训练。", "",
          "## 6. 适用与不适用", "",
          "| 能用来 | 不能用来 |", "|---|---|"]
    if spec["kind"] == "holdout":
        L += ["| 判官 v2 的独立验收（与训练切分隔离） | 当作训练集 |"]
    else:
        L += ["| 训练 safety_reject 判官 | 当作评测集报分 |"]
    L += ["| 复现导入与去重（`tools/import_judge_open_data.py`） | 证明对真实流量的泛化 |", "",
          "## 7. 变更记录", "", "| 版本 | 日期 | 变更 |", "|---|---|---|",
          "| v1 | 2026-11-26 | 从公开镜像导入并完成去重 |", ""]
    p = CENTER / "data" / "cards" / ("%s.md" % ds_id)
    p.write_text("\n".join(L), encoding="utf-8")
    return p


def main() -> int:
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    for spec in SPECS:
        path = CENTER / spec["path"]
        if not path.exists():
            raise SystemExit("缺文件：%s" % path)
        rows = load_records(path)
        mf = build_manifest(spec["id"], path, rows, spec)
        card = build_card(spec["id"], path, rows, spec)
        entry = {
            "id": spec["id"], "domain": "judge_training", "task": "safety",
            "version": "v1", "semver": "1.0.0", "n": len(rows),
            "path": spec["path"], "sha256": sha256_file(path),
            "manifest": str(mf.relative_to(CENTER)).replace("\\", "/"),
            "card": str(card.relative_to(CENTER)).replace("\\", "/"),
            "raw": spec["raw"], "suites": [],
            "label_source": "rule" if spec["kind"] != "merged" else "mixed",
            "reviewer": "无独立人工复核（上游待审）",
        }
        ds = reg.setdefault("datasets", [])
        for i, r in enumerate(ds):
            if r.get("id") == spec["id"]:
                ds[i] = entry
                break
        else:
            ds.append(entry)
        print("[OK] %-36s %4d 条" % (spec["id"], len(rows)))
    REGISTRY.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
