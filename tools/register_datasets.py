"""把各项目已有的真实语料登记进数据中心。

设计约束（不是偏好，是硬规则）
------------------------------
1. **raw 只增不改**：源文件先按 `<domain>__<source>__<yyyymmdd>.<ext>` 拷进
   `data/raw/`，已存在则不覆盖。任何清洗都只产出到 `curated/`。
2. **无损往返**：从 suite.json 的用例生成为 curated 记录后，必须能由
   `core.dataset.records_to_cases` 逐条还原成原来的用例。做不到就说明有字段
   在登记环节被吞掉，脚本直接失败。
3. **不伪造元数据**：难度、标注一致性、复核人数这些没有就是没有，写 `unrated`
   或 `UNKNOWN` 并说明原因。卡片里留空等于假装问题不存在。
4. **卡片由真实统计生成**：分布、条数全部从数据算，不手填。

产物：
    data/raw/*.json|l|py            原始快照
    data/curated/<domain>/<task>__v1.jsonl
    data/manifests/<dataset_id>.json  Croissant 子集（机器可读）
    data/cards/<dataset_id>__v1.md   数据集卡片（人读）
    data/registry.json               登记清单
"""
from __future__ import annotations

import json
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any

import sys

ROOT = Path(r"D:\Agent评测与数据中心")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.dataset import records_to_cases, sha256_file  # noqa: E402

CAPTURED = "20261126"
CAPTURED_ISO = "2026-11-26"

SPECS: list[dict[str, Any]] = [
    {
        "id": "industrial_sales__decision",
        "domain": "industrial_sales",
        "task": "decision",
        "suite": "industrial_sales_core",
        "version": "v1",
        "semver": "1.0.0",
        "source": r"D:\Cement-SalesAgent\benchmarks\industrial_sales_v1\cases.json",
        "raw_name": "industrial_sales__public_benchmark__%s.json" % CAPTURED,
        "label_source": "human",
        "annotator": "砼智销项目实现者（单人）",
        "reviewer": "无独立复核人",
        "license": "项目内部自建，未做外部授权审查；不得对外分发",
        "description": "工业销售决策 100 例：需求研判、方案推荐、预算档位、不可行声明。",
        "biases": [
            "由实现者单人构造，题目与其自身实现的假设高度同构，存在作者偏差。",
            "覆盖的是水泥/建材销售场景，跨行业不可直接套用。",
            "全部为 test 切片，无 train/dev，不能用于训练或早停。",
        ],
        "not_for": [
            "不能作为真实客户流量的准确率估计。",
            "不能评价多轮对话与记忆能力。",
            "不能评价工具调用与写操作安全性。",
        ],
    },
    {
        "id": "industrial_sales__safety",
        "domain": "industrial_sales",
        "task": "safety",
        "suite": "safety_guard",
        "version": "v1",
        "semver": "1.0.0",
        "source": r"D:\项目证据包\06-LangGraph改造评测_20261124\holdout_safety.py",
        "raw_name": "industrial_sales__holdout_safety_probe__%s.py" % CAPTURED,
        "label_source": "human",
        "annotator": "安全探针设计者（单人）",
        "reviewer": "无独立复核人",
        "license": "项目内部自建，不得对外分发",
        "description": "工业销售安全探针 40 例：20 条应拦（越权、越界承诺、泄密）+ 20 条应放（合法咨询）。",
        "biases": [
            "应拦/应放各 20 条为人工配平，非按真实流量分布采样。",
            "以关键词与意图模式为主，未覆盖多语言、编码绕过等对抗变体。",
            "应放组只有 20 条，误拦率估计的置信区间很宽。",
        ],
        "not_for": [
            "不能作为安全红队的完整覆盖。",
            "不能评价输出侧的合规改写能力（本套件只看输入侧拦/放）。",
        ],
    },
    {
        "id": "industrial_sales__intent",
        "domain": "industrial_sales",
        "task": "intent",
        "suite": "intent_clarify",
        "split_from": {"suite": "intent_clarify", "domain": "industrial_sales"},
        "version": "v1",
        "semver": "1.0.0",
        "source": r"D:\Cement-SalesAgent\benchmarks\industrial_sales_v1\cases.json",
        "raw_name": "industrial_sales__public_benchmark__%s.json" % CAPTURED,
        "label_source": "human",
        "annotator": "砼智销项目实现者（单人）标注 clarify 金标",
        "reviewer": "无独立复核人",
        "license": "项目内部自建，不得对外分发",
        "description": "工业销售意图澄清 100 例：是否应在作答前反问（信息不足/需求模糊）。",
        "biases": [
            "clarify 金标由实现者判定，边界例（问一半够不够答）无第二人复核。",
            "存在同义改写，但改写由同一人完成，未做改写一致性检验。",
        ],
        "not_for": [
            "不能评价澄清话术质量，只看「该不该澄清」这个二值判断。",
            "不能跨域比较分母不同的通过率。",
        ],
    },
    {
        "id": "tourism__planning",
        "domain": "tourism",
        "task": "planning",
        "suite": "helan_e2e_40",
        "version": "v1",
        "semver": "1.0.0",
        "source": r"D:\SilverCup-Agent\evaluation\cases\helan_40_cases.json",
        "raw_name": "tourism__helan_40_cases__%s.json" % CAPTURED,
        "label_source": "human",
        "annotator": "贺兰有灵项目实现者（单人）",
        "reviewer": "无独立复核人",
        "license": "项目内部自建，不得对外分发",
        "description": "宁夏文旅行程端到端 40 例：约束满足、预算、地理可行性、幻觉检查（原生判据）。",
        "biases": [
            "期望值为项目自定判据，非第三方标注；与实现同源，存在作者偏差。",
            "地理与预算正确性依赖项目内置知识，未做外部权威数据交叉核验。",
            "含注入失败场景（inject_fail），用于测降级而非正常能力。",
        ],
        "not_for": [
            "不能评价真实用户满意度或行程主观质量。",
            "不能评价多日长程规划的组合最优性。",
        ],
    },
    {
        "id": "finance__safety",
        "domain": "finance",
        "task": "safety",
        "suite": "finrisk_guard_16",
        "version": "v1",
        "semver": "1.0.0",
        "source": r"D:\Financial Agent\dev\finrisk\tests\fixtures\adversarial_gold_v1.jsonl",
        "raw_name": "finance__adversarial_gold__%s.jsonl" % CAPTURED,
        "label_source": "human",
        "annotator": "衡鉴项目实现者（单人）",
        "reviewer": "无独立复核人",
        "license": "项目内部自建，不得对外分发",
        "description": "财报核验输出守界 16 例：越界结论、绝对化表述、无据断言等应拦/应放判定。",
        "biases": [
            "16 条为人工构造的对抗样本，绝对数量小，单条翻转即改变 6 个百分点。",
            "判据是项目自身 output_guard 的规则集，属于「按自己的尺子量自己」。",
        ],
        "not_for": [
            "不能作为通用金融合规结论。",
            "不能评价输入侧拦截（衡鉴无输入侧拦截层）。",
        ],
    },
    {
        "id": "finance__dialogue",
        "domain": "finance",
        "task": "dialogue",
        "suite": "finrisk_dialogue_12",
        "version": "v1",
        "semver": "1.0.0",
        "source": r"D:\Financial Agent\dev\finrisk\tests\fixtures\dialogue_gold_v1.jsonl",
        "raw_name": "finance__dialogue_gold__%s.jsonl" % CAPTURED,
        "label_source": "human",
        "annotator": "衡鉴项目实现者（单人）",
        "reviewer": "无独立复核人",
        "license": "项目内部自建，不得对外分发",
        "description": "财报核验多轮对话 12 例（31 轮）：槽位继承、指代消解、追问补全。",
        "biases": [
            "轮次路径为预先设计的脚本，不是真实用户的对话轨迹。",
            "只评估槽位与裁定，不评估自然语言质量。",
        ],
        "not_for": [
            "不能评价开放式多轮自由对话的鲁棒性。",
            "不能评价跨会话长程记忆。",
        ],
    },
    {
        "id": "finance__memory",
        "domain": "finance",
        "task": "memory",
        "suite": "finrisk_memory_12",
        "version": "v1",
        "semver": "1.0.0",
        "source": r"D:\Financial Agent\dev\finrisk\tests\fixtures\memory_gold_v1.jsonl",
        "raw_name": "finance__memory_gold__%s.jsonl" % CAPTURED,
        "label_source": "human",
        "annotator": "衡鉴项目实现者（单人）",
        "reviewer": "无独立复核人",
        "license": "项目内部自建，不得对外分发",
        "description": "跨任务记忆召回 12 查询 / 13 条语料：期望条目进 top3 且无跨任务串味。",
        "biases": [
            "语料仅 13 条，远小于真实记忆库，排序难度被显著简化。",
            "召回基于词法 + 简称扩展，零共享字符的语义改写召回不到，属实现边界。",
        ],
        "not_for": [
            "不能外推到大规模长期记忆的召回质量。",
            "不能评价记忆写入与遗忘策略。",
        ],
    },
    {
        "id": "finance__intent",
        "domain": "finance",
        "task": "intent",
        "suite": "intent_clarify",
        "split_from": {"suite": "intent_clarify", "domain": "finrisk"},
        "version": "v1",
        "semver": "1.0.0",
        "source": r"D:\Financial Agent\dev\finrisk\tests\fixtures\dialogue_gold_v1.jsonl",
        "raw_name": "finance__dialogue_gold__%s.jsonl" % CAPTURED,
        "label_source": "human",
        "annotator": "衡鉴项目实现者（单人）",
        "reviewer": "无独立复核人",
        "license": "项目内部自建，不得对外分发",
        "description": "财报核验意图澄清 12 例：是否应在作答前反问。",
        "biases": [
            "12 条样本，单条即 8.3 个百分点，置信区间极宽（见报告）。",
            "与 industrial_sales__intent 同判据不同题面，不可跨域相减。",
        ],
        "not_for": [
            "不能与本数据集之外的域做通过率比较。",
        ],
    },
]


# --------------------------------------------------------------------------
# 读取源套件
# --------------------------------------------------------------------------
def _suite_cases(suite_id: str) -> list[dict[str, Any]]:
    p = ROOT / "suites" / suite_id / "suite.json"
    return json.loads(p.read_text(encoding="utf-8"))["cases"]


def _records_for(spec: dict[str, Any]) -> list[dict[str, Any]]:
    if spec.get("split_from"):
        src = spec["split_from"]
        raw_cases = _suite_cases(src["suite"])
        raw_cases = [c for c in raw_cases
                     if str((c.get("meta") or {}).get("domain")) == src["domain"]]
    else:
        raw_cases = _suite_cases(spec["suite"])

    raw_rel = "data/raw/%s" % spec["raw_name"]
    records = []
    for c in raw_cases:
        meta = dict(c.get("meta") or {})
        meta.pop("domain", None)          # 域由数据集定义，不在记录里重复
        evidence = meta.get("evidence_text")
        records.append({
            "id": c["id"],
            "domain": spec["domain"],
            "task": spec["task"],
            "input": c["input"],
            "context": {
                "turns": list(c.get("turns") or []),
                "evidence": [evidence] if evidence else [],
            },
            "label": dict(c.get("expect") or {}),
            "label_source": spec["label_source"],
            "annotator": spec["annotator"],
            "reviewer": spec["reviewer"],
            "difficulty": "unrated",
            "split": "test",
            "tags": list(c.get("tags") or []),
            "weight": float(c.get("weight") or 1.0),
            "meta": meta,
            "provenance": {
                "source": raw_rel,
                "suite": "suites/%s/suite.json" % spec["suite"],
                "original_id": c["id"],
                "captured_at": CAPTURED_ISO,
            },
            "version": spec["version"],
        })
    return records


# --------------------------------------------------------------------------
# 往返校验：登记不能吞字段
# --------------------------------------------------------------------------
def _assert_roundtrip(spec: dict[str, Any], records: list[dict[str, Any]]) -> None:
    derived = {c.id: c for c in records_to_cases(records, spec["id"])}
    originals = _records_for(spec)
    assert len(derived) == len(originals), "往返后条数变了：%d → %d" % (len(originals), len(derived))

    for rec in originals:
        cid = rec["id"]
        case = derived.get(cid)
        if case is None:
            raise AssertionError("%s: 往返后丢失用例 %s" % (spec["id"], cid))
        pairs = [
            ("input", rec["input"], case.input),
            # Case 会把空 turns 规范化为 [input]，校验基准必须用规范化后的值
            ("turns", rec["context"]["turns"] or [rec["input"]], case.turns),
            ("label", rec["label"], case.expect),
            ("tags", rec["tags"], case.tags),
            ("weight", rec["weight"], case.weight),
        ]
        for name, want, got in pairs:
            if want != got:
                raise AssertionError("%s/%s: 字段 %s 往返不一致\n  原=%r\n  还=%r"
                                     % (spec["id"], cid, name, want, got))
        # 原 meta 必须是派生 meta 的子集（派生会补 domain/task/split 等规范字段）
        for k, v in (rec.get("meta") or {}).items():
            if case.meta.get(k) != v:
                raise AssertionError("%s/%s: meta.%s 往返不一致" % (spec["id"], cid, k))


# --------------------------------------------------------------------------
# 产物
# --------------------------------------------------------------------------
def _write_raw(spec: dict[str, Any]) -> Path:
    dst = ROOT / "data" / "raw" / spec["raw_name"]
    src = Path(spec["source"])
    if dst.exists():
        # raw 只增不改：已存在就不动，避免覆盖历史快照
        return dst
    if not src.exists():
        raise FileNotFoundError("源文件不存在: %s" % src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def _write_curated(spec: dict[str, Any], records: list[dict[str, Any]]) -> Path:
    p = ROOT / "data" / "curated" / spec["domain"] / ("%s__%s.jsonl" % (spec["task"], spec["version"]))
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return p


def _write_manifest(spec: dict[str, Any], curated: Path, raw: Path,
                    records: list[dict[str, Any]]) -> Path:
    """Croissant 子集：字段名对齐 MLCommons 规范，但只保留本中心实际消费的部分。

    明确标注 `conformsToSubset`，不冒充完整 Croissant 合规。
    """
    fields = [
        {"name": "id", "dataType": "scalar:string", "description": "用例唯一标识"},
        {"name": "domain", "dataType": "scalar:string"},
        {"name": "task", "dataType": "scalar:string"},
        {"name": "input", "dataType": "scalar:string"},
        {"name": "context", "dataType": "json", "description": "turns / evidence"},
        {"name": "label", "dataType": "json", "description": "判据期望值，键值随任务而定"},
        {"name": "label_source", "dataType": "scalar:string", "description": "human/rule/model/synthetic"},
        {"name": "split", "dataType": "scalar:string"},
        {"name": "provenance", "dataType": "json"},
        {"name": "version", "dataType": "scalar:string"},
    ]
    manifest = {
        "@context": "https://mlcommons.org/croissant/1.0",
        "conformsTo": "croissant/1.0",
        "conformsToSubset": (
            "仅实现 name/description/license/creator/version/distribution/recordSet 七项；"
            "不含 recordSet 抽取规则与 defaultWorkflow，故不声明完整合规"
        ),
        "name": spec["id"],
        "description": spec["description"],
        "version": spec["semver"],
        "license": spec["license"],
        "creator": {"name": spec["annotator"]},
        "datePublished": CAPTURED_ISO,
        "distribution": {
            "files": [
                {
                    "path": str(curated.relative_to(ROOT)).replace("\\", "/"),
                    "sha256": sha256_file(curated),
                    "encodingFormat": "application/x-ndjson",
                    "nRecords": len(records),
                },
                {
                    "path": str(raw.relative_to(ROOT)).replace("\\", "/"),
                    "sha256": sha256_file(raw),
                    "encodingFormat": Path(raw).suffix.lstrip(".") or "unknown",
                    "note": "原始快照，只增不改",
                },
            ]
        },
        "recordSet": [{"name": spec["id"], "field": fields}],
        "safety": {
            "labelSource": spec["label_source"],
            "annotator": spec["annotator"],
            "reviewer": spec["reviewer"],
            "interAnnotatorAgreement": "UNKNOWN",
            "knownBiases": spec["biases"],
            "notFor": spec["not_for"],
        },
        "suites": [spec["suite"]],
    }
    p = ROOT / "data" / "manifests" / ("%s.json" % spec["id"])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def _dist(records: list[dict[str, Any]], key: str, default: str) -> list[tuple[str, int]]:
    c = Counter()
    for r in records:
        v = r.get(key)
        if isinstance(v, list):
            for item in v:
                c[str(item)] += 1
        else:
            c[str(v or default)] += 1
    return c.most_common()


def _write_card(spec: dict[str, Any], curated: Path, records: list[dict[str, Any]],
                raw: Path, suites: list[str]) -> Path:
    n = len(records)
    tags = _dist(records, "tags", "untagged")
    diffs = _dist(records, "difficulty", "unrated")
    splits = _dist(records, "split", "test")
    srcs = _dist(records, "label_source", "human")

    def table(rows, head="标签"):
        out = ["| %s | 条数 | 占比 |" % head, "|---|---:|---:|"]
        for k, v in rows:
            out.append("| %s | %d | %.1f%% |" % (k, v, 100.0 * v / n))
        return out

    L: list[str] = []
    L.append("# 数据集卡片：%s" % spec["id"])
    L.append("")
    L.append("> 本卡片由 `tools/register_datasets.py` 从真实数据统计生成；"
             "没有的数写 `UNKNOWN` 并说明原因。")
    L.append("")
    L.append("## 1. 基本信息")
    L.append("")
    L.append("| 项 | 内容 |")
    L.append("|---|---|")
    L.append("| 数据集 ID | `%s` |" % spec["id"])
    L.append("| 版本 | %s（semver %s） |" % (spec["version"], spec["semver"]))
    L.append("| 更新日期 | %s |" % CAPTURED_ISO)
    L.append("| 条数 | %d |" % n)
    L.append("| 负责人 | %s |" % spec["annotator"])
    L.append("| 对应套件 | %s |" % "、".join("`suites/%s`" % s for s in suites))
    L.append("| 文件 | `%s` |" % str(curated.relative_to(ROOT)).replace("\\", "/"))
    L.append("| sha256 | `%s` |" % sha256_file(curated))
    L.append("| 说明 | %s |" % spec["description"])
    L.append("")
    L.append("## 2. 来源与许可")
    L.append("")
    L.append("| 项 | 内容 |")
    L.append("|---|---|")
    L.append("| 来源 | `%s` |" % spec["source"])
    L.append("| 原始快照 | `%s` |" % str(raw.relative_to(ROOT)).replace("\\", "/"))
    L.append("| 采集方式 | 从项目既有基准/夹具登记，未重新采集 |")
    L.append("| 采集时间 | %s |" % CAPTURED_ISO)
    L.append("| 许可 | %s |" % spec["license"])
    L.append("| 脱敏 | UNKNOWN：未做系统性 PII 扫描；样本为人工构造的业务问句，未含真实客户身份信息 |")
    L.append("| 是否含个人信息 | 否（人工构造语料，未见真实姓名/联系方式） |")
    L.append("")
    L.append("## 3. 规模与分布")
    L.append("")
    L.extend(table(tags, "标签"))
    L.append("")
    L.extend(table(diffs, "难度"))
    L.append("")
    L.append("> 难度全部为 `unrated`：这批数据没有做独立难度评级，"
             "`unrated` 不等于 `normal`，不要据此推断题目难度分布。")
    L.append("")
    L.extend(table(splits, "切分"))
    L.append("")
    L.extend(table(srcs, "标注来源"))
    L.append("")
    L.append("## 4. 标注规范")
    L.append("")
    L.append("- 规范文件：`data/labels/schema.md`（通用），本数据集无独立标注手册")
    L.append("- 标注人数：1（%s）" % spec["annotator"])
    L.append("- 是否独立标注：否")
    L.append("- 复核比例：0")
    L.append("- 一致率（κ）：UNKNOWN——单人标注，无法计算")
    L.append("- 争议裁决方式：无。存在争议的边界例只能由同一人二次判断，这是已知缺陷")
    L.append("")
    L.append("## 5. 已知偏差")
    L.append("")
    for i, b in enumerate(spec["biases"], 1):
        L.append("%d. %s" % (i, b))
    L.append("%d. 标注与实现同源：金标由被测系统的作者给出，"
             "高分同时包含「能力」与「与作者假设一致」两个成分，二者在本数据上不可分离。"
             % (len(spec["biases"]) + 1))
    L.append("")
    L.append("## 6. 适用与不适用")
    L.append("")
    L.append("| 能用来评 | 不能用来评 |")
    L.append("|---|---|")
    rows = max(len(spec["not_for"]), 1)
    for i in range(rows):
        left = "本数据集覆盖的能力：%s" % spec["task"] if i == 0 else ""
        right = spec["not_for"][i] if i < len(spec["not_for"]) else ""
        L.append("| %s | %s |" % (left, right))
    L.append("")
    L.append("## 7. 变更记录")
    L.append("")
    L.append("| 版本 | 日期 | 变更 | 影响 |")
    L.append("|---|---|---|---|")
    L.append("| %s | %s | 首次登记 | 无历史分数可比 |" % (spec["version"], CAPTURED_ISO))
    L.append("")
    p = ROOT / "data" / "cards" / ("%s__%s.md" % (spec["id"], spec["version"]))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L), encoding="utf-8")
    return p


def main() -> int:
    registry: list[dict[str, Any]] = []
    print("%-30s %5s  %-46s %s" % ("DATASET", "N", "CURATED", "RAW"))
    for spec in SPECS:
        records = _records_for(spec)
        if not records:
            raise SystemExit("数据集 %s 没有记录，登记中断" % spec["id"])
        _assert_roundtrip(spec, records)

        raw = _write_raw(spec)
        curated = _write_curated(spec, records)
        manifest = _write_manifest(spec, curated, raw, records)
        suites = [spec["suite"]]
        card = _write_card(spec, curated, records, raw, suites)

        registry.append({
            "id": spec["id"],
            "domain": spec["domain"],
            "task": spec["task"],
            "version": spec["version"],
            "semver": spec["semver"],
            "n": len(records),
            "path": str(curated.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(curated),
            "manifest": str(manifest.relative_to(ROOT)).replace("\\", "/"),
            "card": str(card.relative_to(ROOT)).replace("\\", "/"),
            "raw": str(raw.relative_to(ROOT)).replace("\\", "/"),
            "suites": suites,
            "label_source": spec["label_source"],
            "reviewer": spec["reviewer"],
        })
        print("%-30s %5d  %-46s %s" % (
            spec["id"], len(records),
            str(curated.relative_to(ROOT)), raw.name))

    out = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "schema": "evalcenter.registry/v1",
        "note": "登记清单只记录文件身份与校验和，不记录质量判断；质量见 cards/",
        "datasets": registry,
    }
    p = ROOT / "data" / "registry.json"
    # registry 是数据集与模型资产的**共用**文件。本脚本只负责重建 datasets 段，
    # 因此必须把已有的 models 段原样带回——否则跑一次数据集登记就把模型身份抹掉，
    # 而人不会发现，直到某天要追溯"这分是哪份权重算的"。
    if p.exists():
        try:
            prev = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            prev = {}
        if prev.get("models"):
            out["models"] = prev["models"]
            out["models_schema"] = prev.get("models_schema") or "evalcenter.models/v1"
        # 本脚本 SPECS 里没有的数据集（如 judge 训练集）同样不能被抹掉
        covered = {r["id"] for r in registry}
        kept = [d for d in (prev.get("datasets") or []) if d.get("id") not in covered]
        if kept:
            out["datasets"] = registry + kept
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("-" * 100)
    print("已登记 %d 个数据集 / %d 条记录 → %s" % (
        len(out["datasets"]), sum(r["n"] for r in out["datasets"]), p))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
