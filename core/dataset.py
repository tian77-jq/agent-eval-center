"""数据集层：把「题」从「判分」里拆出来。

为什么要有这一层
----------------
原来的套件是自包含 JSON：用例和判分规则写在同一个文件里。后果是同一批题
只能被一种判分消费，数据中心也就无从接入——`suites/*/suite.json` 既是题库
又是判分器，数据的身份被套件吞掉了。

参考三个开源实现的做法，只取与本地约束相符的部分：

- **inspect_ai**（UK AISI，MIT）：`Task = dataset + solver + scorer`。
  数据集可被多个 scorer 复用，这是「同一批题换判据重跑」的前提。
- **lm-evaluation-harness**（EleutherAI，MIT）：任务带版本与完整性校验
  （`--check_integrity`）。lm-eval 把它做成可选开关，这里改成**默认硬校验**，
  因为本中心的判分规则是数据而非代码，数据被改等于判分被改。
- **Croissant**（MLCommons）：数据集带机器可读元数据（许可、文件、字段、校验和、
  语义化版本）。本项目不引入 JSON-LD 全套，只在 `manifests/*.json` 保留其核心
  四层，字段名对齐，便于将来直接导出为完整 Croissant 描述。

诚实边界
--------
1. 本模块**不做**任何质量判断。数据集好不好、标注准不准，只能看 `cards/`。
2. 校验和只能证明「文件没变」，不能证明「标注变对了」。这两件事不能互相冒充。
3. `records_to_cases` 是无损映射：`register_datasets.py` 生成的反向映射必须
   逐字段还原，否则说明有字段在登记环节被丢掉了。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .contracts import Case

# curated 记录的必填字段，定义见 data/README.md 第 3 节
REQUIRED_FIELDS = ("id", "domain", "task", "input", "label", "label_source", "split", "version")

LABEL_SOURCES = {"human", "rule", "model", "synthetic"}
SPLITS = {"train", "dev", "test"}
# unrated = 未做独立难度评级。允许它存在，但卡片必须写明，
# 否则「难度分布」会用 normal 掩盖从来没评过这件事。
DIFFICULTIES = {"easy", "normal", "hard", "unrated"}


class DatasetError(ValueError):
    """数据集不合法或完整性校验未通过。"""


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class DatasetRef:
    """套件对数据集的引用。sha256 为空表示不校验（不推荐，仅用于草稿）。"""

    id: str
    path: str
    sha256: str = ""
    version: str = ""
    card: str = ""

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> "DatasetRef":
        if not raw.get("id"):
            raise DatasetError("dataset 引用缺少 id")
        if not raw.get("path"):
            raise DatasetError("dataset %s 缺少 path" % raw.get("id"))
        return DatasetRef(
            id=str(raw["id"]),
            path=str(raw["path"]),
            sha256=str(raw.get("sha256") or ""),
            version=str(raw.get("version") or ""),
            card=str(raw.get("card") or ""),
        )


@dataclass
class Dataset:
    ref: DatasetRef
    records: list[dict[str, Any]]
    actual_sha256: str
    path: Path
    meta: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.records)


# --------------------------------------------------------------------------
# 加载与校验
# --------------------------------------------------------------------------
def _validate_record(rec: dict[str, Any], idx: int, source: Path) -> None:
    # input 允许为空串：空输入本身就是一条有效用例（空输入应触发澄清）。
    # 其余字段为空串等同于缺失，因为空域/空标签没有任何语义。
    missing = [
        k for k in REQUIRED_FIELDS
        if rec.get(k) is None or (k != "input" and rec.get(k) == "")
    ]
    if missing:
        raise DatasetError("%s 第 %d 条缺少必填字段 %s" % (source, idx + 1, missing))
    if not isinstance(rec["input"], str):
        raise DatasetError("%s 第 %d 条 input 必须是字符串（空串合法，None 不合法）"
                           % (source, idx + 1))
    if not isinstance(rec["label"], dict):
        raise DatasetError("%s 第 %d 条 label 必须是对象（判据在 label 里，不在自由文本里）"
                           % (source, idx + 1))
    if rec["label_source"] not in LABEL_SOURCES:
        raise DatasetError("%s 第 %d 条 label_source=%r 不合法，只允许 %s"
                           % (source, idx + 1, rec["label_source"], sorted(LABEL_SOURCES)))
    if rec["split"] not in SPLITS:
        raise DatasetError("%s 第 %d 条 split=%r 不合法，只允许 %s"
                           % (source, idx + 1, rec["split"], sorted(SPLITS)))
    diff = rec.get("difficulty")
    if diff is not None and diff not in DIFFICULTIES:
        raise DatasetError("%s 第 %d 条 difficulty=%r 不合法，只允许 %s"
                           % (source, idx + 1, diff, sorted(DIFFICULTIES)))
    # 硬规则：模型标注不得直接进 test（data/README.md 第 3 节）
    if rec["label_source"] == "model" and rec["split"] == "test":
        raise DatasetError("%s 第 %d 条：模型标注不得进入 split=test，必须先人工复核"
                           % (source, idx + 1))


def load_records(path: str | Path, *, validate: bool = True) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise DatasetError("数据集文件不存在: %s" % p)
    rows: list[dict[str, Any]] = []
    with p.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise DatasetError("%s 第 %d 行不是合法 JSON: %s" % (p.name, lineno, exc)) from exc
    if not rows:
        raise DatasetError("数据集为空: %s" % p)

    if validate:
        for i, r in enumerate(rows):
            _validate_record(r, i, p)
        ids = [r["id"] for r in rows]
        dup = {i for i in ids if ids.count(i) > 1}
        if dup:
            raise DatasetError("%s 用例 id 重复: %s" % (p.name, sorted(dup)))
    return rows


def verify_integrity(ref: DatasetRef, actual: str, *, allow_drift: bool = False) -> None:
    """校验和是硬约束：本中心判分规则即数据，数据变了等于判分变了。"""
    if not ref.sha256:
        return
    if actual == ref.sha256:
        return
    msg = (
        "数据集 %s 完整性校验失败：套件声明 sha256=%s…，文件实际=%s…。\n"
        "可能原因：数据被改过 / 套件未随数据升级版本 / 文件不是同一份。\n"
        "处理方式：确认变更后同时升 dataset 版本与 suite 版本，更新引用里的 sha256；"
        "临时排查可设 EVALCENTER_ALLOW_DRIFT=1。"
        % (ref.id, ref.sha256[:12], actual[:12])
    )
    if allow_drift:
        return
    raise DatasetError(msg)


def load_dataset(ref: DatasetRef, root: str | Path, *, allow_drift: bool = False) -> Dataset:
    root = Path(root)
    p = Path(ref.path)
    if not p.is_absolute():
        p = root / p
    actual = sha256_file(p)
    verify_integrity(ref, actual, allow_drift=allow_drift)
    records = load_records(p)

    manifest_path = root / "data" / "manifests" / ("%s.json" % ref.id)
    meta: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            meta = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            meta = {"manifest_error": "manifest 不是合法 JSON"}
    return Dataset(ref=ref, records=records, actual_sha256=actual, path=p, meta=meta)


# --------------------------------------------------------------------------
# 记录 → 用例（无损映射）
# --------------------------------------------------------------------------
def records_to_cases(records: Iterable[dict[str, Any]], dataset_id: str = "") -> list[Case]:
    cases: list[Case] = []
    for r in records:
        ctx = r.get("context") or {}
        meta = dict(r.get("meta") or {})
        # domain 必须与数据集定义一致，否则分区套件会读错域，故强制覆盖。
        meta["domain"] = r.get("domain")
        # 其余规范字段用 setdefault：源夹具可能自带同名键但语义不同
        # （如衡鉴记忆夹具的 "split" 实为查询类别 exact/alias/global）。
        # 覆盖会静默销毁原始信息，那比字段缺失更糟。
        for key, value in (
            ("task", r.get("task")),
            ("difficulty", r.get("difficulty")),
            ("label_source", r.get("label_source")),
            ("dataset", dataset_id or r.get("dataset")),
            ("provenance", r.get("provenance")),
        ):
            meta.setdefault(key, value)
        # 数据集级切分单独存一格，避免与源字段同名冲突
        meta["dataset_split"] = r.get("split")
        cases.append(Case(
            id=str(r["id"]),
            input=str(r["input"]),
            turns=[str(t) for t in (ctx.get("turns") or [])],
            expect=dict(r.get("label") or {}),
            tags=[str(t) for t in (r.get("tags") or [])],
            weight=float(r.get("weight") or 1.0),
            meta=meta,
        ))
    return cases
