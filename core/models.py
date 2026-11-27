"""模型资产管理：给「尺子」和「被测模型」登记权重身份。

为什么数据集和目标模型要放在同一个 registry 里
---------------------------------------------
评测结论 = f(被测权重, 数据集, 判官权重, 提词)。少记任何一个，分数都不可复现。
数据集已经按 sha256 硬校验；模型这边同样要能回答"这一分是哪份权重算的"。

为什么 base 不做全量字节哈希
---------------------------
Qwen3-4B 三个分片约 8GB，全量 sha256 在机械盘上要几十秒，高频核验不现实。
所以 base 用「config.json 哈希 + 分片名 + 分片字节数」做身份，属于**结构性指纹**：
能发现换模型、换精度、换切分，发现不了同尺寸同名的位翻转——这一点写在卡片里，
不假装它等价于逐字节校验。适配器只有几十 MB，直接做全量 sha256。

本模块只依赖标准库
------------------
数据中心要能在**没有 torch 的机器**上核验（`cli.py data verify`）。
真正的权重加载与推理在 judges/ 层，那里才需要 torch/peft。
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

SCHEMA = "evalcenter.models/v1"

KIND_JUDGE = "judge"            # 判官：打分用的尺子（已通过验收并接入判分链路）
KIND_CANDIDATE = "judge_candidate"  # 判官候选：训完但未过验收，不得用于打分
KIND_UNDER_TEST = "under_test"  # 被测对象：接受评测的模型
KINDS = (KIND_JUDGE, KIND_CANDIDATE, KIND_UNDER_TEST)

ADAPTER_WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def inspect_base(base_path: str | Path) -> dict[str, Any]:
    """盘点一个 HF 全量权重目录（结构性指纹，不逐字节哈希）。"""
    p = Path(base_path)
    cfg = p / "config.json"
    if not cfg.exists():
        raise SystemExit("[FAIL] %s 下没有 config.json，不是 HF 权重目录" % p)
    try:
        cfg_obj = json.loads(cfg.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit("[FAIL] %s 不是合法 JSON：%s" % (cfg, exc)) from exc
    shards = sorted(
        ({"name": f.name, "bytes": f.stat().st_size} for f in p.glob("*.safetensors")),
        key=lambda d: d["name"])
    if not shards:
        raise SystemExit("[FAIL] %s 下没有 *.safetensors" % p)
    return {
        "path": str(p),
        "config_sha256_16": sha256_file(cfg)[:16],
        "architectures": cfg_obj.get("architectures"),
        "hidden_size": cfg_obj.get("hidden_size"),
        "num_layers": cfg_obj.get("num_hidden_layers"),
        "dtype": cfg_obj.get("torch_dtype") or cfg_obj.get("dtype"),
        "weight_bytes": sum(s["bytes"] for s in shards),
        "shards": shards,
        "identity": "structural（config 哈希 + 分片名/字节数），非逐字节哈希",
    }


def inspect_adapter(adapter_path: str | Path) -> dict[str, Any]:
    """盘点一个 PEFT LoRA 目录（含权重全量哈希）。"""
    p = Path(adapter_path)
    cfg = p / "adapter_config.json"
    if not cfg.exists():
        raise SystemExit("[FAIL] %s 下没有 adapter_config.json，不是 PEFT 适配器目录" % p)
    cfg_obj = json.loads(cfg.read_text(encoding="utf-8"))
    w = next((p / n for n in ADAPTER_WEIGHT_FILES if (p / n).exists()), None)
    if w is None:
        raise SystemExit("[FAIL] %s 下找不到 %s" % (p, " / ".join(ADAPTER_WEIGHT_FILES)))
    return {
        "path": str(p),
        "declared_base": cfg_obj.get("base_model_name_or_path"),
        "peft_type": cfg_obj.get("peft_type"),
        "r": cfg_obj.get("r"),
        "lora_alpha": cfg_obj.get("lora_alpha"),
        "target_modules": cfg_obj.get("target_modules"),
        "weight_file": w.name,
        "weight_sha256": sha256_file(w),
        "weight_bytes": w.stat().st_size,
        "identity": "weight（适配器权重逐字节 sha256）",
    }


def build_asset(
    asset_id: str,
    kind: str,
    base_path: str | Path,
    *,
    adapter_path: str | Path | None = None,
    declared_task: str = "",
    training_data: dict[str, Any] | None = None,
    license_note: str = "",
    role_note: str = "",
) -> dict[str, Any]:
    if kind not in KINDS:
        raise SystemExit("[FAIL] kind 只能是 %s，收到 %r" % (" / ".join(KINDS), kind))
    base = inspect_base(base_path)
    adapter = inspect_adapter(adapter_path) if adapter_path else None
    return {
        "id": asset_id,
        "kind": kind,
        "version": "v1",
        "base": base,
        "adapter": adapter,
        "declared_task": declared_task,
        "training_data": training_data or {},
        "license": license_note or "UNKNOWN（未声明）",
        "role_note": role_note,
        "fingerprint_of": "base+adapter" if adapter else "base",
        "card": "data/cards/model__%s.md" % asset_id,
        "snapshot": "data/models/%s.json" % asset_id,
        "registered_at": datetime.now().isoformat(timespec="seconds"),
    }


def verify_asset(asset: dict[str, Any]) -> list[str]:
    """按登记值复核磁盘现状，返回问题列表（空列表 = 一致）。"""
    problems: list[str] = []

    base = asset.get("base") or {}
    bp = Path(base.get("path") or "")
    if not bp or not bp.exists():
        problems.append("base 目录不存在：%s" % bp)
    else:
        cfg = bp / "config.json"
        if not cfg.exists():
            problems.append("base 缺 config.json")
        elif sha256_file(cfg)[:16] != base.get("config_sha256_16"):
            problems.append("base config.json 已变（架构或精度被改过）")
        keep = {s["name"]: s["bytes"] for s in base.get("shards") or []}
        now = {f.name: f.stat().st_size for f in bp.glob("*.safetensors")}
        if keep != now:
            missing = sorted(set(keep) - set(now))
            extra = sorted(set(now) - set(keep))
            if missing:
                problems.append("base 缺分片：%s" % ", ".join(missing))
            if extra:
                problems.append("base 多出未登记分片：%s" % ", ".join(extra))
            if not missing and not extra:
                problems.append("base 分片字节数与登记不符")

    adapter = asset.get("adapter")
    if adapter:
        ap = Path(adapter.get("path") or "")
        w = ap / (adapter.get("weight_file") or "")
        if not w.exists():
            problems.append("adapter 权重不存在：%s" % w)
        elif sha256_file(w) != adapter.get("weight_sha256"):
            problems.append("adapter 权重哈希漂移（被改训或被替换）")

    return problems


def load_registry(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"generated_at": None, "schema": SCHEMA, "datasets": [], "models": []}
    reg = json.loads(p.read_text(encoding="utf-8"))
    reg.setdefault("models", [])
    return reg


def upsert_asset(
    registry_path: str | Path,
    asset: dict[str, Any],
    *,
    root: str | Path | None = None,
) -> str:
    """写入 registry 与指纹快照，返回动作（added / replaced）。"""
    p = Path(registry_path)
    base_root = Path(root) if root else p.parent
    reg = load_registry(p)
    rows = reg.setdefault("models", [])
    action = "added"
    for i, row in enumerate(rows):
        if row.get("id") == asset["id"]:
            rows[i] = asset
            action = "replaced"
            break
    else:
        rows.append(asset)
    reg["schema"] = reg.get("schema") or "evalcenter.registry/v1"
    reg["models_schema"] = SCHEMA
    p.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    snap = base_root / asset["snapshot"]
    snap.parent.mkdir(parents=True, exist_ok=True)
    snap.write_text(json.dumps(asset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return action
