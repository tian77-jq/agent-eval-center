"""把一个模型（base 或 base+LoRA）登记进数据中心。

用法：
    python tools/register_model.py --id judge__qwen3-4b-base --kind judge \
        --base D:\\llm-finetune\\models\\Qwen3-4B \
        --task "安全拦/放二分类判官（BLOCK/ALLOW）"

    python tools/register_model.py --id under_test__qwen3-4b-period-lora --kind under_test \
        --base D:\\llm-finetune\\models\\Qwen3-4B \
        --adapter D:\\llm-finetune\\out\\v5-lora-4b-xpu \
        --task "报告期表述合规判定"

只做文件级盘点与登记，不加载权重——所以本脚本在没有任何深度学习依赖的环境里也能跑。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.models import build_asset, upsert_asset, verify_asset  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="登记模型资产")
    ap.add_argument("--id", required=True, help="资产 ID，建议 <kind>__<模型>__<变体>")
    ap.add_argument("--kind", required=True,
                    choices=["judge", "judge_candidate", "under_test"])
    ap.add_argument("--base", required=True, help="基座全量权重目录")
    ap.add_argument("--adapter", default="", help="PEFT LoRA 目录（可选）")
    ap.add_argument("--task", default="", help="该权重被声明负责的任务")
    ap.add_argument("--license", default="", help="许可与分发限制")
    ap.add_argument("--role-note", default="", help="在本中心里的角色与定位")
    ap.add_argument("--train-data", default="", help="训练数据说明（自由文本）")
    ap.add_argument("--registry", default=str(ROOT / "data" / "registry.json"))
    args = ap.parse_args(argv)

    train = {"note": args.train_data} if args.train_data else {}
    asset = build_asset(
        args.id, args.kind, args.base,
        adapter_path=args.adapter or None,
        declared_task=args.task,
        training_data=train,
        license_note=args.license,
        role_note=args.role_note,
    )
    problems = verify_asset(asset)
    if problems:
        print("[FAIL] 登记前自检未通过：")
        for x in problems:
            print("  -", x)
        return 2

    action = upsert_asset(args.registry, asset, root=ROOT)
    print("[OK] %s %s" % (action, args.id))
    print(json.dumps({
        "kind": asset["kind"],
        "fingerprint_of": asset["fingerprint_of"],
        "base_config_sha256_16": asset["base"]["config_sha256_16"],
        "base_weight_bytes": asset["base"]["weight_bytes"],
        "adapter_weight_sha256": (asset.get("adapter") or {}).get("weight_sha256"),
        "snapshot": asset["snapshot"],
        "card": asset["card"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
