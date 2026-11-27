"""把一个内联用例的套件改为引用已登记数据集。

为什么需要这一步
----------------
套件一旦引用数据集，「题」和「判分」就分离了：同一批数据可以配不同 scorer
重跑，卡片也能一一对应到数据而不是套件。这是 inspect_ai 的 Task 抽象与
lm-eval 的 task group 共同的做法。

安全约束
--------
改存储方式**不能**改变行为。所以本工具在写回前做等价性校验：
逐条比对 id / input / turns / expect / tags / weight，以及原 meta 的每个键。
任何一条不一致就中止，不写文件。

同时保留内联原件 `suite.inline.<旧版本>.json`，便于回溯；套件版本号必须升，
因为「这批分是用哪份定义跑出来的」必须能从版本号追到。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(r"D:\Agent评测与数据中心")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.dataset import load_dataset, DatasetRef, records_to_cases, sha256_file  # noqa: E402
from core.suite import load_suite  # noqa: E402


def _eq(a, b, label, cid):
    if a != b:
        raise SystemExit(
            "等价性校验失败 %s/%s：%s\n  原=%r\n  新=%r" % (label, cid, label, a, b))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--datasets", required=True, help="逗号分隔的数据集 id")
    ap.add_argument("--new-version", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--domain-map", default="",
                    help="显式域重命名，形如 finrisk=finance。用于把项目名统一成数据规范里的域。")
    args = ap.parse_args()

    dmap: dict[str, str] = {}
    for pair in [x for x in args.domain_map.split(",") if x.strip()]:
        old, _, new = pair.partition("=")
        if not old or not new:
            raise SystemExit("--domain-map 格式应为 旧=新，收到 %r" % pair)
        dmap[old.strip()] = new.strip()

    suite_dir = ROOT / "suites" / args.suite
    suite_path = suite_dir / "suite.json"
    raw = json.loads(suite_path.read_text(encoding="utf-8"))
    if "cases" not in raw or not raw["cases"]:
        raise SystemExit("套件 %s 没有内联 cases，无需绑定" % args.suite)
    old_version = raw["version"]
    original = load_suite(suite_path).cases

    registry = {d["id"]: d for d in
                json.loads((ROOT / "data" / "registry.json").read_text(encoding="utf-8"))["datasets"]}

    refs = []
    new_cases = []
    for did in [x.strip() for x in args.datasets.split(",") if x.strip()]:
        if did not in registry:
            raise SystemExit("数据集 %s 未登记，先运行 tools/register_datasets.py" % did)
        row = registry[did]
        ref = DatasetRef(id=did, path=row["path"], sha256=row["sha256"],
                         version=row["version"], card=row["card"])
        ds = load_dataset(ref, ROOT)
        refs.append({"id": did, "path": row["path"], "sha256": row["sha256"],
                     "version": row["version"], "card": row["card"]})
        new_cases.extend(records_to_cases(ds.records, did))

    # ---- 等价性校验 ----
    if len(new_cases) != len(original):
        raise SystemExit("条数不一致：原 %d / 新 %d" % (len(original), len(new_cases)))
    by_id = {c.id: c for c in new_cases}
    domain_filled: list[tuple[str, str]] = []
    for oc in original:
        nc = by_id.get(oc.id)
        if nc is None:
            raise SystemExit("新来源缺少用例 %s" % oc.id)
        _eq(oc.input, nc.input, "input", oc.id)
        _eq(oc.turns, nc.turns, "turns", oc.id)
        _eq(oc.expect, nc.expect, "expect", oc.id)
        _eq(oc.tags, nc.tags, "tags", oc.id)
        _eq(oc.weight, nc.weight, "weight", oc.id)
        for k, v in (oc.meta or {}).items():
            if k == "domain":
                continue  # domain 单独处理（可能要按 --domain-map 改名）
            _eq(v, nc.meta.get(k), "meta.%s" % k, oc.id)
        want_domain = dmap.get(oc.meta.get("domain"), oc.meta.get("domain"))
        new_domain = nc.meta.get("domain")
        if want_domain is None and new_domain is not None:
            # 原内联用例没有域字段，由数据集层补齐。这不是冲突，是补全：
            # 域是数据集规范字段，内联时代不存在。必须显式记录补全，不能混作“等价”。
            domain_filled.append((oc.id, new_domain))
        else:
            _eq(want_domain, new_domain, "meta.domain", oc.id)
    print("等价性校验通过：%d 条用例逐字段一致" % len(original))
    if domain_filled:
        values = sorted({v for _, v in domain_filled})
        print("域字段补全  ：%d 条原无 meta.domain，由数据集补齐为 %s（不是等价，是补全）"
              % (len(domain_filled), ", ".join(values)))

    # ---- 备份原件并写回 ----
    archive = suite_dir / ("suite.inline.%s.json" % old_version)
    if not archive.exists():
        shutil.copy2(suite_path, archive)

    raw.pop("cases", None)
    raw["datasets"] = refs
    raw["version"] = args.new_version
    meta = raw.setdefault("meta", {})
    if dmap and isinstance(meta.get("domains"), dict):
        # 分区说明里的域键必须跟着改名，否则报告会出现两个同义域
        meta["domains"] = {dmap.get(k, k): v for k, v in meta["domains"].items()}
    changelog = meta.setdefault("changelog", [])
    changelog.append({
        "version": args.new_version,
        "date": "2026-11-26",
        "change": "用例来源由内联改为引用 data/curated 数据集，逐字段等价校验通过",
        "impact": "判分口径与用例内容不变；套件版本升号以便追溯",
        "note": args.note,
        "domain_map": dmap or None,
        "domain_filled": (
            {"n": len(domain_filled), "values": sorted({v for _, v in domain_filled})}
            if domain_filled else None),
        "inline_archive": archive.name,
    })
    suite_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")

    reloaded = load_suite(suite_path)
    print("已写回 %s → v%s，加载后 %d 例" % (suite_path.name, reloaded.version, len(reloaded)))
    print("数据集：" + "，".join("%s(%s)" % (r["id"], r["sha256"][:8]) for r in refs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
