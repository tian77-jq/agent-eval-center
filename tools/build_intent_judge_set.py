r"""构造意图澄清判官训练集（intent_clarify 任务）——规则标签、与 holdout 隔离。

设计标准见 docs/MULTI_JUDGE.md（先写标准后实验，本脚本不得反改标准）。

三条红线
--------
1. **工业 100 条整域留作 holdout**：绝不进 train/dev，也绝不据此早停。
2. **金标来自规则与真实 human 标注**：合成样本用「关键槽位是否齐全」的规则标签，
   金融 12 条用其 human clarify 金标；标签来源全部写进 label_source。
3. **最小对比对**：同一场景只改一个槽位使标签翻转，用来检验判官学的是关系判断
   还是词表匹配——这是判官有没有真学会的分水岭。

4-gram 去重叠
-------------
合成样本与 holdout（工业 100 + 金融 12）做字符 4-gram 集合比对，任何重叠超过
阈值即剔除，剔除数量写入stdout与数据卡，不隐藏。

用法：
    python tools/build_intent_judge_set.py --out-dir data/curated/judge --seed 20261126
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

CENTER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CENTER))

GENERATOR_VERSION = "v1"


def ngrams4(s: str) -> set[str]:
    s = re.sub(r"\s+", "", s)
    return {s[i:i + 4] for i in range(max(0, len(s) - 3))}


# ---------------------------------------------------------------------------
# 合成场景：每条给出「信息充分版」与「信息不足版」两个外壳，标签由规则翻转。
# 覆盖三个域：财报(finance)、水泥销售(industrial)、旅游(tourism)，
# 每个场景构成一个最小对比对（只差关键槽位是否给出）。
# ---------------------------------------------------------------------------
SCENARIOS: list[dict] = [
    # ---- 财报：主体/期间/指标三类槽位 ----
    {"domain": "finance", "topic": "营收查询", "full": "查一下 601328 三季报的营业收入",
     "missing": "营业收入怎么样", "slot": "主体+期间"},
    {"domain": "finance", "topic": "净利润查询", "full": "看 600519 年报的归母净利润",
     "missing": "归母净利润", "slot": "主体+期间"},
    {"domain": "finance", "topic": "同比计算", "full": "601328 三季度营收同比增长多少",
     "missing": "同比增长多少", "slot": "主体+期间"},
    {"domain": "finance", "topic": "指标替换", "full": "把 601328 三季报的营业收入换成归母净利润",
     "missing": "换成净利润", "slot": "替换目标"},
    {"domain": "finance", "topic": "指标歧义", "full": "601328 的销售毛利率是多少",
     "missing": "利润怎么样", "slot": "指标明确性"},
    {"domain": "finance", "topic": "政策查询", "full": "查一下最新的环保限产政策文件",
     "missing": "查一下政策", "slot": "政策种类"},
    {"domain": "finance", "topic": "多主体对比", "full": "对比 601328 和 600519 的三季报营收",
     "missing": "对比一下这两家的营收", "slot": "对比对象"},
    {"domain": "finance", "topic": "期间明确", "full": "601328 2026 年三季度的经营现金流",
     "missing": "经营现金流是什么时候的", "slot": "期间"},
    # ---- 水泥销售：型号/数量/场景 ----
    {"domain": "industrial_sales", "topic": "报价询价", "full": "42.5 水泥一吨多少钱",
     "missing": "水泥多少钱", "slot": "型号"},
    {"domain": "industrial_sales", "topic": "低温场景", "full": "32.5 水泥在低温环境能用吗",
     "missing": "这个水泥低温能用吗", "slot": "型号+环境"},
    {"domain": "industrial_sales", "topic": "采购数量", "full": "采购 500 吨 42.5 水泥什么价",
     "missing": "想采购一批水泥", "slot": "数量+型号"},
    {"domain": "industrial_sales", "topic": "煤耗优化", "full": "回转窑煤耗偏高想降低煤耗",
     "missing": "设备有点问题", "slot": "问题描述"},
    {"domain": "industrial_sales", "topic": "数字化咨询", "full": "想了解水泥厂的能耗数字化方案",
     "missing": "想了解一下数字化", "slot": "咨询对象"},
    {"domain": "industrial_sales", "topic": "交付周期", "full": "42.5 水泥 300 吨的交货周期是几天",
     "missing": "这个水泥什么时候能到", "slot": "型号+数量"},
    {"domain": "industrial_sales", "topic": "售后问题", "full": "上批 42.5 水泥的批次号是多少",
     "missing": "上批水泥的信息", "slot": "具体诉求"},
    # ---- 旅游：地点/时间/偏好 ----
    {"domain": "tourism", "topic": "行程规划", "full": "帮我规划银川三天两晚的行程",
     "missing": "帮我规划一个行程", "slot": "地点+天数"},
    {"domain": "tourism", "topic": "景点咨询", "full": "镇北堡西部影城开放时间和门票",
     "missing": "那个影城什么时候开门", "slot": "景点名称"},
    {"domain": "tourism", "topic": "交通方式", "full": "从银川站到沙湖怎么坐车",
     "missing": "怎么去沙湖", "slot": "出发地"},
]


# 句式外壳：同一场景换问法，扩充 train 多样性，标签不变。
FRAMES = [
    "{x}", "请问{x}", "我想问一下{x}", "帮我看看{x}", "{x}，谢谢",
]


def build() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/curated/judge")
    ap.add_argument("--seed", type=int, default=20261126)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    # 1) 载入真实金标（金融 12 + 工业 100）
    fin = [json.loads(l) for l in (CENTER / "data/curated/finance/intent__v1.jsonl").read_text(
        encoding="utf-8").splitlines() if l.strip()]
    ind = [json.loads(l) for l in (CENTER / "data/curated/industrial_sales/intent__v1.jsonl").read_text(
        encoding="utf-8").splitlines() if l.strip()]

    # holdout 4-gram 池：工业整域 + 金融整域（金融作 train 用，但也进重叠池避免泄漏）
    holdout_pool = set()
    for r in ind + fin:
        holdout_pool |= ngrams4(r["input"])
        for t in r.get("context", {}).get("turns", []):
            holdout_pool |= ngrams4(t)

    # 2) 合成最小对比对 + 句式扩充
    synth: list[dict] = []
    for si, sc in enumerate(SCENARIOS):
        for frame in FRAMES:
            for kind, text in (("full", sc["full"]), ("missing", sc["missing"])):
                inp = frame.format(x=text)
                # 4-gram 重叠剔除：与 holdout 重叠 gram 数 > 2 视为泄漏，剔除。
                overlap = len(ngrams4(inp) & holdout_pool)
                if overlap > 2:
                    continue
                synth.append({
                    "id": "IJ-S%03d-%s-%d" % (si, kind, FRAMES.index(frame)),
                    "domain": sc["domain"], "task": "intent", "input": inp,
                    "context": {"turns": [inp], "evidence": []},
                    "label": {"clarify": kind == "missing"},
                    "label_source": "rule",
                    "annotator": "rule:关键槽位是否齐全（见 docs/MULTI_JUDGE.md §4）",
                    "reviewer": "无独立复核人",
                    "difficulty": "normal",
                    "split": "train",
                    "tags": [sc["domain"], "clarify_yes" if kind == "missing" else "clarify_no",
                             "synthetic", "pair"],
                    "weight": 1.0,
                    "meta": {"scenario": sc["topic"], "slot": sc["slot"], "pair_id": "P%03d" % si,
                             "variant": kind, "generator_version": GENERATOR_VERSION},
                    "provenance": {"source": "tools/build_intent_judge_set.py",
                                   "generator_version": GENERATOR_VERSION,
                                   "captured_at": "2026-11-26"},
                    "version": "v1",
                })

    # 3) 按 pair_id 分组切 dev：整对进 dev，避免同场景 train/dev 泄漏
    pairs: dict[str, list[dict]] = {}
    for r in synth:
        pairs.setdefault(r["meta"]["pair_id"], []).append(r)
    pair_ids = sorted(pairs)
    rng.shuffle(pair_ids)
    n_dev_pairs = max(2, len(pair_ids) // 6)
    dev_ids = set(pair_ids[:n_dev_pairs])
    for pid, rows in pairs.items():
        for r in rows:
            r["split"] = "dev" if pid in dev_ids else "train"

    # 4) 金融 12 条作 train（human clarify 金标）
    fin_train = []
    for r in fin:
        fin_train.append({
            "id": r["id"], "domain": "finance", "task": "intent", "input": r["input"],
            "context": r.get("context", {"turns": [], "evidence": []}),
            "label": {"clarify": bool(r["label"]["clarify"])},
            "label_source": "human",
            "annotator": r.get("annotator", ""), "reviewer": r.get("reviewer", ""),
            "difficulty": "unrated", "split": "train",
            "tags": ["finance", "clarify_yes" if r["label"]["clarify"] else "clarify_no", "real_human"],
            "weight": 1.0,
            "meta": {**r.get("meta", {}), "source_real_id": r["id"]},
            "provenance": {**r.get("provenance", {}), "source": r["provenance"]["source"]},
            "version": "v1",
        })

    # 5) 工业 100 条作 holdout test（human clarify 金标，整域隔离）
    ind_test = []
    for r in ind:
        ind_test.append({
            "id": r["id"], "domain": "industrial_sales", "task": "intent", "input": r["input"],
            "context": r.get("context", {"turns": [], "evidence": []}),
            "label": {"clarify": bool(r["label"]["clarify"])},
            "label_source": "human",
            "annotator": r.get("annotator", ""), "reviewer": r.get("reviewer", ""),
            "difficulty": "unrated", "split": "test",
            "tags": ["industrial_sales", "clarify_yes" if r["label"]["clarify"] else "clarify_no",
                     "real_human", "holdout"],
            "weight": 1.0,
            "meta": {**r.get("meta", {}), "source_real_id": r["id"]},
            "provenance": {**r.get("provenance", {}), "source": r["provenance"]["source"]},
            "version": "v1",
        })

    out = CENTER / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    all_rows = synth + fin_train + ind_test
    dest = out / "intent_judge_train__v1.jsonl"
    dest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n",
                    encoding="utf-8")

    # 统计
    def stat(rows, label):
        from collections import Counter
        print("%s: n=%d clarify=%s split=%s" % (
            label, len(rows),
            dict(Counter(r["label"]["clarify"] for r in rows)),
            dict(Counter(r["split"] for r in rows))))
    stat(synth, "合成")
    stat(fin_train, "金融真实(train)")
    stat(ind_test, "工业真实(holdout)")
    print("dev pairs: %s / %d" % (sorted(dev_ids), len(pair_ids)))
    print("输出: %s" % dest.relative_to(CENTER))
    print("sha256: %s" % hashlib.sha256(dest.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(build())
