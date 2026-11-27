r"""验证影子模式的"非侵入"承诺（不加载真实模型、不调用 API）。

用 FakeJudge 把 `center_evaluate` 与 `judges.local_qwen.LocalJudge` 都替换掉，
跑两次同数据评测：一次不开影子，一次开影子。断言：

  1. `summary` / `cascade` / `parts` / `details` 两次**逐字节相同**；
  2. 开的这次多出 `payload["shadow"]`，且 `affects_score=false`；
  3. 影子日志每条都带 mode/affects_score/reason，且**不含 gold 字段**；
  4. 再跑一次影子日志是追加而不是覆盖（数据飞轮前提）。

用法（普通 Python 即可，不需要 XPU）：
    python tools/verify_shadow_mode.py
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

CENTER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CENTER))


class FakeJudge:
    """确定性替身：只满足接口，不产生任何真实判定。"""

    def __init__(self, model_path, adapter_path=None, batch_size=1):
        self.model_path = Path(model_path)
        self.adapter_path = Path(adapter_path) if adapter_path else None
        self.usage = {"prompt_tokens": 0, "batches": 0, "calls": 0}

    def fingerprint(self, task):
        return {
            "backend": "fake-for-shadow-verification",
            "model_path": str(self.model_path),
            "adapter": {"path": str(self.adapter_path)} if self.adapter_path else None,
            "task_id": task.id,
        }

    def classify_many(self, task, texts, contexts=None):
        self.usage["calls"] += len(texts)
        self.usage["batches"] += 1
        out = []
        for i, _ in enumerate(texts):
            lab = task.labels[i % len(task.labels)]
            out.append({
                "label": lab, "best_label": lab, "abstained": False,
                "prob": 0.9, "logit_margin": 3.0 + (i % 3),
                "probs": {lab: 0.9}, "raw_logits": {lab: 33.0},
            })
        return out

    def close(self):
        pass


# 系统解释器没有 torch，而 local_qwen 顶层就 import torch。
# 影子模块本身是惰性导入 LocalJudge 的，所以在导入 center_evaluate 之前
# 把 judges.local_qwen 整个替身塞进 sys.modules，验证逻辑与真实路径一致。
_stub = types.ModuleType("judges.local_qwen")
_stub.LocalJudge = FakeJudge
_stub.UNCERTAIN = "UNCERTAIN"
sys.modules["judges.local_qwen"] = _stub

import tools.center_evaluate as ce  # noqa: E402


def _run(out: str, shadow: bool, log: Path) -> dict:
    argv = ["--dataset", "data/curated/judge/public_safety_holdout__v1.jsonl",
            "--policy", "local", "--out", out]
    if shadow:
        argv += ["--shadow-mode", "--shadow-log", str(log),
                 "--shadow-adapter", "out/lora-intent-v1"]
    rc = ce.main(argv)
    if rc != 0:
        raise AssertionError("center_evaluate 返回 %d" % rc)
    return json.loads((CENTER / "reports" / (out + ".json")).read_text(encoding="utf-8"))


def main() -> int:
    work = CENTER / "_resume_work" / "shadow_verify"
    work.mkdir(parents=True, exist_ok=True)
    log = work / "shadow_log.jsonl"
    if log.exists():
        log.unlink()

    off = _run("verify_shadow_mode__off", False, log)
    on = _run("verify_shadow_mode__on", True, log)

    failures = []
    for key in ("summary", "cascade", "parts", "details"):
        if off.get(key) != on.get(key):
            failures.append("判分字段 %s 被影子模式改变" % key)

    n_cases = off["summary"]["local"]["n"]
    sh = on.get("shadow")
    if not sh:
        failures.append("开启后缺少 payload.shadow")
    else:
        if sh.get("affects_score") is not False:
            failures.append("shadow.affects_score 不是 false")
        if sh.get("n") != n_cases:
            failures.append("影子判定条数 %s != 主评测 %s" % (sh.get("n"), n_cases))

    if off.get("shadow") is not None:
        failures.append("未开启时 payload 里不应有 shadow")

    lines = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(lines) != n_cases:
        failures.append("日志条数 %d != %d" % (len(lines), n_cases))
    for rec in lines:
        if rec.get("mode") != "shadow" or rec.get("affects_score") is not False:
            failures.append("日志缺少 shadow/affects_score=false 标记")
            break
        if "gold" in rec or "label" in rec:
            failures.append("日志含金标或主判分标签字段，污染数据飞轮")
            break
        if not rec.get("reason"):
            failures.append("日志缺少 reason 字段")
            break

    n1 = len(lines)
    _run("verify_shadow_mode__append", True, log)
    lines2 = [x for x in log.read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(lines2) != n1 * 2:
        failures.append("第二次影子运行未追加：%d -> %d" % (n1, len(lines2)))

    print("影子模式验证：%s" % ("PASS" if not failures else "FAIL"))
    print("  判分字段一致：summary / cascade / parts / details")
    print("  影子条数：%d；日志追加：%d -> %d" % (n1, n1, len(lines2)))
    print("  日志样例：%s" % json.dumps(lines[0], ensure_ascii=False)[:240])
    for f in failures:
        print("  [FAIL] %s" % f)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
