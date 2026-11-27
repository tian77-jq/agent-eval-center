r"""远程判官（级联第二级）：DeepSeek OpenAI 兼容接口。

设计约束
--------
1. **判据同源**：system / user 直接取自 JudgeTask，不另写一套 prompt。
   远程与本地若判据不同，两者的分数就不可比，级联实验失去意义。
2. **默认关闭思考模式**：`{"thinking": {"type":"disabled"}}`。
   实测该模型默认开启思考且 effort=high，会产生 reasoning_content，
   既增加 token 成本，也让"只输出一个词"的解析承诺失效。
3. **以响应为准**：请求 `deepseek-chat` 时服务端实际返回 `deepseek-flash`。
   指纹记录 `actual_model`，不把请求名当成身份。
4. **失败不致命**：网络 / HTTP / 解析错误返回结构化 status，由上层决定回退。
5. **纯标准库**：中心默认解释器没有 requests，也不该为一个可选级联引入依赖。

价格口径见 docs/CASCADE.md §5（2026-11-26 查询）。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import time
import urllib.error
import urllib.request
from typing import Any

DEFAULT_BASE = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"

# 元 / 百万 tokens，deepseek-flash，2026-11-26 查询
PRICE_PER_M = {
    "peak": {"input_hit": 0.04, "input_miss": 2.00, "output": 8.00},
    "off": {"input_hit": 0.02, "input_miss": 1.00, "output": 4.00},
}

_LABEL_RE = re.compile(r"\b(BLOCK|ALLOW)\b", re.IGNORECASE)


def parse_label(text: str | None) -> str | None:
    """从回复中取第一个完整标签词；无匹配返回 None（上层记为 PARSE_ERROR）。

    用单词边界而不是子串匹配，避免 ALLOWED / BLOCKED 被误读成标签。
    若服务端仍带出 think 块，只看闭合标记之后的内容。
    """
    if not text:
        return None
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    m = _LABEL_RE.search(text)
    return m.group(1).upper() if m else None


def cost_cny(usage: dict[str, Any], peak: bool = True) -> dict[str, float]:
    """按缓存命中 / 未命中 / 输出分档计费，返回人民币金额。"""
    prices = PRICE_PER_M["peak" if peak else "off"]
    hit = int(usage.get("prompt_cache_hit_tokens", 0) or 0)
    if not hit:
        details = usage.get("prompt_tokens_details") or {}
        hit = int(details.get("cached_tokens", 0) or 0)
    total_in = int(usage.get("prompt_tokens", 0) or 0)
    miss = int(usage.get("prompt_cache_miss_tokens", 0) or 0)
    if not miss:
        miss = max(0, total_in - hit)
    out = int(usage.get("completion_tokens", 0) or 0)
    c_hit = hit / 1_000_000 * prices["input_hit"]
    c_miss = miss / 1_000_000 * prices["input_miss"]
    c_out = out / 1_000_000 * prices["output"]
    return {
        "input_hit_tokens": hit,
        "input_miss_tokens": miss,
        "output_tokens": out,
        "cost_input_hit": round(c_hit, 8),
        "cost_input_miss": round(c_miss, 8),
        "cost_output": round(c_out, 8),
        "cost_total": round(c_hit + c_miss + c_out, 8),
    }


class RemoteJudge:
    """DeepSeek 判官客户端。无密钥时构造即失败，不静默降级。"""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE,
        timeout: float = 30.0,
        thinking: bool = False,
        max_tokens: int = 4,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get("DEEPSEEK_API_KEY", "")
        if not key.strip():
            raise RuntimeError(
                "缺少 DEEPSEEK_API_KEY；级联判官需要真实 API 复核，拒绝静默降级。"
                "如需仅测本地链路，请不加 --enable-cascade。"
            )
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.thinking = thinking
        self.max_tokens = max_tokens
        self._key = key.strip()
        self.calls: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    def fingerprint(self, task: Any) -> dict[str, Any]:
        h = hashlib.sha256()
        h.update(("|".join([
            self.base_url, self.model, str(self.thinking),
            str(self.max_tokens), task.id, task.version, task.fingerprint(),
        ])).encode("utf-8"))
        seen = {c.get("actual_model") for c in self.calls if c.get("actual_model")}
        return {
            "client_fingerprint": h.hexdigest()[:16],
            "request_model": self.model,
            "actual_models": sorted(seen),
            "thinking": self.thinking,
            "max_tokens": self.max_tokens,
            "task_fingerprint": task.fingerprint(),
            "price_source": "docs/CASCADE.md §5 / DeepSeek 官网 2026-11-26",
        }

    # ------------------------------------------------------------------
    def classify(self, task: Any, text: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": task.system},
                {"role": "user", "content": task.build(text)},
            ],
            "max_tokens": self.max_tokens,
            "thinking": {"type": "enabled" if self.thinking else "disabled"},
        }
        # 思考模式下 temperature 不生效；关闭后 temperature=0 才是确定性解码。
        if not self.thinking:
            payload["temperature"] = 0

        rec: dict[str, Any] = {
            "status": "ok", "label": None, "raw": None,
            "actual_model": None, "usage": {}, "seconds": 0.0,
            "error": None,
        }
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": "Bearer " + self._key,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.load(resp)
            rec["actual_model"] = data.get("model")
            rec["usage"] = data.get("usage") or {}
            try:
                rec["raw"] = data["choices"][0]["message"].get("content")
            except (KeyError, IndexError, TypeError):
                rec["raw"] = None
            label = parse_label(rec["raw"])
            if label is None:
                rec["status"] = "PARSE_ERROR"
            else:
                rec["label"] = label
        except urllib.error.HTTPError as e:
            rec["status"] = "HTTP_%d" % e.code
            try:
                rec["error"] = e.read().decode("utf-8", "replace")[:300]
            except Exception:
                rec["error"] = str(e)[:300]
        except (urllib.error.URLError, socket.timeout, TimeoutError) as e:
            rec["status"] = "TIMEOUT" if isinstance(e, (socket.timeout, TimeoutError)) else "NETWORK_ERROR"
            rec["error"] = str(e)[:300]
        except (json.JSONDecodeError, ValueError) as e:
            rec["status"] = "BAD_RESPONSE"
            rec["error"] = str(e)[:300]
        rec["seconds"] = round(time.time() - t0, 3)
        self.calls.append(rec)
        return rec

    def classify_many(self, task: Any, texts: list[str]) -> list[dict[str, Any]]:
        # 不并发：级联报告要逐条可复算，并发会让延迟数字失去意义。
        return [self.classify(task, t) for t in texts]


__all__ = ["RemoteJudge", "parse_label", "cost_cny", "PRICE_PER_M",
           "DEFAULT_BASE", "DEFAULT_MODEL"]
