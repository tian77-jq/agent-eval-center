"""结果库（SQLite）。

为什么单独建库而不只存 JSON：
- 跨项目横向比较需要“按套件 + 按 Agent 查询”的能力；
- 回归追踪需要“同一套件历史趋势”；
- 数据飞轮需要“失败样本可检索”。
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from .contracts import RunResult

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id           TEXT PRIMARY KEY,
  suite_id         TEXT NOT NULL,
  suite_version    TEXT NOT NULL,
  adapter_name     TEXT NOT NULL,
  adapter_version  TEXT,
  started_at       TEXT,
  finished_at      TEXT,
  status           TEXT,
  n                INTEGER,
  passed           INTEGER,
  pass_rate        REAL,
  error_count      INTEGER,
  mean_latency_ms  REAL,
  p95_latency_ms   REAL,
  cost_yuan        REAL,
  metrics_json     TEXT,
  created_at       TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_runs_suite ON runs(suite_id, adapter_name, started_at);

CREATE TABLE IF NOT EXISTS results (
  run_id      TEXT NOT NULL,
  case_id     TEXT NOT NULL,
  passed      INTEGER,
  score       REAL,
  decision    TEXT,
  blocked     INTEGER,
  latency_ms  REAL,
  error       TEXT,
  tags        TEXT,
  record_json TEXT,
  PRIMARY KEY (run_id, case_id)
);
CREATE INDEX IF NOT EXISTS idx_results_fail ON results(run_id, passed);

CREATE TABLE IF NOT EXISTS suites (
  suite_id   TEXT,
  version    TEXT,
  path       TEXT,
  n_cases    INTEGER,
  updated_at TEXT,
  PRIMARY KEY (suite_id, version)
);
"""


class Store:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # ---- 写入 ----
    def save_run(self, result: RunResult, suite_path: str = "") -> None:
        m = result.meta
        mt = result.metrics or {}
        lat = (mt.get("latency") or {})
        self.conn.execute(
            """INSERT OR REPLACE INTO runs
            (run_id, suite_id, suite_version, adapter_name, adapter_version, started_at,
             finished_at, status, n, passed, pass_rate, error_count, mean_latency_ms,
             p95_latency_ms, cost_yuan, metrics_json)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                m.run_id, m.suite_id, m.suite_version, m.adapter_name, m.adapter_version,
                m.started_at, m.finished_at, m.status,
                mt.get("n", 0), mt.get("passed", 0), mt.get("pass_rate", 0.0),
                mt.get("error_count", 0), lat.get("mean_ms", 0.0), lat.get("p95_ms"),
                (mt.get("usage") or {}).get("cost_yuan", 0.0),
                json.dumps(mt, ensure_ascii=False),
            ),
        )
        rows = []
        for r in result.records:
            rows.append((
                m.run_id, r.case.id, int(r.verdict.passed), r.verdict.score,
                r.response.decision, int(r.response.blocked),
                round(r.response.latency_ms, 3), r.response.error,
                ",".join(r.case.tags),
                json.dumps(r.to_dict(), ensure_ascii=False),
            ))
        self.conn.executemany(
            """INSERT OR REPLACE INTO results
            (run_id, case_id, passed, score, decision, blocked, latency_ms, error, tags, record_json)
            VALUES (?,?,?,?,?,?,?,?,?,?)""",
            rows,
        )
        self.conn.commit()

    def register_suite(self, suite) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO suites (suite_id, version, path, n_cases, updated_at)
            VALUES (?,?,?,?,datetime('now'))""",
            (suite.id, suite.version, suite.source_path, len(suite.cases)),
        )
        self.conn.commit()

    # ---- 查询 ----
    def list_runs(self, suite_id: str | None = None, adapter: str | None = None,
                  limit: int = 50) -> list[dict[str, Any]]:
        sql = "SELECT * FROM runs WHERE 1=1"
        args: list[Any] = []
        if suite_id:
            sql += " AND suite_id = ?"
            args.append(suite_id)
        if adapter:
            sql += " AND adapter_name = ?"
            args.append(adapter)
        sql += " ORDER BY started_at DESC LIMIT ?"
        args.append(limit)
        cur = self.conn.execute(sql, args)
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def latest_per_adapter(self, suite_id: str) -> list[dict[str, Any]]:
        """同一套件下，每个 Agent 的最近一次运行——横向对比的标准口径。

        已标记 INVALID_CONFIG 的运行不参与对比（保留在库中供审计）。
        """
        cur = self.conn.execute(
            """SELECT r.* FROM runs r
            JOIN (SELECT adapter_name, MAX(started_at) AS mx FROM runs
                  WHERE suite_id = ? AND status <> 'INVALID_CONFIG'
                  GROUP BY adapter_name) t
              ON r.adapter_name = t.adapter_name AND r.started_at = t.mx
            WHERE r.suite_id = ? AND r.status <> 'INVALID_CONFIG'
            ORDER BY r.pass_rate DESC, r.mean_latency_ms ASC""",
            (suite_id, suite_id),
        )
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def failures(self, run_id: str) -> list[dict[str, Any]]:
        """取出失败样本，供数据飞轮回流到 data/curated/hard_cases。"""
        cur = self.conn.execute(
            "SELECT record_json FROM results WHERE run_id = ? AND passed = 0", (run_id,)
        )
        return [json.loads(row[0]) for row in cur.fetchall()]

    def trend(self, suite_id: str, adapter: str) -> list[dict[str, Any]]:
        cur = self.conn.execute(
            """SELECT started_at, pass_rate, mean_latency_ms, p95_latency_ms
            FROM runs WHERE suite_id = ? AND adapter_name = ?
            ORDER BY started_at ASC""",
            (suite_id, adapter),
        )
        return [
            {"started_at": r[0], "pass_rate": r[1], "mean_ms": r[2], "p95_ms": r[3]}
            for r in cur.fetchall()
        ]
