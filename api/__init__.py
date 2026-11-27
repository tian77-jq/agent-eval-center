"""评测中心 HTTP API 层（FastAPI）。

只读端点直接读 `data/` `suites/` `runs/` `reports/` 的真实文件；
写端点只有一个：提交跑批作业，且必须命中白名单。
"""
