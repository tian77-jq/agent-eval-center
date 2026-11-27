# Agent 评测与数据中心 —— 评测中心镜像
#
# 设计取舍（如实）：
#   1. 评测中心 core / suites / adapters / rules / cli 全部**仅依赖 Python 标准库**，
#      所以默认镜像不 pip install 任何东西 —— 镜像小、构建快、无供应链面。
#   2. HTTP API（api/，FastAPI）需要 fastapi + uvicorn。用 build arg 控制：
#        docker build -t agent-eval-center:api --build-arg WITH_API=1 .
#      默认（WITH_API=0）镜像里没有 fastapi，`cli.py serve` 会明确提示缺依赖。
#   3. 本地 4B 判官（judges/local_qwen.py）需要 torch + peft + Intel XPU，
#      **不在本镜像范围内**：`cli.py center evaluate --policy local` 与 `cli.py judge`
#      请在宿主 XPU 环境运行。本镜像覆盖：doctor / data / run / suites / adapters /
#      看板数据构建 / 影子模式非侵入验证 / HTTP API，以及不依赖 torch 的能力套件。
#   4. 非 root 运行；只读代码 + 可写 runs/reports 卷。
FROM python:3.12-slim

ARG WITH_API=0

LABEL org.opencontainers.image.title="agent-eval-center" \
      org.opencontainers.image.description="Agent 评测与数据中心 · 评测中心（stdlib 核心 + 可选 API）" \
      org.opencontainers.image.version="1.1.0"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    CENTER_ROOT=/app

WORKDIR /app

# 先只拷代码（stdlib-only，无需依赖安装）；数据与产物用卷挂载，保证镜像不含个人数据。
COPY cli.py ./
COPY core/ ./core/
COPY judges/ ./judges/
COPY rules/ ./rules/
COPY tools/ ./tools/
COPY adapters/ ./adapters/
COPY suites/ ./suites/
COPY data/ ./data/
COPY web/ ./web/
COPY docs/ ./docs/
COPY api/ ./api/
COPY requirements-api.txt ./
COPY README.md ./

# 仅在 WITH_API=1 时安装 API 依赖；默认镜像保持零第三方依赖。
RUN if [ "$WITH_API" = "1" ]; then \
        python -m pip install --no-cache-dir --disable-pip-version-check \
            -r requirements-api.txt; \
    else \
        echo "WITH_API=0：不安装 fastapi/uvicorn，cli.py serve 将不可用（其余功能不受影响）"; \
    fi

# 非 root：指定固定 uid，便于宿主卷权限对齐
RUN useradd --create-home --uid 10001 eval && \
    mkdir -p /app/runs /app/reports /app/data /app/out && \
    chown -R eval:eval /app
USER eval

# 健康检查：只读自检，不写任何文件
HEALTHCHECK --interval=30s --timeout=20s --start-period=10s --retries=3 \
    CMD ["python", "cli.py", "doctor"]

ENTRYPOINT ["python", "cli.py"]
CMD ["--help"]
