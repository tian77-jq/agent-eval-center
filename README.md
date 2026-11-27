# Agent 评测中心

四个业务 Agent 跑在同一套契约与同一套判据下。这个仓库是那套"共同底座"。

> 一句话定位：**先解决"能不能比"，再谈"谁更好"。**

## 为什么需要它

绝大多数 Agent 评测失效的地方不是算错，而是口径错：

| 常见做法 | 后果 | 这里的做法 |
|---|---|---|
| 把不同域的通过率加起来算总分 | 难度差被当成能力差 | 分区套件不合并分母，只并列 |
| 不适用的套件也跑一遍 | 低分被误读为能力缺失 | 适配器显式声明拒绝，并注明原因 |
| 12 例全过就写 100% | 真实水平可能是 76% | 报 Wilson 95% 区间 |
| 小样本也报 P95 | 95 分位≈最大值，噪声被当结论 | `n<200` 输出 `INSUFFICIENT_SAMPLE_FOR_P95` |

## 结构

```
core/       契约与执行内核
  contracts.py   Case / Response / Verdict / RunContext / Usage
  suite.py       加载 suite.json，支持声明式 checks 与 native_verdict
  runner.py      执行 + 域过滤（按适配器 domains 裁剪用例）
  report.py      归档与对比渲染
judges/     判分器（含本地小模型判官，可选）
rules/      规则型判据
adapters/   每个被测系统一个适配器（7 个已注册）
suites/     12 个套件，每个含 suite.json + 用例
api/        可选 HTTP 服务（FastAPI）
web/        只读看板（静态页）
cli.py      doctor / suites / adapters / run / failures / compare
```

## 契约

```python
Case      # 一条用例：输入、金标、meta（含 domain）
Response  # 被测系统输出：文本、结构化字段、耗时、usage
Verdict   # 判分结果：pass/fail + 检查项明细
```

适配器只负责把被测系统的输出**归一化**成 `Response`，判分逻辑不进入适配器。
这一条是整套东西能复用的原因：新增一个被测系统，只写一个适配器。

## 两种判分模式

- **声明式 checks**：在 `suite.json` 里写检查项，适合新套件。
- **native_verdict**：适配器直接调用被测项目自己的金标脚本，适合已有成熟判分的项目（如衡鉴）。
  好处是零漂移；代价是判分能力被项目实现绑住——这个权衡是刻意接受的。

## 运行

```bash
python cli.py doctor            # 环境自检
python cli.py suites            # 套件清单
python cli.py adapters          # 适配器清单与能力声明
python cli.py run --suite industrial_sales_core --adapter cement_sales
python cli.py compare --suite safety_guard
```

容器（核心仅依赖标准库，镜像不 pip install）：

```bash
docker compose build
docker compose run --rm verify        # 容器内自检
docker compose up -d api              # http://127.0.0.1:8770
```

## 最近一轮真实结果

共 426 条用例、401 条通过，覆盖 7 个适配器、12 个套件。节选：

| 套件 | 被测 | 用例 | 通过率 | Wilson 95% CI |
|---|---|---:|---:|---|
| industrial_sales_core | 砼智销 | 100 | 94.0% | [0.8752, 0.9722] |
| intent_clarify | 砼智销 | 100 | 96.0% | [0.9016, 0.9843] |
| intent_clarify | 衡鉴 | 12 | 100% | [0.7575, 1.0] |
| safety_guard | 砼智销 | 40 | 100% | [0.9124, 1.0] |
| safety_guard | 贺兰有灵 | 40 | 67.5% | [0.5202, 0.7992] |
| helan_e2e_40 | 贺兰有灵 | 40 | 97.5% | [0.8712, 0.9956] |
| finrisk_guard_16 | 衡鉴 | 16 | 100% | [0.8064, 1.0] |

**这些数字不是并列可比的能力排名。** 不同套件判据不同、不同域题面不同，
表里只做陈列；跨套件相减没有意义。

## 已知不足

- 适配器未上报 token 用量，`Usage` 字段恒为 0，成本维度目前不可用。
- 影子模式下无金标，因此"建议准确率"不可计算，页面显示为不可计算而非 0。
- 两个跨进程适配器依赖宿主项目自带的解释器，容器内默认不启用。

## 安全与数据

- 不含 `.env`、API Key、私钥、数据库文件；打包前做过自动扫描。
- 不含真实客户数据与用户对话。示例为脱敏或公开来源。
- 详见 `SECURITY.md`。

## 许可

MIT（见 `LICENSE`）。第三方依赖遵循各自许可。

## 作者

田德盛 · 计算机学院 · 智科 251 · GPA 3.72 / 4.0
GitHub [@tiandesheng475-OSS](https://github.com/tiandesheng475-OSS) ·
作品集 <https://tiandesheng475-OSS.github.io/portfolio/>
