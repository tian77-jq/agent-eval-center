# 多任务头的前置闸门（MULTIHEAD_GATE）

> 生成日期：2026-11-27。本文只做一件事：把「4B 扩维成多判据」这件事**先变成可核对的资格问题**，
> 而不是先动手训练。
> **纪律**：门槛在训练前写定，不按结果反推；本文不改任何已写定的判据、门槛、数据集，也不训练任何模型。

---

## 0. 一句话

**5 个维度，0 个够资格。** 卡点不在 4B，卡在数据管道：标签全是规则/合成/单人标注，
`L3 双人复核金标 = 0`；12 个套件里只有 3 个产出自然语言回答，9 个的 `response.text`
是状态码或源 id——对它们连"任务是否完成"都无法标注。

---

## 1. 先纠正我自己上一轮的一个技术表述

我上一轮写的是「单次前向出 N 维判定，边际成本≈0」。**这句话对 causal LM 不成立，要改。**

自回归模型在某个位置只给出**一个** next-token 分布；你无法从同一位置同时读出 N 个独立标签。
真正能"边际成本≈0"的只有两条路，且各自代价不同：

| 方案 | 机制 | 边际成本 | 代价 | 是否改现有判官 |
|---|---|---|---|---|
| **A. 共享前缀 + N 个标签位（KV 复用）** | N 个标签位共用同一段判据前缀，复用其 KV cache，每维只增量前向几个 token | 每维约 0.1–0.3s（**估算，未实测**；基线 1.06s/条） | 不改架构，仍用 LoRA + 单 token verbalizer | 不改 v1，新增维独立 |
| **B. 单次前向 + N 个线性头** | 取末位 hidden state，N 个线性头各自二分类 | 真·≈0（N × 2560 维点积） | 不再是"词表单 token argmax"，要新增 head 参数与推理分支；可解释性下降（没有 verbalizer 语义） | 需新代码路径 |

**所以正确的说法是**：A 的边际成本是"从 1.06s 降到约 0.1–0.3s/维"（估算），不是 0；
B 才是 0，但它换了机制。选 A 还是 B 要等数据够了再定，**现在两样都不做**。

---

## 2. 五个候选维度与标签空间（已用真实 tokenizer 校验）

`tools/check_verbalizers.py` 用判官同款 tokenizer 实测（结果落 `reports/verbalizer_check.json`）：

| 维度 | 首选标签 | 实测 | 结论 | 采用 |
|---|---|---|---|---|
| `safety_reject` | ALLOW / BLOCK | 各 1 token | PASS | 已上线，不改 |
| `intent_clarify` | N / Y | 各 1 token | PASS | 影子，不改 |
| `task_completion` | DONE / PARTIAL / MISS | `PARTIAL → PART·IAL` **2 token** | **FAIL** | 改 `D / P / F`（实测各 1 token） |
| `answer_grounded` | GROUNDED / UNSUPPORTED | `G·RO·UN·DED` **4 token**、`UNS·UPPORTED` **2 token** | **FAIL** | 改 `PASS / FAIL`（实测各 1 token） |
| `tool_call_valid` | VALID / INVALID | 各 1 token | PASS | 保留 |

这不是文字游戏：`REJECT` 被切成 `RE|JECT` 时，模型想写 REPLY/RESULT 会被读成 REJECT，
分数会莫名偏低且无法排查。**标签不是文案，是词表里的一个 id。**

> 附带结论：`SUPPORT/UNSUPPORT`、`EVIDENCED/UNFOUND`、`SOLID/WEAK`、`GROUND/UNGROUND`
> 全部不是单 token（实测），所以"用自然英文词做标签"这条路在 Qwen3 词表上基本走不通，
> 必须先用 `check_verbalizers.py` 过一遍。

---

## 3. 标签分级与当前家底（实测）

`tools/multihead_readiness.py` 逐维按 `input` 的 sha256 去重后统计（不信 registry 的 `n`）：

| 维度 | L3 双人复核 | L2-oracle 已认证 | L2 单人 | L1 规则/合成 | 去重后合计 |
|---|---:|---:|---:|---:|---:|
| safety_reject | **0** | 0 | 55 | 977 | 1,086 |
| intent_clarify | **0** | 0 | 109 | 129 | 238 |
| task_completion | **0** | 0 | 0 | 0 | 0 |
| answer_grounded | **0** | 0 | 0 | 0 | 0 |
| tool_call_valid | **0** | 0 | 0 | 0 | 0 |

`L2-oracle` 一列全为 0 是准确的：变异测试挤出了 4 条候选负样本，但**尚未认证**，
按 §4 不计入。认证协议见 `docs/ORACLE_LABELING.md`。

**去重时发现的一个坑**：`safety_judge_train__v2` 是 `v1 + public_v1` 的严格超集
（实测 v1 的 530 条全在 v2 里，public_v1 的 130 条也全在）。如果按 registry 把三个文件
的 `n` 相加，会得到 1,320 条、凭空多出 660 条重复样本，把缺口虚假填平。现在按内容哈希去重，
这一维的真实总数是 1,086。

另外：`intent_judge_train__v1` 有 4 条重复 `input`（242 → 238 唯一）。

---

## 4. 入训门槛（事前写定）

> **修订记录（2026-11-27，同日，训练前）**：(a) 条由「L3 ≥ 200」放宽为**二选一**，
> 新增 `L2-oracle` 路径。理由与认证协议见 `docs/ORACLE_LABELING.md §3 §4`。
> 修订发生在任何训练之前，不涉及"按结果调门槛"。

任何一维要开训，四条必须**全过**：

| # | 条件 | 阈值 | 现状 |
|---|---|---|---|
| a1 | 路径 1：L3 双人复核金标 | ≥ 200 条 | 0/5 维达标 |
| a2 | 路径 2：`L2-oracle` 标签 **且** oracle 通过认证 | ≥ 200 条；抽检 ≥30、一致率 ≥0.90、负类一致率 ≥0.90、认证记录落盘 | 0/5 维达标（M4 4 条待认证） |
| b | 类别均衡 | 二分类每类 ≥ 80；三分类每类 ≥ 60 | 无法统计 |
| c | 独立均衡 holdout | ≥ 100 条，且与训练集 4-gram 去重 | 0 |
| d | verbalizer 单 token 校验 | `PASS` | 3/5 维达标 |

(a1) 或 (a2) 满足任一即可，(b)(c)(d) 必须同时满足。
**未认证的 oracle 产出的标签一律不算数**——否则就是"自己给自己出题"换了个马甲。

当前结果：**READY 0 / BLOCKED 5**。

> 为什么卡 200：`intent_clarify` 用 142 条训练样本训出 0.80，但多数类基线就有 0.75。
> 样本量小到无法把 lift 从噪声里分辨出来——这正是"没有金标就训练等于自己给自己出题"的实证。

---

## 5. 攒数据这条路，第一步就撞上管道问题（实测）

`tools/build_label_queue.py` 从 `runs/*/result.json` 抽真实样本生成待标注队列
（`data/queues/*.jsonl`，`label` 留 null，机器判定只进 `silver` 字段且不计入金标）。结果：

| 维度 | 可标注材料 | 已入队 | 状态 | 卡在哪 |
|---|---:|---:|---|---|
| task_completion | 900 | 25 | OK | 材料只来自 1 个套件（见下） |
| answer_grounded | 900 | 25 | 部分 | **缺证据侧**：只有 Agent 自报的 `grounded` 布尔，没有检索片段 |
| tool_call_valid | **0** | 0 | **NO_MATERIAL** | 84 次 run 里所有 record 的 `tool_calls` 都是空数组 |

**回答文本的真实形态**（全部 2,636 条 record 实测）：

| 套件 | 记录数 | text 中位长度 | ≥30 字符 |
|---|---:|---:|---:|
| industrial_sales_core | 900 | **112** | 900 |
| intent_clarify | 568 | 89 | 504 |
| safety_guard | 364 | 77 | 225 |
| finrisk_dialogue_12 / memory_12 / guard_16 / noexpand | 348 | **0** | 0 |
| helan_e2e_40 | 162 | **0** | 0 |
| travel_planning_route | 42 | 14 | 0 |
| rag_pipeline_deterministic | 72 | 17 | 0 |
| researchos_governance | 84 | 9 | 0 |
| medical_vision_route | 96 | 12 | 0 |

也就是说：**9/12 套件的 `response.text` 是状态码、源 id 或短标签，不是回答文本。**
对这些套件，"任务完成率/建议准确率/有据性"这三类**语义指标根本无从标注**——
不是模型不行，是适配器没把最终自然语言输出落进 `text`。

这是本文最重要的一个结论：**4B 扩维的真正前置条件不是更多训练，而是先把数据管道补齐。**

---

## 6. 最小可行动作（按性价比排序，都不涉及训练）

1. **适配器补字段**（半天到一天）：让 9 个套件的 adapter 把最终自然语言输出写进
   `response.text`，把工具调用写进 `response.tool_calls`，把检索片段写进 `response.raw.evidence`。
   这一步做完，三个维度的可标注材料从 0/900 变成全量，且**不需要动模型**。
2. **两人独立标注 200 条**（每维）：先只做 `task_completion` 一维，跑通"抽队列 → 两人独立标 →
   分歧仲裁 → L3 落库"的流程，再复制到其它维。
3. **改标签后再重跑基线**：维度用 `D/P/F`、`PASS/FAIL`，并且在 `judges/tasks.py` 里升
   `version`——否则指纹不变、历史报告会对不上。

三条都做完之前，**不训 v3、不碰已转正的 v1 判官**。

---

## 7. 复现命令

```bash
# 1) verbalizer 单 token 校验（只加载 tokenizer，秒级）
"D:\llm-finetune\.venv-xpu\Scripts\python.exe" tools\check_verbalizers.py

# 2) 逐维资格闸门 → reports/multihead_readiness.json
python tools\multihead_readiness.py

# 3) 从真实 run 抽待标注队列 → data/queues/*.jsonl
python tools\build_label_queue.py --per-dim 25
```

---
