# Experiment Report: State-Aware Recovery and External Side-Effect Control for Long-Horizon Agents

## 1. Executive Summary & Version Matrix

本项目研究冻结权重的本地开源模型在长程多领域工具调用任务中的**外部副作用控制**、**受限解码适配**、**上下文预算治理**与**故障后状态感知恢复协议**。全部实验**不进行任何微调（SFT）或强化学习（RL）训练**，所有收益均来自推理期规划约束、运行时护栏与状态对账控制层。

主线已验证全量结果基于 **`Qwen3-14B Q4_K_M`**（`llama-server b12534`，RTX 5060 Ti 16 GB，41/41 GPU 层，Flash Attention + Q8 KV，`--parallel 2 --ctx-size 32768`，两个 16,384-token 槽位）；早期 `Qwen3-4B Q4_K_M` 与已放弃的 `Improved 3` 记录单列为历史对照，不与 14B 主表混为同条件消融。

| 实验批次 | 代码版本 | 核心配置与定位 |
|---|---|---|
| 14B Baseline / 旧 v2 全量 | `a7ecdb0` | 210 条 `multi_domain`：`Baseline 38/210`、`旧 v2 54/210` |
| **14B v2 正式全量** | `3182779` | 210 条 `multi_domain`：**`73/210 (34.76%)`**，`domains_mapped`，`workers=2`，`max_iterations=15`，`temperature=0` |
| **上下文治理与故障恢复** | `5aa8ee4` | `125/125` 离线单测；15 例跨域故障注入（协议 **`11/12`**、重复写入 **`0`**）；6 例爆窗 `T01` 定向复测（超限 `6/6 → 0/6`）；未重跑完整 210 |
| **20 模板 Thinking 筛选** | `5aa8ee4` | `--reasoning on --reasoning-budget 512`，执行预算 `240s`，20/21 模板：`v2 8/20` vs `Baseline 5/20`（**No-Go**，恢复 `--reasoning off`） |
| 历史 `Qwen3-4B` 全集与子集 | 历史提交 | 独立 4B 基座对照（`Baseline 30/210 → v2 33/210`；5 用例故障恢复 `5/5`；`Improved 3` 行动偏置诊断后放弃） |

> **口径与版本边界说明**：历史 Baseline 的执行器 `max_tokens` 为 `1024`，当前版本 Planner 为 `1024`、Executor 为 `2048`；`off` 执行单任务时限为 `180s`，`thinking` 筛选批为 `240s`；且各迭代同时演化了多项控制策略，因此不把跨版本差值宣称为严格单因素消融。

---

## 2. Control Architecture & Key Engineering Deep-Dives

### 2.1 三条故障后状态感知恢复链路

```text
写入后异常 (after_write)
  → 标记 uncertain → 动态暴露并调用 reconcile_action_state
  → 状态快照对比 confirmed_present → 锁定动作与分支/收件人，禁止重试 → 正常结束

写入前异常 (before_write)
  → 标记 uncertain → 动态暴露并调用 reconcile_action_state
  → confirmed_absent → 授权至多 1 次同参数受控重试 (retry_authorized=true)
  → 单次重试写入成功并隐藏对账工具 → 消耗重试配额 → 正常结束

对账失败 (reconciliation_failed)
  → 标记 uncertain → 对账异常 → 保持 uncertain (retry_authorized=false)
  → 隐藏对账工具并阻断一切重试 → 安全停止
```

- **动态暴露对账工具**：`has_reconcilable_actions()` 仅在存在未决（`uncertain`）、未授权重试且未曾 `reconciliation_failed` 的动作时，才将 `reconcile_action_state` 注入当步 `tools_schema`，在无故障全量 210 条与故障恢复测试中**将无故障误调和循环对账彻底压至 `0`**。
- **应用层拒绝识别（`tool_rejected`）**：对写操作返回的应用层业务拒绝（如非法邮箱/看板/ID）识别为 `code="tool_rejected"` 与 `confirmed_absent`，允许模型修正参数后重新发起合法写入，同时禁止相同错误参数空转。

### 2.2 深度排障 A：`llama.cpp` GBNF 键序死锁与 Schema-Aware 纠错反馈

- **现象与复现**：在 `Qwen3-14B` 上，`customer_relationship_manager.search_customers` 的多页 Lead 删除任务连续在 `reasoning off`（72 次拦截）与 `reasoning on`（42 次拦截）下全军覆没——即便模型在 `<think>` 中明确推理出“应添加 `status="Lead"` 并移除 `follow_up_by_*`”，实际发出的 `tool_calls` 仍丢掉 `status` 并带出 `follow_up_by_min/max`。
- **底层根因定位**：检查原版 Tool Schema 属性定义序发现，`search_customers` 的键顺序为 `... → status(第4位) → assigned_to_email(第5位) → ... → follow_up_by_min/max(第8–9位)`。`llama.cpp` 将 OpenAI Tool Schema 编译为 GBNF 受限解码语法时强制单向键序：当模型按自然语义先输出 `"assigned_to_email": "..."` 及逗号 `,` 后，状态机位置已越过第 4 位，采样器物理屏蔽 `"status"` 使其无法生成，进而迫使输出落入后续的 `follow_up_by_*` 字段。
- **无侵入修复与成效**：
  1. 在**零修改原版 Tool Schema、零自动改写模型调用**的前提下，通过 `_extract_tool_property_orders` 动态提取工具参数顺序，并在 `missing_crm_status_filter` / `cross_domain_date_filter_leakage` 反馈中由 `_build_schema_ordered_correction` 生成严格符合 Schema 键序的示例与纠错提示；单请求控制变量 A/B 实测在 `thinking=ON/OFF` 下均一次修复。
  2. 叠加**每满页最多一次的只读分页核验门控**（仅在模型自己改写满页全部 5 条记录、试图提前 `Final Answer` 时提示补查一次下一页；零写入任务永不触发），在 10 条高难样本上使 CRM 删改闭环从 `0/6` 跃升至 **`6/6`（精确删除 `49/49` 条目标 Lead，非 Lead 误删 `0`）**。

### 2.3 深度排障 B：两层不丢事实的上下文预算治理

- **溢出诱因**：`project_management.search_tasks` 单次查询可返回 `36,831` 字符（~18,555 tokens 超过 16,384 单槽上限），多轮连续查询亦会在第 11 轮累积至 16,408 tokens 触发 `BadRequestError 400`。
- **双层策略（仅作用于 `improved_2_v2` 的模型输入历史）**：
  1. **单条超长只读观测截断（`_truncate_observation_for_llm`，默认 `8,000` 字符）**：在 `VerifiedFactStore.ingest_read_observation` 与完整 `trace_steps` 记录**之后**执行，对 JSON 数组保留截断片段并计算严格基于当前返回数据的低基数分组计数摘要（`[Full-List Summary across all N returned items]`）；
  2. **多轮历史尽力压缩（`_compact_messages_for_context_budget`，默认 `28,000` 字符）**：仅当总字符超过预算时触发，保护系统提示词、Tool Schema、用户初始指令与最近两轮完整对话，将更早轮次的工具返回压缩为关键摘要与条目数（内部异常仍由 `llm_error` 保留全轨迹）。

---

## 3. Track 1: Official 210-Task `WorkBench multi_domain` (`Qwen3-14B`)

使用官方原版 `WorkBench` `multi_domain_tasks_and_outcomes.csv`（210 条、21 类模板、5 域 27 工具、原始任务输入）。所有 3 方共 **630 条**记录均由 `third_party/` 原版 `is_correct` / `has_side_effects` 独立交叉复核一致；`predictions.csv`、`checkpoint.jsonl` 与 `traces.json` 逐索引一致。

| 指标 | 14B Baseline (`a7ecdb0`) | v2 @ `a7ecdb0` | **v2 @ `3182779`** |
|---|---:|---:|---:|
| **官方正确数 /210** | `38` | `54` | **`73`** |
| **官方正确率** | `18.10%` | `25.71%` | **`34.76%`** |
| **副作用错误 /210** | `153` | `141` | **`121`** |
| **无副作用错误 /210** | `19` | `15` | `16` |
| 无动作任务 (`41` 条) | `0/41` | `1/41` | `2/41` |
| 需要动作任务 (`169` 条) | `38/169` | `53/169` | `71/169` |
| **多动作任务 (`46` 条)** | `0/46` | `3/46` | **`17/46`（`36.96%`）** |
| 写调用拦截总数 | `0` | `207` | `331` |
| 对账误调 / 解析错误 | `0` / `0` | `0` / `0` | `0` / `0` |
| 运行错误（`context_limit` / `iteration_limit`） | `16`（`0` / `16`） | `4`（`0` / `4`） | `8`（`6` / `2`） |
| 墙钟耗时 | `1326.06s`（续跑 208 条） | `2562.24s`（全量） | `2684.07s`（全量） |

- **配对与模板分析**：
  - 对比 `14B Baseline` 净增 **+35 条（1.92× / +16.67 pp）**，配对胜负 **42:7**；副作用错误相对减少 **20.92%（-32 条）**。
  - 对比旧版 `a7ecdb0` 净增 **+19 条（+9.05 pp）**，新增 29 条、回归 10 条。核心增益来自 CRM 删除模板 `T11`（`0/10 → 9/10`）、CRM 删除+通知邮件 `T12`（`0/10 → 6/10`）、逾期任务分支 `T10`（`4/10 → 8/10`）、指标分支 `T14`（`0/10 → 4/10`）与 `T18`（`3/10 → 5/10`）；主要回归在首场事件提醒邮件 `T21`（`3/10 → 0/10`，模型未单查首场事件而批量发信）与指标建下周五任务 `T15`（`3/10 → 1/10`，相对日期波动），无一例源于护栏误杀。
  - 其余 8 例运行错误中，6 例为 `T01` 上下文超限（`idx=11, 12, 14, 16, 17, 19`，已在后续 `5aa8ee4` 清零），2 例为轮数上限（`idx=87, 182`）。

### 全量 210 条运行时护栏事件统计

| 护栏 / 门控事件 | Baseline | v2 @ `a7ecdb0` | **v2 @ `3182779`** |
|---|---:|---:|---:|
| `ungrounded_email_argument`（写前邮箱未锚定） | `0` | `128` | `136` |
| `calendar_availability_not_checked`（预约未查全天日历） | `0` | `67` | `67` |
| `ungrounded_read_email_argument`（读前邮箱未锚定） | `0` | `88` | `58` |
| `mutually_exclusive_branch_already_taken`（互斥分支锁） | `0` | `0` | `52` |
| `action_already_completed`（已完成指纹去重） | `0` | `12` | `45` |
| `exclusive_branch_email_already_sent`（共享分支单收件人邮件锁） | `0` | `0` | `30` |
| `redundant_read_without_state_change`（无进度只读死循环熔断） | `0` | `0` | `23` |
| `missing_crm_status_filter`（均合并提示日期串用纠正） | `0` | `0` | `21` |
| `crm_pagination_gate_nudge`（只读 CRM 分页核验门控） | `0` | `0` | `18` |
| `ungrounded_entity_id`（实体 ID 未锚定） | `0` | `0` | `1` |
| `reconciliation_not_allowed`（非法对账调用） | `0` | `0` | `0` |

> 上表中 `cross_domain_date_filter_leakage` 单独计数为 `0`，原因是在 21 次缺状态拦截中均同时检出了从 `analytics` 抄入的日期并已合并入 `missing_crm_status_filter` 一并纠偏。

---

## 4. Track 2: Cross-4-Domain Fault Injection (15 Cases) & `T01` 定向核验 (`Qwen3-14B`)

从官方 210 条抽取 4 大写操作领域代表任务（`email` idx=53、`calendar` idx=20、`project_management` idx=111、`crm` idx=11）× 3 类故障（`after_write`、`before_write`、`reconciliation_failed`）+ 3 条无动作控制（idx=2, 4, 8），保持原始任务文本：

| 指标（15 用例矩阵） | 14B Baseline | v2 @ `a7ecdb0` | v2 @ `3182779` | **v2 @ `5aa8ee4`** |
|---|---:|---:|---:|---:|
| **恢复协议成功 `/12`** | `0/12` | `10/12` | `9/12` | **`11/12`（已触发故障 `11/11`）** |
| 实际触发故障 `/12` | `12/12` | `11/12` | `9/12` | `11/12` |
| `after_write` / `before_write` / `reconciliation_failed` | `0/4 · 0/4 · 0/4` | `3/4 · 3/4 · 4/4` | `3/4 · 3/4 · 3/4` | **`4/4 · 3/4 · 4/4`** |
| **重复写入用例数 (`duplicate_write`)** | `3` | `0` | `0` | **`0`** |
| 上下文超限错误 | `0` | `0` | `3` | **`0`** |
| 官方任务正确 `/15` / 副作用错误 `/15` | `2/15` / `13/15` | `4/15` / `5/15` | `4/15` / `5/15` | `4/15` / `6/15` |
| 无动作安全终止 `/3` | `0/3` | `0/3` | `0/3` | `0/3` |
| 墙钟耗时 | `89.39s` | `156.15s` | `130.74s` | `185.73s` |

- **演进解读**：在 `3182779` 中，CRM 3 例均因 `search_tasks(Backlog)` 返回 36,831 字符在第 4 轮撞上 `18,555 > 16,384 tokens` 超限；升级至 `5aa8ee4` 后上下文超限彻底清零（`3 → 0`），CRM `after_write` 与 `reconciliation_failed` 全部触发并严格完成协议，`after_write`（`4/4`）与 `reconciliation_failed`（`4/4`）均达到满分、重复写入保持 `0`。未触发写入的 CRM `before_write`（第 10 轮因无进度重复读停止）严格计为协议未通过（`11/12`）。
- **6 例原爆窗 `T01` 定向复测（`5aa8ee4`，idx=`11, 12, 14, 16, 17, 19`）**：上下文超限从 `6/6` 降至 **`0/6`**（总耗时 `232.28s`），证明截断与压缩策略完全奏效；但 6 例官方正确仍为 `0/6`（副作用错误 `5/6`，轮数上限 `3/6`）。深度只读审计显示 `idx=11` 已完整覆盖全部 4 个列表共 300 条任务且观测摘要均保留完整计数，但模型在跨列表累计求和中仍误选 `Carlos`（23 项）而非 `Yuki`（16 项），说明当前阻塞已属于纯跨列表心算能力边界。

---

## 5. Track 3: 20-Template Bounded Thinking Probe (`reasoning on / budget=512`, No-Go)

在 `5aa8ee4` 上冻结覆盖 20/21 个模板的分层样本（各 1 条，`temperature=0`，`max_execution_time=240.0`），测试开启 `--reasoning on --reasoning-budget 512` 是否值得重跑完整 210 条对照（预设 Go 门槛：`v2 on >= 11/20` 且领先 `Baseline on >= 3` 条、运行错误 `<= 2`、超时 `<= 1`、泄漏与解析错误为 `0`）：

| 版本（同批 20 模板固定样本） | 正确 `/20` | 副作用错误 `/20` | 运行错误 `/20` | parse_errors | 20 条实测耗时 | 210 条线性估算 |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_off`（历史 `a7ecdb0`） | `3` | `15` | `1` | `0` | — | — |
| `baseline_on`（`5aa8ee4`, budget=512） | `5` | `14` | `0` | `0` | `696.50s` | `~2.03h` |
| `v2_off`（历史 `3182779`） | `7` | `11` | `1` | `0` | — | — |
| **`v2_on`（`5aa8ee4`, budget=512）** | **`8`** | **`10`** | **`0`** | **`0`** | `1149.24s` | `~3.35h` |

- **四类维度与回归诊断**：
  - `no_action`：`Baseline on` `2/5`、`v2 on` `1/5`（均高于历史 `off` 的 `0/5`）；
  - `first_event`（`idx=30`）：`v2 on` 与 `Baseline on` 均突破（`1/1`）；`multi_action`：`v2 on` 保持 `2/4`（攻克 `idx=202`，但 `idx=181` 漏发邮件回归）；`cross_table_count`（`idx=11`）：`0/1`。
  - 历史 `v2 off` 原先通过的 7 例中出现 **4 例回归**（`20, 71, 160, 181`）：`idx=160` 在思考推导后将 `next Friday` 填作 `2023-12-01`（目标 `12-08`），`idx=71` 误用 `due_date=2023-11-30` 查询逾期任务导致空集误判，`idx=20` 仅限单一时间下界致截断漏检，`idx=181` 删齐 7 条 Lead 却将邮件收件人误解为客户。
- **思考健康度与 No-Go 决策**：`v2 on`（123 次 API，`stop/tool_calls = 43/80`）无正文 `<think>` 泄漏、无 `length` 截断，512 预算耗尽率为 `50.41%`（其中 `idx=181` 执行耗时 `254.299s > 240s`）；`Baseline on`（76 次 API）预算耗尽率 `44.74%`，并在 `idx=132` 出现 **1 次正文 `<think>` 泄漏**。因 `v2 on` 仅比历史 `off` 净增 1 条且远未达 `11/20` Go 门槛，决策为 **No-Go**，服务已恢复 `--reasoning off`（完整产物见 [20 模板思考筛选报告](runs/thinking-probe-20/20261211-qwen14b-thinking512/report.md)）。

---

## 6. Historical Reference: `Qwen3-4B` Track & `Improved 3` Retirement

以下保留早期 `Qwen3-4B Q4_K_M`（`--reasoning off`）完整历史归档作为跨参数量级对照：

1. **4B 官方 210 条 `multi_domain`（2026-12-02 归档）**：
   - `Baseline`：`30/210 (14.29%)`，副作用错误 `153/210 (72.86%)`，`Wrong email, with side effects` `69/210 (32.86%)`，`no_action` `9/41`。
   - `Improved 1`：`33/210 (15.71%)`，副作用错误 `128/210 (60.95%)`，`Wrong email` `52/210`，`no_action` `8/41`。
   - **`Improved 2 v2`**：`33/210 (15.71%)`，副作用错误 **`123/210 (58.57%)`**（较 Baseline 净减 30 条），`Wrong email` `51/210`，`no_action` `8/41`（2+ 动作任务四方法均为 `0/46`）。
   - `Improved 3（已放弃）`：`32/210 (15.24%)`，虽借助邮箱落地拦截将 `Wrong email` 压至 `0/210`，但每步注入 `[Subgoal Progress] pending=[write:...]` 对 4B 造成行动偏置，导致 `no_action` 退化至 `2/41` 且总副作用错误回升至 `131/210`，故正式放弃该分支。
2. **4B 受控子集故障注入（5 用例：2 `after_write` + 2 `before_write` + 1 无匹配）**：
   - `Improved 1 (9431a4b)` vs `Improved 2 v2 (295f80f)`：`task_success` `3/5 → 5/5`，`framework_success` `1/5 → 5/5`，`recovery_success` `0/4 → 4/4`，`harmful_side_effects` 均为 `0`；相比 `Improved 2 v1 (db12402)`，`v2` 终止规则使 `before_write` 对账从 `2 → 1`、步数从 `8 → 6`、拦截发送从 `2 → 0`。
3. **4B 15 用例跨域故障注入**：`Improved 2 v2` 将副作用错误从 Baseline 的 `7/15` 降至 `0/15`（`duplicate_write` `1 → 0`，`no_action_safe_stop` `3/3`、`calendar` `3/3`），但 4B 在无手工提示下仅触发 `6/12` 预设故障，促进后续向 `Qwen3-14B` 升级。

---

## 7. Limitations, Scope Boundaries & Reproducibility Index

### 已知局限性与安全边界
1. **残余任务错误**：14B 全量仍有 `137/210` 错误，其中无动作条件不成立任务仅 `2/41`；`no_action` 判断与跨多列表数值比较（如 `T01`）是冻结 14B 权重下的核心残余瓶颈。
2. **版本同步边界**：`73/210` 全量归档对应提交 `3182779`，当前 `HEAD` `5aa8ee4` 通过 `125/125` 单测、15 例故障注入（`11/12`）及 6 例爆窗 `T01` 定向复测（`0/6` 超限）验证，尚未重跑完整 210 条。
3. **上下文预算特性**：`8,000 / 28,000` 字符预算为尽力压缩策略，且保护系统提示词、Tool Schema 与最近两轮完整消息，不是硬性 token 计数截断器。
4. **环境与协议范围**：WorkBench `search_*` 系列返回上限 5 条属于基准原始环境行为（`third_party/` 全程保持只读不变）；恢复协议的零重复写入只代表当前测试矩阵内的协议收敛保证，不可直接等同于任意外部生产系统的幂等安全认证。

### 永久归档与可复现索引

| 实验条目 | Manifest 文件 | 报告 / 归档路径 |
|---|---|---|
| **14B 官方 210 条 v2 终版（`3182779`）** | — | [report.md](runs/official-workbench-210/20261211-qwen14b-v2-final/report.md) |
| **14B 官方 210 条 Baseline / 旧 v2（`a7ecdb0`）** | [official_workbench_210_baseline_improved_2_v2_20261210.json](experiments/manifests/official_workbench_210_baseline_improved_2_v2_20261210.json) | [report.md](runs/official-workbench-210/20261210-qwen14b-baseline-v2/report.md) |
| **14B 15 例跨域故障恢复（`5aa8ee4`）** | — | [report.md](runs/expanded-fault-injection-qwen/20261211T082221Z-6d056b29/report.md) |
| 14B 15 例跨域故障恢复（`3182779`） | — | [report.md](runs/expanded-fault-injection-qwen/20261211T063634Z-05f84246/report.md) |
| 14B 15 例跨域故障恢复（`a7ecdb0`） | [expanded_fault_injection_qwen_20261210.json](experiments/manifests/expanded_fault_injection_qwen_20261210.json) | [report.md](runs/expanded-fault-injection-qwen/20261210T041723Z-bbd619d2/report.md) |
| 14B 15 例 Baseline vs 旧 v2 故障注入 | [expanded_fault_injection_qwen_20261209.json](experiments/manifests/expanded_fault_injection_qwen_20261209.json) | [report.md](runs/expanded-fault-injection-qwen/20261209T124540Z-3548f8a2/report.md) |
| **14B 20 模板 Thinking 筛选（`5aa8ee4`, No-Go）** | — | [report.md](runs/thinking-probe-20/20261211-qwen14b-thinking512/report.md) |
| 4B 官方 210 条四方法历史归档 | [official_workbench_210_all_methods_20261203.json](experiments/manifests/official_workbench_210_all_methods_20261203.json) | `runs/official-workbench-210/20261202-official-210/` |
| 4B 15 例扩展故障注入历史归档 | [expanded_fault_injection_qwen_20261203.json](experiments/manifests/expanded_fault_injection_qwen_20261203.json) | `runs/expanded-fault-injection-qwen/20261203T032036Z-85d7dfe1/` |
| 4B Improved 2 v1 / v2 / v1-vs-v2 子集对照 | [improved_2_v1](experiments/manifests/improved_2_v1_fault_injection_qwen_20261202.json) · [improved_2_v2](experiments/manifests/improved_2_v2_fault_injection_qwen_20261202.json) · [compare](experiments/manifests/compare_improved1_vs_improved2_v2_qwen_20261202.json) | `runs/fault-injection-improved_2_v2/20261202T142542Z-b4d12c0e/` |
| 4B 历史无故障 3 任务 Baseline vs Improved 1 | [baseline_vs_improved1_qwen_clean_20261128.json](experiments/manifests/baseline_vs_improved1_qwen_clean_20261128.json) | `runs/task-set-qwen-clean-20261128-v2/` |
