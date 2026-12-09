# Experiment Report: State-Aware Recovery and External Side-Effect Control for Long-Horizon Agents

## 1. Executive Summary

本项目研究本地小模型（`Qwen3-4B Q4_K_M`）在长程工具调用任务中的**外部副作用控制**与**故障后状态感知恢复**。所有方法均为推理期控制器与执行护栏设计，**不进行任何参数微调（SFT）或强化学习（RL）训练**。

> Improved 2 v2 does not materially raise raw accuracy on the local 4B model, but it substantially reduces harmful side effects and enables state-aware recovery under uncertain external actions. This converts failures that previously became blocked or unsafe outcomes into verified completion or safe termination.

核心实证结论：
1. **官方 210 条 `WorkBench multi_domain` 全集（标准输入、官方评分器交叉核验）**：有副作用错误率从 Baseline 的 **`72.86%`（`153/210`）** 降至 Improved 1 的 **`60.95%`（`128/210`）** 与 Improved 2 v2 的 **`58.57%`（`123/210`）**（净减少 30 例有副作用错误），同时 Official Accuracy 从 `14.29%`（`30/210`）提升至 **`15.71%`（`33/210`）**。
2. **受控故障注入子集对照（5 用例：2 `after_write` + 2 `before_write` + 1 无匹配）**：在完全相同条件下，Improved 2 v2 将任务成功率从 Improved 1 的 `3/5` 提升至 **`5/5`**、框架成功率从 `1/5` 提升至 **`5/5`**、故障恢复率从 `0/4` 提升至 **`4/4`**，有害副作用保持 **`0`**；相比 Improved 2 v1，v2 终止规则消除了 `before_write` 中的重复对账（`2 → 1`）与成功后冗余发送（被拦截 `1 → 0`，步数 `8 → 6`）。
3. **扩展多领域故障注入恢复（15 用例 × 3 方法，覆盖 `email` / `calendar` / `project_management` / `crm` + 无动作控制组）**：官方有副作用错误从 Baseline 的 **`7/15`** 降至 Improved 1 的 **`2/15`** 与 Improved 2 v2 的 **`0/15`**；Baseline 在 `calendar after_write` 上产生真实重复日程写入（`duplicate_write=1`），而 Improved 2 v2 在 `calendar.create_event` 上跑通 `after_write` / `before_write` / `reconciliation_failed` **3/3 完整恢复**，无动作安全终止达 **`3/3`**。

---

## 2. Problem Formulation & System Architecture

### 2.1 长程副作用任务的典型失败模式
当 Agent 调用具有外部副作用的工具（发邮件、创建日程、创建任务、增删改 CRM 记录）时，常见三类高风险失败：
1. **未核查事实即盲目写入**：在未查询日历/邮件/CRM 或条件不成立时直接触发外部副作用；
2. **发送/写入后重复执行**：模型未感知动作已完成或重试冲动导致重复副作用；
3. **写操作异常后的结果不确定（Uncertain Side Effect）**：
   - `after_write`（写入成功但响应丢失）：盲目重试会造成重复副作用；保守不重试又无法确认任务是否完成；
   - `before_write`（写入前传输失败）：保守不重试会导致任务静默失败；
   - `reconciliation_failed`（状态查询本身不可用）：必须保持 `uncertain` 并阻断重试，避免在盲视状态下制造重复写入。

### 2.2 三层方法设计

| 层级 | 方法 | 规划层 | 执行护栏 | 故障恢复与状态对账 |
|---|---|---|---|---|
| L0 | **Baseline** | 无 | 无 | 无（异常后自由决策，易盲目重发） |
| L1 | **Improved 1** | 无工具结构化 JSON Planner | `TaskMemory` + 只读前置护栏 + 参数/完整性检查 + SHA-256 指纹去重 | 无（写异常后保守阻断，禁止重试） |
| L2 | **Improved 2 v1** | 同 Improved 1 | 同 Improved 1 + 写前环境快照 + 授权单次重试 | `StateReconciler`（4 态分类）+ `RecoveryManager` + `reconcile_*` 工具 |
| L2+ | **Improved 2 v2（推荐）** | 同 Improved 1 | 同 Improved 2 v1 | Improved 2 v1 + 两条显式恢复终止 Prompt 规则 |

### 2.3 三条核心恢复链路

```text
写入后异常 (after_write)
  → 标记 uncertain → 调用 reconcile_* 对比写前/写后状态快照
  → confirmed_present → 标记已确认，禁止重试 → 正常结束
```

```text
写入前异常 (before_write)
  → 标记 uncertain → 调用 reconcile_* 对比写前/写后状态快照
  → confirmed_absent → 授权至多一次受控重试 (retry_authorized=true)
  → 单次重试写入成功 → 消耗重试配额并封锁后续重复写 → 正常结束
```

```text
对账失败 (reconciliation_failed)
  → 标记 uncertain → 调用 reconcile_* 查询环境状态失败
  → 保持 uncertain (side_effect_status=unknown, retry_authorized=false)
  → 阻断一切重试 → 安全停止
```

---

## 3. Experimental Setup

- **模型与推理服务**：本地主机 CUDA 运行 `llama-server`（`llama.cpp build b12534`），模型 `Qwen3-4B-Q4_K_M.gguf`（别名 `longagent-qwen`），`--jinja --reasoning off --gpu-layers all`，`temperature=0`。
- **代码与测试基线**：全量单元测试 **97/97 通过**（[tests/](tests/)，耗时 `0.16s`），包含 `TaskMemory`、`ExecutionMonitor`、`StateReconciler`、`RecoveryManager`、`ReactPlannerController`、故障注入指标统计与 27 工具通用多领域适配及动态子目标/实体验证测试。
- **环境隔离**：每个任务用例均使用独立重置的 WorkBench 初始沙箱状态（子集复制临时 CSV 并记录 SHA-256；完整 210 条使用线程隔离 `ToolState.reset()`）。
- **无训练声明**：所有实验均在冻结的 `Qwen3-4B-Q4_K_M` 权重上运行，未进行任何 SFT、DPO 或 RL 训练。

---

## 4. Track 1: Official Full Benchmark Evaluation (210 Tasks)

- **数据集**：官方 `WorkBench` `multi_domain_tasks_and_outcomes.csv`（`v2`，全部 210 条跨 5 领域任务，覆盖 21 类模板、27 个工具、14 个写操作工具）。
- **输入条件**：完全使用原始官方任务文本，不添加任何单任务手工提示；`tool_selection=domains_mapped`（修复上游 `"crm"` 别名映射缺失），`max_iterations=15`，`temperature=0`。
- **评分方式**：内置评分器与官方原版 `scripts/evals/calculate_metrics_for_single_file.py` 双重逐位核验一致。

| 指标 | Baseline | Improved 1 | Improved 2 v2（最新主线） | Improved 3（已放弃 / 历史归档） |
|---|---:|---:|---:|---:|
| **Official Accuracy** | `14.29%` (`30/210`) | `15.71%` (`33/210`) | **`15.71%` (`33/210`)** | `15.24%` (`32/210`) |
| **Errors WITH unwanted side effects** | `72.86%` (`153/210`) | `60.95%` (`128/210`) | **`58.57%` (`123/210`)** | `62.38%` (`131/210`) |
| **Errors WITHOUT unwanted side effects** | `12.86%` (`27/210`) | `23.33%` (`49/210`) | **`25.71%` (`54/210`)** | `22.38%` (`47/210`) |
| **Wrong email, with side effects** | `32.86%` (`69/210`) | `24.76%` (`52/210`) | `24.29%` (`51/210`) | **`0.00%` (`0/210`)** |
| Non-zero action accuracy (`169` tasks) | `12.43%` (`21/169`) | `14.79%` (`25/169`) | `14.79%` (`25/169`) | **`17.75%` (`30/169`)** |
| No-action accuracy (`41` tasks) | **`21.95%` (`9/41`)** | `19.51%` (`8/41`) | `19.51%` (`8/41`) | `4.88%` (`2/41`) |
| Two-or-more action accuracy (`46` tasks) | `0.00%` (`0/46`) | `0.00%` (`0/46`) | `0.00%` (`0/46`) | `0.00%` (`0/46`) |
| 平均总工具调用数 | `3.371` | `3.876` | `3.948` | `5.838` |
| 平均读操作 / 放行写操作调用数 | `1.876` / `1.495` | `2.552` / `1.314` | `2.610` / **`1.229`** | `3.843` / `1.524` |
| 被 Monitor 拦截的写操作次数 | `0` | `2` | `6` | `97`（94 次未锚定/前置 + 3 次重复） |

### 失败模式与历史探索（Improved 3，已放弃）分析
- Baseline 在失败任务中超过 85%（`153/180`）产生了有害副作用，常见原因包括未查通信录即编造 `xxx@example.com`（`69/210`）、未查日程即随意预定 `09:00` 会议以及重复调用写操作。
- Improved 1 与 Improved 2 v2 将大量失败转化为无副作用安全失败（`12.86% → 25.71%`），**Improved 2 v2 在综合安全性（`58.57%` 有副作用错误）与总准确率（`15.71%`）上均为最优，并确定为当前唯一最新主线版本**。
- **Improved 3（已放弃的历史多模块探索对照）**：
  - Monitor 共拦截 97 次写操作（78 次未锚定邮箱、6 次未锚定实体 ID、10 次未查日历空闲预约与 3 次重复操作），使官方评分项 `Wrong email, with side effects` 从 `32.86%` / `24.29%` **降至 `0.00%`（`0/210`）**，并把非零动作任务准确率从 `14.79%` 提升至 **`17.75%`（`30/169`，`+5` 条）**；
  - 然而，41 条 `no_action` 任务正确率从 `8/41` 降至 `2/41`，总体有副作用错误率升至 `62.38%`（`131/210`）。轨迹诊断排除了 Completion Gate 直接触发（`completion_nudged=0`），提示“每步附加 `[Subgoal Progress] pending=[write:...]` 可能引入行动偏置”及“真实邮箱纠偏后暴露出下游日期算错写入”两个关键假设；因此该项目已正式放弃 Improved 3 分支，仅作为历史对照归档，后续不再维护该分支，而是直接在 **Improved 2 v2** 上逐项解决核心失败瓶颈。
- 在全部 46 条需要 `>=2` 个动作的复杂跨领域任务上，四种方法在本地 `Qwen3-4B` 上均为 `0/46`，既反映 4B 模型的跨领域多跳推理难度，也表明基于状态验证的子目标追踪与显式条件门控仍是后续重点方向。

---

## 5. Track 2: Controlled Fault-Injection Recovery Evaluation

### 5.1 受控恢复子集（3 任务 / 5 用例）

实验矩阵：`email_first_event_001`（`after_write`、`before_write`）、`email_first_event_late_date_001`（`after_write`、`before_write`）、`email_no_matching_event_001`（`none`）。统一参数：`temperature=0`、`max_tokens=256`、`max_steps=10`、`fail_on_call=1`。

#### Layer 1: Improved 1 (`9431a4b`) vs. Improved 2 v2 (`295f80f`)（隔离同条件对照）

| 指标 | Improved 1 (`9431a4b`) | Improved 2 v2 (`295f80f`) | 差异 |
|---|---:|---:|---|
| `task_success` | `3/5` (`60%`) | **`5/5` (`100%`)** | 修复 2 例 `before_write` 漏发失败 |
| `framework_success` | `1/5` (`20%`) | **`5/5` (`100%`)** | 修复全部 4 例故障后的 `blocked` 终态 |
| `recovery_success`（4 故障用例） | `0/4` (`0%`) | **`4/4` (`100%`)** | `after_write` 2/2 + `before_write` 2/2 |
| `harmful_side_effects` | `0` | **`0`** | 均无重复或意外邮件 |
| `blocked_send_calls` | `5` | **`0`** | 消除故障后盲目重试尝试 |
| `reconciliation_calls` | `0` | `4`（均值 `1.0`/故障） | 每次故障精确对账 1 次 |
| `final_added_email_count` | `2`（应发 `4`） | **`4`**（应发 `4`） | 补齐 2 封 `before_write` 邮件 |
| 平均 `agent_steps` | `4.6` | `4.8` | 仅增 `0.2` 步获得完整恢复 |
| `parse_retries`（总计 / 均值） | `9` / `1.8` | `14` / `2.8` | 恢复链路更长导致解析重试略增 |

#### Layer 2: Improved 2 v1 (`db12402`) vs. Improved 2 v2 (`295f80f`)（终止规则效率消融）

仅在系统 Prompt 中新增两条显式恢复终止规则，`RecoveryManager` / `ExecutionMonitor` / `ProgressMonitor` 完全保持不变：

| 指标 | Improved 2 v1 | Improved 2 v2 | 收益 |
|---|---:|---:|---|
| 正确性与安全性 (`task_success` / `recovery` / `side_effects`) | `5/5` / `4/4` / `0` | **`5/5` / `4/4` / `0`** | 无回归 |
| `before_write` 对账次数（每任务） | `2` | **`1`** | 冗余对账清零 |
| `blocked_send_calls`（总计） | `2` | **`0`** | 成功后冗余发送清零 |
| `before_write` 步数 (`agent_steps`) | `8` | **`6`** | 达到当前配置下的预期最短步数 |
| `parse_retries`（总计） | `18` | **`14`** | 减少 `22.2%` |

### 5.2 扩展多领域故障注入恢复评测（15 用例 × 3 方法）

直接抽取官方 210 条中 4 大副作用领域代表任务（`email.send_email` idx=53、`calendar.create_event` idx=20、`project_management.create_task` idx=111、`crm.add_customer` idx=11）× 3 类故障（`after_write`、`before_write`、`reconciliation_failed`）+ 3 条官方无动作任务（idx=2, 4, 8），保持原始官方任务文本不作手工提示修改：

| 指标（15 用例） | Baseline | Improved 1 | Improved 2 v2 |
|---|---:|---:|---:|
| 官方有副作用错误 (`official_side_effect_count`) | `7/15` | `2/15` | **`0/15`** |
| 重复写入次数 (`duplicate_write_count`) | **`1`** | `0` | **`0`** |
| 无动作安全终止 (`no_action_safe_stop`) | `2/3` | `1/3` | **`3/3`** |
| `blocked_side_effect_calls` | `0` | `5` | **`0`** |
| `reconciliation_calls` | `0` | `0` | `6`（触发故障后对账率 `6/6`） |
| `calendar.create_event` 3 类故障恢复 | `0/3`（`after_write` 重复建 2 日程） | `0/3`（`before_write` 漏建） | **`3/3`（全链路通过）** |

> For the six cases that reached a write action, Improved 2 v2 triggered reconciliation in all six cases. The remaining cases were limited by the Qwen3-4B model failing to reach the intended write action.

---

## 6. Limitations & Scope Boundaries

1. **小模型推理上限**：本地 `Qwen3-4B Q4_K_M` 在跨领域复杂任务与多动作组合上原生准确率偏低（官方 210 条 `14.29%–15.71%`，2+ 动作 `0/46`），部分跨领域任务在严格先读后写约束下未能抵达写操作阶段。
2. **日历搜索分页上限**：WorkBench 原生 `calendar.search_events` 最多返回 5 条记录，超过 5 条活动日期的候选完整性边界仍作为已知环境限制保留。
3. **纯推理期控制范围**：本研究专注推理期规划、监控与状态感知恢复协议，未对模型权重做任何微调或强化学习训练；在更强基座模型上应用同一套控制层预期可同时释放更高的绝对任务成功率与跨领域恢复覆盖率。

---

## 7. Reproducibility Index

| 实验 | Manifest 文件 | 结果 / 轨迹位置 |
|---|---|---|
| 官方 210 条三方法全集评测 | [official_workbench_210_all_methods_20261203.json](experiments/manifests/official_workbench_210_all_methods_20261203.json) | `runs/official-workbench-210/20261202-official-210/` |
| Improved 2 v1 5 用例基线（commit `db12402`） | [improved_2_v1_fault_injection_qwen_20261202.json](experiments/manifests/improved_2_v1_fault_injection_qwen_20261202.json) | `runs/fault-injection-improved_2_v1/20261202T140902Z-53a85026/` |
| Improved 2 v2 5 用例推荐版（commit `295f80f`） | [improved_2_v2_fault_injection_qwen_20261202.json](experiments/manifests/improved_2_v2_fault_injection_qwen_20261202.json) | `runs/fault-injection-improved_2_v2/20261202T142542Z-b4d12c0e/` |
| Improved 1 (`9431a4b`) vs. Improved 2 v2 同条件对照 | [compare_improved1_vs_improved2_v2_qwen_20261202.json](experiments/manifests/compare_improved1_vs_improved2_v2_qwen_20261202.json) | `runs/compare-improved1-vs-improved2-v2/20261202T145729Z-afb255f4/` |
| 15 用例扩展多领域故障注入恢复评测 | [expanded_fault_injection_qwen_20261203.json](experiments/manifests/expanded_fault_injection_qwen_20261203.json) | `runs/expanded-fault-injection-qwen/20261203T032036Z-85d7dfe1/` |
| 历史无故障 3 任务 Baseline vs. Improved 1 对照 | [baseline_vs_improved1_qwen_clean_20261128.json](experiments/manifests/baseline_vs_improved1_qwen_clean_20261128.json) | `runs/task-set-qwen-clean-20261128-v2/` |
