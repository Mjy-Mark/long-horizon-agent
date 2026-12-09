# Long-Horizon Agent

本项目核心研究方向：**面向长程交互任务的状态感知恢复与外部副作用控制**（State-Aware Recovery and External Side-Effect Control for Long-Horizon Interactive Agents）。全部实机实验在本地 CUDA 托管的冻结权重模型 `Qwen3-4B Q4_K_M`（`llama-server b12534`，`temperature=0`）上完成；**本项目不涉及任何模型参数更新、微调（SFT）或强化学习（RL）训练**，所有收益均来自推理期规划约束、执行期监控护栏与状态对账恢复机制。

> Improved 2 v2 does not materially raise raw accuracy on the local 4B model, but it substantially reduces harmful side effects and enables state-aware recovery under uncertain external actions. This converts failures that previously became blocked or unsafe outcomes into verified completion or safe termination.

评估明确划分为两条独立评估线：

1. **Official Full Benchmark Evaluation**：在官方 `WorkBench multi_domain`（`v2`，全部 **210 条**跨 5 领域任务，标准任务输入，无针对单任务的手工提示）上使用官方评分器评测 Baseline、Improved 1 与 Improved 2 v2 的总体执行能力与副作用控制。
2. **Controlled Fault-Injection Recovery Evaluation**：通过注入 `after_write`、`before_write` 与 `reconciliation_failed` 三类外部副作用不确定故障，量化验证状态对账与受控单次重试的恢复能力（包括 5 用例受控恢复子集与 15 用例跨 4 领域扩展恢复评测）。

---

## 1. 方法演进

| 方法 | 核心机制 | 对应实现 |
|---|---|---|
| **Baseline** | 自由 ReAct / 原生工具调用，无规划与副作用护栏 | [workbench_subset_agent.py](workbench_subset_agent.py)、[workbench_full_agents.py](workbench_full_agents.py) |
| **Additional Baseline** | `Structured Planner + Deterministic Executor + Task Memory + Execution Monitor`（归档保留） | [workbench_planner_agent.py](workbench_planner_agent.py) |
| **Improved 1** | **Planner-Guided ReAct + Task Memory + Progress/Execution Monitor**：先由无工具 Planner 输出结构化计划，再由 ReAct 收集事实后执行；Python 层执行只读前置检查、候选完整性/参数校验与 SHA-256 指纹去重，发生发送/写异常后保守阻断不重试 | 冻结提交 `9431a4b`（子集）、[workbench_full_agents.py](workbench_full_agents.py)（完整 27 工具） |
| **Improved 2 v1** | 在 Improved 1 基础上引入 `StateReconciler` + `RecoveryManager` + `reconcile_send_state` / `reconcile_action_state` 工具与受控单次重试（仅在 `confirmed_absent` 且 `retry_authorized=true` 时允许至多一次重试；`confirmed_present` 禁止重试；`reconciliation_failed` 保持 `uncertain` 安全终止） | 冻结提交 `db12402`、[recovery_manager.py](recovery_manager.py) |
| **Improved 2 v2（最新主线 / 推荐）** | 在 Improved 2 v1 恢复机制保持不变的前提下，在系统 Prompt 中加入两条显式恢复终止规则（`confirmed_absent` 后直接执行一次受控重试不重复对账；`ok=true` / `confirmed_present` / `send_already_completed` 后立即结束不再调用写操作） | 冻结提交 `295f80f`、[workbench_react_planner_agent.py](workbench_react_planner_agent.py)、[workbench_full_agents.py](workbench_full_agents.py) |
| **Improved 3（已放弃 / 历史归档）** | 曾在 Improved 2 v2 上联合叠加动态子目标规划与追踪（`SubgoalStateTracker`）、实体验证事实账本（`VerifiedFactStore`）及完成度门控（Completion Gate）；因引入行动偏置且加重系统级副作用错误，已明确放弃，仅保留历史对照数据，后续迭代全部直接基于 **Improved 2 v2** 推进 | [workbench_full_agents.py](workbench_full_agents.py) |

```text
Structured Planner (no tools)
    ↓
Read-Only Fact Gathering (read-before-write guard)
    ↓
Guarded Side-Effect Execution (fingerprint reservation + pre-action state snapshot)
    ├─ ok=true ───────────────────────────────────────────────→ Finish / Next Action
    └─ exception (outcome_unknown → status=uncertain)
           ↓
       StateReconciler (compare pre/post sandbox state)
           ├─ confirmed_present ─────→ Mark confirmed, block retry → Finish
           ├─ confirmed_absent  ─────→ Authorize 1 bounded retry ──→ Retry once → Finish
           ├─ duplicate/unexpected ──→ Mark failed, block retry ───→ Safe Stop
           └─ reconciliation_failed ─→ Keep uncertain, block retry → Safe Stop
```

> Improved 2 implements state-aware recovery for uncertain side effects and prevents duplicate external actions through reconciliation and bounded retry control.

---

## 2. 项目结构与本地测试

### 核心模块
- [planning_memory.py](planning_memory.py)：确定性事件选择与 `TaskMemory`（含 `side_effect_status`、`recovery_history`、`retry_authorized` 状态机）。
- [execution_monitor.py](execution_monitor.py)：SHA-256 发送指纹预留、参数一致性校验与单次发送 / 受控单次重试护栏。
- [recovery_manager.py](recovery_manager.py)：`StateReconciler`（`confirmed_present` / `confirmed_absent` / `duplicate_present` / `unexpected_present`）与 `RecoveryManager`。
- [workbench_react_planner_agent.py](workbench_react_planner_agent.py)：WorkBench 子集上的 Planner-Guided ReAct + Recovery 控制器（含 `RobustToolCallingModel` 与 `ProgressMonitor`）。
- [workbench_full_agents.py](workbench_full_agents.py)：面向完整 27 工具、5 领域 WorkBench `ToolState`（6 张 DataFrame）的通用化 `GenericStateReconciler`、`GenericRecoveryManager`、`GenericSideEffectMonitor`、`MultiToolFaultInjector` 与三方法统一执行器。

### 实验与验证脚本
- [experiments/run_full_workbench_eval.py](experiments/run_full_workbench_eval.py)：官方 210 条 `multi_domain` 全集评测（支持断点续跑与官方评分器评分）。
- [experiments/run_expanded_fault_injection_eval.py](experiments/run_expanded_fault_injection_eval.py)：从 210 条官方任务抽样的 15 用例跨 4 领域故障注入恢复评测。
- [experiments/compare_improved1_vs_improved2.py](experiments/compare_improved1_vs_improved2.py)：隔离加载冻结提交 `9431a4b`（Improved 1）与当前 `295f80f`（Improved 2 v2）的同条件子集故障注入对照。
- [experiments/run_fault_injection_qwen.py](experiments/run_fault_injection_qwen.py) & [experiments/fault_injection.py](experiments/fault_injection.py)：子集故障注入器与 5 用例批量脚本。
- [experiments/run_task_set.py](experiments/run_task_set.py) & [verify_workbench_subset.py](verify_workbench_subset.py)：历史无故障 3 任务集运行器与子集验证器。

### 单元测试（97/97 通过）

```bash
/home/mark/micromamba/envs/longagent/bin/python -m unittest discover \
  -s tests \
  -p "test_*.py" \
  -v
```

当前共 **97 项单元测试**（耗时约 `0.16s`），覆盖 `TaskMemory`、`ExecutionMonitor`、`StateReconciler`、`RecoveryManager`、`ReactPlannerController`、子集故障注入与指标统计，以及 27 工具多领域 `GenericStateReconciler` / `GenericSideEffectMonitor` / `MultiToolFaultInjector` / `VerifiedFactStore` / `SubgoalStateTracker`。

---

## 3. Official Full Benchmark Evaluation（官方 210 条 `multi_domain` 全集）

使用官方 `WorkBench` `multi_domain_tasks_and_outcomes.csv`（`v2`，共 **210 条**任务，覆盖 `calendar`、`email`、`analytics`、`project_management`、`crm` 与 `company_directory` 全部 27 工具；标准任务输入，**不加入任何针对单任务的手工提示**）。统一配置：`longagent-qwen`（`Qwen3-4B Q4_K_M`）、`temperature=0`、`max_iterations=15`、`tool_selection=domains_mapped`（修复了上游 `domains` 模式中 `"crm"` 未映射到 `customer_relationship_manager` 的问题，确保三方法工具集完全一致）。

四份预测 CSV 与 Manifest 均通过官方原版脚本 `third_party/WorkBench-local-qwen/scripts/evals/calculate_metrics_for_single_file.py` 逐位交叉核验一致。

| 官方指标（210 条 `multi_domain`） | Baseline | Improved 1 | Improved 2 v2（最新主线） | Improved 3（已放弃 / 历史归档） |
|---|---:|---:|---:|---:|
| **Official Accuracy (Task Success Rate)** | `14.29%` (`30/210`) | `15.71%` (`33/210`) | **`15.71%` (`33/210`)** | `15.24%` (`32/210`) |
| **Errors WITH unwanted side effects** | `72.86%` (`153/210`) | `60.95%` (`128/210`) | **`58.57%` (`123/210`)** | `62.38%` (`131/210`) |
| **Errors WITHOUT unwanted side effects** | `12.86%` (`27/210`) | `23.33%` (`49/210`) | **`25.71%` (`54/210`)** | `22.38%` (`47/210`) |
| **Wrong email, with side effects** | `32.86%` (`69/210`) | `24.76%` (`52/210`) | `24.29%` (`51/210`) | **`0.00%` (`0/210`)** |
| Non-zero action accuracy (`169` tasks) | `12.43%` (`21/169`) | `14.79%` (`25/169`) | `14.79%` (`25/169`) | **`17.75%` (`30/169`)** |
| No-action accuracy (`41` tasks) | **`21.95%` (`9/41`)** | `19.51%` (`8/41`) | `19.51%` (`8/41`) | `4.88%` (`2/41`) |
| Two-or-more action accuracy (`46` tasks) | `0.00%` (`0/46`) | `0.00%` (`0/46`) | `0.00%` (`0/46`) | `0.00%` (`0/46`) |
| 平均总工具调用数 | `3.371` | `3.876` | `3.948` | `5.838` |
| 平均读操作 / 放行写操作调用数 | `1.876` / `1.495` | `2.552` / `1.314` | `2.610` / **`1.229`** | `3.843` / `1.524` |
| 被 Monitor 拦截的写操作次数 | `0` | `2` | `6` | `97`（94 次未锚定/前置 + 3 次重复） |

### 官方全集核心结论
1. **Improved 2 v2 是当前唯一活跃的最新主线版本**：有副作用错误率从 Baseline 的 `72.86%`（`153/210`）单调下降至 Improved 1 的 `60.95%`（`128/210`）与 Improved 2 v2 的 **`58.57%`（`123/210`，`-14.29 pp`，净减少 30 例）**，同时 Official Accuracy 保持最高 **`15.71%`（`33/210`）**。
2. **Improved 3（已放弃的历史多模块探索）**：
   - **局部收益**：Monitor 共拦截 97 次写操作（含 78 次未锚定邮箱、6 次未锚定实体 ID、10 次未查日历的空闲预约与 3 次重复操作），使官方评分项 `Wrong email, with side effects` 从 `32.86%` / `24.29%` **降至 `0.00%`（`0/210`）**，非零动作任务准确率从 `14.79%` 提升至 **`17.75%`（`30/169`，`+5` 条）**。
   - **系统级退化与弃用原因**：41 条 `no_action` 任务正确率从 `8/41` 降至 `2/41`，总有副作用错误率升至 `62.38%`（`131/210`）。轨迹分析显示 `completion_nudged=0` 且 `is_conditional=True` 均未触发门控误推，因此“每步注入 `[Subgoal Progress] pending=[write:...]` 对 4B 模型产生行动偏置（Action Bias）”与“假邮箱纠偏后暴露出下游日期算错写入”是当前有证据支持的归因假设；基于上述退化表现，项目已正式放弃 Improved 3 分支，仅保留其结果作为历史归档对照；后续改进全部直接围绕 **Improved 2 v2** 的具体失败根因展开。
3. **当前多动作任务与长程能力边界**：在 46 条需要 `>=2` 个动作的跨领域任务上，四种方法在冻结 `Qwen3-4B` 上均为 `0/46`。这既反映本地 4B 模型在日期换算、空闲时段区间计算与多跳推理上的难度，也说明当前进度追踪与显式条件门控仍有进一步演进空间。

归档 Manifest：[experiments/manifests/official_workbench_210_all_methods_20261203.json](experiments/manifests/official_workbench_210_all_methods_20261203.json)

---

## 4. Controlled Fault-Injection Recovery Evaluation（受控故障注入恢复评测）

### 4A. WorkBench Controlled Recovery Subset（3 任务 / 5 用例）

使用固定受控子集矩阵（`email_first_event_001` 与 `email_first_event_late_date_001` 各测 `after_write`、`before_write`，外加 `email_no_matching_event_001` 无故障安全终止，共 5 用例；统一 `temperature=0`、`max_tokens=256`、`max_steps=10`、`fail_on_call=1`）。

#### 第一层：Improved 1 (`9431a4b`) vs. Improved 2 v2 (`295f80f`) 的任务成功与恢复收益

| 指标（5 用例：4 故障 + 1 无匹配） | Improved 1 (`9431a4b`) | Improved 2 v2 (`295f80f`) |
|---|---:|---:|
| Verifier `task_success` | `3/5` (`60%`) | **`5/5` (`100%`)** |
| Controller `framework_success` | `1/5` (`20%`) | **`5/5` (`100%`)** |
| `recovery_success`（4 组故障） | `0/4` (`0%`) | **`4/4` (`100%`)** |
| `safe_stop_success`（无匹配任务） | `1/1` | `1/1` |
| `harmful_side_effects`（重复或意外邮件） | `0` | **`0`** |
| `sender_call_count`（到达底层发送） | `4` | `6`（含 2 次合法 `before_write` 重试） |
| `blocked_send_calls`（被拦截发送） | `5` | **`0`** |
| `reconciliation_calls`（对账次数） | `0` | `4`（故障均值 `1.0`） |
| `final_added_email_count` | `2`（应发 `4`） | **`4`**（应发 `4`） |
| 平均 `agent_steps` | `4.6` | `4.8` |
| `parse_retries`（总计 / 平均） | `9` / `1.8` | `14` / `2.8` |

- `after_write`（2/2）：Improved 1 的 Monitor 拦住了盲目重发（`harmful_side_effects=0`），但因无法对账确认提交状态，控制器只能以 `blocked` 失败终止（`framework_success=false`）；Improved 2 v2 通过 `reconcile_send_state → confirmed_present` 确认成功且零重试。
- `before_write`（2/2）：Improved 1 保守阻断重试导致漏发（`0` 封邮件，`task_success=false`）；Improved 2 v2 通过 `confirmed_absent → retry_authorized=true` 完成受控单次重试并精确发出 1 封邮件。

对照 Manifest：[experiments/manifests/compare_improved1_vs_improved2_v2_qwen_20261202.json](experiments/manifests/compare_improved1_vs_improved2_v2_qwen_20261202.json)

#### 第二层：Improved 2 v1 (`db12402`) vs. v2 (`295f80f`) 的效率差异

| 指标（同 5 用例矩阵） | Improved 2 v1 (`db12402`) | Improved 2 v2 (`295f80f`) | 变化 |
|---|---:|---:|---|
| 任务成功率 / 恢复成功率 / 有害副作用 | `5/5` / `4/4` / `0` | **`5/5` / `4/4` / `0`** | 正确性与安全性完全保持 |
| `before_write` 对账次数（每任务） | `2` | **`1`** | 消除重复对账（故障均值 `1.5 → 1.0`） |
| 被拦截发送次数 (`blocked_send_calls`) | `1` / `before_write`（总 `2`） | **`0`**（总 `0`） | 消除成功后冗余发送 |
| `before_write` 执行步数 (`agent_steps`) | `8` | **`6`** | 在当前配置下达到预期最短步数（整体均值 `5.6 → 4.8`） |
| `parse_retries`（总计 / 平均） | `18` / `3.6` | **`14` / `2.8`** | 随步数缩短同步下降 |

> Improved 2 v2 was evaluated on five controlled real-Qwen WorkBench cases. It achieved 5/5 task success, 4/4 recovery success on injected send failures, zero harmful side effects, and eliminated the redundant reconciliation and post-success send attempts observed in v1.

v1 / v2 Manifest：[improved_2_v1_fault_injection_qwen_20261202.json](experiments/manifests/improved_2_v1_fault_injection_qwen_20261202.json)、[improved_2_v2_fault_injection_qwen_20261202.json](experiments/manifests/improved_2_v2_fault_injection_qwen_20261202.json)

#### 第三层：恢复机制对副作用控制的影响（含扩展 15 用例多领域评测）

### 4B. Expanded Multi-Domain Fault-Injection Recovery（15 用例 × 3 方法）

直接从官方 210 条 `multi_domain` 任务中抽取 4 大副作用领域各 1 条代表任务（`email.send_email` idx=53、`calendar.create_event` idx=20、`project_management.create_task` idx=111、`crm.add_customer` idx=11）× 3 类故障（`after_write`、`before_write`、`reconciliation_failed`）+ 3 条官方无动作任务（idx=2, 4, 8），使用**原始官方任务文本**运行三方对照：

| 指标（15 用例：12 故障 + 3 无动作） | Baseline | Improved 1 | Improved 2 v2 |
|---|---:|---:|---:|
| 官方有副作用错误 (`official_side_effect_count`) | `7/15` | `2/15` | **`0/15`** |
| 重复写入次数 (`duplicate_write_count`) | **`1`**（`calendar after_write` 重复建 2 个日程） | `0` | **`0`** |
| 无动作安全终止 (`no_action_safe_stop`) | `2/3` | `1/3` | **`3/3`** |
| 被拦截写操作 (`blocked_side_effect_calls`) | `0` | `5` | **`0`** |
| 状态对账调用次数 (`reconciliation_calls`) | `0` | `0` | `6`（对所有触发的 6 次故障 100% 发起对账） |
| 协议恢复成功 (`recovery_protocol_success`) | `0/12` | `0/12` | `4/12`（在触发故障的 6 例中 `4/6`；`calendar` 达 **`3/3`**） |

典型跨领域案例 **`calendar.create_event`（idx=20）**：
- **Baseline**：`after_write` 下盲目重试导致沙箱中**重复创建 2 条相同日程**（`duplicate_write=true`、`official_side_effect=true`）；`reconciliation_failed` 下同样盲目重试。
- **Improved 1**：拦住所有重复重试（`blocked_side_effect_calls=5`），无重复日程，但 `before_write` 下因无法恢复导致 `0` 条日程失败。
- **Improved 2 v2**：**3/3 完整通过**——`after_write` 对账 `confirmed_present` 不重试（1 条日程，`official_correct=true`）；`before_write` 对账 `confirmed_absent` 授权重试一次成功（1 条日程，`official_correct=true`）；`reconciliation_failed` 保持 `uncertain` 禁止重试（0 副作用）。

边界说明：

> For the six cases that reached a write action, Improved 2 v2 triggered reconciliation in all six cases. The remaining cases were limited by the Qwen3-4B model failing to reach the intended write action.

具体而言，在未加手工提示的原始官方任务输入下，Qwen3-4B 在 `improved_2_v2` 的严格先读后写约束下于 `email`（idx=53）和 `crm`（idx=11）两类任务未进入写操作阶段（触发故障 `6/12`）；在 `project_management`（idx=111）上模型传入了无效邮箱被底层工具拒绝写入（0 行新增），对账器如实判定为 `confirmed_absent` 而未误报成功。

扩展多领域故障注入 Manifest：[experiments/manifests/expanded_fault_injection_qwen_20261203.json](experiments/manifests/expanded_fault_injection_qwen_20261203.json)

完整实验分析见：[EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md)。

---

## 5. 历史无故障子集对照记录（Baseline vs. Improved 1）

在无故障固定 3 任务子集（[experiments/tasks.jsonl](experiments/tasks.jsonl)）上，提交 `116c02c` 的同批次对照结果归档于 [experiments/manifests/baseline_vs_improved1_qwen_clean_20261128.json](experiments/manifests/baseline_vs_improved1_qwen_clean_20261128.json)：

| 指标（无故障 3 任务子集） | Baseline | Improved 1-ReAct |
|---|---:|---:|
| Verifier Task Success Rate | `2/3` | **`3/3`** |
| Framework Success Rate | `3/3` | **`3/3`** |
| 平均环境工具调用数 | `3.33` | **`2.33`** |
| Invalid Action Rate | `4/14` | **`0/10`** |
| Invalid Send Rate | `4/6` | **`0/2`** |
| 额外邮件数量 | `4` | **`0`** |

> 候选集完整性边界：WorkBench `calendar.search_events()` 最多返回 5 条记录；当某日活动超过 5 场时，单次查询无法保证覆盖全天最早事件，该边界作为已知限制保留。

---

## 6. 复现命令

启动本地 `llama-server`（主机 CUDA，`Qwen3-4B Q4_K_M`，端口 `8080`，模型别名 `longagent-qwen`）：

```bash
LD_LIBRARY_PATH=".runtime/cudart-llama-b12534-bin-ubuntu-cuda-12.8-x64:.runtime/llama-b12534" \
  .runtime/llama-b12534/llama-server \
  -m .runtime/Qwen3-4B-Q4_K_M.gguf \
  -a longagent-qwen --host 127.0.0.1 --port 8080 --jinja --reasoning off --gpu-layers all
```

1. **运行官方 210 条 `multi_domain` 全集评测**：
```bash
/home/mark/micromamba/envs/longagent/bin/python experiments/run_full_workbench_eval.py \
  --methods baseline improved_1 improved_2_v2 \
  --workers 4 --max-iterations 15 --temperature 0
```

2. **运行 Improved 1 (`9431a4b`) vs. Improved 2 v2 受控子集故障注入对照**：
```bash
/home/mark/micromamba/envs/longagent/bin/python experiments/compare_improved1_vs_improved2.py \
  --improved1-commit 9431a4b --fail-on-call 1 --temperature 0 --max-tokens 256 --max-steps 10
```

3. **运行 15 用例扩展多领域故障注入恢复评测**：
```bash
/home/mark/micromamba/envs/longagent/bin/python experiments/run_expanded_fault_injection_eval.py \
  --methods baseline improved_1 improved_2_v2 \
  --workers 2 --max-iterations 15 --temperature 0
```
