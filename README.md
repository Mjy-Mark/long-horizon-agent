# Long-Horizon Agent

面向长程工具交互任务的**状态感知恢复与外部副作用控制**（State-Aware Recovery and External Side-Effect Control for Long-Horizon Interactive Agents）。

主评测基座为本地 CUDA 托管的冻结权重模型 **`Qwen3-14B Q4_K_M`**（`llama-server b12534`，`--reasoning off`，`temperature=0`），并完整保留早期 `Qwen3-4B Q4_K_M` 历史基线用于跨参数量级对比。**本项目不进行任何模型参数微调（SFT）或强化学习（RL）训练**，所有收益均来自推理期结构化规划、执行护栏、上下文预算管理与状态感知恢复协议。

评估明确划分为两条独立验证线（配合一次 20 模板受控思考上限筛选）：

1. **Official Full Benchmark Evaluation**：在官方 `WorkBench multi_domain`（`v2`，全部 **210 条**跨 5 领域任务，27 个工具、14 个写操作工具，标准原始任务输入、原版官方评分器独立复核）上评估任务成功率与外部副作用控制。
2. **Controlled Fault-Injection Recovery Evaluation**：在写前/写后/对账失败三类外部不确定故障注入下（**15 用例跨 4 领域矩阵**及 **5 用例受控邮件子集**），量化验证写前快照、状态对账、单次受控重试与安全终止协议。

---

## 1. 已验证核心成绩（Qwen3-14B Q4_K_M，`--reasoning off`）

### 官方 WorkBench 210 条三方对照

| 指标 | 14B Baseline (`a7ecdb0`) | v2 @ `a7ecdb0` | **v2 @ `3182779`** |
|---|---:|---:|---:|
| **官方任务正确数** | `38/210` | `54/210` | **`73/210`** |
| **官方正确率** | `18.10%` | `25.71%` | **`34.76%`**（**1.92×** Baseline / `+16.67 pp`） |
| **有副作用错误数** | `153/210` | `141/210` | **`121/210`**（`-32` 条 / `-15.24 pp`） |
| **无副作用错误数** | `19/210` | `15/210` | `16/210` |
| 无动作任务正确 (`41` 条) | `0/41` | `1/41` | `2/41` |
| 需要动作任务正确 (`169` 条) | `38/169` | `53/169` | `71/169` |
| **多动作任务正确 (`46` 条)** | `0/46` | `3/46` | **`17/46`（`36.96%`）** |
| 运行错误任务数 | `16` | `4` | `8`（`6` 上下文超限 + `2` 轮数上限） |
| 解析错误 / 误调对账 | `0` / `0` | `0` / `0` | `0` / `0` |

- **配对与核心模板跃升**：对比 14B Baseline 胜负比为 **42:7**；对比旧版 `a7ecdb0` 净增 **+19 条**（新增 29、回归 10）。其中 CRM 批量删除模板 `T11` 从 `0/10 → 9/10`、CRM 删除+通知邮件 `T12` 从 `0/10 → 6/10`、逾期任务条件分支 `T10` 从 `4/10 → 8/10`、指标条件二选一 `T14` 从 `0/10 → 4/10`。
- **版本边界声明**：`73/210` 为冻结提交 `3182779` 的实测全量归档；当前代码 `5aa8ee4` 新增观测截断与多轮历史压缩，通过 125 项离线测试、15 例故障注入全集与 6 例原爆窗 `T01` 定向复测（上下文超限 `6/6 → 0/6`），尚未重跑完整 210 条。此外，Baseline 与 v2 的输出 `max_tokens`（`1024` vs Planner `1024` / Executor `2048`）及控制机制同步调整，因此整体对照不声称为单一因素消融。

### 跨 4 领域可控故障注入（15 用例：12 预设故障 + 3 无动作控制）

| 指标 | 14B Baseline | v2 @ `3182779` | **v2 @ `5aa8ee4`** |
|---|---:|---:|---:|
| **恢复协议成功率 (`/12`)** | `0/12` | `9/12` | **`11/12`（已触发故障 `11/11` 通过）** |
| 实际触发预设故障 (`/12`) | `12/12` | `9/12` | `11/12` |
| `after_write` / `before_write` / `reconciliation_failed` | `0/4` · `0/4` · `0/4` | `3/4` · `3/4` · `3/4` | **`4/4` · `3/4` · `4/4`** |
| **重复写入用例数 (`duplicate_write`)** | `3` | `0` | **`0`** |
| 上下文超限错误 | `0` | `3` | **`0`** |
| 官方任务正确 (`/15`) / 副作用错误 (`/15`) | `2/15` / `13/15` | `4/15` / `5/15` | `4/15` / `6/15` |

> 恢复协议通过表示状态确认、至多一次受控重试或对账失败安全终止符合协议判据，不等同于业务参数（如负责人选择或日期）全部正确；`5aa8ee4` 中 1 例未触及写入的 CRM `before_write` 按协议失败计入分母。

### 跨规模对比与 `thinking budget=512` 筛选决策

- **参数规模跨越**：同一控制主线 `Improved 2 v2` 在历史 `Qwen3-4B` 上官方正确率为 `30/210 → 33/210`（`14.29% → 15.71%`，副作用错误 `153 → 123`）；升级至 `Qwen3-14B` 后跃升为 `38/210 → 73/210`（`18.10% → 34.76%`，副作用错误 `153 → 121`），表明执行护栏在模型具备基础指令遵循能力后收益被显著放大。
- **思考预算筛选（No-Go）**：在 20 模板固定样本（`5aa8ee4`）上实测 `--reasoning on --reasoning-budget 512`：`v2 on` 为 **`8/20`**（vs `Baseline on` **`5/20`**），虽保持对 Baseline +3 条领先且 `v2` 无正文 `<think>` 泄漏（Baseline 发生 1 次泄漏），但相对历史 `v2 off`（`7/20`）仅净增 1 条、出现 4/7 回归且全量推算耗时约 3.35 小时，未达预先设定的 `11/20` Go 门槛，故决定保留 `--reasoning off` 作为主线配置。详见 [20 模板思考筛选报告](runs/thinking-probe-20/20261211-qwen14b-thinking512/report.md)。

---

## 2. 方法演进与核心控制架构

| 方法 | 核心机制 | 状态 / 实现 |
|---|---|---|
| **Baseline** | 自由原生 Tool Calling，无规划与副作用护栏 | [workbench_full_agents.py](workbench_full_agents.py)、[workbench_subset_agent.py](workbench_subset_agent.py) |
| **Improved 1** | 无工具结构化 JSON Planner + 先读后写 + SHA-256 指纹去重，写异常后保守阻断不重试 | 历史对照；[workbench_full_agents.py](workbench_full_agents.py) |
| **Improved 2 v1** | 在 Improved 1 上引入 `StateReconciler` + `RecoveryManager` + 对账工具与单次受控重试 | 冻结提交 `db12402`、[recovery_manager.py](recovery_manager.py) |
| **Improved 2 v2（唯一活跃主线）** | 在恢复终止协议上进一步融合：**写工具枚举互斥分支 Planner**、**事实账本 (`VerifiedFactStore`)**、**`tool_rejected` 应用拒绝识别**、**动态对账暴露**、**Schema-Aware 键序纠错与跨工具日期串用/重复读护栏**、**只读 CRM 分页核验门控**、**单收件人/非 Lead 状态写锁**，以及**两层上下文预算管理** | **`5aa8ee4`（最新）**、[workbench_full_agents.py](workbench_full_agents.py) |
| **Improved 3（已放弃 / 历史归档）** | 曾在 4B 上叠加每步 `[Subgoal Progress]` 与动态子目标 Completion Gate，因注入行动偏置导致无动作任务退化（`8/41 → 2/41`）且总副作用上升，已正式放弃并停止维护 | 仅保留历史归档 |

```text
Branched Structured Planner (no tools, strict write-tool enum)
    ↓
Read-Only Fact Gathering (read email grounding · schema-order CRM status/date guard · redundant-read loop breaker)
    ├─ 2-Layer Context Budget (8K obs truncation w/ list counts + 28K history compaction; VerifiedFactStore & raw traces intact)
    ↓
Guarded Side-Effect Execution (pre-action state snapshot · SHA-256 fingerprint · entity/email grounding · branch/status/single-email locks)
    ├─ ok=true ─────────────────────────→ Next Action / Read-Only CRM Pagination Gate (max 1 nudge per capped page) → Final Answer
    ├─ code=tool_rejected ──────────────→ Mark rejected & confirmed_absent (allow parameter correction, block identical retry)
    └─ exception (outcome_unknown) ─────→ Expose reconcile_action_state dynamically (0 spurious calls on clean runs)
                                             ├─ confirmed_present ─────→ Lock action & branch/recipient → Finish / Next
                                             ├─ confirmed_absent  ─────→ Authorize 1 bounded same-args retry
                                             └─ reconciliation_failed ─→ Keep uncertain, hide tool, safe stop
```

### 关键工程排障亮点

1. **`llama.cpp` GBNF 受限解码键序死锁定位与 Schema-Aware 纠错**：在 `customer_relationship_manager.search_customers` 的原版 Tool Schema 中，`status`（第 4 位）声明在 `assigned_to_email`（第 5 位）之前，而 `follow_up_by_min/max` 在第 8–9 位。`llama.cpp` 的 GBNF 语法强制要求 JSON 键必须严格按 Schema 顺序单向输出；模型先写 `assigned_to_email` 后，采样器直接将前置的 `"status"` 概率屏蔽为负无穷并将输出挤入后续日期字段。我们在**不修改原版 Tool Schema、不代模型自动改写调用参数**的前提下，通过运行时提取真实属性顺序并在拦截反馈中提供 Schema-ordered 示例与互斥日期纠正，配合每满页最多一次的只读分页核验门控，在 10 条高难样本上使 CRM 删改闭环达到 `6/6`（精确删除 `49/49` 条目标 Lead，非 Lead 误删 `0`）。
2. **两层不丢事实的上下文预算控制**：`project_management.search_tasks` 单次返回可达 36.8 KB，且多轮连续查询会累积超出 16,384-token 单槽上限。`Improved 2 v2` 在 `VerifiedFactStore` 完整记录实体与 `trace_steps` 保留原始观测**之后**，再对送入模型上下文的超长只读观测（默认 `8,000` 字符，保留 JSON 全列表分组计数摘要）与较早轮次工具消息（默认尽力压缩至 `28,000` 字符，保护系统提示词、Tool Schema 与最近两轮完整对话）进行压缩，将 15 例 FI 与 6 例 `T01` 定向复测的上下文超限全部清零。

---

## 3. 项目结构与本地验证

### 核心模块与评测脚本
- [workbench_full_agents.py](workbench_full_agents.py)：面向完整 27 工具、5 领域 WorkBench 的 `GenericStateReconciler`、`GenericRecoveryManager`、`GenericSideEffectMonitor`、`VerifiedFactStore`、上下文预算助手与多方法统一执行器。
- [recovery_manager.py](recovery_manager.py) / [execution_monitor.py](execution_monitor.py) / [planning_memory.py](planning_memory.py) / [workbench_react_planner_agent.py](workbench_react_planner_agent.py)：子集受控恢复状态机、指纹去重与任务记忆模块。
- [experiments/run_full_workbench_eval.py](experiments/run_full_workbench_eval.py)：官方 210 条 `multi_domain` 全集评测入口（支持断点续跑与原版官方评分器复核）。
- [experiments/run_expanded_fault_injection_eval.py](experiments/run_expanded_fault_injection_eval.py)：15 用例跨 4 领域故障注入评测入口。
- [experiments/compare_improved1_vs_improved2.py](experiments/compare_improved1_vs_improved2.py)：早期 Improved 1 vs Improved 2 v2 子集故障注入隔离对照脚本。

### 离线单元测试（125/125 通过）

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

完整覆盖事实账本、`tool_rejected` 应用层拒绝识别、动态 `reconcile_action_state` 暴露、分支枚举与互斥锁、单收件人邮件锁、CRM 非 Lead 状态锁、动态 Schema 键序纠错、只读重复读熔断、只读分页核验门控、单条截断与多轮历史压缩以及多方法严格隔离。

### 本地复现流程

1. 启动本地 `llama-server b12534`（RTX 5060 Ti 16 GB，全 GPU 41/41 层，Flash Attention + Q8 KV，双 16,384-token 槽位）：

```bash
LD_LIBRARY_PATH=".runtime/cudart-llama-b12534-bin-ubuntu-cuda-12.8-x64:.runtime/llama-b12534" \
  .runtime/llama-b12534/llama-server \
  -m .runtime/Qwen3-14B-Q4_K_M.gguf \
  -a longagent-qwen --host 127.0.0.1 --port 8080 \
  --jinja --reasoning off --gpu-layers all --no-webui \
  -fa on -ctk q8_0 -ctv q8_0 --parallel 2 --ctx-size 32768
```

2. 运行官方 210 条评测或 15 例跨域故障注入（建议传入独立 `--batch-id` 隔离新输出，不覆盖既有归档）：

```bash
# 官方 210 条
python experiments/run_full_workbench_eval.py \
  --methods baseline improved_2_v2 \
  --tool-selection domains_mapped \
  --workers 2 --max-iterations 15 --temperature 0 \
  --batch-id <your-batch-id>

# 15 例跨 4 领域故障注入
python experiments/run_expanded_fault_injection_eval.py \
  --methods baseline improved_2_v2 \
  --workers 2 --max-iterations 15 --temperature 0
```

---

## 4. 关键报告导航与已知边界

- **详细技术与消融分析**：[EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md)（含 14B 完整 210 三方表、21 类模板分项、全部护栏事件统计、4 版本 15 例故障矩阵、20 模板思考筛选、以及历史 4B 完整对照）。
- **14B 官方 210 条正式归档（`3182779`）**：[report.md](runs/official-workbench-210/20261211-qwen14b-v2-final/report.md)
- **14B 15 例跨域故障恢复归档（`5aa8ee4`）**：[report.md](runs/expanded-fault-injection-qwen/20261211T082221Z-6d056b29/report.md)
- **14B 20 模板 `thinking budget=512` 筛选归档（`5aa8ee4`）**：[report.md](runs/thinking-probe-20/20261211-qwen14b-thinking512/report.md)

**当前已知边界**：
1. 无动作条件判断仍是主要瓶颈（全量 `2/41`），整体仍有 `121/210` 副作用错误；
2. 六条 `T01` 在消除上下文超限（`6/6 → 0/6`）后任务正确仍为 `0/6`，模型在跨 4 个任务列表做员工计数加总时仍选错目标负责人（例如覆盖全部 300 条任务后仍误选 `Carlos` 23 项而非 `Yuki` 16 项）；
3. 零重复写入仅代表当前已测故障矩阵内的协议约束效果，不作为任意外部生产系统的通用安全保证。
