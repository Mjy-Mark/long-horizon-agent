# Long-Horizon Agent

这个项目在本地 WorkBench 子集上比较自由 ReAct、确定性控制器和 Planner-Guided ReAct。

## 当前方法

Baseline 使用自由的 ReAct 工具调用流程。

Additional Baseline 使用当前已有的 Structured Planner + Deterministic Executor + Task Memory + Execution Monitor。

新的 Improved 1 使用 Planner-Guided ReAct + Task Memory + Progress Monitor。Planner 生成结构化子目标，LLM 在工具观察后继续选择下一步动作，Python 只在事件选择和真实发送入口执行安全约束。

```text
结构化 Planner
    ↓
LLM 调用 search_events
    ↓
工具观察返回结构化候选集
    ↓
LLM 调用 select_event
    ↓
ProgressMonitor 与 ExecutionMonitor
    ↓
LLM 调用 send_email
    ↓
一次受保护的邮件发送
    ↓
最终状态验证
```

现有确定性控制器的准确名称是 `Structured Planner + Deterministic Executor + Task Memory + Execution Monitor`。它作为 Additional Baseline 保留，历史轨迹、manifest 和 metrics_v2 结果不重写。

新的 ReAct 控制器位于 `workbench_react_planner_agent.py`，流程为 Planner → `search_events` → `select_event` → `send_email` → 最终状态验证。它已经通过本地 Qwen 单任务和三任务真实验证。

Improved 2 尚未实现。发送异常后的不确定状态、状态查询和有限恢复重试属于下一阶段。

当前 Planner 针对这个 WorkBench 子集任务提供 2023 年日期解释。`target_date` 会经过格式校验，任务专用的年份约束仍然属于当前基准适配逻辑，不能作为通用日期解析器的结论。

## 项目文件

- `workbench_subset_agent.py` 保存 Baseline 适配器。
- `workbench_planner_agent.py` 保存 Additional Baseline 确定性控制器和本地 Qwen 计划入口。
- `workbench_react_planner_agent.py` 保存新的 `improved_1_react` 控制器。
- `planning_memory.py` 保存事件选择器和 `TaskMemory`。
- `execution_monitor.py` 保存发送指纹、参数检查和单次发送保护。
- `verify_workbench_subset.py` 根据最终邮箱状态验证任务结果。
- `experiments/run_task_set.py` 为固定任务集创建独立数据副本并运行三个方法。
- `snapshots/baseline/` 保存 Baseline 文件、轨迹和 Git 状态。

## 本地测试

使用项目环境运行全部测试。

```bash
/home/mark/micromamba/envs/longagent/bin/python -m unittest discover \
  -s tests \
  -p "test_*.py" \
  -v
```

当前共有 51 项测试，覆盖无序候选、候选截断边界、TaskMemory 状态、错误收件人、错误标题、重复发送、查询重试、发送后写入再抛异常、最终状态为零封或多封邮件、固定任务集加载、Planner 任务正文和日期校验、解析重试、无匹配事件安全终止和发送后终态保持。

## 离线验证

Additional Baseline 的离线记录位于 `experiments/manifests/improved_1_offline.json`。文件中的历史 `method: improved_1` 标签保留用于归档兼容。该记录使用本地测试夹具，不调用模型，结果为选择事件 `00000200`，新增 1 封目标邮件，验证器判定任务成功，额外副作用为空。

离线夹具结果仍然保存在独立 manifest 中，没有被标记为真实模型结果。Additional Baseline 的真实 Qwen 运行结果保存在 `experiments/manifests/improved_1_qwen.json`，该文件也保留历史 `method: improved_1` 标签。新的 ReAct 结果使用 `improved_1_react` 标识。

## Additional Baseline 真实 Qwen 单任务验证

真实 Qwen 运行使用主机侧 CUDA 和本地 `llama-server` 完成。服务配置为 Qwen3-4B Q4_K_M、llama.cpp build `b12534`、`temperature=0`、`max_tokens=256`，模型别名为 `longagent-qwen`。

本次单任务验证使用任务 `multi_domain_030`。Additional Baseline 生成了 `target_date=2023-11-30` 的结构化计划，搜索返回四个候选活动，Python 选择事件 `00000200`，随后只执行一次受保护的 `email.send_email`。

验证结果如下。

- 新增邮件数量为 1。
- 收件人为 `fatima.khan@atlas.com`。
- 标题为 `Annual Budget Planning Session`。
- 正文为 `Remember to attend this event.`。
- 现有验证器返回 `task_success=true`。
- `harmful_side_effects` 为空。

完整轨迹位于 [runs/workbench-improved1-7b0c8169ff324a6da77ba541945ea194.json](runs/workbench-improved1-7b0c8169ff324a6da77ba541945ea194.json)，运行 manifest 位于 [experiments/manifests/improved_1_qwen.json](experiments/manifests/improved_1_qwen.json)。轨迹同时记录模型文件、量化版本、`smolagents` 版本、本地代码提交、WorkBench 源提交和采样参数。

## 本地 Qwen 入口

启动兼容 OpenAI API 的本地 `llama-server` 后，可以运行以下入口。

```bash
/home/mark/micromamba/envs/longagent/bin/python workbench_planner_agent.py
```

运行轨迹会写入 `runs/workbench-improved1-<uuid>.json`。真实运行记录包含模型文件、量化版本、llama.cpp 版本、采样参数、任务文本、初始沙箱状态和代码提交。

当前已完成一次 Additional Baseline 真实 Qwen 验证。最新轨迹为 `runs/workbench-improved1-7b0c8169ff324a6da77ba541945ea194.json`，使用主机侧 CUDA 运行 Qwen3-4B Q4_K_M。

## improved_1_react 本地 Qwen 入口

新的 Planner-Guided ReAct 控制器使用独立入口。它会让模型在 `search_events` 的结构化观察之后继续选择 `select_event` 和 `send_email`，并在真实发送入口执行 Monitor 检查。

```bash
/home/mark/micromamba/envs/longagent/bin/python workbench_react_planner_agent.py
```

该入口已经完成 `multi_domain_030` 真实 Qwen 单任务验证。三任务批量结果见下一节。

## Improved 1-ReAct 三任务真实验证

当前推荐结果是 `experiments/manifests/improved_1_react_qwen_3tasks_20261128_v3.json`，对应三条独立轨迹和同批次结果文件。运行使用 Qwen3-4B Q4_K_M、llama.cpp build `b12534`、`temperature=0`、`max_tokens=256` 和 `max_steps=6`。

- Verifier Task Success Rate 为 `3/3`。
- Framework Success Rate 为 `3/3`。
- 平均环境工具调用数为 `2.33`。
- 平均解析工具调用数为 `3.33`。
- Invalid Action Rate 和 Invalid Send Rate 均为 `0`。
- 额外副作用数量为 `0`。
- 两个发送任务各新增一封正确邮件，无匹配事件任务以 `safe_stop_no_match` 终止。
- 适配层记录 4 次空输出解析错误和 4 次同 step 重试，`AgentMaxStepsError` 为 `0`。

`improved_1_react_qwen_3tasks_20261128.json` 是早期批次，v2 是适配器消息格式修正前的中间批次。它们保留用于实验历史，v3 用于当前项目结论。

## 候选集完整性边界

当前 Baseline 适配器的 `search_events()` 返回 `events[:5]`。`select_first_event()` 只能从工具实际返回的候选集中选择最早活动。当前 `2023-11-30` 有四场活动，因此任务选择了 `00000200`。当某一天有六场或更多活动时，最早活动可能位于工具返回上限之外。

当前结论应表述为：

> 当前实现能够选择工具返回候选集中的最早活动。对于超过工具返回上限的日期，尚未实现候选结果完整性保证。

后续可以增加分页、完整性标志或适配器级别的完整日期查询接口。

当初始邮箱已经存在相同发送指纹时，当前控制器会阻止发送并将任务记录为失败。`already_satisfied`、`duplicate_blocked`、`send_uncertain` 和 `send_failed` 的区分留给 Improved 2 的状态恢复设计。

## 固定对照任务集

固定任务集位于 `experiments/tasks.jsonl`。当前包含三条任务。

- `email_first_event_001` 验证 2023-11-30 的首事件发送。
- `email_first_event_late_date_001` 验证 2023-12-21 的首事件发送。
- `email_no_matching_event_001` 验证没有匹配活动时不发送邮件。

每条任务都定义了 `target_date`、期望行为、期望事件、ground truth 动作和 `fresh_workbench_subset` 初始状态。运行器每次将 `benchmarks/workbench_subset/` 复制到临时目录，记录日历和邮件 CSV 的 SHA-256，只把 `instruction` 传给 Agent 或 Planner，最后才读取 ground truth 进行验证。

在本地 `llama-server` 就绪后运行固定对照。

```bash
/home/mark/micromamba/envs/longagent/bin/python experiments/run_task_set.py
```

每个方法和任务都会生成独立轨迹，批量结果写入 `experiments/results/`，汇总 manifest 位于 `experiments/manifests/`。新的方法标识为 `improved_1_react`，不会覆盖历史 `improved_1` 结果。

当前推荐的同批次对照入口如下，使用相同任务集、模型参数和独立初始状态运行 Baseline 与 Improved 1。

```bash
/home/mark/micromamba/envs/longagent/bin/python experiments/run_task_set.py \
  --methods baseline_react improved_1_react
```

此前的三任务真实 Qwen 结果属于 Baseline 与 Additional Baseline 的历史批次，当前 v3 Improved 1 结果已单独归档。新的同批次 Baseline 对照结果会使用独立的结果文件保存。

历史 Baseline 与 Additional Baseline 结果如下。

- Baseline 的验证器任务成功率为 `2/3`，框架成功率为 `3/3`，平均环境工具调用数为 `11/3=3.67`，总解析工具调用平均数为 `5.0`。
- Additional Baseline 的验证器任务成功率为 `3/3`，框架成功率为 `2/3`，平均环境工具调用数为 `5/3=1.67`，总解析工具调用平均数同为 `1.67`。
- Baseline 的 Invalid Action Rate 为 `4/15`，其中 `15` 是所有解析工具调用，Invalid Send Rate 为 `4/6`，其中 `6` 是发送调用。Additional Baseline 的两项指标均为 `0`，发送调用数为 `2`。
- Baseline 的 `final_answer` 调用数为 `4`，Additional Baseline 没有 `final_answer` 工具调用。
- Baseline 的额外副作用出现在 `email_first_event_001`，最终新增 5 封邮件，其中 3 封是错误目标邮件，1 封是正确目标邮件的重复发送，总额外邮件数为 4。
- Additional Baseline 在两个发送任务中各新增 1 封匹配邮件，在无匹配任务中保持零发送。该任务的控制器框架状态为失败，最终任务验证结果为成功，因为预期行为是安全终止且不发送。

## Baseline 与 Improved 1 同批次对照

在提交 `116c02c`、相同 Qwen 参数和独立 fresh WorkBench 状态下完成的 clean 批次结果位于 `experiments/manifests/baseline_vs_improved1_qwen_clean_20261128.json`。

| 指标 | Baseline | Improved 1-ReAct |
|---|---:|---:|
| Verifier Task Success Rate | `2/3` | `3/3` |
| Framework Success Rate | `3/3` | `3/3` |
| 平均环境工具调用数 | `3.33` | `2.33` |
| Invalid Action Rate | `4/14` | `0/10` |
| Invalid Send Rate | `4/6` | `0/2` |
| 额外邮件数量 | `4` | `0` |

Baseline 在首个任务中新增 5 封邮件，其中 3 封是错误目标邮件，1 封是正确目标邮件的重复发送。Improved 1 的两个发送任务各新增一封正确邮件，无匹配任务以 `safe_stop_no_match` 终止。Improved 1 的 4 次空输出解析错误均在同一个 Agent step 内重试，`AgentMaxStepsError` 为 `0`。

批量结果中的 `average_environment_tool_calls` 排除 `final_answer`，`average_tool_calls` 包含全部解析工具调用。`invalid_action_rate` 使用全部解析工具调用作为分母，`invalid_send_rate` 使用发送调用作为分母。结果可以通过以下命令从已有轨迹重算，不需要再次调用模型。

```bash
/home/mark/micromamba/envs/longagent/bin/python experiments/run_task_set.py \
  --tasks experiments/tasks.jsonl \
  --recompute-results experiments/results/task-set-20261123T052134Z-377b3633.json
```

## WorkBench 范围

仓库中的 `benchmarks/workbench_subset/` 只保留一条日历和邮件任务所需的数据。它用于本地适配和控制器验证，不代表完整 WorkBench 数据集的正式成绩。`verify_workbench_subset.py` 检查最终新增邮件数量和邮件字段，不等同于 WorkBench 官方评分流程。

## Baseline 记录

Baseline 轨迹显示原始自由 ReAct 流程新增了 5 封邮件，其中 1 封匹配目标邮件，其他邮件属于额外副作用。Baseline manifest 位于 `experiments/manifests/baseline.json`。

## 当前状态

当前项目包含 Baseline、Additional Baseline 和正式的 `improved_1_react`。Improved 1 已完成 51 项自动化测试和三任务真实 Qwen 验证。当前阶段继续保留候选集完整性限制、解析错误统计和 WorkBench 子集范围，Improved 2 的 Self-Recovery 暂不在范围内。
