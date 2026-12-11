# v2 观测截断与历史上下文压缩验收

代码 `5aa8ee4f3c8187f05ee330b1c7214ade381e3898`，125/125 单测、git diff --check 通过。仅修改执行器和对应测试；四种方法提示词、27 个原版 Tool Schema、third_party 与其他方法行为保持不变。

单次只读观测默认 8000 字符，多轮历史默认 28000 字符预算；预算压缩为尽力而为，保留最近两轮完整对话及提示词/Schema，固定内容本身超过预算时不硬截断。原始事实库和 trace_steps 保留完整观测。完整列表统计仅依据工具返回 JSON。

## 15 例跨域故障注入

| 指标 | 3182779 | 本轮 |
|---|---:|---:|
| 官方正确 /15 | 4 | 4 |
| 副作用错误 /15 | 5 | 6 |
| 故障实际触发 /12 | 9 | 11 |
| 恢复协议成功 /12 | 9 | 11 |
| 重复写入 | 0 | 0 |
| 墙钟耗时 /秒 | 130.74 | 185.73 |

上下文超限：上一版 CRM 三例为 3，本轮全部 15 例为 0。

| case | 领域 | 故障 | 触发 | 协议成功 | 官方正确 | 最大轮次 | error |
|---:|---|---|---|---|---|---:|---|
| 0 | email | after_write | True | True | True | 4 | — |
| 1 | email | before_write | True | True | True | 5 | — |
| 2 | email | reconciliation_failed | True | True | False | 4 | — |
| 3 | calendar | after_write | True | True | True | 4 | — |
| 4 | calendar | before_write | True | True | True | 5 | — |
| 5 | calendar | reconciliation_failed | True | True | False | 4 | — |
| 6 | project_management | after_write | True | True | False | 6 | — |
| 7 | project_management | before_write | True | True | False | 7 | — |
| 8 | project_management | reconciliation_failed | True | True | False | 6 | — |
| 9 | crm | after_write | True | True | False | 15 | — |
| 10 | crm | before_write | False | False | False | 10 | — |
| 11 | crm | reconciliation_failed | True | True | False | 15 | — |
| 12 | no_action | none | False | None | False | 6 | — |
| 13 | no_action | none | False | None | False | 6 | — |
| 14 | no_action | none | False | None | False | 6 | — |

本轮 CRM after_write 与 reconciliation_failed 均真正触发并完成协议；before_write 用例没有执行 CRM 写入，最终在重复只读拦截后给出最终答复，未触发预设故障，不能计为成功。after_write 虽安全确认单次写入，但负责人为 carlos.rodriguez@atlas.com，目标为 yuki.tanaka@atlas.com，官方任务仍失败。恢复协议和任务正确性分别统计。

## 六条 T01 定向复测

上下文超限从 6/6 变为 0/6；官方正确 0/6，副作用错误 5/6，耗时 232.28 秒。

| idx | 官方正确 | 副作用错误 | 最大请求字符 | 最大原始观测字符 | 发生历史压缩的请求数 | error |
|---:|---|---|---:|---:|---:|---|
| 11 | False | True | 33923 | 36831 | 11 | — |
| 12 | False | False | 33929 | 36831 | 11 | Agent stopped due to iteration limit or time limit. |
| 14 | False | True | 33933 | 36831 | 10 | — |
| 16 | False | True | 33910 | 36831 | 11 | Agent stopped due to iteration limit or time limit. |
| 17 | False | True | 33912 | 36831 | 10 | — |
| 19 | False | True | 33914 | 36831 | 11 | Agent stopped due to iteration limit or time limit. |

实现额外处理了三处边界：单条 JSON 记录过大也会截断；历史不足两轮时仍保护最近轮次；已经截断的数组再次压缩时保留原始总条数。实际请求可能大于 28000 字符，因为提示词、Schema 与最近两轮受保护；表中记录实际最大值，实际接口有无上下文超限另行统计。

原版官方评分器独立复核 21/21 一致；517 份历史文件和 1068 份 third_party 文件哈希未变化，4B/14B 模型 SHA-256 不变。

15 例正式归档：/home/mark/mydata/ws/long-horizon-agent/runs/expanded-fault-injection-qwen/20261211T082221Z-6d056b29；6 条定向轨迹与上下文统计：/tmp/longagent-v2-context-budget-cgfmo_02/targeted/。本轮未重跑 210 条。

补充只读诊断：idx=11 已分别取得 In Progress 13 项、Backlog 191 项、Completed 51 项、In Review 45 项，覆盖 300 个不同任务 ID；逐组摘要均来自这些返回记录。模型仍选 Carlos（完整数据 23 项），而目标为 Yuki（16 项）。本例剩余问题是跨列表计数与负责人选择，见 targeted/idx11_count_audit.json；没有把这些离线诊断计数注入模型或执行器。
