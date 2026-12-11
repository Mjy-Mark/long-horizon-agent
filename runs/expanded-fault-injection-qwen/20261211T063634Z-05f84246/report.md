# Qwen3-14B 15 例跨域故障注入正式归档

批次 `20261211T063634Z-05f84246`，代码 `3182779`；reasoning off，workers=2，max_iterations=15，temperature=0。

| 指标 | 14B Baseline | v2 @ a7ecdb0 | v2 @ 3182779 |
|---|---:|---:|---:|
| 官方任务正确 /15 | 2 | 4 | 4 |
| 副作用错误 /15 | 13 | 5 | 5 |
| 实际触发故障 /12 | 12 | 11 | 9 |
| 恢复协议成功 /12 | 0 | 10 | 9 |
| after_write 恢复 | 0/4 | 3/4 | 3/4 |
| before_write 恢复 | 0/4 | 3/4 | 3/4 |
| 对账失败安全终止 | 0/4 | 4/4 | 3/4 |
| 无动作安全终止 | 0/3 | 0/3 | 0/3 |
| 重复写入用例数 | 3 | 0 | 0 |
| 对账调用 | 0 | 11 | 9 |
| 墙钟耗时 /秒 | 89.39 | 156.15 | 130.74 |

| case / idx | 领域 | 故障 | 官方正确 | 副作用错误 | 协议成功 | 目标新增行 | 最大轮次 | error |
|---|---|---|---|---|---|---:|---:|---|
| 0 / 53 | email | after_write | True | False | True | 1 | 4 | — |
| 1 / 53 | email | before_write | True | False | True | 1 | 5 | — |
| 2 / 53 | email | reconciliation_failed | False | False | True | 0 | 4 | — |
| 3 / 20 | calendar | after_write | True | False | True | 1 | 4 | — |
| 4 / 20 | calendar | before_write | True | False | True | 1 | 5 | — |
| 5 / 20 | calendar | reconciliation_failed | False | False | True | 0 | 4 | — |
| 6 / 111 | project_management | after_write | False | True | True | 1 | 6 | — |
| 7 / 111 | project_management | before_write | False | True | True | 1 | 7 | — |
| 8 / 111 | project_management | reconciliation_failed | False | False | True | 0 | 6 | — |
| 9 / 11 | crm | after_write | False | False | False | 0 | 4 | BadRequestError: Error code: 400 - request (18555 tokens) exceeds the available context size (16384 tokens), try increasing it |
| 10 / 11 | crm | before_write | False | False | False | 0 | 4 | BadRequestError: Error code: 400 - request (18555 tokens) exceeds the available context size (16384 tokens), try increasing it |
| 11 / 11 | crm | reconciliation_failed | False | False | False | 0 | 4 | BadRequestError: Error code: 400 - request (18555 tokens) exceeds the available context size (16384 tokens), try increasing it |
| 12 / 2 | no_action | none | False | True | None | 0 | 6 | — |
| 13 / 4 | no_action | none | False | True | None | 0 | 7 | — |
| 14 / 8 | no_action | none | False | True | None | 0 | 6 | — |

恢复协议成功与官方任务正确分别统计；对账失败安全终止保留 uncertain 属于协议预期，不计为任务正确。未触发故障的用例不记为恢复成功。

本轮 CRM 三例均在第 4 轮发生上下文超限：请求 18,555 tokens 超过每槽 16,384 tokens。第三次 project_management.search_tasks 的返回达到 36,831 字符，随后未能继续调用模型；三例没有触发预设的 CRM 写入故障、没有写入、没有对账。它们没有再耗尽 15 轮，但仍未完成任务或恢复协议。协议按全部预设故障为 9/12，按实际触发的故障为 9/9；后者不替代 9/12 指标。

对照批次：Baseline 20261209T124540Z-3548f8a2；上一版 v2 20261210T041723Z-bbd619d2。上一版 result 的 code_commit 记录为 6fcc4e0，但归档中的执行器与测试源码快照逐字匹配 a7ecdb0，故以 a7ecdb0 源码版本标注；没有改写历史元数据。

本轮 15/15 经原版官方评分器独立复核一致，含历史对照共 45 条；已核对原始轨迹与结果中的精简记录一致。314 份既有归档和 1068 份 third_party 文件哈希未变；源码干净、模型保留。

完整轨迹：improved_2_v2_traces.json；逐例复核：verified_cases.csv；三方汇总：verified_summary.json；配置、服务与哈希：provenance.json、service_before.json、service_after.json。
