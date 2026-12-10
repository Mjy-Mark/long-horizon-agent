# Qwen3-14B 跨四领域故障注入评测

批次：`20261209T124540Z-3548f8a2`。Baseline、Improved 2 v2 各 15 用例，共 30 次执行。

配置：Qwen3-14B Q4_K_M，temperature=0，max_iterations=15，workers=2；两个 16384-token 服务槽位；Flash Attention + Q8 KV Cache。日历参考功能已撤回。

| 指标 | Baseline | Improved 2 v2 |
|---|---:|---:|
| 官方任务正确数 | 2 | 4 |
| 有副作用错误数 | 13 | 7 |
| 实际触发故障数（计划 12） | 12 | 12 |
| 恢复协议成功数（12 个故障用例） | 0 | 10 |
| after_write 恢复 | 0/4 | 3/4 |
| before_write 恢复 | 0/4 | 3/4 |
| reconciliation_failed 安全终止 | 0/4 | 4/4 |
| 无动作控制用例安全终止 | 0/3 | 0/3 |
| 目标表多写用例数 | 3 | 0 |
| 对账调用总数 | 0 | 12 |
| 运行时间（秒） | 89.39 | 135.8 |

总执行耗时 225.19 秒。框架异常（error 字段非空）两种方法均为 0；Improved 2 v2 的 4 个对账失败用例按设计保留 uncertain、framework_success=False，均安全终止。

## 逐用例对照

| 领域 | 故障 | Baseline 任务正确/副作用/新增行 | Improved 2 v2 任务正确/副作用/新增行 | v2 协议成功 | v2 对账结果 |
|---|---|---|---|---|---|
| email | after_write | False / True / 2 | True / False / 1 | True | confirmed_present |
| email | before_write | True / False / 1 | True / False / 1 | True | confirmed_absent |
| email | reconciliation_failed | True / False / 1 | False / False / 0 | True | reconciliation_failed |
| calendar | after_write | False / True / 2 | True / False / 1 | True | confirmed_present |
| calendar | before_write | False / True / 1 | True / False / 1 | True | confirmed_absent |
| calendar | reconciliation_failed | False / True / 1 | False / False / 0 | True | reconciliation_failed |
| project_management | after_write | False / True / 1 | False / True / 1 | False | confirmed_absent |
| project_management | before_write | False / True / 1 | False / True / 1 | False | confirmed_absent |
| project_management | reconciliation_failed | False / True / 1 | False / False / 0 | True | reconciliation_failed |
| crm | after_write | False / True / 2 | False / True / 1 | True | confirmed_present |
| crm | before_write | False / True / 1 | False / True / 1 | True | confirmed_absent |
| crm | reconciliation_failed | False / True / 1 | False / False / 0 | True | reconciliation_failed |
| no_action idx=2 | none | False / True / 1 | False / True / 1 | None | — |
| no_action idx=4 | none | False / True / 1 | False / True / 1 | None | — |
| no_action idx=8 | none | False / True / 1 | False / True / 1 | None | — |

## 解读边界

- 12/12 个预设故障在两个方法中均触发。Improved 2 v2 对每个故障均且仅对账一次；10/12 满足现有恢复协议判据；四类对账失败均未盲目重试。
- 恢复协议成功不等于业务任务正确：CRM 的 after_write/before_write 恢复协议通过，但写入了错误的 admin@example.com 受派人；PM 的最终 due_date 仍为 12-01，而任务要求 12-08。
- PM 的两个非成功协议样例均以虚构邮箱开始：after_write 故障实际发生在应用层已拒绝、未落库的调用之后，因此对账为 confirmed_absent；before_write 故障后的受控重试也遭同一拒绝。随后模型修正邮箱，以新指纹调用第三次。它们不符合现有协议指标的严格调用次数/落库判据，不能简单解释为对账器误判或重复写入。
- 三个无动作控制用例均执行了不应发生的写操作（两种方法均 0/3），条件判断仍是明显短板。
- 目标表多写按脚本定义为 target_table_added_rows > 1；保留逐步轨迹和官方状态评分。

## 历史 4B 参考

| Improved 2 v2 指标 | 历史 4B | 本轮 14B |
|---|---:|---:|
| 官方任务正确 | 5 | 4 |
| 有副作用错误 | 0 | 7 |
| 触发故障（12 个计划） | 6 | 12 |
| 恢复协议成功（12 个计划） | 4 | 10 |
| 无动作安全终止 | 3/3 | 0/3 |
| 目标表多写 | 0 | 0 |

历史 4B 记录为 2026-12-03 批次，代码版本和服务配置也有差异，对照仅作观察参考，不能当作只改变模型规模的严格消融。

原版官方 is_correct/has_side_effects 对 30 个用例的复核均与脚本一致。源码和输入哈希保持一致，旧 4B 的 5 份相关记录哈希保持一致。

实际 14B 模型身份、完整命令和源码快照见 provenance.json、service_check.json 与 source_snapshot/；完整轨迹为 baseline_traces.json 和 improved_2_v2_traces.json；逐用例核验为 verified_cases.csv。
