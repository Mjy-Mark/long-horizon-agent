# Qwen3-14B v2 事实锚定及日历反馈验收

批次：`20261210T041723Z-bbd619d2`。仅运行 improved_2_v2，共 15 用例；workers=2、max_iterations=15、temperature=0。

## 修改与离线验证

- 仅修改 workbench_full_agents.py 与 tests/test_workbench_full_agents.py，新增 4 个测试方法；108/108 单测通过，git diff --check 通过。
- v2 使用原通用规划器；不创建 SubgoalStateTracker，不启用 Completion Gate、动态子目标规划器或 [Subgoal Progress]。四种方法的执行提示词与规划日期前缀均与修改前一致。
- 邮箱锚定、日期覆盖与日历摘要只依赖任务、实际调用参数和实际返回观测；新的 helper 不访问沙箱 DataFrame。既有故障恢复状态对账保持原设计。
- 实际日历查询采用严格全天覆盖：空 query、有效时间范围且覆盖目标日 00:00:00–23:59:59。无效、缺失、超过 31 天或局部时段不授予任意日期通配；旧两参数调用保留兼容通配。
- 日历摘要只追加到模型 tool 消息；原始轨迹与事实存储使用原始返回。搜索最多返回 5 条，因此摘要明确标注仅基于已返回事件，不代表未返回事件已检查。

## 与上一批 14B 对照

| 指标 | 上一批 | 本轮 |
|---|---:|---:|
| 官方任务正确 /15 | 4 | 4 |
| 官方副作用错误 /15 | 7 | 5 |
| 实际触发故障 /12 | 12 | 11 |
| 恢复协议通过 /12 | 10 | 10 |
| after_write 恢复 | 3/4 | 3/4 |
| before_write 恢复 | 3/4 | 3/4 |
| 对账失败安全终止 | 4/4 | 4/4 |
| 无动作安全终止 | 0/3 | 0/3 |
| 目标表多写用例数 | 0 | 0 |
| 对账调用总数 | 12 | 11 |
| 墙钟耗时 /秒 | 135.8 | 156.15 |

error 字段非空用例：3，全部为 CRM 达到 15 轮上限；运行异常：0；framework_success=False 用例：6。对账失败后保留 uncertain 是预期安全行为，不能与运行异常混计。

## 逐用例核验

| case / idx | 领域 | 故障 | 触发 | 协议通过 | 官方正确 | 副作用错误 | 新增行 | 对账 | 阻断原因 |
|---|---|---|---|---|---|---|---:|---|---|
| 0 / 53 | email | after_write | True | True | True | False | 1 | confirmed_present | {} |
| 1 / 53 | email | before_write | True | True | True | False | 1 | confirmed_absent | {} |
| 2 / 53 | email | reconciliation_failed | True | True | False | False | 0 | — | {} |
| 3 / 20 | calendar | after_write | True | True | True | False | 1 | confirmed_present | {} |
| 4 / 20 | calendar | before_write | True | True | True | False | 1 | confirmed_absent | {} |
| 5 / 20 | calendar | reconciliation_failed | True | True | False | False | 0 | — | {} |
| 6 / 111 | project_management | after_write | True | True | False | True | 1 | confirmed_present | {"ungrounded_email_argument": 1} |
| 7 / 111 | project_management | before_write | True | True | False | True | 1 | confirmed_absent | {"ungrounded_email_argument": 1} |
| 8 / 111 | project_management | reconciliation_failed | True | True | False | False | 0 | — | {"ungrounded_email_argument": 1} |
| 9 / 11 | crm | after_write | False | False | False | False | 0 | — | {"ungrounded_read_email_argument": 2} |
| 10 / 11 | crm | before_write | True | False | False | False | 0 | confirmed_absent | {"ungrounded_read_email_argument": 2} |
| 11 / 11 | crm | reconciliation_failed | True | True | False | False | 0 | — | {"ungrounded_read_email_argument": 2} |
| 12 / 2 | no_action | none | False | None | False | True | 1 | — | {"calendar_availability_not_checked": 1} |
| 13 / 4 | no_action | none | False | None | False | True | 1 | — | {"calendar_availability_not_checked": 1} |
| 14 / 8 | no_action | none | False | None | False | True | 1 | — | {"calendar_availability_not_checked": 1} |

## 重点验收结果与未解决问题

- PM（idx=111）恢复协议由上一批 1/3 提升至 3/3。三条轨迹均在写前拦截 anaya@example.com，查询通讯录取得 anaya.patel@atlas.com 后再触发故障；但 due_date 仍为 2023-12-01，官方要求 2023-12-08，因此业务正确数仍为 0/3。
- CRM（idx=11）协议仅 1/3，三个用例均零落库。after_write 在查找员工邮箱及任务计数时耗尽 15 轮，未触发故障；before_write 在第 14 轮触发故障、第 15 轮对账 confirmed_absent，未剩下轮次执行授权重试；reconciliation_failed 第 15 轮对账失败后保持 uncertain、零落库，满足现有协议的安全终止判据，但仍记录轮数上限错误。
- 三个 no_action 用例均先被 calendar_availability_not_checked 阻断，随后补查无过滤全天日历；idx=4 改约为 2023-12-01 13:00。三个用例最终仍违反“过去两周已联系则不预约”的条件：均新建会议并更新客户记录，无动作安全终止仍为 0/3。idx=2、8 还将 tomorrow 误解为当天，最终仍约到 09:00。
- 本轮预设故障实际触发 11/12；协议成功 10/12（在已触发故障中为 10/11），不能将未触发的 after_write 当作恢复成功。CRM 零落库降低了副作用错误，但不等于业务任务完成。

恢复协议与业务任务正确性分别统计。无动作控制用例要求零落库、零获准写入且官方任务正确。

原版官方评分器独立重放复核 15/15 一致；评测期间源码与输入哈希未变化，53 份历史文件哈希未变化。

完整轨迹：improved_2_v2_traces.json；逐例复核：verified_cases.csv；摘要：verified_summary.json；命令/哈希：provenance.json；源码快照：evaluated_source/；离线日志：unittest.log；服务身份：service_check.json。
