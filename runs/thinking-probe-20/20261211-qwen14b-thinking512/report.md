# 20 模板固定样本：reasoning on / 512 决策评测

代码 `5aa8ee4f3c8187f05ee330b1c7214ade381e3898`。v2 与 Baseline 各 20 条，workers=2、max_iterations=15、max_execution_time=240.0、temperature=0；服务仅切换 reasoning on / 512，保持 41/41 GPU 层、Q8 KV、Flash Attention、两个 16K 槽位。

固定索引覆盖 20/21 个模板，每模板一条；不是随机抽样，样本准确率不作为全量准确率的无偏估计。off 数据来自既有归档：Baseline @ a7ecdb0，v2 @ 3182779；on 运行 @ 5aa8ee4。还存在 180s/240s 时限及 Baseline 输出 token 上限差异，表格用于工程筛选，不把差异完全归因于 thinking 开关。

## 核心 2×2 对照

| 版本 | 正确 /20 | 副作用错误 /20 | 运行错误 /20 | parse_errors | 20 条墙钟 /秒 | 210 条线性估计 /小时 |
|---|---:|---:|---:|---:|---:|---:|
| baseline_off | 3 | 15 | 1 | 0 | 无独立实测 | — |
| baseline_on | 5 | 14 | 0 | 0 | 696.50 | 2.03 |
| v2_off | 7 | 11 | 1 | 0 | 无独立实测 | — |
| v2_on | 8 | 10 | 0 | 0 | 1149.24 | 3.35 |

off 子集没有独立墙钟时间，不能从旧逐任务 executor 耗时精确还原。历史全量参考：Baseline 1326.06 秒（续跑 208 条，不含早先两条），v2 @3182779 为 2684.07 秒。on 的 210 条估计为本批墙钟 ×10.5，仅供排期。

## 四类维度

| 维度 | Baseline off | Baseline on | v2 off | v2 on |
|---|---:|---:|---:|---:|
| no_action | 0/5 | 2/5 | 0/5 | 1/5 |
| multi_action | 0/4 | 0/4 | 2/4 | 2/4 |
| cross_table_count | 0/1 | 0/1 | 0/1 | 0/1 |
| first_event | 0/1 | 1/1 | 0/1 | 1/1 |
| off_correct_seven | 2/7 | 1/7 | 7/7 | 3/7 |

多动作四例逐项：

| idx | v2 off 正确 | v2 on 正确 | Baseline on 正确 |
|---:|---|---|---|
| 140 | True | True | False |
| 181 | True | False | False |
| 190 | False | False | False |
| 202 | False | True | False |

off 正确七例中的回归索引：[20, 71, 160, 181]。期望写入、获准写调用轨迹（可能包含应用层拒绝）、CRM customer_name 参数、阻断原因与最终答复详见 regressions.json；逐任务四方对照见 paired_comparison.csv，最终状态以官方评分为准。

## 回归原因核对

- idx=20：邮件查询仅设置 date_min=2023-10-19，返回的截断结果没有目标邮件；随后使用未观察到的 ID 12345678 和 sender@example.com，后者被写前邮箱护栏阻断，最终没有预约会议。
- idx=71：用 due_date=2023-11-30 的精确日期过滤查找 overdue 任务，空结果被当作没有逾期任务，执行了 Good work this sprint 邮件分支；目标应为 Overdue tasks。
- idx=160：条件分支和负责人正确，但 next Friday 被写为 2023-12-01；官方目标 due_date 为 2023-12-08。
- idx=181：7 个目标 Lead 已删除，但把邮件接收人理解为客户而非 Nadia；未发送要求的 Reprioritising 邮件，因此整个任务仍失败。

本批 v2 on 唯一非空 customer_name 查询位于 idx=2，值为 Jessie Thomas，与任务中的客户名一致；四条回归未发现该字段误填。参数见 customer_name_filter_audit.json。

idx=30 首场会议提醒已突破，实际邮件收件人、标题与正文匹配官方目标。idx=11 仍未突破：无参数 search_tasks 返回 No search parameters provided，模型未继续构造有效查询或创建 CRM 记录。

## 思考健康度

- baseline_on：API 调用 76，结束原因 {'tool_calls': 56, 'stop': 20}；content think 泄漏 1，工具参数 think 泄漏 0；执行/请求超时 0/20，整例墙钟超过 240 秒 0/20。
  服务端预算耗尽事件 34，自然结束事件 42，耗尽比例 0.4474；reasoning_content 重新分词接近 512（>=500）的调用 36，比例 0.4737。
- v2_on：API 调用 123，结束原因 {'stop': 43, 'tool_calls': 80}；content think 泄漏 0，工具参数 think 泄漏 0；执行/请求超时或实际超预算 1/20（显式超时错误0），整例墙钟超过 240 秒 1/20。
  服务端预算耗尽事件 62，自然结束事件 61，耗尽比例 0.5041；reasoning_content 重新分词接近 512（>=500）的调用 65，比例 0.5285。

服务端预算比例按思考段结束事件统计，排除预检；SDK 内部重试可能产生额外服务端事件。重新分词为近似交叉检查，不等于服务端预算计数。max_execution_time 的原实现不含 Planner 阶段，且在轮次边界检查；执行超时和整例墙钟超过 240 秒分开统计。原始 request/response、reasoning_content、usage、finish_reason 均保留在 api/。

## Go / No-Go

结论：**No-Go**。v2 正确 8/20，较 Baseline on 净领先 3 条，较归档 off 净增 1 条。

运行前已冻结规则：v2>=11/20、领先 Baseline on>=3 条，并且运行错误<=2/20、执行/请求超时<=1/20、解析错误和正文/工具参数 think 泄漏为 0；10/20 归入未达 Go 门槛。

最终服务 PID 1503783，reasoning off，健康 ok。源码、模型、third_party 和 553 份既有历史文件哈希不变，旧活动服务日志只追加退出信息，原始前缀与快照保留。原版官方评分器独立复核本轮40/40一致，含 off 对照共80条。

产物：verified_cases.csv、paired_comparison.csv、verified_summary.json、api_diagnostics.csv、thinking_health.json、regressions.json、decision.json、provenance.json。

## 最终复核补充

v2 on 新增正确索引为 [2, 30, 80, 156, 202]，失去正确索引为 [20, 71, 160, 181]，新增5条、回归4条，净增1条。相对日期四例中仅80转正，111和120仍错，160回归。

Baseline idx132 第3次API响应正文含思考文本及关闭 think 标签，是运行期泄漏；预检阶段没有泄漏。v2 所有123次API均无正文或工具参数泄漏。Planner20/20正常JSON，fallback0，无length结束。

v2 idx181 的 executor elapsed=254.299秒、整例墙钟275.429秒，error为空。它在最后一次API返回后结束，原循环未再检查240秒，因此显式超时错误为0，但实测执行超预算为1，Go/No-Go的执行超时计数按1保守记录，仍不改变No-Go结论。
