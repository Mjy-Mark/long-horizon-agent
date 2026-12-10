# Qwen3-14B 官方 WorkBench 210 条正式对照

批次：`20261210-qwen14b-baseline-v2`；代码：`a7ecdb038c4156fd4f6d3967a8794cda4c31ac31`。Baseline 与 Improved 2 v2 各 210 条，共 420 条。

配置：Qwen3-14B Q4_K_M，longagent-qwen，workers=2，max_iterations=15，temperature=0，domains_mapped；两个 16384-token 槽位。未注入人为故障。

## 官方指标

| 指标 | Baseline | Improved 2 v2 |
|---|---:|---:|
| 任务正确数 /210 | 38 | 54 |
| 准确率 /% | 18.1 | 25.71 |
| 副作用错误数 /210 | 153 | 141 |
| 无副作用错误数 /210 | 19 | 15 |
| error 字段非空数 | 16 | 4 |
| 阻断写调用总数 | 0 | 207 |
| 对账调用总数 | 0 | 0 |
| 解析错误总数 | 0 | 0 |
| 平均工具调用数 | 5.186 | 6.79 |
| 墙钟耗时 /秒 | 1326.06 | 2562.24 |
| 无动作任务 | 0/41 | 1/41 |
| 需要动作的任务 | 38/169 | 53/169 |
| 至少两个动作的任务 | 0/46 | 3/46 |

## 运行错误与配对结果

- baseline：上下文相关错误 0，轮数上限 16，其他错误 0；只读邮箱阻断 0，tool_rejected 0。索引与完整错误见 verified_summary.json 和 verified_cases.csv。
- improved_2_v2：上下文相关错误 0，轮数上限 4，其他错误 0；只读邮箱阻断 88，tool_rejected 0。索引与完整错误见 verified_summary.json 和 verified_cases.csv。

配对结果：两者均正确 34；仅 v2 正确 20；仅 Baseline 正确 4；两者均错误 152。

## 可追溯性

- 代码在启动前已由 a7ecdb0 提交固定。108 项离线测试通过。原有 Baseline 索引 0、1 的检查点保留，续跑其余 208 条；v2 全量运行。Baseline 的 wall_clock_seconds 为本次续跑耗时，不含此前两条的推理时间。
- 使用原版 WorkBench is_correct / has_side_effects 独立复核 420/420 一致；预测 CSV、检查点、轨迹逐索引一致。
- 已记录的 202 份源码/输入哈希保持一致，288 份其他批次历史文件未变化。
- 正确性按官方状态比较且要求 error 为空；副作用按官方环境状态评分。framework_success 或模型宣称完成均不替代任务正确性。
- 14B 模型身份、实际服务参数及源码/数据哈希见 provenance.json；执行命令、PID、退出状态见 process_status.json；原始日志见 evaluation.log。
- 原始逐条轨迹：baseline_traces.json、improved_2_v2_traces.json；官方格式预测：两个 predictions.csv；独立复核：verified_cases.csv；逐任务对照：paired_comparison.csv。
- 按任务模板分组的正确数、副作用错误数与运行错误数见 template_metrics.csv。
