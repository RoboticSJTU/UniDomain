# 第五周：15 个原失败任务最终结果

本表对应冻结清单
[`prepared_failure15_v8/prepared_manifest.json`](prepared_failure15_v8/prepared_manifest.json)。
`通过`表示候选计划同时通过精确 PDDL 回放、定向物理图回放和物理不变量检查；
它不是机器人实机执行成功率。

| 序号 | 任务 | 门控后的处理 | 实际新增 GPT-4.1 调用 | 最终结果 |
|---:|---|---|---:|---|
| 1 | Desktop-16 | 保留初始状态和目标，只重新规划 | 0 | 通过；7 步 |
| 2 | Desktop-17 | 保留初始状态和目标，只重新规划 | 0 | 通过；7 步 |
| 3 | Desktop-18 | 将“书在 rack 上、宏观也在 table 上”投影为最近支撑关系，再重新规划 | 0 | 通过；7 步 |
| 4 | Desktop-19 | 保留初始状态和目标，只重新规划 | 0 | 通过；7 步 |
| 5 | Desktop-20 | 门控要求重新识别目标书；按用户决定放弃该任务 | 未运行（名义 1 次） | 放弃，不计入已运行任务 |
| 6 | Kitchen-12 | 只复核红、橙两个盘子的直接支撑；确认二者分别在 rack 槽位中，再重新规划 | 1 | 通过；8 步 |
| 7 | Kitchen-13 | 删除 plate→table 的宏观祖先边，保留各 plate→rack 的最近支撑边，再重新规划 | 0 | 通过；8 步 |
| 8 | Combination-8 | 从自然语言中的明确上下顺序确定性重建完整目标，再重新规划 | 0 | 通过；25 步 |
| 9 | Combination-16 | 只复核红盘子的直接支撑，其余状态锁定 | 1 | 通过；6 步 |
| 10 | Combination-18 | 只复核红盘子的任务相关直接支撑；保留既定的任务相关场景剪枝口径 | 1 | 通过；6 步 |
| 11 | Combination-19 | 分别复核完整目标和黄盘子的直接支撑 | 2 | 通过；6 步 |
| 12 | Combination-36 | 保留初始状态和目标，只重新规划 | 0 | 通过；21 步 |
| 13 | Combination-38 | 删除积木到 table 的宏观祖先边，保留真实的相邻积木支撑链，再重新规划 | 0 | 通过；21 步 |
| 14 | Combination-39 | 删除积木到 table 的宏观祖先边，保留真实的相邻积木支撑链，再重新规划 | 0 | 通过；21 步 |
| 15 | Combination-40 | 保留初始状态和目标，只重新规划 | 0 | 通过；21 步 |

## 汇总

- 实际运行 14 个任务，14 个都生成了通过三重符号验收的候选计划。
- Desktop-20 按用户决定未运行，因此不能写成“15/15 修复成功”。
- 14 个已运行任务合计新增 5 次 GPT-4.1 调用。
- C38 和 C39 不再让额外 VLM 重写整座积木塔；二者都使用确定性最近支撑投影，计划按黄/红顶层、紫/橙中层、绿/蓝底层的顺序拆塔。
- 旧的 C38 v3 和 C39 v2 虽通过三重符号检查，但其 VLM 支撑链与图像上下关系相反，属于“错误初态上的符号自洽”，不得作为成功结果；本表只采用 v8。

## 逐任务证据

每个已运行任务的目录均包含：

- `run_manifest.json`：门控路线、实际调用次数和验收结论；
- `reconstruction_result.json`：重建状态与变更；
- `accepted_problem.pddl`：被验收的问题；
- `accepted_plan.txt`：被验收的计划；
- `planner/exact_pddl_validation.json`；
- `planner/graph_certificate.json`；
- `planner/physical_invariant_validation.json`。

统一结果目录为 [`live_failure15_v8`](live_failure15_v8)。
