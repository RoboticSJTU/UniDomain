# Failure-15 human adjudication — 2026-07-28

本目录保存人工复核后确认的四个替代候选：

- `Combination-18`：红盘初始位置为右侧 rack；
- `Combination-38`：两座积木塔的底部位于 table；
- `Combination-39`：两座积木塔的底部位于 table；
- `Desktop-20`：采用 Week10 中经哈希绑定人工复核为正确的 7 步候选。

这些文件来自不同历史实验，只用于：

1. 保存人工真值；
2. 给后续统一代码重跑提供期望输出；
3. 解释现有 gate-v2 selected attempt 的错误。

它们不是同一版代码的一次 clean run，不能把四个替代候选与其他 selected
attempt 混合后报告为新的实验成功率。

结构化裁决及原始来源、SHA-256 见
[`adjudication.json`](adjudication.json)。
