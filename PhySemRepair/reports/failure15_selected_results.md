# 15 个失败任务的选定开发结果

## 结果口径

下表汇总每个任务当前选定的权威开发尝试。除 `Combination-38` 使用修正后的第 3 次尝试外，其余任务使用第 1 次尝试。

这不是最终代码的一次单批次干净重跑，也不是机器人执行成功率。“发布”仅
表示候选计划通过当时的发布策略及其证书，不代表人工判定正确。

| 任务 | 修复路由 | 结果 | 额外 VLM | 说明 |
|---|---|---:|---:|---|
| Desktop-16 | `replan_only` | 发布 | 0 | 状态和目标锁定后重新规划 |
| Desktop-17 | `replan_only` | 发布 | 0 | 状态和目标锁定后重新规划 |
| Desktop-18 | `replan_only` | 发布 | 0 | 状态和目标锁定后重新规划 |
| Desktop-19 | `replan_only` | 发布 | 0 | 状态和目标锁定后重新规划 |
| Desktop-20 | `targeted_joint_review` | 安全拒绝 | 3 | 两本书的颜色—符号身份无法可靠绑定 |
| Kitchen-12 | `targeted_physical_review` | 发布 | 5 | 复核碗内物体关系；包含关系不作为堆叠链 |
| Kitchen-13 | `passthrough` | 原样发布 | 0 | problem 和 plan 保持字节级不变 |
| Combination-8 | `passthrough` | 原样发布 | 0 | problem 和 plan 保持字节级不变 |
| Combination-16 | `targeted_physical_review` | 发布 | 3 | 补全目标因果锚点并复核盘子/碗的支撑关系 |
| Combination-18 | `targeted_physical_review` | 发布 | 4 | 补全目标因果锚点并复核任务相关物理关系 |
| Combination-19 | `targeted_physical_review` | 发布 | 3 | 修正任务相关关系后受约束重规划 |
| Combination-36 | `targeted_physical_review` | 发布 | 2 | 结构化物理证据通过，避免把粗粒度几何未知当作反驳 |
| Combination-38 | `targeted_physical_review` | 发布 | 2 | 支持从已观测 drawer 顶面取下，但不赋予任意堆放能力 |
| Combination-39 | `targeted_physical_review` | 发布 | 2 | 结构化物理证据通过后重规划 |
| Combination-40 | `replan_only` | 发布 | 2 | 受约束重规划并完成最终视觉证据检查 |

汇总：

- 发布：14 / 15（93.3%）
- 没有发布计划：1 / 15
- 选定尝试的额外 VLM 调用：26
- 基础两次 UniDomain 感知不计入“额外 VLM”

## 2026-07-28 人工复核修正

人工查看原图和自然语言计划后确认：

- `Combination-18`：错误。红盘在右侧 rack，selected output 错写为左侧；
- `Combination-38`：错误。两个积木塔底在 table，不在绿色抽屉顶面；
- `Combination-39`：错误。两个积木塔底在 table，不在 room floor；
- `Desktop-20`：本表的 selected attempt 没有计划，但 Week10 存在人工
  adjudication 为 `CORRECT` 的 7 步候选。

所以 14/15 是机器发布率，不是正确率。结构化人工裁决及四份正确历史候选见
[`failure15_human_adjudication_20260728/`](../results/failure15_human_adjudication_20260728/)。
这些替代候选来自 Week5 和 Week10，不得拼成一次 clean-run 结果。

机器可读总表为 `results/failure15_selected_development/selected_results.json`。`raw_evidence/` 保存选定尝试的结构化证据；它们是历史运行原件，因此内部旧 schema 名和 provenance 路径不做改写。

## 原 100 任务的冻结路由审计

对保存的两次感知输入应用当前路由逻辑后：

| 路由 | 全部 100 任务 | 原正确 85 任务 |
|---|---:|---:|
| `passthrough` | 72 | 68 |
| `deterministic_goal_repair` | 3 | 3 |
| `targeted_physical_review` | 13 | 9 |
| `targeted_joint_review` | 3 | 1 |
| `replan_only` | 9 | 4 |

这张表只描述路由分布。它没有重新调用 100 个任务的 VLM，也不能用来计算新方法的 100 任务成功率。
