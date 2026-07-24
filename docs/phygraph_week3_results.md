# PhyGraph-PDDL Week 3 Formal v2 结果

## 结论

第三周的正式 smoke study 已完成，但结果支持的是一个较窄且可证伪的结论：

> 在冻结的 3 个 closed-inventory 场景上，将 anchor target 与 relation mode 分开，并用共享类型约束合并同一 anchor 的 `inside/direct_support`，能消除 4 个相对 legacy exclusive-location Oracle/compiler 的 planning-relevant operational mismatch，使 plan found 从 2/9 提高到 5/9；当前数据没有证明 `direct_support` 在物理上为假，也没有证明 global consistency 优于等价的 typed-local baseline。

这不是强泛化结果，也不是在线执行失败修复结果。

## 协议完整性

- inference 与 evaluation 使用两个不同的 hash-locked study manifest；resolver 进程不接收 Week-2 gold manifest、evaluation artifact 或 Oracle path。
- inference-only Week-2 release 只包含 9 个 candidate 和 9 个 run manifest；文件打开监控测试覆盖全部 9 个 candidate。
- `matrix_audit.json` 验证恰好 27 个唯一 run，三策略对同一 `(scene, sample)` 使用完全相同的 candidate、context、catalog、config、study 和 provenance。
- 每个 resolver 在规划前后复验 Python 3.10.20/platform，以及 Fast Downward 23.06 的入口脚本、release binary、version、Git commit 和 clean worktree；Conda explicit 与 pip-freeze 是 hash-locked snapshot 文件，不是逐 run 重新采集的 live package attestation。
- 收尾时另行只读执行 `conda list --explicit` 与 `pip freeze --all`，输出分别与两个 snapshot 逐字节一致；这只能证明收尾时环境一致，不能证明每个 run 期间依赖从未短暂变化。
- 计划回放要求 predicted compiler goal 与 Oracle replay goal 的 S-expression 相同。

## 结果

### Week-2 sparse proposal

| 项目 | 结果 |
|---|---:|
| 完整 model run | 9/9 |
| relation attempts | 10（1 次 schema error，随后重试成功） |
| valid-only 显式 gold | 72 = 42 true + 30 false |
| 主动提出 / 未提出 | 42 / 30 |
| Positive recall | 42/42 = 100% |
| Explicit-false recall | 0/30 = 0% |
| Target-only anchor Top-1 | 42/42 = 100% |
| Same-anchor multi-mode | 4 |
| Competing-anchor subject | 0 |

`42/(42+0)=100%` 只能称为 explicit-binary-scoped positive precision；另有 20 个白名单外 asserted-true proposal 未被该 gold scope 判定，不能据此声称全图 precision 为 100%。未提出的 30 个显式关系仍是 `not_proposed`，不是 `false`。

### Belief 与规划

| Strategy | Fused coverage | Fused anchor | Fused operational exact | Projection ready | Plan found | Oracle-valid |
|---|---:|---:|---:|---:|---:|---:|
| `local_top1` | 42/45 | 42/45 | 38/45 | 5/9 | 2/9 | 2/2 |
| `typed_local_anchor` | 42/45 | 42/45 | 42/45 | 5/9 | 5/9 | 5/5 |
| `global_consistency` | 42/45 | 42/45 | 42/45 | 5/9 | 5/9 | 5/5 |

Perception scope 不包含不可见的 Desktop tissue，因此 typed/global 在该 scope 为 42/42 operational exact；planning-fused scope 加入每个 Desktop run 的 hidden language referent 后为 42/45。三种方法对已解析 subject 的 anchor 都是 100% 正确。

`local_top1` 相对 legacy operational gold 的 4 个 mismatch 是：

- Combination sample 1/2：`egg1 -> bowl_blue` 的 raw rank-1 mode 是 `direct_support`，gold operational mode 是 `inside`；
- Kitchen sample 2：`jujube1 -> bowl1` 与 `walnut1 -> bowl1` 同样需要保留多 mode 后按固定 precedence 投影为 `inside`。

当前 Oracle 将 location mode 定义为互斥状态，因此这些数字只衡量旧 compiler 所需的 operational projection；它不能判定物体在 bowl 内时 `direct_support` 是否也在物理上成立。这使 Combination sample 1/2 和 Kitchen sample 2 从 compiler fail-closed 变为可规划，产生额外 3 个有效计划。全部 12 个 predicted-state plan 均通过 fused-Oracle 初态回放。Oracle-state upper bound 对三个唯一 task template 为 3/3，长度分别为 Combination 6、Desktop 7、Kitchen 8 步。

## 负结果与边界

- `typed_local_anchor` 与 `global_consistency` 的 9/9 个语义决策相同；不能把收益归因于 global optimization。
- Combination sample 0 因两个 rack fixture 没有位置候选而弃权；Desktop 的 3 个 run 因 `tissue1` 未观测而弃权。系统没有用 goal 猜位置。
- 0 个真实 competing-anchor subject 意味着 rack/table 父节点歧义尚未被实验检验。
- category-role catalog 是看过开发场景后整理的 PDDL-specific baseline；没有 held-out category/layout 证据。
- exact enumeration 只适合当前小图；没有规模曲线。
- Oracle replay 是符号验证，不是机器人真实执行。

## 下一步判定

第三周已经足够完整，不应继续在这 3 张图上调 resolver。第四周应构建冻结的新评测集，重点加入：

1. direct parent 与 macro ancestor 同时存在的 competing-anchor 场景；
2. false intermediate、遮挡、陌生 category 和布局变化；
3. crop/segmentation/depth/contact 的定向重观测；
4. `typed_local_anchor`、`global_consistency`、active re-observation 的严格消融；
5. 每个新场景只保留独立 Oracle，避免把同图重复 run 当独立场景。

只有 active re-observation 在 held-out competing-anchor 数据上显著优于 typed-local，才有理由把“全局验证 + 定向视觉复核”作为会议论文的核心方法。

机器可读结果：[summary.json](../outputs/phygraph_week3/formal_v2/summary.json)；完整性 gate：[matrix_audit.json](../outputs/phygraph_week3/formal_v2/matrix_audit.json)。
