# PhyGraph-PDDL 第二周：GPT-4.1 Closed-Inventory Smoke 结果

## 实验口径

- 日期：2026-07-22；请求模型名：`gpt-4.1`；temperature：0。
- 使用工作区的 VVEAI credential profile。产物记录了请求模型名，但没有保存提供商返回的模型快照或官方 OpenAI 身份证明，因此这里不能声称后端已被独立验证为某个官方 GPT-4.1 snapshot。
- 3 个场景，每场独立运行 3 次：Combination-16、Desktop-16、Kitchen-12。
- 主实验为 closed inventory：模型只得到图像以及可见实体的 ID/category，不得到 instruction、goal、role、Oracle relation 或 PDDL。
- 每个结果都通过 Week-2 manifest 严格绑定 candidate、图像、Oracle、gold scope 和 SHA-256；没有跨重复投票、合并或 best-of-N 选优。

原始产物位于 `outputs/phygraph_week2/gpt-4.1/closed_inventory/`，机器可读汇总为 `outputs/phygraph_week2/gpt-4.1/summary.json`。

## 运行可靠性

| 项目 | 结果 |
|---|---:|
| 完整 run | 9/9 (100%) |
| relation API calls | 10 |
| 首次尝试 Schema-valid | 8/9 (88.89%) |
| attempt-level Schema-valid | 9/10 (90.00%) |
| invalid JSON / API error | 0 / 0 |

Desktop-16 sample_0 首答给多个关系使用了 `target: null`，不符合严格 Schema；该 attempt 被保留为零覆盖，第二次调用通过。正式指标没有隐藏这次失败。

## 正式主结果：所有 attempt 微平均

主指标只使用 `planning_relevant=true` 的 gold。失败 attempt 仍贡献完整 gold/query 分母和零命中。

| 指标 | 结果 |
|---|---:|
| Relation coverage | 42/76 = 55.26% |
| Strict ternary accuracy | 42/76 = 55.26% |
| Covered accuracy | 42/42 = 100% |
| Exact-kind parent Top-1 | 38/44 = 86.36% |
| Parent Recall@3 / Recall@5 | 42/44 = 95.45% |
| Parent MRR | 40/44 = 90.91% |

分场景 strict accuracy：Combination-16 为 63.64%，Desktop-16 为 37.50%，Kitchen-12 为 55.56%。Desktop 数字包含首次 Schema error，不能只挑重试后的结果。

## Valid-only 诊断

Valid-only 恰好对应 9 个 run 各自唯一的最终合法响应，并不是从多个合法候选中挑最好结果；但它排除了协议失败，因此不能替代上面的正式 all-attempt 数字。

| 指标 | 结果 |
|---|---:|
| Relation coverage / strict accuracy | 42/72 = 58.33% |
| Covered accuracy | 42/42 = 100% |
| Exact-kind parent Top-1 | 38/42 = 90.48% |
| Parent Recall@3 / Recall@5 | 42/42 = 100% |
| Parent MRR | 40/42 = 95.24% |

All-edge valid-only 诊断为：coverage/strict 58/90 = 64.44%，parent Top-1 54/60 = 90.00%，Recall@3 58/60 = 96.67%，MRR 56/60 = 93.33%。设施边不能用来抬高论文主指标。

## 结果该如何解释

最终 9 个合法输出覆盖了全部 planning-relevant gold-true 关系（42/42），所有被覆盖 whitelist relation 的 judgment 都正确；这三张干净图中没有出现书/盘子同时被断言在 rack 和 table 上，也没有 transitive shortcut、cycle、self-edge 或同 triple 冲突。

但是，30 个 planning-relevant gold-false 没有一条被显式输出。当前 prompt 明确规定“absence 不是 false”且不要因为某关系未出现就补 false，所以 58.33% valid-only strict accuracy 主要测量开放候选的输出覆盖率，不等价于视觉三分类准确率。100% covered accuracy 也不能单独作为主结果。

唯一 4 条额外 asserted-true candidate 是：

- Combination sample_1/sample_2：egg 同时为 `direct_support(egg, bowl)` 和 `inside(egg, bowl)`；
- Kitchen sample_2：jujube、walnut 各自同时为 `direct_support(x, bowl)` 和 `inside(x, bowl)`。

这暴露了 ontology 边界：真实物体可以既在容器内又接触容器底部，但当前规划图把 `inside`、`direct_support`、`held` 当作互斥的唯一 symbolic location。它不是适合用场景规则删除的视觉错误；后续应把“父实体选择”和“关系模式选择”分解，并由 typed global consistency 层解析到规划状态。

## 成本与范围

- 23,879 input tokens，10,681 output tokens，共 34,560 tokens。
- 按仓库 GPT-4.1 价表估算为 $0.133206；这不是代理服务实际账单。
- 累计模型时间约 204.4 秒；调用有并行，不能当作实验墙钟耗时。

这只是 3 张 clean tabletop 图的 closed-inventory smoke test，不能证明跨场景泛化，也不能代表 open-inventory 检测、遮挡、陌生物体或真实在线规划表现。
