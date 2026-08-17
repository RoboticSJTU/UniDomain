# UniDomain 在线规划失败修复：六周工作索引

本分支保存“物理语义图 + 验证门控在线修复”项目第一周至第六周的实现、测试、实验定义、自然语言报告和最终汇总结果。

## 每周内容

| 周次 | 核心目标 | 主要文档 | 汇总结果 |
|---|---|---|---|
| 第一周 | 用三个人工审计场景建立物理语义图，经编译器生成 PDDL，再交给原求解器规划 | [phygraph_week1.md](phygraph_week1.md) | `outputs/phygraph_week1/*/summary.json` |
| 第二周 | 用 GPT-4.1 从图像构建受对象清单约束的场景图，并量化识别错误和不确定性 | [phygraph_week2.md](phygraph_week2.md)、[phygraph_week2_gpt41_results.md](phygraph_week2_gpt41_results.md)、[phygraph_week2_seal.md](phygraph_week2_seal.md) | `outputs/phygraph_week2/gpt-4.1/summary.json` |
| 第三周 | 增加局部关系消歧、支持关系约束和冻结实验审计 | [phygraph_week3.md](phygraph_week3.md)、[phygraph_week3_results.md](phygraph_week3_results.md) | `outputs/phygraph_week3/formal_v2/summary.json` |
| 第四周 | 在原论文 15 个失败任务上接入物理语义修复，并对修复前后计划做人工可执行性判定 | [week4_failure15_before_after_comparison.md](week4_failure15_before_after_comparison.md) | `outputs/online_repair/week4_v1/baseline_failure15_audit_v5.json`、`adjudication_v2.json` |
| 第五周 | 用有向支持图和四类证书判断是否需要额外 VLM；通过验证时保留原 UniDomain 两次调用 | [online_repair_week5.md](online_repair_week5.md)、[week5_four_new_candidate_plan_comparison.md](week5_four_new_candidate_plan_comparison.md) | `failure15_summary_v8.md`、全 100 任务与 BlockWorld-20 门控审计 |
| 第六周 | 加入关系级视觉复核、证据新鲜度与来源约束，并审计原成功任务的回退风险 | [online_repair_week6.md](online_repair_week6.md) | 15 个失败任务视觉汇总、最终四任务重放与成功 85 任务静态风险审计 |

## 代码入口

- `src/unidomain/phygraph/`：物理语义图、观测协议、VLM 解析、图验证、PDDL 编译与命令行入口。
- `src/unidomain/online_repair/`：验证门控、视觉复核、证据证书、候选计划判定与在线修复流程。
- `src/unidomain/task_planner/week5.py`：原 UniDomain 规划管线与 Week 5/6 门控模块的集成层。
- `tests/phygraph/`、`tests/online_repair/`：确定性单元测试、回归测试与本地规划器测试。

## 数据与复现边界

仓库只保存小型、人工审计的数据定义：

- `data/phygraph/`
- `data/meta_domain/meta_domain.json`
- `data/online_repair/physical_semantic_contract_v1.json`
- `data/online_repair/week4_failure15_v1.json`

UniDomain-100 原始任务和原论文结果仍按上游仓库的方式下载：

```bash
unidomain download tasks
unidomain download results
```

公开分支跟踪最终汇总结果和第一周用于确定性重放的无图片 fixture；不跟踪包含基准图片副本、完整 VLM 请求/响应或本机绝对路径的其余原始运行目录。完整实验可以由上述代码、数据定义和本地 API/规划器环境重新运行。

## 验证

无需本地 Fast Downward 的测试：

```bash
pytest -q -m "not planner and not frozen and not dataset" tests/phygraph
pytest -q -m "not dataset and not frozen" tests/online_repair
```

带 Fast Downward 的完整 PhyGraph 测试：

```bash
pytest -q -m "not frozen and not dataset" tests/phygraph
```

第三周的 `frozen` 测试绑定了 2026 年 7 月 22 日实验快照的文件哈希。当前分支继续加入了第四至第六周代码、打包配置和规划器修复，因此冻结验证应当拒绝当前工作树；CI 不把这种预期的历史环境漂移误报成当前代码回归，也不会改写旧哈希来掩盖漂移。

下载 `tasks` 和 `results` 后，可额外运行 `dataset` 测试；它们不会被误算为干净 clone 立即具备的离线测试。
