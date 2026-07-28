# 文件迁移与架构映射

新目录只保留当前在线方法的运行闭包。旧文件仍留在 UniDomain 工作区，便于追溯；运行新项目时不需要导入旧在线修复包。

## Diffusion Policy 风格的顶层映射

| 工程角色 | 当前实现 | 从旧入口迁移的职责 |
|---|---|---|
| Config | `src/physemrepair/config/`、`configs/` | 方法、任务、模型、规划器、Runner 和输出的组合 |
| Dataset | `src/physemrepair/datasets/` | `TaskInput`、`Benchmark`、manifest 校验与安全路径解析 |
| Method | `src/physemrepair/method/` | 单任务 agent 生命周期和 `run_physem_repair` 调用 |
| Runner | `src/physemrepair/runner/` | attempt、resume、并发、任务 artifact 与 batch summary |
| Workspace | `src/physemrepair/workspace/` | 装配 Dataset/Method/Runner、环境配置和实验生命周期 |
| Artifact store | `src/physemrepair/artifacts/` | canonical JSON、原子写入、读取、receipt 与 attempt 分配 |
| CLI | `src/physemrepair/cli.py` | 参数解析、配置加载、Workspace 创建 |

`scripts/run_failure15.py` 现在是兼容薄入口，旧脚本内可复用的类和 helper
仍通过原名称导出。安装后的正式命令是：

```bash
physemrepair-failure15 \
  --config configs/experiment/failure15_gpt41.json \
  --fast-downward /path/to/fast-downward.py
```

## 核心实现

| 旧职责 | 新文件 |
|---|---|
| 在线修复公开入口与当前完整编排 | `src/physemrepair/pipeline.py` |
| 选择性门控 | `src/physemrepair/routing.py` |
| 发布条件 | `src/physemrepair/release_policy.py` |
| 物理语义契约 | `src/physemrepair/physical_contract.py` |
| 数据模型 | `src/physemrepair/models.py` |
| PDDL S-expression 解析 | `src/physemrepair/pddl_parsing.py` |
| 状态诊断 | `src/physemrepair/state_diagnosis.py` |
| 状态重建 | `src/physemrepair/state_reconstruction.py` |
| 图计划证书 | `src/physemrepair/graph_verifier.py` |
| 物理不变量验证 | `src/physemrepair/physical_invariant_verifier.py` |
| 符号计划验证 | `src/physemrepair/symbolic_plan_verifier.py` |
| 指令目标验证 | `src/physemrepair/instruction_goal_verifier.py` |
| 有序目标验证 | `src/physemrepair/ordered_goal_verifier.py` |
| 结构化复核 | `src/physemrepair/structured_review.py` |
| 视觉落地证书 | `src/physemrepair/visual_grounding_verifier.py` |
| 视觉证据阶段 | `src/physemrepair/visual_evidence_stage.py` |
| 关系图复核 | `src/physemrepair/relation_graph_review.py` |
| 多来源关系融合 | `src/physemrepair/relation_fusion.py` |
| 自适应颜色区域 | `src/physemrepair/color_regions.py` |
| 稳定支撑面区域 | `src/physemrepair/fixture_surfaces.py` |
| 支撑关系投影 | `src/physemrepair/support_projection.py` |
| 动作能力约束 | `src/physemrepair/affordance_guard.py` |
| 证据 provenance | `src/physemrepair/evidence_provenance.py` |
| 复核提示协议 | `src/physemrepair/review_protocol.py` |

## 入口与数据

| 内容 | 新位置 |
|---|---|
| 公开 Python 入口 | `physemrepair.run_physem_repair` |
| 安装后的实验入口 | `physemrepair-failure15` |
| 兼容脚本入口 | `scripts/run_failure15.py` |
| 实验组合配置 | `configs/experiment/failure15_gpt41.json` |
| 方法配置 | `configs/method/physemrepair_strict.json` |
| 任务配置 | `configs/task/failure15.json` |
| 选定结果离线审计 | `scripts/audit_selected_results.py` |
| 15 任务清单 | `benchmarks/failure15/manifest.json` |
| 冻结感知与基础计划 | `benchmarks/failure15/frozen_inputs/` |
| 场景图像 | `benchmarks/failure15/images/` |
| 新实验和调试产物 | `outputs/<experiment>/` |
| 机器可读选定结果 | `results/failure15_selected_development/selected_results.json` |

## 配置安全边界

配置文件是严格 JSON 数据，不是 Python 程序：

- `_target_` 是封闭 `Literal` 白名单，不会触发动态 import；
- 未知字段、错误标量类型和可执行表达式语法会被拒绝；
- 配置路径必须限制在项目根目录内；
- 密钥只通过配置中声明的环境变量名读取；
- 本机 Fast Downward 路径来自环境变量或显式 CLI 参数。

## `pipeline.py` 的后续迁移

为了不改变在线算法和测试注入语义，本轮没有一次性移动
`run_physem_repair` 的 2000 多行控制流。当前 Method 把它当作稳定兼容边界。
后续按以下阶段逐步抽取，最终使 `pipeline.py` 只保留兼容 façade：

| 待拆职责 | 建议内部模块 |
|---|---|
| guarded planning 与三证书 candidate validation | `method/planning_stage.py` |
| goal/physical structured review | `method/semantic_review_stage.py` |
| scene relation roster 与 reconciliation | `method/scene_repair_stage.py` |
| region refresh 与 visual recertification | `method/visual_recertification_stage.py` |
| disposition、call accounting 和最终报告 | `method/reporting.py` |

每一步都必须保留 `physemrepair.run_physem_repair` 的签名、现有 artifact
路径/schema、fail-closed 发布策略和测试所需的 planner/VLM 注入边界。

## 输出目录迁移

- `outputs/` 保存新运行和中间产物，默认由 Git 忽略；
- `results/` 只保存人工选择并完成审计、需要被论文或报告引用的结果；
- 不自动删除或覆盖旧结果，也不把一次成功运行直接视为精选结果。

## 未迁移内容

以下内容不是当前方法的运行依赖，因此没有复制：

- 早期人工 oracle 标注实验；
- 已淘汰的兼容流程和历史批处理脚本；
- 与当前方法无关的可视化、临时输出和调试日志；
- 旧的逐阶段文档、缓存、模型密钥和本机绝对路径；
- 未被在线入口调用的研究原型。
