# 文件迁移与命名映射

新目录只保留当前在线方法的运行闭包。旧文件仍留在 UniDomain 工作区，便于追溯；运行新项目时不需要导入旧在线修复包。

## 核心实现

| 旧职责 | 新文件 |
|---|---|
| 在线修复总入口 | `src/physemrepair/pipeline.py` |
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
| 15 任务在线运行器 | `scripts/run_failure15.py` |
| 选定结果离线审计 | `scripts/audit_selected_results.py` |
| 15 任务清单 | `benchmarks/failure15/manifest.json` |
| 冻结感知与基础计划 | `benchmarks/failure15/frozen_inputs/` |
| 场景图像 | `benchmarks/failure15/images/` |
| 机器可读选定结果 | `results/failure15_selected_development/selected_results.json` |

## 未迁移内容

以下内容不是当前方法的运行依赖，因此没有复制：

- 早期人工 oracle 标注实验；
- 已淘汰的兼容流程和历史批处理脚本；
- 与当前方法无关的可视化、临时输出和调试日志；
- 旧的逐阶段文档、缓存、模型密钥和本机绝对路径；
- 未被在线入口调用的研究原型。
