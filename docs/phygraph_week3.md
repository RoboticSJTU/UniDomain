# PhyGraph-PDDL 第三周：Typed Goal-Independent Candidate Resolver

## 本周问题

第三周不再修改 VLM 的原始输出，而是检验一个独立、可证伪的问题：

> 在不知道任务目标和期望计划的条件下，通用类型与物理图约束能否把 Week-2 稀疏候选解析成一致的 physical belief；当证据不足或存在多个近优解释时，系统能否诚实弃权，而不是用场景规则补出一个可规划状态？

本周 resolver 解决的是静态候选一致性，不是视觉模型训练，也不是执行后失败恢复。Planner 接入只通过一个明确的、fail-closed planning projection 边界进行；三个现有场景仍然只是 smoke test。

## 版本边界

第三周不会修改以下冻结契约：

- Week-1 `OracleScene` schema `0.1`；
- Week-2 `RawVLMCandidateScene` schema `0.2`；
- `week2_gpt41_closed_v1` 的 prompt、9 个 candidate 和历史 evaluation。

新 belief 使用：

```text
schema:  PhysicalBeliefScene 0.3
stage:   consistent_physical_belief
input:   raw_vlm_candidates 0.2 sparse proposals
output:  belief + separate PlanningProjection
```

`PhysicalBeliefScene` 继续声明：

```text
relation_output_semantics = sparse_candidates
missing_candidate_semantics = not_proposed
```

resolver 不会把缺失候选补成 false，也不会把 belief 伪装成 Oracle observation。

## 输入资产

当前协议使用以下版本化文件：

```text
data/phygraph/week2_gpt41_closed_v1_inference_release.json
data/phygraph/week3/category_roles_v1.json
data/phygraph/week3/resolver_config_v1.json
data/phygraph/week3/inference_study_v1.json
data/phygraph/week3/evaluation_study_v1.json
data/phygraph/week3/environment_v1.json
data/phygraph/week3/context/combination_16.json
data/phygraph/week3/context/desktop_16.json
data/phygraph/week3/context/kitchen_12.json
```

完整的 Week-2 mixed release 与 `week2_manifest.json` 只供 sparse 评分和事后评测使用，不进入正式 resolver 进程。

每次 resolution 的 `Week3InputBinding` 记录：

- Week-3 inference study manifest 的 SHA-256；
- raw candidate 路径及 SHA-256；
- sibling `run_manifest.json` 的 SHA-256；
- Week-2 inference-only release manifest 的 SHA-256；正式 inference binding 中 `week2_input_manifest_sha256=null`；
- category-role catalog 的 SHA-256；
- task context 的 SHA-256。
- resolver config 的 SHA-256。

正式 resolver 只验证 inference-only release。该 release 恰好包含 9 个 candidate 与 9 个 sibling run manifest，不含 Week-2 evaluation、report、summary 或 gold input manifest；run-linked prompt、response 和 validated output 再由 run manifest 传递校验。完整 mixed release 与 gold manifest 只能由独立的 post-hoc evaluation 进程读取。

`inference_study_v1.json` 锁定三种 strategy、3×3 run matrix、resolver/schema/CLI 源码、catalog、config、context、Domain、observation spec、inference release 和运行环境，但明确禁止 `week2_input_manifest` 与 `evaluation_oracle` artifact。`evaluation_study_v1.json` 通过 path+SHA 引用 inference study，再单独锁定 Week-2 gold manifest、三个 fused Oracle 及 evaluator/validator。belief 中的 `study_manifest_sha256` 恒指 inference study，而不是 evaluation study。

`environment_v1.json` 进一步记录 Python 3.10.20、Conda explicit snapshot、pip-freeze snapshot、Fast Downward 23.06、入口脚本 SHA、release binary SHA、Git commit 与 `astar(lmcut())`。每个正式 resolver 在规划前后复验 Python executable/version/platform、snapshot **文件哈希**、Fast Downward 文件/version/commit/clean worktree 和 planner 配置；不一致会使 run fail-closed。它不会在每个 run 内重新执行 `conda list --explicit` 或 `pip freeze --all`，所以两个依赖清单只能称为 hash-locked snapshot，不能称为 per-run live package attestation。正式实验收尾时另行只读重算，两份 live 输出均与 snapshot 逐字节一致，但这只是事后环境一致性检查。

## 新的 physical belief 语义

第三周将位置表示分成两个层次：

1. **Anchor entity**：subject 当前依附、位于其中或被其持有的父实体。
2. **Relation modes**：同一 subject/anchor pair 上由图像支持的 `direct_support`、`inside` 或 `held` 模式。

例如物体位于 bowl 内并接触底部时，可以保留：

```text
anchor: bowl1
modes: [inside, direct_support]
```

这不是两个 competing anchors。真正的竞争是同一 subject 指向不同 target，例如同时提出 `plate → rack` 和 `plate → table`。

`held` 与其他模式不能在同一 anchor option 中共存。belief 可以保留多个模式，但旧 compiler 仍要求每个 movable 只有一个 operational location。Planning projection 因此依据固定 precedence：

```text
held > inside > direct_support
```

选择一个可审计的 `operational_mode`；其余已支持模式仍保存在 belief 中，不会被删除或冒充成 false。

## 类型知识

`category_roles_v1.json` 是跨场景共享的 category-level catalog，不是逐实例 Oracle role 文件。它提供例如：

- `direct_support` target 需要 `surface`；
- `inside` target 需要 `container`；
- `held` target 需要 `robot`，subject 需要 `movable`。

未知 category 默认 `roles_complete=false`。当配置要求已知 target capability 时，未知或不兼容能力不会被模型置信度覆盖，而是留下拒绝原因并触发后续弃权。catalog 必须对所有方法相同，不能为某张图或某个失败案例增加专用规则。

但 v1 catalog 是看过三个开发场景后按 UniDomain 类别语义整理的 PDDL-specific **development baseline**，并不是外部独立 ontology。文件自身声明 `claim_scope=smoke_test_only`。它不能支持类别泛化结论；正式方法需要在 held-out category/instance/layout 上比较开放词汇 affordance 预测或外部预先冻结 ontology，并把 `intrinsic_stack_target` 等 PDDL 角色留在 adapter 层。

## 候选聚合

同一 `(kind, subject, target)` 若出现 duplicate 或互相冲突的判断，不进行投票；相应 anchor option 不进入 typed-local/global 选择。对同一 `(subject, target)` 上合法且 asserted-true 的多个 modes，先逐 mode 应用独立阈值，再以保守的固定最大值聚合 anchor score：

```text
score(anchor) = max(P_true(mode))
```

这些 mode 来自同一次回答，不能假设为相互独立；最大值不会像 noisy-OR 那样仅因重复语义模式而制造更高置信度。该分数仍只是预先固定的解析启发式，不是经过校准的真实后验概率。不同 anchor 的分数没有被归一化，不能据此声称 probabilistic calibration。

`anchor_confidence` 与 `operational_confidence` 分开保存。低于 `min_mode_probability` 的 mode 仍留在 evidence 中，但不能借同 anchor 的另一个高分 mode 通过阈值，也不能仅因 precedence 被投影成操作位置。

默认配置为：

```text
min_parent_probability:        0.50
min_mode_probability:          0.50
ambiguity_margin:              0.05
max_assignments:               100000
anchor_probability_aggregation: max
hierarchical_anchor_policy:    abstain
require_known_target_capability: true
```

配置在比较前统一冻结，不能按 scene、sample 或 Oracle 结果调参。

## 四条比较轨道

### Local Top-1

`local_top1` 是类型过滤后的局部基线：

- 每个 subject 独立处理；
- 按 VLM 原始 rank 选择第一个 type-compatible asserted-true mode；
- 低于统一阈值时标记 ambiguous；
- 不检查跨 subject 的环、held 容量或全图 shortcut；
- 不做图级纠错。

它不是完全未处理的 Week-2 raw baseline，因为它与 global 方法共享 category-role catalog 和最低阈值。纯 raw anchor retrieval 继续由 `week2_sparse` 报告。

### Typed Local Anchor

`typed_local_anchor` 与 global 方法共享完全相同的 type filter、逐 mode 阈值、same-anchor mode 合并、ambiguity margin 和 operational precedence，但每个 subject 独立选择 anchor，不使用环、robot capacity 或跨实体层级关系。它是关键消融：若它与 global 同样消除 bowl 案例相对旧 compiler 的 operational mismatch，收益只能归因于 ontology/mode aggregation，不能归因于全局图优化。

### Global Consistency

`global_consistency` 先把同一 anchor 的 modes 合并成一个 option，再联合枚举每个 subject 的一个 anchor 或 `None`。目标分数是已选 anchor probability 之和，并施加通用约束：

- 一个 subject 最多选择一个 anchor target；
- self anchor 禁止；
- relation mode 必须满足 target capability；
- 非 held parent graph 无环；
- 一个 robot 最多持有一个物体；
- 两个候选 target 在当前图中形成祖先/后代层级时，保留 direct-parent/ancestor-support 语义歧义并 abstain；
- duplicate/conflicting semantic triple 不通过静默投票修复；
- `held` 不与 `inside/direct_support` 组合。

求解器保留距最优分数不超过 `ambiguity_margin` 的所有近优可行 assignment。只有当这些 assignment 对某个 subject 的 anchor 和 modes 完全一致，且不存在 direct-parent/ancestor-support 混淆时，该 subject 才标为 `resolved`；否则标为 `ambiguous`。因此 rack/table 问题在只有稀疏候选时会安全弃权，真正选择直接父节点需要第四周的 crop/depth/contact 定向观测。

### Oracle Upper Bound

Oracle 只作为评测与编译上界，不是可部署 resolver：

- 不接收或改写 Week-2 candidate；
- 不参与 local/global 的候选选择、阈值设置或 constraint tuning；
- perception/anchor 对照只使用 Week-2 manifest 锁定的 perception whitelist；其 `gold_scope` 按场景明确记录为 `image_only` 或 `visible_relations_from_oracle_fused`；
- Planner 上界若需要不可见语言事实，必须单独标为 Week-1 `oracle_fused`，不能与上述 manifest-scoped perception 指标混报；
- Oracle 在三个场景上各只有一份 gold，不能因为与 3 个 model run 配对就声称有 9 个独立 Oracle 场景。

当前 Week-1 Oracle 将 relation modes 定义为互斥 location，因此它能提供 anchor target 与旧 compiler planning 上界，但不能验证新的 `inside + direct_support` multi-mode truth。正式 relation-mode accuracy 需要按新 ontology 独立标注的新版本 gold；不能看过这 9 个输出后原地修改旧 Oracle。

## 公平比较协议

local Top-1、typed-local 与 global 必须满足：

- 使用完全相同的 raw candidate、category-role catalog、task context 和 resolver config；
- 每个 candidate run 独立解析，不跨 sample 投票；
- 同一个 Schema-error attempt 继续在 Week-2 protocol reliability 中报告；Week-3 对每个完整 run 的唯一合法 response 做解析时，不得宣称该失败消失；
- 同时报告 strict all-run 指标和 resolved-only 诊断，不能只挑可解析样本；
- Oracle 单独列为 ceiling，不进入方法平均值；
- local/global/Oracle 使用同一 Domain、goal 和 Planner 配置时，才能比较 planning projection 或 plan success；
- 未实际调用 Planner 时，只能报告 projection readiness，不能将 `ready` 写成规划或执行成功。

建议分层报告：

| 层次 | 主指标 |
|---|---|
| Raw proposal | positive recall、unscored proposals、target-only anchor Recall@K |
| Resolution | strict anchor accuracy、resolved-only anchor accuracy、resolution coverage、abstention |
| Structure | competing anchors、same-anchor multi-mode、cycle/held-capacity rejection、hierarchical abstention |
| Projection | ready / abstained / infeasible、blocker 分布 |
| Planner | plan found、plan validity、same-goal Oracle-relative plan success |
| Execution（第五周以后） | observed effect match、failure detection、recovery success |

exact-kind 与 target-only anchor 指标必须分开；否则同一 bowl 上的 `inside/direct_support` 会再次被错误计作父节点失败。

## Goal-independent 保证

`Week3TaskContext` 包含 gold goal，是因为 planning projection 最终需要构造 compiler input；它不代表 resolver 可以看 goal。实现边界是：

```text
raw candidates + category roles + non-spatial context metadata
                    │
                    ▼
             PhysicalBeliefScene
                    │ belief 已确定
                    ▼
       attach context.goal for PlanningProjection
```

anchor candidates、scores、near-optimal assignments、resolutions 和 constraint trace 均不得读取：

- `context.goal`；
- 原始任务 instruction；
- PDDL goal predicates；
- Oracle relations、instance roles 或最终 plan；
- scene-specific expected answer。

正式测试应包含 goal-permutation invariance：在 raw candidate、entity set、catalog、completeness metadata 和配置不变时，只替换 `context.goal`，`entities`、`anchor_candidates`、`resolutions`、`constraint_trace` 和 `diagnostics` 必须完全不变；允许变化的是 downstream `PlanningProjection.scene.goal`，以及用于审计整个 context 文件的 `input_binding.task_context_sha256`。由于该输入哈希会变化，不能要求整个 `physical_belief.json` 字节哈希不变，比较时必须检查上述语义字段。

## Task context 与泄漏控制

task context 只允许提供：

- known robot；
- goal/instruction 中必须出现在规划对象集里的 language referent；
- visible inventory / held-candidate completeness 声明；
- hand-state provenance；
- projection 阶段使用的 gold goal。

这些字段必须遵守：

1. supplemental entity 可以补充 ID/category，但不能携带空间 relation 或 instance physical role；role 只能由共享 category catalog 得到。
2. `language_referent` 不得生成一个视觉位置候选。若该 movable 在图像候选中没有 anchor，resolver 必须标为 `unobserved`，planning projection 必须 abstain。
3. `scene_id` 与 `source_task` 只用于输入绑定，不得成为求解特征。
4. completeness flags 是 benchmark protocol metadata，必须记录 provenance，并在真实 open-inventory 实验中由可复现的 inventory protocol 替代或单独消融。
5. catalog、阈值、precedence 和 constraints 在读取 per-scene Oracle evaluation 之前冻结；不允许 task-ID 分支。
6. Oracle 数据只能在 evaluation/upper-bound 分支加载；local/global 进程不得接收 Oracle path。
7. 所有输入引用 frozen candidate SHA-256；任何重写 prompt、candidate 或 inventory 都产生新实验版本。

Desktop 的 `tissue1` 是 `language_referent` 且 `observed=false`。如果图像候选没有它的位置，正确行为是 projection abstain，而不是从 goal 猜测 tissue 位于 drawer 或 table。这是防止 goal leakage 的刻意测试。

## Fail-closed 行为

resolution status 分为：

- `resolved`：所有近优可行解释一致；
- `ambiguous`：多个近优解释仍竞争，或证据低于阈值；
- `unobserved`：required locatable entity 没有被提出位置候选；
- `unsupported`：所有 type-compatible 候选均被显式判断为 false；
- `incompatible`：候选存在，但没有类型/结构上可用的解释。

planning projection status 分为：

- `ready`：所有 locatable movable/fixture anchor 已解析，inventory/roles 完整，搜索未截断，且投影通过旧 OracleScene 安全验证；
- `abstained`：存在未解析 locatable entity、incomplete inventory/roles 或搜索截断；
- `infeasible`：所选 operational projection 无法满足 compiler-scene contract。

`incoming_support_complete` 不再由全局 `visible_inventory_complete` 直接复制。ready projection 要求 closed inventory 完整、每个 locatable movable/fixture 都有唯一 resolved anchor、stable root/robot 不允许父节点，并保存 `ProjectionCompletenessCertificate`；否则不能安全导出 `clear`。`hand_free` 仍依赖 context 中显式记录的 benchmark initial-hand protocol，因此当前 planner 结果必须称为 **protocol-assisted closed-inventory**，不能称纯 image-only。

以下情况不得自动选择一个结果：

- 未提出某个 required locatable entity 的 anchor；
- top candidates 的差异落在 ambiguity margin 内；
- target capability 未知或不兼容；
- duplicate/conflicting triple；
- parent cycle；
- 一个 robot 被分配多个 held subject；
- direct-parent 与 ancestor-support 候选形成层级但无法从稀疏候选判别；
- exact search 超过 `max_assignments`；
- visible inventory、held-state candidate coverage 或 physical roles 不完整；
- 投影无法通过 `OracleScene` validation。

搜索截断时必须标记 `diagnostics.truncated=true`，相关 resolution 不得伪装成 exact optimum，projection 必须 abstain。`--allow-unknown` 一类闭世界诊断开关不属于正式 Week-3 结果。

## 审计产物

每个 strategy、scene 和独立 sample 应保存到新目录，不覆盖 Week-2 run：

```text
outputs/phygraph_week3/formal_v2/
  resolution/<strategy>/<scene_id>/sample_<n>/
  evaluation/perception/<strategy>/<scene_id>/sample_<n>.json
  evaluation/planning_fused/<strategy>/<scene_id>/sample_<n>.json
  evaluation/oracle_plan_validation/<strategy>/<scene_id>/sample_<n>/
  oracle_upper_bound/<scene_id>/
  matrix_audit.json
  summary.json
```

每个目录至少保存：

```text
input_binding.json
resolver_config.json
physical_belief.json
planning_projection.json
constraint_trace.json
resolution_manifest.json
```

其中：

- `physical_belief.json` 是 goal-independent 主产物；
- `planning_projection.json` 单独保存 goal 与旧 compiler-facing scene；
- `constraint_trace.json` 记录每个候选被接受、拒绝或弃权的通用规则；
- `resolution_manifest.json` 记录输入、配置、belief、projection 和 planner artifacts 的 hashes；
- Oracle 不在 resolver 进程内加载。`evaluate-belief` 在 belief 与 resolution manifest 已经 create-only 落盘后另写 evaluation sidecar；perception 与 `oracle_fused` track 分目录、分 scope、分 hash，不能混报；
- `validate-plan` 将已找到的 predicted-state plan 在单独编译的 fused-Oracle 初态上逐步回放，分别报告 applicability 与 goal satisfaction；它同时验证 hash-bound `compiler_scene.json` 的 goal 与 Oracle goal 的 S-expression 完全一致。它仍只是 symbolic Oracle-relative validation，不是真实执行。
- `matrix_audit.json` 是汇总前置 gate：必须恰好存在 27 个唯一 `(strategy, scene, sample)`，每个 run 为 formal、输入执行后复验通过、artifact receipt 覆盖完整，且同一 `(scene, sample)` 的三策略 binding 与 Week-2 provenance 完全一致。

跨场景汇总只有在 matrix gate 通过后才可生成，并保留 per-scene/per-run 明细。Oracle upper bound 使用独立目录，不进入方法平均值。

## Formal v2 实际结果

`outputs/phygraph_week3/formal_v2/matrix_audit.json` 已通过：27/27 个 run 完整且三策略输入公平。机器可读汇总位于 `outputs/phygraph_week3/formal_v2/summary.json`。

Planning-fused belief 的 micro 结果为：

| Strategy | Coverage | Anchor accuracy | Operational exact | Plan found | Same-goal Oracle replay |
|---|---:|---:|---:|---:|---:|
| `local_top1` | 42/45 = 93.33% | 42/45 = 93.33% | 38/45 = 84.44% | 2/9 | 2/2 |
| `typed_local_anchor` | 42/45 = 93.33% | 42/45 = 93.33% | 42/45 = 93.33% | 5/9 | 5/5 |
| `global_consistency` | 42/45 = 93.33% | 42/45 = 93.33% | 42/45 = 93.33% | 5/9 | 5/5 |

这里的 45 个 subject 是 3 张图各重复 3 次后的计数，不是 45 个独立场景。三份 Desktop run 各有一个 image-only 未观测的 `tissue1`，因此三种方法都只解析 42/45；resolved-only anchor accuracy 都是 100%。

相对 `local_top1`，两种 mode-aware 方法消除 4 个相对 legacy exclusive-location Oracle/compiler 的 same-anchor operational mismatch：Combination 的两个 egg run，以及 Kitchen sample 2 的 jujube/walnut；operational exact 增加 4/45，plan found 增加 3/9。这不证明 `direct_support` 在物理上为假。所有 12 个找到的计划均从 fused Oracle 初态可执行并满足同一个 goal。

关键负结果是：`typed_local_anchor` 与 `global_consistency` 在 9 个真实 run 上的 `(status, target, selected_modes, operational_mode)` 完全一致。当前候选有 4 个 same-anchor multi-mode subject、0 个 competing-anchor subject，所以结果只支持“类型化 mode aggregation 对 legacy operational projection 有用”，不支持“全局图优化比局部方法更好”。三个 Oracle-state task template 均可解，计划长度分别为 6、7、8 步。

## 当前范围与不能声称的结论

当前只有 3 个场景、每场 3 个同图重复 run。它们可以验证：

- frozen candidate 能否被新 schema 读取；
- same-anchor multi-mode 是否被正确保留；
- local/global 输出是否可审计、可弃权；
- goal 是否与 belief resolution 隔离；
- fail-closed projection 是否工作。

它们不能证明：

- 跨场景、跨物体、跨布局或跨 Domain 泛化；
- global consistency 比 local 方法具有统计显著优势；
- category-role catalog 能覆盖陌生类别；
- open-inventory、遮挡或 bbox identity 已解决；
- VLM probability 已校准；
- 真实机器人执行或在线失败恢复成功；
- 规则不是 patch 的经验结论已经得到大规模验证。

第三周的三场景结果只能称为 smoke、pipeline acceptance 或 exploratory analysis。要讨论强泛化，必须在冻结 ontology/config 后增加未见场景、未见布局、竞争 anchor、环、类型不兼容、held 容量、遮挡和 unknown-category 的独立测试集，并将 Oracle 标注与模型输出隔离。

resolver 只能在 raw 已提出的候选中选择；正确 anchor 不在 Top-K 时不可能凭一致性“创造”出来。当前真实 9 runs 的 competing-anchor 数为 0，所以它们只检验 same-anchor mode 解析，不能检验 rack/table 纠错。第四周必须单独报告 candidate recall，并用局部 crop、多视角/分割、depth/contact query 补候选；当前模块应称 **candidate disambiguation**，不是端到端 VLM recognition repair。

当前 global 使用最多 100000 个 assignment 的精确枚举，只适合小型 smoke。拥挤场景的正式实现需要 ILP/CP-SAT/MaxSAT 等可扩展求解器与 object-count/branching scaling 曲线；发生截断时当前实现一律 fail-closed，不能据此声称规模泛化。

## 与后续周的边界

- 第三周：静态、goal-independent typed candidate disambiguation 与公平消融。
- 第四周：只针对影响计划的歧义做视觉定向复核。
- 第五周：比较 predicted action effect 与新的执行后观测，修复 belief 并安全重规划。

仅仅在内部 graph 上应用 action effect 或因预条件违反而重新调用 Planner，不等于执行后失败恢复。真正的在线恢复必须重新观察物理世界，并核对 expected-vs-observed relation change。
