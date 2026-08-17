# PhyGraph-PDDL 第二周：Image-only VLM Candidate Baseline

## 本周问题

第二周不再假设人工 Oracle 是系统输入，而是测量一个更具体、可证伪的问题：

> VLM 只看当前图像、不接收任务指令和目标时，能否找出物体的直接物理父节点，并诚实保留 rack/table 等竞争候选与 unknown？

本周仍不做物理一致性修复。唯一父节点、无环、类型兼容和稳定支撑链等约束属于第三周。把它们提前用于改写 VLM 输出，会掩盖本周需要测量的原始错误。

## 与第一周的边界

```text
Week 1 OracleScene                 Week 2 RawVLMCandidateScene
-------------------------------    ---------------------------------
物理真值输入                        VLM 原始候选
每个 movable 位置必须一致           允许 rack/table 多候选
类型、无环、手部约束必须成立         允许类型错、自边、环、多 held
可以进入安全 PDDL compiler           禁止直接进入 Oracle compiler
用于上界与单元测试                   用于感知误差测量
```

原始候选图与 Oracle Schema 完全分离。`RawVLMCandidateScene` 只验证 JSON 结构、ID、置信度、哈希和引用关系，不会投票、删冲突或选择置信度最高的父节点。

## 两条评测轨道

### Closed inventory：主关系实验

系统只向 VLM 提供图中可见实体的：

```json
{"id": "plate_red", "category": "plate"}
```

不提供 role、relation、property、instruction、goal 或 PDDL Domain。这样可以单独测量“直接支撑识别”，避免物体命名差异污染 rack/table 指标。

### Open inventory：诊断实验

第一阶段由 VLM 自己检测可见实体，第二阶段只接收第一阶段产生的 ID/category。当前 Oracle 没有 bbox identity gold，因此 open-inventory 的 exact-ID 分数只作诊断，不能和 closed-inventory 的主关系结果混报。

## 两阶段观察器

```text
image
  ├─ Stage 1: visible entity inventory       (open track only)
  └─ Stage 2: relation/property candidates
                  │
                  ├─ direct_support = 直接接触父节点，不是传递祖先
                  ├─ inside
                  ├─ held
                  └─ T/F/U + probability + evidence + rank
                              │
                              ▼
                    raw_candidate_scene.json
```

每次调用保存 prompt、所有失败/成功响应、validation error、模型参数、延迟，以及 image/prompt/response SHA-256。API 参数中的 key/token/password 字段会被脱敏。离线 replay 会锁定源图、源 prompt、原始响应、closed inventory 和 raw candidate，并要求当前渲染 prompt 与源 prompt 字节一致；因此改 prompt、改库存或原地覆盖 replay 源目录都会被拒绝。

## 资产协议

`data/phygraph/week2_manifest.json` 明确使用 repository-root 相对路径，并固定三张图和三个 Oracle fixture 的 SHA-256。每个场景还必须逐项列出 `scored_relations`；校验器会确认这些 triple 存在于锁定的 Oracle、端点均进入 closed inventory，且不含 `instruction_explicit` 证据。Desktop 只使用 `desktop_16_image_only.json`；不可见 tissue 和 robot 不进入 closed inventory。Combination/Kitchen 使用 fused fixture 时，也只能评分 manifest 中明确列出的可见关系。

校验：

```bash
conda run -n unidomain python -m unidomain.phygraph verify-week2 \
  --manifest data/phygraph/week2_manifest.json \
  --root .
```

## 运行

Closed-inventory 实呼示例：

```bash
conda run -n unidomain python -m unidomain.phygraph observe \
  --image data/tasks/Combination/task_16.jpg \
  --scene-id combination_16 \
  --source-task Combination-16 \
  --inventory-mode closed_inventory \
  --oracle-inventory data/phygraph/oracle/combination_16.json \
  --output outputs/phygraph_week2/closed_inventory/combination_16/sample_0
```

这里的 `--oracle-inventory` 只抽取 `observed=true` 实体的 ID/category。CLI 和测试会拒绝通过该接口传入 role 等额外字段。

Open-inventory 实呼：

```bash
conda run -n unidomain python -m unidomain.phygraph observe \
  --image data/tasks/Combination/task_16.jpg \
  --scene-id combination_16_open \
  --source-task Combination-16 \
  --inventory-mode open_inventory \
  --output outputs/phygraph_week2/open_inventory/combination_16/sample_0
```

离线重放不会调用 API：

```bash
conda run -n unidomain python -m unidomain.phygraph observe \
  --image data/tasks/Combination/task_16.jpg \
  --scene-id combination_16 \
  --source-task Combination-16 \
  --inventory-mode closed_inventory \
  --replay-dir outputs/phygraph_week2/closed_inventory/combination_16/sample_0 \
  --output outputs/phygraph_week2/replay/combination_16/sample_0
```

正式 Oracle 评分必须通过 hash-locked manifest 绑定 candidate、原图、Oracle 和 gold scope：

```bash
conda run -n unidomain python -m unidomain.phygraph evaluate \
  --candidate outputs/phygraph_week2/closed_inventory/combination_16/sample_0/raw_candidate_scene.json \
  --manifest data/phygraph/week2_manifest.json \
  --manifest-scene combination_16 \
  --root . \
  --output outputs/phygraph_week2/closed_inventory/combination_16/sample_0/evaluation.json
```

直接传 `--oracle` 只保留为单元测试或临时诊断入口，输出会标记 `strict_input_binding.verified=false`，不能用于正式实验数字。严格模式还要求 candidate 同目录的 `run_manifest.json` 为 `complete`，并验证其中记录的 candidate/image SHA-256；被编辑的 candidate、错图、错误 Oracle 或失败 run 都会拒绝评分。复用 observer 输出目录时，会在新运行开始时删除旧 candidate，失败后也不会留下可被误评分的历史文件。

## 指标

- 主指标只使用 `planning_relevant=true` 的显式 gold triple，报告 coverage、strict/covered ternary accuracy 和 macro-F1；
- `all_edge_*` 另报包含 rack/drawer 等设施边的诊断结果，不能用来替代论文主指标；
- covered triple 上的三分类 Brier score；
- 直接父节点 Top-1、Recall@K 和 MRR；
- 多位置、同 triple 冲突、自边、支撑环和 target-role mismatch；
- transitive shortcut：例如把 `plate → rack → table` 错写成直接 `plate → table`；
- unknown/abstention coverage；
- schema-valid rate、状态分布、重试次数、调用延迟和成本；失败 JSON、Schema/API attempt 不会从分母中消失。

Oracle 未显式标注的关系不会自动成为 false。Closed inventory 未提供的实体所涉及的 gold triple 会列入 `excluded_gold_triples`，而不是静默删除或惩罚关系模型。

## 当前状态

- Schema、两阶段 observer、离线 replay、closed-inventory evaluator、CLI 和 hash-locked manifest 已实现。
- 当前 `tests/phygraph` 共 150 个测试通过；其中 VLM 测试使用 FakeAgent/recorded JSON，不依赖网络，也不会产生模型费用。
- 原 DashScope `qwen-vl-max` 凭据仍返回 `401 invalid_api_key`；随后使用工作区已有 GPT-4.1 credential profile 完成了 3 场景 × 3 次 closed-inventory 真实 smoke run。
- 严格 all-attempt 主结果为：relation coverage/strict accuracy 42/76 = 55.26%，covered accuracy 100%，exact-kind parent Top-1 38/44 = 86.36%，Recall@3 42/44 = 95.45%。完整解释见 [GPT-4.1 smoke 结果](phygraph_week2_gpt41_results.md)。

三个场景只用于管线验收；扩大盲标 image-only gold 并完成 open-inventory 评测后，才能讨论泛化。

## 尚未完成

- open-inventory 的 bbox identity gold 与客观实体匹配；
- 从视觉直接预测 `stable_support_root`、`intrinsic_stack_target` 等物理角色；
- 多候选物理一致性求解；
- 规划相关的定向裁剪复核；
- Raw candidate 到安全 Belief/Oracle graph 的解析与 Planner 接入。

后面三项分别属于第三至第五周，不能在第二周用手工规则提前“修好”。
