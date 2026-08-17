# PhySemRepair 方法说明

## 研究问题

视觉语言模型把场景转成 PDDL 后，规划失败不一定来自求解器。常见问题包括：

1. 物体身份绑定错误，例如颜色描述与书名 ID 在两次感知间错位；
2. 直接支撑关系错误，例如把 table 上的塔底识别成 drawer 或 room floor；
3. 两次感知对任务相关对象给出不一致的状态或目标；
4. PDDL 计划在符号上成立，但违反唯一支撑、顶部可取或容器状态等物理约束；
5. 验证器无法区分“视觉证据不足”和“视觉证据明确反驳”。

PhySemRepair 不直接修改某个任务的 `problem.init`。它把在线修复拆成任务无关的
诊断、有限授权复核、完整状态重建、经典规划和证据绑定发布。任何状态变化都
必须能追溯到冻结输入、结构化复核和独立视觉证据。

## 输入与信任边界

每个任务输入包括：

- 自然语言指令与场景图像；
- UniDomain 第一次正常感知产生的 problem；
- UniDomain 第二次正常感知产生的候选 problem；
- 候选 plan；若基础规划无解，该项可以为空；
- UniDomain meta-domain。

两份 problem 都是正常感知产物，不是人工 oracle。人工判断只用于离线实验
复核，不进入在线推理。

系统区分三类信息：

- **候选状态**：可以被诊断，但不能直接当作视觉真值；
- **结构化 VLM 复核**：只能在门控授权的对象和谓词范围内提出完整候选；
- **确定性证据**：PDDL 回放、图不变量、像素区域、支撑面及其来源证明，用于
  决定候选是否可以重建或发布。

## 当前端到端流程

```text
UniDomain 两次正常感知 + 候选计划
                    │
                    ▼
        物理语义图、两次感知差异与计划诊断
                    │
        ┌───────────┼────────────┐
        │           │            │
   字节级透传    仅重规划      目标/物理定向复核
                                 │
                                 ▼
                    目标复核后的物理范围扩展
                    + 跨 pass 身份冲突审计
                                 │
                    冲突未解析 ──┴──► 安全拒绝
                                 │
                                 ▼
                    受约束状态重建与第一次重规划
                                 │
                                 ▼
              无候选边的实体区域与场景支撑面观测
                                 │
       ordered chain：先做强像素接触 + full-geometry PASS 认证
                       并延迟普通 relation VLM
                                 │
          common workspace baseline 只作为几何假设
                                 ▼
       仍有 eligible blocker：构造 exact-complete 的
       定向 RelationGraphRequest，并绑定 observation 哈希
                                 │
          独立 edge-blind visible_contact 关系证据
                                 ▼
                  scene-root 支撑关系对账
                                 │
              不确定 ────────────┴──► 安全拒绝
                                 │ 若根关系改变
                                 ▼
                    再次完整重建与重新规划
                                 │
                                 ▼
       重建 full request；roster 缺项时做一次有界 region refresh
       随后用请求绑定的 observation 重新认证
                                 │
                                 ▼
        符号 + 图 + 物理不变量 + full-request 视觉证书 PASS
                                 │
                       发布或安全拒绝
```

这里的“复用 observation”首先指复用与图像收据绑定、且不包含候选关系边的
实体 bbox 和支撑面观测。定向 relation observation 也只能在与
`RelationGraphRequest` 成对保存、请求 roster exact-complete 且两者语义哈希
仍匹配时复用；复用后必须针对新 claim 重新验证。旧候选的 fusion 判定和证书
不会直接复用于新计划。

## 1. 物理语义图与局部诊断

系统把 PDDL 状态转换成有向物理关系图：

- 节点表示可移动物体、容器、机器人和稳定支撑面；
- 边采用 `child → immediate physical parent` 方向；
- `on(x, y)` 表示 `x` 由 `y` 直接支撑；
- `inside(x, c)` 表示 `x` 位于容器 `c`；
- table、rack、drawer 等类型具有不同的支撑和动作能力。

诊断只展开与指令、计划动作及支撑祖先有关的因果切片。它可以删除已经由图
中路径证明为宏观祖先的冗余支撑边，但不会在两个不可比较的父节点之间猜测。

## 2. 选择性路由

本地诊断联合比较两次感知、候选状态和候选计划：

| 路由 | 条件 | 处理 |
|---|---|---|
| `passthrough` | problem 和 plan 已完整验证 | problem 与 plan 字节级原样发布 |
| `replan_only` | 状态与目标可锁定，但计划缺失或不合格 | 在满足严格证明时零额外感知重规划 |
| `deterministic_goal_repair` | 指令中的显式顺序可确定性编译 | 重建目标并重新规划 |
| `targeted_goal_review` | 目标语义或身份需要复核 | 只运行目标复核 |
| `targeted_physical_review` | 任务相关物理关系冲突 | 只运行物理复核 |
| `targeted_joint_review` | 目标和物理状态都不确定 | 先目标复核，再物理复核 |
| `blocked_invalid_artifact` | 输入缺失或结构不合法 | 不调用修复模型，直接拒绝 |

路由不读取任务 ID。对象别名只有在唯一且可证明时才允许对齐；候选不唯一时
保持不确定。

## 3. 目标条件化的物理复核范围

路由发生在目标复核之前，因此初始物理切片不会自动包含目标复核新引入的对象。
目标复核完成后，系统运行
`expand_goal_conditioned_physical_scope`，重新计算物理复核范围：

1. 找出原目标与复核目标之间发生变化的物理关系端点；
2. 加入通过 `visible_attribute` 或 `scene_reference` 完成视觉绑定的对象；
3. 排除机器人与 table、rack、drawer 等稳定根节点；
4. 对只有 `inside` 关系、且未被目标复核视觉绑定的隐藏对象保持锁定；
5. 将其余新增对象并入 `subjects_to_review`。

这个步骤只扩展“哪些对象必须被物理复核”，不会让目标 reviewer 直接修改初态。
结果保存为：

```text
identity/goal_conditioned_physical_scope.json
```

## 4. 跨感知 pass 的身份冲突审计

一个 closed-roster 目标复核只能在第二次感知给出的 ID 中选择对象，不能独自
证明第一遍的颜色 ID 与第二遍的书名 ID 指向同一实体。因此系统在目标复核后
运行 `detect_cross_pass_identity_conflicts`。

当前实现检测两类风险：

- 指令中的视觉描述能匹配第一遍的一个或多个描述性 ID，但目标复核选择了一个
  不包含该描述的第二遍 ID，且没有独立别名证书；
- 两个不同、互不相容的视觉描述被目标复核绑定到同一个第二遍对象。

检测到冲突时，当前系统返回 `cross_pass_identity_unresolved` 并拒绝继续发布。
它**不会**自动建立别名，也没有声称已经解决视觉身份消歧。审计产物为：

```text
identity/cross_pass_identity_audit.json
```

## 5. 结构化复核与受约束重建

只有路由要求时才调用 goal/physical review VLM。提示词限定：

- 可见对象 roster 和需要复核的对象；
- 合法谓词、对象类型与物理父节点种类；
- 完整的结构化输出 schema；
- `ambiguous`、`not_visible` 和替代关系。

VLM 不能输出任意新 problem。输出必须通过对象、谓词、类型、置信度、关系
方向、支撑链和证据范围验证。随后 `reconstruct_problem` 按完整切片重建：

- 没有目标复核时锁定目标；
- 没有物理复核时锁定初态；
- 未列入物理复核范围的关系保持锁定；
- `clear` 等派生事实由重建后的直接支撑图重新生成；
- 所有变化记录在 `reconstruction_result.json`。

这一步生成候选状态，而不是在原始 `problem.init` 上执行任务特定 patch。

## 6. 物理能力约束与经典重规划

重规划前，系统从物理语义配置编译动作能力约束：

- 只有可堆叠对象才能作为 `stack` 的目标；
- table、rack 等稳定支撑面使用领域已有的专用取放动作；
- 当领域没有 drawer 顶面的专用谓词时，只允许保留已观测支撑和执行取下，
  不会赋予任意放置能力；
- `inside` 不会被编译成垂直堆叠边。

随后使用 Fast Downward 求解，并立即执行符号回放、图回放和物理不变量检查。

## 7. 场景根支撑关系对账

结构化 physical reviewer 可能正确识别塔内次序，却把整个塔的根误判为附近
drawer 或抽象 floor。初次候选重规划后，视觉阶段生成不含候选关系边的实体
区域和场景支撑面，并附带 bbox/surface 的来源质量证明。系统随后运行
`reconcile_scene_root_supports`。

该模块不读取 task ID、计划或期望答案，只对以下结构对象工作：

- 有序支撑链的最底层物体；
- 或在缺少显式链时，结构上支撑其他被复核物体的塔底。

### 7.1 栈内接触与定向 roster

对于 ordered chain，系统先使用独立 detector/mask bbox 沿重力方向验证相邻
物体的接触和次序，并把这些接触与 `full_request.json` 中的
`direct_support(upper, lower)` claim 及其 `full_geometry_certificate.json`
结果逐边对齐。普通 relation VLM 在这一步被延迟，使确定性几何先缩小真正仍
需复核的实体范围。

只有当一条链的选定次序完整、处置为 `KEPT` 或 `REORDERED`，并且每一对相邻
接触都由强像素证据认证为 `SUPPORTED`，而且对应的 full-geometry
direct-support claim 已经为 `PASS` 时，后续定向 relation roster 才能排除该
链中已完成双重认证的**非根成员**。塔底根节点始终保留；table、rack、drawer
等稳定表面始终保留；其他任务相关实体也全部保留。

强像素接触本身不等于可以裁剪。例如某条相邻边虽然几何上接触，但其
full-geometry claim 仍因 `competing_rack_membership_unresolved` 等原因是
`UNKNOWN`，则该 contact 的 child 和 parent 都会保留到 edge-blind relation
roster。任一接触缺失、接触证据不强、claim 缺失或 claim 非 `PASS` 都不能被
裁剪。这个步骤不读取候选 plan 或 PDDL 中的期望父边。

### 7.2 common workspace baseline 不是 table 事实

当至少两个完整可见的塔底给出一致高度时，像素模块可以估计 common workspace
baseline。该 baseline 只说明“多个根可能接触同一条工作平面”，不包含该平面
属于 table、rack、drawer 或 floor 的语义。因此：

- baseline 只以 `surface_hypothesis` 保存，不进入强支撑面集合；
- 它会使自由文本 VLM 给出的 table surface 失效，而不会自动合并成 table
  的像素表面；
- 只有独立、edge-blind 的 relation observation 对每个根给出高置信
  `direct_support(root, table)`，且证据类型为 `visible_contact`，才能把共同
  平面的语义归属提升为 table；
- `projection_only`、垂直投影重合或“场景宏观上是桌面”都不能完成该归属。

因此 baseline 提供几何位置，独立 relation graph 提供语义父节点，两者职责
分离。

### 7.3 根关系的保守更新

根关系只有同时满足下列条件才会改变：

1. 塔底 bbox 来自独立 detector/mask 证据；
2. 候选支撑面具有独立像素来源，或 common baseline 已由独立
   `visible_contact` 证据归属到具体稳定表面；
3. 沿重力方向的接触距离、水平投影和方向满足冻结策略；
4. 没有同样可信的竞争支撑面；
5. 至少两个独立塔底接触同一个场景根，且支撑面坐标一致。

因此它不会把“场景宏观上是桌面”编译成所有物体的 `on_table`。只会修改塔底，
例如：

```text
yellow → purple → green → table
red    → orange → blue  → table
```

单塔、弱来源表面、竞争父节点或缺失证据都会得到 `ABSTAINED`，不会猜测。
当前实现还没有独立、强来源的 floor boundary 证据；自由文本 VLM 的 floor
线段或 floor 标签不足以认证物理地面。因此需要把根归属到 floor、但缺少这种
独立证据时，结果保持 `UNKNOWN`/`ABSTAINED` 并 fail closed。

发生改变时，系统从锁定的基础 problem 和对账后的完整 physical review 再次
运行状态重建与 Fast Downward，而不是对第一次重建结果做原子替换。

相关产物包括：

```text
scene_surface_reconciliation.json
scene_surface_reconstruction.json
scene_surface_replan/
```

## 8. 重规划后的 observation 复用与重新认证

scene-root 对账改变状态和计划后，旧视觉证书已经绑定到旧请求，不能继续使用。
系统会：

1. 基于新 problem 和新 plan 重建完整视觉 claim request；
2. 比较新 `full_request` 的实体 roster 与旧 bbox/surface observation；
3. roster 未变时直接复用旧 observation，region VLM 调用数为零；
4. 若新 `full_request` 引入旧 observation 缺失的实体，只允许发起一次有界
   region refresh，并强制
   `run_visual_grounding_stage(..., run_relation_review=False)`；
5. refresh 必须返回覆盖新 roster 的 observation 和质量上下文；失败时立即以
   `scene_surface_region_refresh_abstained` 拒绝，不循环刷新，也不使用缺项
   observation 继续认证；
6. 使用最终 observation 重新运行确定性几何验证，重新编译指令初态证据并做
   claim projection；
7. 重新计算 relation-review eligibility；
8. 若已有定向 relation observation，则先验证它与 exact-complete
   `RelationGraphRequest`、图像收据、重力轴和成对语义哈希仍一致，再对新
   claim 重新运行 relation fusion；
9. 分别生成绑定新 full request 的严格证书和用于 evidence projection 的审计
   证书。

因此，实体 roster 不变时重新认证仍是零 region 调用；只有 roster 扩张且旧
observation 确实缺项时才增加一次 bounded region refresh。该 refresh 本身不
运行 relation VLM，后续 relation 调用仍须重新满足 §9 的 eligibility。合格的
relation observation 是可复核的原始观测，不等于可复用的结论；旧 relation
fusion verdict 和旧证书不会被复制。若新请求引入的关系无法由这些
observation 验证，就保持 `UNKNOWN` 或 `FAIL`。

## 9. ordered-chain 延迟与 eligible relation review

### 9.1 为什么延迟普通 relation VLM

relation-graph VLM 不是固定调用。对于没有 ordered chain 的任务，系统按普通
eligibility 规则决定是否调用；对于包含 ordered chain 的任务，初次视觉阶段
仍计算并记录 eligibility，但延迟普通 relation VLM。只有强像素接触及对应
full-geometry direct-support `PASS` 完成安全裁剪、且 scene-root 前置分析后仍
有必要时，才对缩小后的 roster 发起定向调用。若像素视觉证书已为 `PASS`，
则不需要这次调用。

定向 `RelationGraphRequest` 是 role-free、edge-blind 的：它只包含图像收据、
重力轴以及精确的实体 ID/type roster，不包含候选支撑边、计划动作或期望答案。
返回的 relation observation 必须：

1. 对 roster 中每一个实体恰好给出一个 assignment；
2. 不遗漏实体，也不增加 roster 外实体；
3. 只引用 roster 内的 parent/competitor；
4. 与请求的图像收据、重力轴和实体类型一致；
5. 形成无环父图。

这里的 exact-complete 指“完整覆盖这一次定向请求的 roster”，不要求重新覆盖
最初 full-roster observation。请求和 observation 分别计算语义 SHA-256，并
成对写入 reconciliation/fusion 结果；任一缺失或不匹配都拒绝使用。

### 9.2 scene-root 专用门控

普通 relation eligibility 要求所有非 `PASS` claim 都属于可安全复核的白名单。
scene-root 对账还需要处理一种更窄的情况：reconciliation 已明确点名某些根，
但这些根当前的 `direct_support` 或 `floor_support` claim 本身正是待替换对象，
不能先要求它们通过普通 fusion eligibility。

当前专用门控不采用
“`relation_review_recommended OR ordinary_eligibility`”的宽松条件，也不会让
一个不可复核的 root claim 触发全局拒绝。它执行以下精确规则：

1. 仅在 ordered-chain 的普通 relation review 已延迟、reconciliation 状态为
   `ABSTAINED` 且明确返回 `relation_review_recommended` 时启用；
2. 只把 reconciliation 点名的 root subject 所对应、当前非 `PASS` 的
   `direct_support`/`floor_support` claim 加入 exemption；
3. 豁免集合只能包含上述 claim，且每个点名 root 都必须至少被其中一项覆盖；
   身份 claim、非根物理 claim 和未被 reconciliation 请求的 claim 都不能
   豁免；
4. 除这些精确 root claim 外，**其余每一个非 PASS claim**仍必须逐项满足普通
   relation eligibility，包括身份先为 `PASS`、问题类别在白名单内、无强像素
   反驳且无证书级错误；
5. 任一非豁免 blocker 不合格时，不调用 scene relation VLM。

这使专用门控只放宽 reconciliation 真正需要重新判定的根边，同时继续保护场景
中的 rack membership、inside、identity 和其他 direct-support blocker。
`scene_relation_targeting.json` 同时记录请求的 root、精确 exemption、保留
roster 和非 scene blocker 的门控结果。

### 9.3 普通 blocker eligibility

只有基础几何证书的**全部剩余非 PASS claim** 都满足可复核条件时，
`should_run_relation_review` 才为真：

- claim 必须是 `direct_support`、`inside` 或 rack membership；
- subject 与 target 的身份 claim 已经 `PASS`；
- `UNKNOWN` 只能来自预先列举的深度或支撑面缺失类别；
- `FAIL` 只能来自白名单内的弱几何问题，而且不能有 detector/mask 或
  pixel-derived strong surface 支持；
- 证书级错误、身份不确定、强像素几何反驳或任何不支持的 blocker 都会阻止
  relation VLM 调用。

`competing_rack_membership_unresolved` 是一个白名单内的 direct-support
`UNKNOWN`：它表示强 2D 接触附近仍存在一个可见 rack，像素几何不能证明父
节点的排他性。该状态可以请求独立、edge-blind relation review 来消歧，但
**不能**被强像素接触直接升级为 `PASS`，也不能据此裁剪对应的 child/parent。

独立 relation graph 只有在图像收据、重力轴、实体 roster 和父图结构均一致，
且对应关系证据达到阈值时，才能把 eligible claim 升级为 `PASS`。它不能覆盖
强像素证据，也不能修改非 eligible claim。

## 10. 发布证书与严格视觉要求

候选计划需要四类证书：

1. **符号回放**：动作前提、效果和目标在 PDDL 上成立；
2. **图结构回放**：直接支撑与包含关系随动作正确转移；
3. **物理不变量**：唯一父节点、无环、顶部可取、容器状态和动作能力合法；
4. **实际像素/视觉验证**：完整因果 claim 集在 full-request 严格证书中得到
   `PASS`。

视觉阶段明确区分两份视觉证书：

- `certificate.json` 绑定 `full_request.json`，覆盖完整因果 claim 集。它是
  严格发布证书，也是 pipeline 中 `visual_certificate.status` 和结果字段
  `pixel_visual_certificate_status` 的唯一来源；
- `projected_certificate.json` 绑定 evidence projection 后的 `request.json`。
  它只用于审计哪些 claim 由 instruction/evidence sidecar 处理、哪些仍需视觉
  证据，不能参与 release decision，也不能代替 `certificate.json`。

因此 projected certificate 即使为 `PASS` 或 `NOT_APPLICABLE`，也不能掩盖
full-request certificate 中的 `UNKNOWN`/`FAIL`。

发布策略为 fail-closed：

- 字节级 passthrough 可使用与“状态和计划均未改变”绑定的豁免；
- `replan_only` 只有在初态、目标和完整因果切片均锁定且两次感知一致时，才
  能使用显式 plan-only 零调用豁免；
- 任何 physical state change 都必须取得最终 `certificate.json` 的实际
  `PASS`；
- structured physical review 不能把后续 `UNKNOWN` 当成正证据；
- `UNKNOWN` 和 `FAIL` 都不能发布发生物理状态变化的候选。

`EvidenceGroundingCertificate` 作为另一份审计产物，单独记录指令与多源证据
的汇总状态；它与 `projected_certificate.json` 都不会替代 full-request
`certificate.json`，也不参与上述发布豁免。即使 evidence certificate 或
projected certificate 为 `PASS`，只要 `certificate.json` 不是 `PASS`，发生
physical state change 的候选仍会被拒绝。

旧版本的 physical-review visual abstention 放行不属于当前发布策略。

## 审计产物与调用计数

每次运行会按实际经过的分支保存输入绑定、复核、重建、规划和证书产物。
`result.json` 汇总最终 disposition、证书状态、scene-root 对账状态及调用数。

额外调用按以下阶段分别计数：

- goal/physical structured review；
- 初次 visual region observation；
- scene-root 重规划后、仅在新 full request 缺少实体时触发的 bounded region
  refresh；
- 条件式 relation graph review。

这些计数不包含 UniDomain 原有两次正常感知。重规划后若 observation roster
已完整，bbox/surface 重新认证是确定性的零 region 调用；若新 full request
引入缺失实体，则把 bounded refresh 的实际 region VLM 调用计入
`visual_grounding_vlm_calls`，并在 `scene_surface_region_refresh` 中记录
`attempted`、`succeeded` 和 `missing_entity_ids`。refresh 阶段固定
`run_relation_review=False`。重新计算后仍满足 relation eligibility 时，才
可能另增 relation VLM 调用。ordered-chain 的普通 relation review 会先标记为
deferred；若之后的像素认证已经足够，则为零次 relation 调用，否则只对上述
定向 exact-complete roster 调用。

## 泛化边界与实验口径

泛化来自关系类型、图约束、证据来源、动作能力和 fail-closed 发布策略，而不
是 15 个任务编号或人工物理图。当前限制包括：

- 跨 pass 身份冲突目前只能检测并拒绝，尚未实现独立身份消歧；
- scene-root 对账要求多根共面，单个物体的错误根关系会保守拒绝；
- common workspace baseline 目前只是几何假设，必须由独立 edge-blind
  `visible_contact` 证据完成具体表面归属；
- floor boundary 目前没有独立强证据来源，相关根关系会保守拒绝；
- 2D bbox 与支撑面不能证明所有遮挡、深度和真实接触；
- 发布证书不等价于真实机器人闭环执行；
- 新对象类型或新动作语义仍需扩展物理语义配置。

本轮代码改动的单元测试与归档回放说明这些安全条件按设计工作，但不能据此
宣称新的任务成功率。仓库中的 selected development 结果早于当前严格发布
策略，其中已有人工确认的 false positive。当前代码仍需要：

1. 对冻结 15 任务进行一次新的、单批次干净运行；
2. 对原 100 任务检查成功案例回退；
3. 对发布计划进行执行级或人工逐项复核。

在这些实验完成前，不应把历史机器发布率表述为当前方法的规划正确率或机器人
执行成功率。
