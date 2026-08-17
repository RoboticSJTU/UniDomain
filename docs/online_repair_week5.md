# UniDomain 在线规划修复：第五周实现报告

> **第六周口径更新（2026 年 7 月 23 日）**
>
> 本文冻结的 `v8` 结果只代表 14 个候选通过三重符号验证，不能等同于已修复或实机成功。
> 第六周加入像素视觉证书后，14 个已运行任务中只有 Combination-39 和
> Combination-40 保留为四证书候选；其余为 6 个 UNKNOWN、6 个 FAIL。
> Desktop-20 按决定跳过。最终 selected evidence 包含 15 次区域调用和 2 次
> 无角色、candidate-edge-blind 关系调用，共 17 次额外调用，不含 UniDomain 原有两次。
> C39/C40 的关系调用各 1 次且无重试，两例名义和本次实际在线口径均为
> `原 2 + 区域 1 + 关系 1 = 4`。
>
> 关系图与区域阶段使用同一个 GPT-4.1 和同一图像，不是独立模型或传感器；
> “edge-blind”只表示关系 prompt 不接收候选边，并剥离 `evidence_role` /
> `request_support_surfaces`。最终只局部消费 C39/C40 各自的两条 rack 边。
>
> 对 85 个原报告成功任务，目前只有 67 个静态透传；其余 18 个是尚未运行所选路线
> 和任务执行的回退风险，因此不能宣称“无回退”。BlockWorld 20/20 也只有静态审计。
> 最新结果以
> [`online_repair_week6.md`](online_repair_week6.md)、
> [`final_four_v5/summary.json`](../outputs/online_repair/week6_v1/final_four_v5/summary.json)、
> [`failure15_visual_summary_v3.json`](../outputs/online_repair/week6_v1/failure15_visual_summary_v3.json)
> 和
> [`gate_audit_success85_static_risk.json`](../outputs/online_repair/week6_v1/gate_audit_success85_static_risk.json)
> 为准；旧 `final_four_v2` / `final_four_v3` / `final_four_v4` 已被 v5 取代。

## 本周交付结果

第五周已经实现为一条默认接入 `task_planner_pipeline` 的“验证后再选择性修复”流程。
它不读取任务 ID，也不维护某个失败案例的补丁表。

最终冻结版本是
[`prepared_failure15_v8`](../outputs/online_repair/week5_v1/prepared_failure15_v8/prepared_manifest.json)。
按此前决定不运行 Desktop-20 后，其余 14 个原失败任务全部生成了通过三重符号验收的候选计划，
实际只新增 5 次 GPT-4.1 调用。逐项结果见
[`failure15_summary_v8.md`](../outputs/online_repair/week5_v1/failure15_summary_v8.md)。

这里的“通过”严格限定为规划层候选通过验证，不等同于机器人实机执行成功。

## 最终流程

1. 使用 UniDomain 已生成的问题和计划建立定向物理图，边统一表示为
   `被支撑物 → 最近物理父节点`。
2. 分别检查初始图、逐步计划回放和目标图，输出 `PASS / FAIL / UNKNOWN`。
3. 在调用额外 VLM 前先执行确定性最近支撑投影：
   - 将 `on(x, typed_fixture)` 规范为 `on_table / on_rack / on_plate` 等类型谓词；
   - 如果候选父节点之间存在可证明的祖先路径，只保留最近父节点；
   - 两个无关父节点、环或不完整链不会被猜测，仍交给后续复核。
4. 如果原计划和图全部通过，问题与计划按字节原样透传，额外调用为 0。
5. 如果只需重新规划，锁定初始状态和目标，直接用加过物理约束的 domain 重规划。
6. 只有仍存在像素歧义的组件才调用 GPT-4.1：
   - 目标错误只重建完整目标；
   - 物理错误只重建争议对象的直接父节点；
   - 两者同时错误才执行两个独立阶段。
7. 竖直堆叠要求 VLM 同时给出从上到下的有序支撑链，程序检查该顺序与箭头完全一致。
8. JSON 格式正确但存在低置信度、多子节点、方向冲突或不可操作支撑时，
   blocker 会反馈给同一阶段重试；超过上限则安全拒绝。
9. 重规划 domain 自动加入以下通用约束：
   - 只有可堆叠对象能参与 `stack / unstack`；
   - 固定 fixture 不能作为普通积木移动；
   - 支撑着其他物体的对象不能先被拿走；
   - 从 floor 取物也必须满足 `clear`。
10. 候选计划只有同时通过以下三项才会写为接受结果：
    - 完整精确 PDDL 回放；
    - 定向物理图回放；
    - 物理不变量检查。

## 为什么这不是案例 patch

核心规则只依赖谓词类型、图上的祖先关系、动作前置条件和支撑方向：

- “书在 rack 上，同时宏观在 table 上”会被识别为
  `book → rack → table`，删除冗余 `book → table`；
- C38/C39 的积木同理，保留相邻积木边，删除跨过中间积木的 table 祖先边；
- 如果两个 rack 都可能直接支撑同一本书，但二者之间没有祖先关系，系统不会擅自删除任何边；
- rack 中并排、前后排列的盘子由各自槽位独立支撑，不因二维遮挡而形成 plate→plate 箭头。

这些规则没有任务编号、颜色组合或对象名称分支。

## 15 个原失败任务

最终实测口径：

- 14 个已运行任务：14 个产生三重验证通过的候选计划；
- Desktop-20：按用户决定放弃，未调用模型；
- 实际新增 GPT-4.1：5 次；
- C38、C39、Kitchen-13：通过确定性支撑投影降为 0 次额外调用；
- Kitchen-12：1 次复核后正确识别两个盘子分别位于 rack，生成 8 步计划；
- Combination-19：目标和物理状态各复核一次，是已运行任务中唯一使用 2 个额外阶段的任务。

完整自然语言表格与证据路径见
[`failure15_summary_v8.md`](../outputs/online_repair/week5_v1/failure15_summary_v8.md)。

## 100 任务静态门控审计

最终审计文件是
[`gate_audit_all100_v4.json`](../outputs/online_repair/week5_v1/gate_audit_all100_v4.json)：

| 路线 | 任务数 |
|---|---:|
| 原样通过 | 67 |
| 只重新规划（含确定性支撑投影） | 9 |
| 确定性目标修复 | 1 |
| 定向物理复核 | 10 |
| 定向目标复核 | 9 |
| 联合复核 | 4 |

静态统计中，23/100 个任务会触发额外 VLM，名义额外阶段总数为 27。
若原 UniDomain 固定为每任务 2 次调用，则总调用量为 `200 + 27 = 227`，
平均 `2.27 次/任务`；单任务最多额外 2 次，即总计最多 4 次。
结构或语义验证失败后的重试属于实际调用开销，不包含在名义阶段数中。

## 原成功任务回退检查

[`gate_audit_blockworld20_v4.json`](../outputs/online_repair/week5_v1/gate_audit_blockworld20_v4.json)
显示：

- BlockWorld 20/20 的源图均为 `PASS`；
- 20/20 均走字节级 `passthrough`；
- 20/20 额外 VLM 调用为 0；
- 初始状态、目标和原计划全部锁定。

这证明静态门控没有误触发这 20 个原成功任务；它不是一次新的机器人实机 20/20 重跑。

## 验证与代码位置

- 在线修复测试：175 项通过；
- 全项目测试：366 项通过；
- 选择门控：`src/unidomain/online_repair/selective_gate.py`；
- 最近支撑投影：`src/unidomain/online_repair/support_projection.py`；
- 图证书：`src/unidomain/online_repair/graph_certificate.py`；
- 结构化语义重试：`src/unidomain/online_repair/structured_stage.py`；
- 完整 PDDL 验证：`src/unidomain/online_repair/symbolic_validation.py`；
- 规划入口集成：`src/unidomain/task_planner/week5.py`。

## 当前边界

1. 14 个结果是符号候选，不是实机执行结果；正式评测仍需逐项运行。
2. 截至第五周尚未加入像素级 mask/重力轴证书。完整但像素错误的 VLM 支撑树仍可能在纯符号层自洽，
   因此系统优先保留可确定投影的已有相邻边，并对额外重建采用有序链和可操作性约束。
3. 100 任务统计是门控静态审计，不是 100 个任务的完整重新调用与执行。
4. GPT-4.1 经第三方兼容接口调用；产物记录请求模型名和调用日志，但当前接口未提供足够的
   provider/system-fingerprint 信息来证明具体后端版本。
