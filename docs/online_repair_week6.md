# UniDomain 在线规划修复：第六周实现与实测报告

> 完成日期：2026 年 7 月 23 日
>
> 本周目标：给第五周的三重符号候选增加像素视觉证书，并且只在证据确实不足、
> 额外 VLM 有机会解决问题时才调用关系图复核。
>
> 重要口径：本文中的 `PASS` 是四张规划/视觉证书通过，不是机器人实机执行成功。

## 一、最终结论

第六周已经完成正式实现，并接入默认在线规划发布门。

第五周曾有 14 个任务通过三重符号验证。加入严格的第四张视觉证书后：

| 第六周视觉结果 | 数量 | 含义 |
|---|---:|---|
| PASS | 2 | Combination-39、Combination-40 可保留为四证书候选 |
| UNKNOWN | 6 | 图像不能证明隐藏身份、容器深度或接触关系，安全拒绝 |
| FAIL | 6 | 存在明确身份/支撑几何矛盾，安全拒绝 |
| 按决定跳过 | 1 | Desktop-20 |

因此，第五周的“14 个候选”不能继续表述为“14 个已经修复的任务”。
当前更准确的结论是：

> 14 个已运行任务均有三重符号候选；经过第六周像素视觉验收后，
> 只有 Combination-39 和 Combination-40 保留为四证书候选。

完整机器可读汇总见
[`failure15_visual_summary_v3.json`](../outputs/online_repair/week6_v1/failure15_visual_summary_v3.json)。

## 二、第六周解决的核心问题

第五周检查的是：

1. 计划是否能按 PDDL 前置条件完整回放；
2. 定向物理图是否自洽；
3. 计划是否违反物理不变量。

这三项都可能被一个“完整但看错图像”的初始状态同时骗过。
例如，VLM 可以把实际在 rack 槽位里的物体描述成在 table 上，
之后的规划和符号验证仍可能完全自洽。

第六周增加了第四个问题：

> 候选计划依赖的初始物理关系，是否有来自当前任务原图、且未被候选边提示的像素证据？

它不使用人工 oracle 物理图，也不读取某个任务的正确答案。

## 三、正式在线流程

对非原样透传的候选，默认流程现在是：

1. 对原任务图像做方向归一化、RGB 转换和元数据剥离，冻结图像 SHA256、
   宽度和高度。
2. 根据候选计划提取动作相关实体和初始物理关系，但第一阶段只把实体名单
   发送给 GPT-4.1，不发送候选关系、PDDL、计划或任务 ID。
3. 在发送给 VLM 的推理副本上叠加通用的 `0–1000` 坐标网格；
   冻结 receipt 仍绑定无网格的原始归一化图像。
4. VLM 只输出对象身份、可见性、bbox 和可见 fixture 表面。
5. 对符合通用命名语义的彩色 block、bowl 和 drawer，使用图像像素做
   family-aware 颜色区域锚定；歧义会覆盖 VLM 的猜测并变成 `AMBIGUOUS`。
6. 在 rack bbox 内独立检测细长水平横杆，不跨遮挡补线，也不把 bbox 外的暗线
   当成 rack 表面。
7. 使用冻结阈值做确定性几何验证，得到第一张几何视觉证书。
8. 只有当所有非 PASS 项都恰好是
   `rack_depth_or_contact_unverified` 时，才调用额外的边盲关系图 VLM。
9. 关系图仍调用同一个 GPT-4.1、查看同一张归一化任务图；它不是第二个模型或新传感器。
   它的独立性仅指输入对候选边盲：prompt 会剥离区域阶段的 `evidence_role` 和
   `request_support_surfaces`，也不发送候选关系、PDDL、计划或任务 ID，只保留图像
   receipt、重力方向和无角色实体 roster。
10. 程序最后才把这份 candidate-edge-blind 观察与候选边比较。child、parent、
    `relation_kind` 必须完全一致，且 `relation_kind` 与 `evidence_kind` 必须满足
    严格白名单：`direct_support → visible_contact`、`inside → enclosure`、
    `rack_membership → rack_slot | front_occlusion`；`projection_only` 不能放行。
    只有置信度也达标时，才允许把对应 UNKNOWN 升级为 PASS。
11. 最终候选只有同时通过精确 PDDL、物理图、物理不变量和视觉证书，
    才能写入接受结果。

原问题和原计划均通过的任务仍走字节级透传，不解码图像，也不增加 VLM 调用。

完整 receipt 链为：

> `task_id + 原始 JPG receipt` → `evaluation_binding receipt` →
> `accepted problem/plan receipts` → `归一化图像 + request + policy receipts` →
> `v2 视觉证书 + relation observation semantic hash`

其中 `evaluation_binding` 还绑定原发布 problem/plan；第五周接受的 problem/plan
则由 v5 的 `call_accounting.json` 另行记录路径与 SHA256。因而最终证书不能脱离
某个具体任务、原图或候选 problem/plan 被复用。

最终 v5 还递归验证每次结构化 VLM 阶段的 input、prompt、schema、每个 attempt
record、accepted validated draft 和 stage manifest。运行时 observation 必须能由
accepted draft 加上 manifest 中的 `gpt-4.1` producer 唯一重建；模型名、图像哈希和
实际 attempt 数也必须一致。该检查替换了 C8 中 producer 标记矛盾的旧证据。

## 四、为什么额外 VLM 不会强行翻案

关系图复核的预调用门必须同时满足：

- 几何证书状态是 `UNKNOWN`，不能是 `FAIL`；
- 没有证书级 receipt 或重力错误；
- 至少存在一个非 PASS claim；
- 所有非 PASS claim 都是 `on_rack(subject, rack)`；
- 每条 claim 的全部问题都恰为 `rack_depth_or_contact_unverified`；
- subject 和 rack 各自的身份 claim 已经 PASS。

下列情况一律不调用关系图：

- 对象不可见或身份歧义；
- bbox 与候选 rack 明确不相交；
- 支撑方向反了；
- 接触间隙明确过大；
- `inside` 只能由二维框推断；
- 同时还存在其他种类的 UNKNOWN。

几何证书也采用保守可见性语义：只要接触关系任一端是
`PARTIALLY_VISIBLE`，就返回 `contact_extent_incomplete / UNKNOWN`，
不能用被裁剪或遮挡后的 bbox 边缘证明接触。

即使已经调用关系图，图像 receipt、重力方向、实体 roster、父节点引用或无环性
有任一不匹配，也不会升级。

升级后的 v2 证书除自己的 request/policy 绑定外，还能通过
`relation_observation_semantic_sha256` 单独绑定关系 observation 的语义哈希，
并记录被升级的 claim ID，不能只保留一个脱离证据的 `PASS` 字符串。

需要特别说明：关系图不是独立模型、独立相机或独立传感器，它与区域观察使用同一
GPT-4.1 和同一图像。这里的“独立”仅是 candidate-edge-blind 的信息隔离。C39/C40
的整图 observation 还包含其他父边，但这些边不被当作正确结论；融合器只局部消费
预调用门列出的绿碗、白碗两条 `bowl → rack1` 边。

最终审计还发现，C39 关系 observation 的积木子图有 4/6 条父边与确定性几何证书
不一致，C40 也有 2/6 条不一致。当前 `relation_context_valid` 只表示 receipt、重力、
roster、引用、无环性和证据类型合法，不表示整张场景图正确。两例的 PASS 因而都只能
解释为 rack 局部证据满足现有融合规则，不能解释为完整关系图获得了独立复核。这是
后续论文实验必须单独报告和消融的有效性风险。

## 五、15 个原失败案例的实测

Desktop-20 继续按此前决定跳过。其余 14 个任务全部完成第六周视觉验收。

| 序号 | 任务 | 第四视觉证书 | 是否调用关系图 | 主要原因 |
|---:|---|---|---|---|
| 1 | Desktop-16 | UNKNOWN | 否 | 粉色书和抽屉内纸巾不可见；白书的 rack 深度仍不可判定 |
| 2 | Desktop-17 | UNKNOWN | 否 | 粉色书和纸巾不可见；白书只有二维 rack 证据 |
| 3 | Desktop-18 | UNKNOWN | 否 | 粉色书、纸巾和 table 不可见；不能补猜隐藏关系 |
| 4 | Desktop-19 | UNKNOWN | 否 | table 身份歧义、纸巾不可见；两本书的 rack 深度未证明 |
| 5 | Desktop-20 | 跳过 | 否 | 按用户决定放弃该书本识别失败案例 |
| 6 | Kitchen-12 | FAIL | 否 | bowl 到 table 的接触间隙过大；食物 inside 只有二维证据 |
| 7 | Kitchen-13 | FAIL | 否 | bowl/table 支撑方向与像素几何冲突；两个 inside 未证明 |
| 8 | Combination-8 | FAIL | 否 | 积木 8 不可见；新 GPT-4.1 bbox 还使积木 6 到积木 2 的接触间隙明确超阈值 |
| 9 | Combination-16 | FAIL | 否 | 蓝碗身份歧义，书本到 table 的接触间隙过大 |
| 10 | Combination-18 | UNKNOWN | 否 | table 支撑面未可靠定位，corn 在 bowl 内只有二维证据 |
| 11 | Combination-19 | UNKNOWN | 否 | table 身份歧义，corn 的 containment 深度未证明 |
| 12 | Combination-36 | FAIL | 否 | 白碗身份歧义，绿碗与 rack 的局部几何不相交 |
| 13 | Combination-38 | FAIL | 否 | 橙碗像素区域歧义，多个碗与 rack 的几何重叠过小 |
| 14 | Combination-39 | PASS | 是 | 仅绿碗、白碗的 rack 深度为 UNKNOWN；边盲关系观察给出 rack-slot 证据 |
| 15 | Combination-40 | PASS | 是 | 仅绿碗、白碗的 rack 深度为 UNKNOWN；边盲关系观察给出 rack-slot 证据 |

逐 claim 状态、问题码和证据目录都已写入机器汇总，不需要依赖这张人工表。

## 六、四个重点候选的变化

### Combination-8

图中可见七个积木，但积木 8 位于关闭抽屉内。
旧冻结目录的 stage manifest 与 observation producer 标记不一致，v5 没有继续使用
该证据，而是用当前严格 schema 重新调用 GPT-4.1。新证据表明：

- `identity:block8 = UNKNOWN`；
- `in_drawer(block8, drawer) = UNKNOWN`；
- `on(block6, block2)` 的归一化接触间隙为 100，超过冻结阈值，因此为 FAIL；
- 不满足 rack-only 升级条件；
- 最终证书为 FAIL。

这里的 FAIL 是像素证书对当前 bbox 的确定性判断，不是机器人执行失败；它也暴露了
单次 VLM 框定位误差会造成保守拒绝的泛化边界。

### Combination-38

局部颜色模块可靠定位了六个积木以及绿、黄、白三个碗，
但橙碗的颜色 mask 高度只有同 family 参考高度约一半。
程序没有外推被遮挡的底部，而是把橙碗保持为 `AMBIGUOUS`。

同时，当前 rack bbox 与多个碗的局部重叠不足，产生明确 FAIL。
因为已有身份歧义和几何矛盾，关系图不会被允许覆盖结果。

### Combination-39

像素模块修正了 GPT-4.1 对两座积木塔的示意性 bbox：

- 六个积木身份、相邻接触和 table 底座全部 PASS；
- 四个碗身份全部 PASS；
- 橙碗和黄碗已有局部 rack 接触；
- 只有绿碗和白碗缺少足够的 rack 深度/接触证据。

预调用门因此通过。candidate-edge-blind 关系图在不知道候选边的情况下，把四个碗都观察为
`bowl → rack1`，证据类型为 `rack_slot`。程序不采纳整图中的其他边，只使用当前仍为
UNKNOWN 的绿碗和白碗两条 rack 边，将最终证书升级为 PASS。

### Combination-40

处理过程与 Combination-39 相同：

- 积木塔和 table 关系由像素几何通过；
- 绿碗、白碗的 rack 深度为唯一剩余不确定项；
- 边盲关系图给出 `rack_slot` 证据；
- 只升级这两条 claim，最终为 PASS。

四案例冻结证据重放结果见
[`final_four_v5/summary.json`](../outputs/online_repair/week6_v1/final_four_v5/summary.json)。
旧 `final_four_v2`、`final_four_v3` 和 `final_four_v4` 已被 v5 取代，不应再用于
结果或调用量统计。

## 七、VLM 调用量

最新汇总统计的是最终结果实际选中的冻结证据链，而不是调试期间所有研究调用：

| 选中证据类型 | 额外 VLM 调用数 |
|---|---:|
| 实体/区域定位 | 15 |
| 无角色、candidate-edge-blind 关系图复核 | 2 |
| 合计 | 17 |

这里不包含 UniDomain 原本每任务的两次调用。

说明：

- 15 次区域调用和 2 次关系调用只计算最终被选中的证据，不包含被替代的研究版本；
- `final_four_v5` 是冻结证据的确定性重放，构建 v5 本身新增调用为 0；
- C8 的新版区域阶段调用 2 次：第一次输出了超出 `[0,1000]` 的坐标，被 schema
  拒绝后第二次通过；
- C39、C40 的新版无角色关系阶段各调用 1 次，均一次成功、没有 schema 或语义重试；
- 两例都只局部消费绿碗、白碗的 rack 边，整图其他输出不进入最终结论。

因此 C39/C40 的名义在线成本与本次被选中证据的实际成本相同：

> UniDomain 原始 2 次 + 区域定位 1 次 + 关系图 1 次 = 4 次。

全 15 例的“17 次额外调用”不能直接加到某次完整 100 任务在线运行上：它是冻结
selected-evidence accounting；其中原始 UniDomain 两次调用未计入。

## 八、原成功任务回退检查

最新 85 个原报告成功任务审计见
[`gate_audit_success85_static_risk.json`](../outputs/online_repair/week6_v1/gate_audit_success85_static_risk.json)。
它给出的结论不是“无回退”：

| 静态路线 | 数量 | 当前可得结论 |
|---|---:|---|
| 字节级 `passthrough` | 67 | 静态门没有改写 problem/plan |
| 非透传、需要复核 | 18 | 未调用 VLM、未重规划、未执行任务，属于未解决回退风险 |

18 个静态未实测风险按路线分组如下：

- 定向物理复核 7 个：Kitchen-1、Kitchen-2、Kitchen-3、Kitchen-4、Kitchen-5、
  Combination-26、Combination-29；
- 定向目标复核 8 个：Kitchen-9、Combination-11、Combination-12、
  Combination-13、Combination-14、Combination-15、Combination-17、Combination-25；
- 联合复核 3 个：Combination-27、Combination-28、Combination-30。

因此目前不能宣称 85 个原成功任务“无回退”。67 个透传任务只有静态字节保持证据；
另外 18 个必须完整运行所选路线并执行任务后才能排除回退。BlockWorld 20/20 虽然都在
67 个透传任务中，但也只完成了静态门控审计，不是新的模拟器或机器人 20/20 实测。

## 九、为什么这不是案例 patch

生产路径不接收任务 ID，也没有失败案例查找表。

它只依赖：

- 当前问题中的类型谓词；
- 候选计划实际使用的对象；
- 当前图像 receipt；
- 通用颜色 family 和连通域几何；
- 重力方向、接触间隙、正交重叠和 fixture 表面；
- `child → direct parent` 的关系图约定；
- `relation_kind → evidence_kind` 的严格兼容映射；
- FAIL、UNKNOWN 和 PASS 的统一升级规则。

评测脚本当然需要列出要评测的 15 个任务，但机器汇总明确记录了：

- 生产策略不使用任务 ID；
- 只有评测样本选择使用任务 ID。

当前泛化边界也必须明确：

- 颜色模块依赖 UniDomain 使用的 `block_red`、`bowl_green` 一类语义命名，
  不是适用于任意开放词汇对象的通用分割器；
- 单张 RGB 图像不能可靠证明关闭抽屉内的物体；
- bbox containment 不能证明三维 `inside`；
- rack-slot 关系仍来自 VLM，而不是深度相机或真实接触传感器。

## 十、代码与产物

核心实现：

- 区域定位和正式流水线：
  `src/unidomain/online_repair/visual_stage.py`
- 确定性几何证书：
  `src/unidomain/online_repair/visual_grounding.py`
- 自适应颜色区域：
  `src/unidomain/online_repair/adaptive_color_regions.py`
- 自适应 rack 横杆：
  `src/unidomain/online_repair/adaptive_fixture_surfaces.py`
- 边盲关系图：
  `src/unidomain/online_repair/relation_graph_stage.py`
- 安全融合与预调用门：
  `src/unidomain/online_repair/visual_relation_fusion.py`
- 四证书发布规则：
  `src/unidomain/online_repair/acceptance.py`
- task planner 接入：
  `src/unidomain/task_planner/week5.py`

评测与汇总：

- `scripts/build_week6_visual_audit.py`
- `scripts/summarize_week6_failure15.py`
- `outputs/online_repair/week6_v1/final_four_v5`
- `outputs/online_repair/week6_v1/failure15_remaining_v1`
- `outputs/online_repair/week6_v1/failure15_visual_summary_v3.json`
- `outputs/online_repair/week6_v1/gate_audit_success85_static_risk.json`

## 十一、验证状态

- 第六周在线修复测试：`315 passed`；
- Python 编译检查通过；
- 所检查文件均未出现超过 127 字符的行；
- 当前环境没有安装 Ruff，因此未运行 Ruff。

全仓测试为 `494 passed, 12 failed`。12 个失败都来自第三周冻结 study 记录的
`pyproject.toml` SHA256 与当前既有脏工作区文件不一致；第六周没有修改该文件，也
没有为了让测试变绿而改写第三周冻结 manifest。

## 十二、可以形成的会议论文主线

当前最适合的论文主线不是“为 15 个任务写修复规则”，而是：

> **Verification-Gated Selective Evidence Escalation for Online Robot Planning**

可强调三个贡献：

1. 把符号计划可执行性与像素事实正确性分成不同证书；
2. 用 uncertainty type 决定是否值得调用额外 VLM，而不是所有任务固定增加调用；
3. 让同一 VLM 在看不到候选边的隔离输入上构图，再做可审计的局部精确融合。

但目前还不能直接投稿。下一步至少需要：

- 在真实执行或可靠模拟器中先运行 C39、C40；
- 对 PASS 候选做重复采样稳定性测试；
- 加入遮挡、颜色变化、bbox 偏移和错误候选边的系统扰动实验；
- 为 `inside` 引入独立 enclosure 证据或主动开抽屉/多视角观察；
- 报告成功率、拒绝率、错误接受率和调用成本，而不只报告符号计划数量。
