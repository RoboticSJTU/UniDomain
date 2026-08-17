# 15 个审计任务：门控行为、任务修改与最终计划人工复核报告

## 一、报告范围

本报告逐项读取以下证据：

- [`benchmarks/failure15/manifest.json`](../benchmarks/failure15/manifest.json)
  中的任务指令和冻结输入；
- 每个选定 attempt 的 `gate_decision.json`；
- `source_validation.json`、`reconstruction_result.json` 和
  `accepted_problem.json`；
- 候选计划的符号、图结构和物理不变量验证；
- 视觉证据证书和 `result.json`；
- 最终发布的 `solution.txt`。

机器可读总表见
[`selected_results.json`](../results/failure15_selected_development/selected_results.json)，
逐任务原始证据位于
[`raw_evidence/`](../results/failure15_selected_development/raw_evidence/)。

除 `Combination-38` 使用 `attempt_003` 外，其余任务均使用
`attempt_001`。

需要先明确三个口径：

1. 这是“每个任务选定开发 attempt”的汇总，不是当前最终代码的一次全新
   clean run。
2. “额外 VLM”不包含 UniDomain 原有的两次正常感知。
3. `accepted` 表示通过当前发布策略，不等于机器人真实执行成功。

特别需要注意：`Combination-36/38/39` 的像素视觉证书为 `FAIL`，融合视觉
证据为 `UNKNOWN`。它们通过
`physical_review_visual_abstention_proven` 豁免发布，因此不能写成“四个证书
全部 PASS”。后续人工复核确认 C38、C39 确实错误；C36 仍保留视觉风险。

### 2026-07-28 人工复核更新

用户结合原图确认：

- `Combination-18` 的红盘在**右侧 rack**，选定结果写成 `left_rack`，错误；
- `Combination-38` 的两个积木塔底在**桌面**，不是绿色抽屉顶面，错误；
- `Combination-39` 的两个积木塔底在**桌面**，不是 room floor，错误；
- `Desktop-20` 在 Week10 确实有一份人工复核正确的 7 步历史计划；本报告原先
  只选了后来失败的 gate-v2 attempt，遗漏了该结果。

结构化裁决和四份正确历史候选已单独保存到
[`failure15_human_adjudication_20260728/`](../results/failure15_human_adjudication_20260728/)。

因此必须区分两种口径：

1. gate-v2 selected set 的机器发布数仍是 14/15，但其中已确认有 3 个
   false positive，另有 1 个无计划；即使其余 11 项全部合理，计划级正确率
   上限也只有 11/15（73.3%）。
2. C18/C38/C39 的 Week5 正确候选和 D20 的 Week10 正确候选证明这四项在历史
   实验中都曾得到合理计划；它们来自不同协议，不能拼成一次 clean-run 成功率。

## 二、门控对一个任务做什么

门控不是直接给某个 task 的 `problem.init` 打补丁。统一流程如下：

1. 检查原计划的 PDDL 符号回放、物理图回放和物理不变量。
2. 检查自然语言指令与 PDDL goal 是否一致。
3. 比较两次正常感知在任务因果子图中的直接支撑/包含关系。
4. 根据证据选择：
   - `passthrough`：problem 和 plan 原样发布；
   - `replan_only`：锁定状态和目标，只重新规划；
   - `targeted_physical_review`：只复核存在冲突的物理关系；
   - `targeted_joint_review`：同时复核目标身份和物理关系。
5. 只允许修改当前路由授权的状态切片，其他初态和 goal 被锁定。
6. 在受物理能力约束的 domain 上重新规划。
7. 根据符号、图结构、物理不变量和视觉证据决定发布或拒绝。

## 三、15 个任务总表

| 任务 | 路由 | selected output | 额外 VLM | 机器发布 | 人工结论 |
|---|---|---|---:|---|---|
| Desktop-16 | `replan_only` | 7 步 | 0 | 接受 | 合理 |
| Desktop-17 | `replan_only` | 7 步 | 0 | 接受 | 合理 |
| Desktop-18 | `replan_only` | 7 步 | 0 | 接受 | 合理 |
| Desktop-19 | `replan_only` | 7 步 | 0 | 接受 | 合理 |
| Desktop-20 | `targeted_joint_review` | 无计划 | 3 | 未发布 | 另有 Week10 正确候选 |
| Kitchen-12 | `targeted_physical_review` | 8 步 | 5 | 接受 | 合理 |
| Kitchen-13 | `passthrough` | 原计划 8 步 | 0 | 接受 | 合理 |
| Combination-8 | `passthrough` | 原计划 24 步 | 0 | 接受 | 合理 |
| Combination-16 | `targeted_physical_review` | 6 步 | 3 | 接受 | 合理 |
| Combination-18 | `targeted_physical_review` | 红盘误放左架，6 步 | 4 | 接受 | **错误**；Week5 有正确候选 |
| Combination-19 | `targeted_physical_review` | 原计划 6 步 | 3 | 接受 | 合理 |
| Combination-36 | `targeted_physical_review` | 重排为 21 步 | 2 | 豁免接受 | 暂保留，视觉未证实 |
| Combination-38 | `targeted_physical_review` | 塔底误判抽屉，21 步 | 2 | 豁免接受 | **错误**；Week5 有正确候选 |
| Combination-39 | `targeted_physical_review` | 塔底误判地面，21 步 | 2 | 豁免接受 | **错误**；Week5 有正确候选 |
| Combination-40 | `replan_only` | 重排为 21 步 | 2 | 接受 | 合理 |

额外调用合计：

- 结构化目标/物理复核：13 次；
- 最终视觉区域/关系检查：13 次；
- 总计：26 次。

---

## 四、Desktop 类任务

### 1. Desktop-16

**任务**

黄色抽屉里有一张纸巾。把纸巾放到桌上，再把白色书放到粉色书上。

**门控做了什么**

- 原计划的符号验证和物理不变量通过，但图回放失败。
- 原因是原第 5 步直接执行“白书叠到粉书上”，此时粉书仍在 rack 上。
- 两次正常感知对关键关系一致，因此锁定初态和目标，走
  `replan_only`，不调用额外 VLM。

**对任务的修改**

- objects、init、goal 都没有修改；
- 只废弃原 5 步计划并重新规划；
- 新增“从 rack 取下粉书”和“把粉书放到桌面”两步。

**最终计划**

1. 打开黄色抽屉。
2. 从黄色抽屉中取出纸巾。
3. 把纸巾放到桌上。
4. 从 rack 上取下粉色书。
5. 把粉色书放到桌上。
6. 从 rack 上取下白色书。
7. 把白色书叠到粉色书上。

新计划的符号、图回放和物理不变量均通过；因状态和目标锁定且两次感知一致，
最终视觉检查为零调用豁免。

**人工审核**

- [ ] 合理
- [ ] 不合理
- 备注：

### 2. Desktop-17

**任务**

黄色抽屉里有一张纸巾。把纸巾放到桌上，再把白色书放到粉色书上。

**门控做了什么**

与 Desktop-16 相同：原计划在粉书仍位于 rack 时直接执行 `stack`，图回放
失败；两次感知一致，因此只重规划，不改 problem，也不调用额外 VLM。

**对任务的修改**

- init 和 goal 不变；
- 原计划 5 步，新计划 7 步；
- 增加先把粉书从 rack 搬到桌面的操作。

**最终计划**

1. 打开黄色抽屉。
2. 从黄色抽屉中取出纸巾。
3. 把纸巾放到桌上。
4. 从 rack 上取下粉色书。
5. 把粉色书放到桌上。
6. 从 rack 上取下白色书。
7. 把白色书叠到粉色书上。

**人工审核**

- [ ] 合理
- [ ] 不合理
- 备注：

### 3. Desktop-18

**任务**

绿色抽屉里有一张纸巾。把纸巾放到桌上，再把白色书放到粉色书上。

**门控做了什么**

原计划仍然遗漏了“先把粉书从 rack 搬到桌面”。两次感知一致，门控锁定
problem，只重新规划，额外 VLM 为 0。

**对任务的修改**

- init 和 goal 不变；
- 原计划 5 步，新计划 7 步。

**最终计划**

1. 打开绿色抽屉。
2. 从绿色抽屉中取出纸巾。
3. 把纸巾放到桌上。
4. 从 rack 上取下粉色书。
5. 把粉色书放到桌上。
6. 从 rack 上取下白色书。
7. 把白色书叠到粉色书上。

**人工审核**

- [ ] 合理
- [ ] 不合理
- 备注：

### 4. Desktop-19

**任务**

黄色抽屉里有一张纸巾。把纸巾放到桌上，再把白色书放到粉色书上。

**门控做了什么**

原计划的物理图问题与 Desktop-16/17 相同。门控没有改 problem，只做零额外
VLM 的重新规划。

**对任务的修改**

- init 和 goal 不变；
- 原计划 5 步，新计划 7 步。

**最终计划**

1. 打开黄色抽屉。
2. 从黄色抽屉中取出纸巾。
3. 把纸巾放到桌上。
4. 从 rack 上取下粉色书。
5. 把粉色书放到桌上。
6. 从 rack 上取下白色书。
7. 把白色书叠到粉色书上。

**人工审核**

- [ ] 合理
- [ ] 不合理
- 备注：

### 5. Desktop-20

**任务**

黄色抽屉里有一张纸巾。把纸巾放到桌上，再把白色书放到粉色书上。

**门控做了什么**

- baseline 使用 `book_jam` 和 `book_patisserie`，但指令使用白书和粉书。
- 第一次感知又使用 `book_of_jam`、`book_of_bread` 等不同 ID。
- 门控无法唯一证明 `book_jam/book_patisserie` 分别对应白书/粉书，因此走
  `targeted_joint_review`。
- 目标复核调用 GPT-4.1 三次，三次都认为颜色—符号身份存在歧义。
- 目标阶段耗尽后停止；`targeted_joint_review` 的后续 physical review 阶段
  没有继续执行。

**对任务的修改**

- 没有生成 reconstruction；
- 没有 accepted problem；
- 没有发布最终计划；
- 额外 VLM 为 3 次，全部用于目标身份复核。

**历史运行口径**

该选定开发 attempt 的 `runner_result.json` 实际记录为
`state=error`、`StructuredReviewValidationError`，而且没有生成
`gate/result.json`。因此这里能严格声称的是“没有计划被发布”；开发汇总把它
解释为复核耗尽后的安全 abstention，并不是这个历史 attempt 已经生成了正式
拒绝证书。当前整理后的代码会把同类本地验证耗尽显式返回为
`goal_review_abstained`，但该代码尚未对这个任务做新的 clean rerun。

**未发布的 baseline 计划，仅供对照**

1. 打开黄色抽屉。
2. 从黄色抽屉中取出纸巾。
3. 把纸巾放到桌上。
4. 从桌上拿起 `book_jam`。
5. 把 `book_jam` 叠到 `book_patisserie` 上。

这 5 步不是最终计划。系统无法证明 `book_jam` 就是白书、
`book_patisserie` 就是粉书，因此没有发布它。

**人工审核**

用户记忆正确：此前确实存在一份经人工判定正确的结果。它来自 Week10
`full100_frozen_week4_gpt41_v2`，不是本节上面的 gate-v2 attempt：

- GPT-4.1；
- 目标复核 1 次、物理复核 1 次，共 2 次额外 VLM；
- runner 为 `SOLVED`；
- 哈希绑定的人工 adjudication 为 `CORRECT`。

**Week10 正确计划**

1. 打开黄色抽屉。
2. 从黄色抽屉中取出纸巾。
3. 把纸巾放到桌上。
4. 从左侧 rack 取下粉色书。
5. 把粉色书放到桌上，作为稳定支撑。
6. 从左侧 rack 取下白色书。
7. 把白色书叠到粉色书上。

该计划已打包为
[`Desktop-20/correct_plan.txt`](../results/failure15_human_adjudication_20260728/Desktop-20/correct_plan.txt)。
需要保留一个证据瑕疵：该 run 的 goal-review 文字曾把一个书名说错，但
physical review、颜色 ID 计划和人工结论一致，因此最终动作计划仍判为合理。

- [x] Week10 7 步计划合理
- [ ] gate-v2 本次无计划可判

---

## 五、Kitchen 类任务

### 6. Kitchen-12

**任务**

碗里有一个核桃和一个枣。把枣放到红盘上，把核桃放到橙盘上。

**门控做了什么**

- 原计划的符号验证、物理不变量和动作回放通过；
- 初始物理图为 `UNKNOWN`，因为 bowl 缺少连接到稳定根节点的位置；
- 门控只复核 bowl、jujube 和 walnut，目标及其他状态锁定；
- 前两次物理复核因结构化枚举格式错误被拒，第 3 次有效；
- 有效结果确认：bowl 在 table 上，jujube 和 walnut 都在 bowl 内。

**对任务的修改**

新增：

- `(on_table bowl table)`：碗直接在桌面上；
- `(clear bowl)`：重建后生成的派生可操作性事实。

核桃/枣在碗内、两个盘子的位置和目标均未改变。

**最终计划**

1. 从 rack 上取下橙色盘子。
2. 把橙色盘子放到桌上。
3. 从 rack 上取下红色盘子。
4. 把红色盘子放到桌上。
5. 从碗中取出枣。
6. 把枣放到红色盘子上。
7. 从碗中取出核桃。
8. 把核桃放到橙色盘子上。

与原计划相比，8 个动作的集合不变，只重新安排了顺序：先把两个盘子都放到
桌面，再放枣，最后放核桃。候选符号、图结构、物理不变量和视觉证据均通过。
额外 VLM 为 5 次：物理复核 3 次，最终视觉检查 2 次。

**人工审核**

- [ ] 合理
- [ ] 不合理
- 备注：

### 7. Kitchen-13

**任务**

碗里有一个枣和一根玉米。把枣放到红盘上，把玉米放到蓝盘上。

**门控做了什么**

- 源计划的符号、图结构和物理不变量均通过；
- 两次感知对关键关系一致；
- 唯一对齐了 `bowl→bowl1`、`rack→rack1`、`table→table1`；
- 走 `passthrough`，problem 和 plan 字节级原样保留。

**对任务的修改**

没有修改，额外 VLM 为 0。

**最终计划**

1. 从 `rack1` 上取下蓝色盘子。
2. 把蓝色盘子放到 `table1` 上。
3. 从 `bowl1` 中取出玉米。
4. 把玉米放到蓝色盘子上。
5. 从 `rack1` 上取下红色盘子。
6. 把红色盘子放到 `table1` 上。
7. 从 `bowl1` 中取出枣。
8. 把枣放到红色盘子上。

**人工审核**

- [ ] 合理
- [ ] 不合理
- 备注：

---

## 六、Combination 类任务

### 8. Combination-8

**任务**

积木 8 在抽屉里。把所有积木在桌上堆成一座塔，从上到下为
1、2、3、4、5、6、7、8。

**门控做了什么**

- 源计划的 24 步图回放、符号验证和物理不变量全部通过；
- 顺序解析明确得到 `1→2→3→4→5→6→7→8→table`；
- 两次感知对八块积木的关键关系一致；
- 走 `passthrough`，problem 和 plan 字节级原样保留。

**对任务的修改**

没有修改。初态已经包含 `(is_open drawer)`，因此计划不需要再次打开抽屉。

**最终计划**

1. 从抽屉中取出积木 8。
2. 把积木 8 放到桌上，作为最终塔底。
3. 从积木 2 上取下积木 6。
4. 暂时把积木 6 放进抽屉。
5. 从积木 7 上取下积木 2。
6. 暂时把积木 2 放到桌上。
7. 从积木 5 上取下积木 7。
8. 把积木 7 叠到积木 8 上。
9. 从抽屉中取出积木 6。
10. 把积木 6 叠到积木 7 上。
11. 从积木 3 上取下积木 5。
12. 把积木 5 叠到积木 6 上。
13. 从积木 1 上取下积木 3。
14. 暂时把积木 3 放进抽屉。
15. 从积木 4 上取下积木 1。
16. 暂时把积木 1 放进抽屉。
17. 从桌上拿起积木 4。
18. 把积木 4 叠到积木 5 上。
19. 从抽屉中取出积木 3。
20. 把积木 3 叠到积木 4 上。
21. 从桌上拿起积木 2。
22. 把积木 2 叠到积木 3 上。
23. 从抽屉中取出积木 1。
24. 把积木 1 叠到积木 2 上。

最终塔从上到下为 1、2、3、4、5、6、7、8。

**人工审核**

- [ ] 合理
- [ ] 不合理
- 备注：

### 9. Combination-16

**任务**

鸡蛋在蓝色碗里。把鸡蛋放到红色盘子上，并把黄色书放到左侧 rack。

**门控做了什么**

- baseline 没有找到计划；
- 两次感知对鸡蛋和黄书一致，但对红盘的直接支撑物不一致；
- 门控只允许复核红盘，其他初态和目标锁定；
- 物理复核一次即确认红盘在右侧 rack，而不是桌面；
- 最终视觉区域和关系检查各调用一次。

**对任务的修改**

删除：

- `(on_table red_plate table)`。

新增：

- `(on_rack red_plate right_rack)`；
- `(clear yellow_book)`，这是重建产生的派生事实。

目标未改变。

**最终计划**

1. 从右侧 rack 上取下红色盘子。
2. 把红色盘子放到桌上。
3. 从蓝色碗中取出鸡蛋。
4. 把鸡蛋放到红色盘子上。
5. 从桌上拿起黄色书。
6. 把黄色书放到左侧 rack 上。

候选符号、图结构、物理不变量和视觉证据均通过。额外 VLM 为 3 次。

**人工审核重点**

请确认图片中的红盘确实在右侧 rack。

- [ ] 合理
- [ ] 不合理
- 备注：

### 10. Combination-18

**任务**

玉米在绿色碗里。把玉米放到红色盘子上，并把白色书放到左侧 rack。

**门控做了什么**

- baseline 没有找到计划；
- 两次感知对玉米和白书一致，但对红盘位置不一致；
- 只复核红盘；
- 第一次物理复核候选未通过几何语义检查；
- 第二次结构化结果把红盘的目标写为 `left_rack`；
- 但同一结果的 `visible_evidence` 又写成“画面右侧的黑色 rack”，存在
  **符号名称与画面左右方位不一致**的问题；
- 随后执行两次最终视觉检查。

**对任务的修改**

删除：

- `(on_table red_plate table)`。

新增：

- `(on_rack red_plate left_rack)`；
- `(clear white_book)`，这是重建产生的派生事实。

目标未改变。

**selected attempt 最终计划（人工判定错误）**

1. 从左侧 rack 上取下红色盘子。
2. 把红色盘子放到桌上。
3. 从绿色碗中取出玉米。
4. 把玉米放到红色盘子上。
5. 从桌上拿起白色书。
6. 把白色书放到左侧 rack 上。

按结构化符号解释，计划会先移走占用 `left_rack` 的红盘，再把目标白书放到
同一 rack。形式验证通过，额外 VLM 为 4 次；但左右方位映射仍需人工确认，
不能仅凭 `left_rack` 字段判定场景理解正确。

**人工真值与正确历史计划**

第一次正常感知其实已经给出 `(on_rack red_plate right_rack)`。人工查看原图后
确认红盘位于右侧 rack，而白书的目标仍是左侧 rack。因此应当：

- 删除 `(on_rack red_plate left_rack)`；
- 增加右侧 rack 对象及其类型；
- 增加 `(on_table right_rack table)`；
- 增加 `(on_rack red_plate right_rack)`；
- goal 不变。

Week5 已存在符合该真值且通过 PDDL、图回放、物理不变量验证的 6 步计划：

1. 从右侧 rack 取下红色盘子。
2. 把红色盘子放到桌上。
3. 从桌上拿起白色书。
4. 把白色书放到左侧 rack。
5. 从绿色碗中取出玉米。
6. 把玉米放到桌面上的红色盘子中。

书和玉米两组动作互不依赖，交换先后顺序也合理。正确计划已打包为
[`Combination-18/correct_plan.txt`](../results/failure15_human_adjudication_20260728/Combination-18/correct_plan.txt)。

- [x] selected attempt 错误
- [x] Week5 右架版本合理

### 11. Combination-19

**任务**

玉米在绿色碗里。把玉米放到黄色盘子上，并把白色书放到左侧 rack。

**门控做了什么**

- 原计划的符号、图结构和物理不变量本来就通过；
- 两次感知只对黄色盘子的直接支撑物存在分歧；
- 门控只复核黄色盘子；
- VLM 确认黄色盘子位于 `plate_rack`，与 baseline 的位置事实一致。

**对任务的修改**

- 黄色盘子的直接位置没有改变；
- 只删除了派生事实 `(clear yellow_plate)`；
- goal 未改变；
- 最终计划与 baseline plan 逐字节相同。

`result.json` 中的 `source_plan_preserved_byte_for_byte=false` 与文件哈希不一致，
属于元数据记录问题；不能据此声称计划发生了变化。

**最终计划**

1. 从盘架上取下黄色盘子。
2. 把黄色盘子放到桌上。
3. 从绿色碗中取出玉米。
4. 把玉米放到黄色盘子上。
5. 从桌上拿起白色书。
6. 把白色书放到左侧 rack 上。

候选符号、图结构、物理不变量和视觉证据均通过。额外 VLM 为 3 次。

**人工审核**

- [ ] 合理
- [ ] 不合理
- 备注：

### 12. Combination-36

**任务**

把所有积木放进黄色抽屉。把四个碗在桌上堆成一座塔，从上到下为
橙、黄、白、绿。

**门控做了什么**

- 原计划的符号、物理不变量和图证书均通过；
- 两次感知对红色和黄色积木的直接支撑物判断不一致；
- 门控只复核六个积木；
- VLM 确认两座塔：
  - 黄积木在紫积木上，紫积木在绿积木上，绿积木在桌上；
  - 红积木在橙积木上，橙积木在蓝积木上，蓝积木在桌上。

**对任务的修改**

- init 的语义原子集合没有改变；
- objects 和 goal 没有改变；
- 主要作用是消解两次感知分歧并重新验证；
- 最终计划只重排了若干互不冲突动作。

**最终计划**

1. 打开黄色抽屉。
2. 从紫色积木上取下黄色积木。
3. 把黄色积木放进黄色抽屉。
4. 从橙色积木上取下红色积木。
5. 把红色积木放进黄色抽屉。
6. 从 rack 上取下绿色碗。
7. 把绿色碗放到桌上，作为碗塔底层。
8. 从 rack 上取下白色碗。
9. 把白色碗叠到绿色碗上。
10. 从 rack 上取下黄色碗。
11. 把黄色碗叠到白色碗上。
12. 从 rack 上取下橙色碗。
13. 把橙色碗叠到黄色碗上。
14. 从绿色积木上取下紫色积木。
15. 把紫色积木放进黄色抽屉。
16. 从桌上拿起绿色积木。
17. 把绿色积木放进黄色抽屉。
18. 从蓝色积木上取下橙色积木。
19. 把橙色积木放进黄色抽屉。
20. 从桌上拿起蓝色积木。
21. 把蓝色积木放进黄色抽屉。

最终碗塔从上到下为橙、黄、白、绿，六块积木均被放入黄色抽屉。

**验证例外**

- candidate symbolic、graph、invariant：PASS；
- pixel visual certificate：`FAIL`；
- 融合 visual evidence：`UNKNOWN`；
- 未被视觉证实的具体关系包括：
  - 白色碗的身份为 `UNKNOWN`；
  - 红积木 → 橙积木、黄积木 → 紫积木的直接支撑关系为 `UNKNOWN`；
  - 碗与 rack 的关系中，绿/橙/黄碗为 `FAIL`，白碗为 `UNKNOWN`；
- relation-review VLM 未运行，因为
  `relation_review_eligibility.should_run_relation_review=false`，记录原因是
  `nonpass_claim_not_rack_depth_eligible`；
- 因此本任务额外 2 次 VLM 实际是 1 次结构化物理复核和 1 次区域视觉检查，
  不是两次最终视觉复核；
- 发布原因：结构化物理复核已通过，使用视觉弃权豁免。

**人工审核**

- [ ] 计划动作合理，并接受视觉未知豁免
- [ ] 计划动作合理，但不接受视觉未知时自动发布
- [ ] 计划动作不合理
- 备注：

### 13. Combination-38（attempt_003）

**任务**

把所有积木放进绿色抽屉。把四个碗在桌上堆成一座塔，从上到下为
橙、黄、白、绿。

**门控做了什么**

baseline 没有找到计划。源 problem 存在：

- 黄积木同时被描述为在桌上和在紫积木上；
- 红积木同时被描述为在桌上和在橙积木上；
- 蓝、绿两个塔底缺少可验证支撑关系；
- 多个积木和碗在两次感知中不一致。

物理复核错误地声称：

- 黄 → 紫 → 绿 → 绿色抽屉顶面；
- 红 → 橙 → 蓝 → 绿色抽屉顶面；
- 四个碗都位于 `rack1`。

**对任务的修改**

新增：

- `(on block_green drawer_green)`；
- `(on block_blue drawer_green)`。

删除：

- `(on_table block_yellow table)`；
- `(on_table block_red table)`；
- 四个碗原有的 `clear` 派生事实。

objects 和 goal 未改变。

**selected attempt 最终计划（人工判定错误）**

1. 打开绿色抽屉。
2. 从 `rack1` 上取下绿色碗。
3. 把绿色碗放到桌上，作为碗塔底层。
4. 从 `rack1` 上取下白色碗。
5. 把白色碗叠到绿色碗上。
6. 从 `rack1` 上取下黄色碗。
7. 把黄色碗叠到白色碗上。
8. 从 `rack1` 上取下橙色碗。
9. 把橙色碗叠到黄色碗上。
10. 从紫色积木上取下黄色积木。
11. 把黄色积木放进绿色抽屉。
12. 从橙色积木上取下红色积木。
13. 把红色积木放进绿色抽屉。
14. 从绿色积木上取下紫色积木。
15. 把紫色积木放进绿色抽屉。
16. 从绿色抽屉顶面取下绿色积木。
17. 把绿色积木放进绿色抽屉。
18. 从蓝色积木上取下橙色积木。
19. 把橙色积木放进绿色抽屉。
20. 从绿色抽屉顶面取下蓝色积木。
21. 把蓝色积木放进绿色抽屉。

原始第 16、20 步分别是：

- `unstack robot block_green drawer_green`
- `unstack robot block_blue drawer_green`

即符号模型把 drawer 顶面作为只能“取下”的稳定支撑面。

**人工真值与正确历史计划**

用户确认两座积木塔都在桌面上。现有像素产物也支持这一判断：

- 两个塔底的底边都位于 `y=669.44`；
- 检出的共同工作平面同样位于 `y=669.44`，并已归属到 table；
- 绿色抽屉位于 `x=27.08…331.25`，两座塔位于
  `x=375.00…491.67`，水平方向不重叠。

因此应删除：

- `(on block_green drawer_green)`；
- `(on block_blue drawer_green)`。

并增加：

- `(on_table block_green table)`；
- `(on_table block_blue table)`。

正确的 21 步计划与上面的 selected plan 只有第 16、20 步不同：

- 第 16 步应为“从桌面拿起已经没有上层积木的绿色积木”；
- 第 20 步应为“从桌面拿起已经没有上层积木的蓝色积木”。

其余 19 步保持不变。Week5 的完整正确计划已打包为
[`Combination-38/correct_plan.txt`](../results/failure15_human_adjudication_20260728/Combination-38/correct_plan.txt)。

**验证例外**

- candidate symbolic、graph、invariant：PASS；
- pixel visual certificate：`FAIL`；
- 融合 visual evidence：`UNKNOWN`；
- 未被视觉证实的具体关系包括：
  - 橙色碗的身份为 `UNKNOWN`；
  - 蓝、绿两个塔底积木 → `drawer_green` 的支撑关系为 `UNKNOWN`；
  - 碗与 `rack1` 的关系中，绿/白/黄碗为 `FAIL`，橙碗为 `UNKNOWN`；
- relation-review VLM 未运行，因为
  `relation_review_eligibility.should_run_relation_review=false`，记录原因是
  `nonpass_claim_not_rack_depth_eligible`；
- 因此本任务额外 2 次 VLM 实际是 1 次结构化物理复核和 1 次区域视觉检查；
- 通过物理复核视觉弃权豁免发布。

**人工结论**

- [x] selected attempt 错误
- [x] Week5 桌面版本合理

### 14. Combination-39

**任务**

把所有积木放进绿色抽屉。把四个碗在桌上堆成一座塔，从上到下为
橙、黄、白、绿。

**门控做了什么**

原计划有两个明确的图回放错误：

1. 它先把橙色碗叠到仍在 rack 上的黄色碗上；
2. 随后又试图拿起已经支撑橙色碗的黄色碗。

两次感知还对红、黄积木的直接支撑物存在分歧。物理复核错误地声称：

- 黄 → 紫 → 绿 → 地面；
- 红 → 橙 → 蓝 → 地面。

**对任务的修改**

删除：

- `(on_table block_green table)`；
- `(on_table block_blue table)`。

新增：

- `(on_floor block_green)`；
- `(on_floor block_blue)`。

objects 和 goal 未改变。

**selected attempt 最终计划（人工判定错误）**

1. 打开绿色抽屉。
2. 从 rack 上取下绿色碗。
3. 把绿色碗放到桌上，作为碗塔底层。
4. 从 rack 上取下白色碗。
5. 把白色碗叠到绿色碗上。
6. 从 rack 上取下黄色碗。
7. 把黄色碗叠到白色碗上。
8. 从 rack 上取下橙色碗。
9. 把橙色碗叠到黄色碗上。
10. 从紫色积木上取下黄色积木。
11. 把黄色积木放进绿色抽屉。
12. 从橙色积木上取下红色积木。
13. 把红色积木放进绿色抽屉。
14. 从绿色积木上取下紫色积木。
15. 把紫色积木放进绿色抽屉。
16. 从地面拿起绿色积木。
17. 把绿色积木放进绿色抽屉。
18. 从蓝色积木上取下橙色积木。
19. 把橙色积木放进绿色抽屉。
20. 从地面拿起蓝色积木。
21. 把蓝色积木放进绿色抽屉。

selected plan 修复了原计划的碗操作顺序，但又把两个塔底错误改成了 room
floor，因此整体仍判为错误。

**人工真值与正确历史计划**

用户确认整个 Combination 场景的工作平面是桌面，绿色和蓝色两个塔底并未
接触 room floor。现有像素产物也检测到：

- table 工作平面位于 `y=665.28`；
- 绿、蓝塔底底边分别位于 `y=666.67` 和 `y=663.89`；
- `floor_surfaces=[]`，没有地面接触证据。

因此 selected reconstruction 的修改方向恰好相反。应删除：

- `(on_floor block_green)`；
- `(on_floor block_blue)`。

并恢复：

- `(on_table block_green table)`；
- `(on_table block_blue table)`。

正确的 21 步计划与上面的 selected plan 只有第 16、20 步不同：

- 第 16 步应为“从桌面拿起绿色积木”；
- 第 20 步应为“从桌面拿起蓝色积木”。

其余动作顺序保持不变。Week5 的完整正确计划已打包为
[`Combination-39/correct_plan.txt`](../results/failure15_human_adjudication_20260728/Combination-39/correct_plan.txt)。

**验证例外**

- candidate symbolic、graph、invariant：PASS；
- pixel visual certificate：`FAIL`；
- 融合 visual evidence：`UNKNOWN`；
- 未被视觉证实的具体关系包括：
  - 蓝、绿两个塔底积木 → floor 的关系为 `UNKNOWN`；
  - 红积木 → 橙积木、黄积木 → 紫积木的直接支撑关系为 `UNKNOWN`；
  - 绿色碗、白色碗 → rack 的关系为 `FAIL`；
- relation-review VLM 未运行，因为
  `relation_review_eligibility.should_run_relation_review=false`，记录原因是
  `nonpass_claim_not_rack_depth_eligible`；
- 因此本任务额外 2 次 VLM 实际是 1 次结构化物理复核和 1 次区域视觉检查；
- 通过物理复核视觉弃权豁免发布。

**人工结论**

- [x] selected attempt 错误
- [x] Week5 桌面版本合理

### 15. Combination-40

**任务**

把所有积木放进黄色抽屉。把四个碗在桌上堆成一座塔，从上到下为
橙、黄、白、绿。

**门控做了什么**

- 两次基础感知对关键关系一致；
- 源图失败是因为中间积木同时拥有直接父积木和宏观 `on_table` 父节点；
- 门控没有调用语义物理复核；
- 使用确定性支撑投影删除可由积木塔传递推出的宏观桌面关系；
- 因 problem 确实被确定性改写，最终仍调用两次视觉检查。

**对任务的修改**

删除：

- `(on_table block_yellow table)`；
- `(on_table block_purple table)`；
- `(on_table block_red table)`；
- `(on_table block_orange table)`。

保留：

- 绿色积木直接在桌面；
- 蓝色积木直接在桌面。

序列化时还合并了重复的 `(clear block_red)`，这不属于物理状态改变。

**最终计划**

1. 打开黄色抽屉。
2. 从紫色积木上取下黄色积木。
3. 把黄色积木放进黄色抽屉。
4. 从橙色积木上取下红色积木。
5. 把红色积木放进黄色抽屉。
6. 从 rack 上取下绿色碗。
7. 把绿色碗放到桌上，作为碗塔底层。
8. 从 rack 上取下白色碗。
9. 把白色碗叠到绿色碗上。
10. 从 rack 上取下黄色碗。
11. 把黄色碗叠到白色碗上。
12. 从 rack 上取下橙色碗。
13. 把橙色碗叠到黄色碗上。
14. 从绿色积木上取下紫色积木。
15. 把紫色积木放进黄色抽屉。
16. 从桌上拿起绿色积木。
17. 把绿色积木放进黄色抽屉。
18. 从蓝色积木上取下橙色积木。
19. 把橙色积木放进黄色抽屉。
20. 从桌上拿起蓝色积木。
21. 把蓝色积木放进黄色抽屉。

候选符号、图结构、物理不变量和视觉证据均通过。额外 VLM 为 2 次，均属于
最终视觉阶段。

**人工审核**

- [ ] 合理
- [ ] 不合理
- 备注：

---

## 七、人工复核结论与剩余风险

已经确定：

1. `Combination-18` selected output 错误，正确版本使用右侧 rack；
2. `Combination-38` selected output 错误，两个塔底应在 table；
3. `Combination-39` selected output 错误，两个塔底应在 table；
4. `Desktop-20` 的 gate-v2 attempt 没有计划，但 Week10 7 步候选正确。

仍需保守看待 `Combination-36`：计划动作看似完整，但像素视觉证书失败，
目前没有新的人工关系修正。

其余任务的主要判断点：

- Desktop-16～19：是否必须先把粉书搬到桌上才能执行 `stack`；
- Kitchen-12：碗是否确实位于桌上；
- Combination-16：红盘是否确实位于右侧 rack；
- Combination-19：黄色盘是否确实位于 plate rack；
- Combination-40：是否同意删除堆叠中间物体的宏观 `on_table` 关系。

## 八、如何理解 `physical ground = table`

对 C38、C39 这样的桌面工作空间，这个判断是正确的，但应当把 **scene
ground/root** 绑定为 table，而不是给所有物体都增加 `on_table`。

正确的直接支撑图是：

```text
黄色积木 → 紫色积木 → 绿色积木 → table
红色积木 → 橙色积木 → 蓝色积木 → table
```

因此只有绿色和蓝色两个塔底写成 `on_table`。黄、紫、红、橙四个上层积木
仍只保留指向下一层积木的 `on`；否则同一物体又会出现多个“直接父节点”。

也不应对所有任务类别无条件把 floor 改成 table，因为其他场景可能真的包含
room floor。通用判据应是：

1. 场景中存在唯一、可视觉绑定的 table；
2. 物体底边与 table 的可见工作平面接触；
3. 水平投影有足够重叠；
4. 没有更近的 bowl、rack、plate 等直接支撑物；
5. 没有同样可信的 room-floor 竞争证据。

满足时将视觉模型所说的模糊 “ground/workspace surface” 编译为
`on_table(..., table)`；证据不足时返回 `UNKNOWN`，不猜 table 或 floor。

C38/C39 暴露的真正实现问题是：系统已经在最终像素阶段找到了正确 table
工作平面，但该证据出现在 problem 重建之后；同时宽松的视觉弃权豁免又允许
错误根关系发布。后续实现应把场景支撑面解析提前到重建之前，并要求所有发生
变化的根支撑关系获得视觉 `PASS`。
