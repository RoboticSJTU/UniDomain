# PhyGraph-PDDL 第一周：Oracle MVP

## 目标

第一周只验证一个可证伪假设：如果视觉关系完全正确，能否通过统一物理图和 Domain 级观察规则生成安全的 PDDL 初始状态，并复用 UniDomain 的 Fast Downward 规划器修复代表性失败。

本阶段不调用 VLM，也不把人工标注作为最终系统输入。Oracle 标注是编译器的 gold fixture 和感知模块的上界实验。

## 数据流

```text
Oracle scene JSON
  ├─ entities: stable ids, categories, physical roles
  ├─ relations: direct_support / inside / held, with T/F/U
  └─ non-spatial properties and gold goal
          │
          ▼
physical consistency validator
          │
          ▼
executable observation spec
  ├─ direct support → on_table / on_rack / on / ...
  ├─ containment → in_bowl / in_drawer / ...
  ├─ top-free ∧ not-held → clear
  ├─ intrinsic support eligibility → intrinsic_stack_target
  └─ rooted support chain → valid_stack_context certificate
          │
          ├─ observation_domain.json
          └─ objects / init / goal
                    │
                    ▼
          original UniDomain planning()
```

`meta_domain.json` 不会被修改。wrapper 会复制它，增加两个静态物理资格谓词和一个动态支撑证书：

```lisp
(intrinsic_stack_target ?o)
(stable_support_root ?support)
(valid_stack_context ?o)
```

`stack` 的目标参数必须同时满足：

```lisp
(clear ?o2)
(intrinsic_stack_target ?o2)
(valid_stack_context ?o2)
```

这里的 `clear` 精确定义为“顶部无物且当前未被持有”，不再承担支撑能力。wrapper 会从动作 effect 自动维护该不变量：拿取物体需要并删除其 `clear`，放下物体恢复自身 `clear`；`on` 与 `on_plate` 被声明为单占用支撑，放置前要求 target 为 `clear`，放置后删除 target 的 `clear`。初始状态若给同一单占用 target 标两个 true occupant，会直接拒绝编译。

`valid_stack_context(o)` 是编译器签发、动作维护的 certificate：当 `o` 的直接支撑链经由具有承重资格的中间物，最终到达 `stable_support_root` 时才为 true。所有二元 `direct_support` 映射（`on_table/on_plate/on/...`）共享这套证书更新，不再从某个谓词名字猜测“是否有根”。放置动作通过 conditional effect 建立证书；拿取或删除支撑边会撤销证书；删除支撑边前还必须满足 `clear(subject)`，因此不能留下仍带上层物体的悬空后代证书。

书在 rack 上可以是 `clear`，但没有有效 certificate；书移动到稳定 table/counter 后，certificate 会随位置动态成立。`on_floor` 是原 Domain 丢失了 floor 实体参数的一元特例，由编译器先检查对应物理 floor 的 stable-root 角色，再签发证书。纸巾即使位于稳定表面并持有 certificate，缺少 `intrinsic_stack_target`，仍不能成为底座。这些规则不读取 task id。

原 Domain 还把同一个 `(on x y)` 用于堆叠和锅盖。observation spec 因此显式加入仅适用于 `lid → pot` 的映射；`stack` 消费的是独立 certificate，而不是原始 `(on ...)`，所以非稳定 rack 上的 `lid → pot` 不会误生合法堆叠链。

结构设施之间的物理边，例如 `rack → table` 和 `drawer → drawer`，仍保留在 PhyGraph 中用于祖先与稳定链推理，但不会生成可被 `push_from_table` 等动作误用的 `(on_table rack table)`。这类未映射边必须显式标记 `planning_relevant=false`；任何无法映射且与规划相关的 true/unknown 关系都会阻止规划。

## Oracle 标注约束

- Oracle 关系中禁止出现 `on_table`、`on_rack`、`clear` 等 Domain 谓词。
- 每个 movable 实体必须有且仅有一个 true 位置，或者至少一个 unknown 位置候选。
- `direct_support` 的目标必须是 surface；`inside` 的目标必须是 container；`held` 的目标必须是 robot。
- 一个机器人最多持有一个物体。
- movable 的 true/unknown 位置不能标成 `planning_relevant=false` 来绕过安全检查。
- 支撑/包含父图不得有环。
- false 与 unknown 保存在 sidecar 中，不通过 PDDL 的“缺省不存在”来冒充同一种状态。
- `held_candidates_complete`、每个实体的 `roles_complete` 和 `incoming_support_complete` 必须显式说明；不完整时对应的静态 affordance、`hand_free`、`top_free/clear` 为 unknown。
- PDDL 标识符只允许小写，避免大小写在 Planner 中碰撞。
- `Desktop-16` 中不可见的 tissue 位置来自指令，标注 provenance 为 `instruction_explicit`；不能把它计入 image-only 感知准确率。

这里的 `inside/direct_support/held` 是互斥的 semantic location-parent，而不是把容器内部所有接触力都逐一展开的力学接触图；`inside` 吞并了容器内部的微观支撑关系。

## 已有 fixtures

| Fixture | 来源 | 重点 |
|---|---|---|
| `combination_16.json` | 真实失败图像 | 盘子直接在 rack 上，rack 才直接在 table 上 |
| `kitchen_12.json` | 真实失败图像 | 两个盘子在 rack 上、果实在 bowl 中 |
| `desktop_16.json` | 真实失败图像 + 明确指令事实 | rack 上的书不能直接成为 stack target |
| `desktop_16_image_only.json` | 同一真实图像，仅视觉证据 | 抽屉内 tissue 与机器人手状态保持 unknown |
| `stack_chain_synthetic.json` | 合成单元测试 | table 上的两层稳定堆叠链 |
| `unknown_location_synthetic.json` | 合成单元测试 | unknown 不进入经典 PDDL init |
| `held_synthetic.json` | 合成单元测试 | `holding` 与 `hand_free` 互斥；待真实采集替换 |

`data/phygraph/oracle_manifest.json` 固定了 Oracle 标注版本和三张源图的 SHA-256。原始 benchmark 图像仍遵循仓库现有策略，不随这组小型 fixtures 重新分发；外部复核者需要先取得对应 UniDomain task assets，再用 manifest 校验文件。

## 使用方法

当前机器应显式使用项目的 Python 3.10 Conda 环境。

只编译并输出审计文件：

```bash
conda run -n unidomain python -m unidomain.phygraph compile \
  --scene data/phygraph/oracle/combination_16.json \
  --domain data/meta_domain/meta_domain.json \
  --output outputs/phygraph_week1/combination_16
```

编译并规划：

```bash
conda run -n unidomain python -m unidomain.phygraph plan \
  --scene data/phygraph/oracle/combination_16.json \
  --domain data/meta_domain/meta_domain.json \
  --output outputs/phygraph_week1/combination_16
```

默认情况下，只要存在 unknown 或 planning-relevant unmapped relation，就会在调用 Planner 之前拒绝运行。`--allow-unknown` 仅用于诊断经典闭世界行为，不应作为实验设置。

## 输出文件

```text
phygraph.json             normalized Oracle input
observation_spec.json     本次实际使用的观察规则
observation_domain.json   增强后的 JSON Domain
derived_graph.json        support ancestors、top_free、stack certificate truth
observation_trace.json    每个 PDDL atom 的来源、规则和真值
compiled_problem.json     init + known_false + unknown sidecar
domain.pddl
problem.json
problem.pddl
results-0/outputs.txt
solution.txt
summary.json
```

## 当前端到端结果

三个真实失败场景均可由 Fast Downward 求解，并产生了预期的物理修复动作：

| 场景 | 计划长度 | 关键行为 |
|---|---:|---|
| Combination-16 | 6 | 先把 red plate 从 rack 移到 table，再把 egg 放上去 |
| Kitchen-12 | 8 | 先把两个 plate 分别从 rack 移到 table，再取出 bowl 中的物体放到 plate |
| Desktop-16 | 7 | 先把 pink book 从 rack 移到 table，再把 white book 堆上去；不再使用 tissue 作为底座 |

## 验收

```bash
conda run -n unidomain python -c \
  "import os; from pathlib import Path; from dotenv import load_dotenv; load_dotenv(); assert Path(os.environ['FAST_DOWNWARD_PATH']).is_file()"
conda run -n unidomain python -m pytest -q -m "not planner" tests/phygraph
REQUIRE_PLANNER=1 conda run -n unidomain python -m pytest -q -m planner tests/phygraph/test_planner_integration.py
```

设置 `REQUIRE_PLANNER=1` 后，Planner 缺失会失败而不是产生“全部 skip、退出码为 0”的假绿结果。当前结果：72 个 schema/compiler/pipeline/planner-error/CLI 测试和 15 个 Fast Downward 集成测试通过。集成测试覆盖稳定 counter、非稳定 table、稳定 floor、跨 `on_plate` 的有根链、非稳定 `lid → pot`、证书撤销、双占用无解、重复输出目录和合法零步计划等正反例。无 Planner 的 72 项测试已加入 GitHub CI。

Planner 的“无计划”只在 Fast Downward 明确报告 translator/search unsolvable，或固定的完备 A* 搜索输出 `Completely explored state space` 时接受；timeout、incomplete search、崩溃和输入错误会传播为执行失败，不再伪装成“已证明无解”。

本次本地验收使用 Fast Downward revision `d70b107cd7e7b9825e00813b7c5447892ae3cc96`；在新环境复现实验时应固定同一 revision，并安装 `pip install -e ".[dev]"`。

## 仍未覆盖

- `held=true` 目前只有明确标记为 synthetic 的 fixture，需要补一对真实抓持/空手图像。
- 真实 Oracle 场景目前只有三个，不构成泛化实验。
- Goal 仍是 gold PDDL；结构化 GoalIR 属于后续工作。
- unknown 目前只能安全拒绝；三值 `known__p` Domain 编译属于下一阶段。
- `intrinsic_stack_target` 仍来自 Oracle 物理角色；后续需要由几何、材料和姿态线索预测，并进一步升级为依赖 payload 的 `can_support(payload, target)`。
- 非空间 property 的候选全集尚无 completeness 字段；当前只对 fixture 中显式列出的任务相关属性负责，不能把“未标注”普遍解释为已知 false。
- wrapper 已维护 `clear` 与 rooted-support certificate，但尚未系统审计原 Domain 的其他动态不变量，例如个别动作对 `hand_free` 的维护。
- 当前结果只证明“表示与编译假设可行”，不能证明 VLM 感知已经解决。
