# PhySemRepair

PhySemRepair 是一个面向机器人在线规划的物理语义验证与选择性修复模块。它
接收 UniDomain 正常两次感知产生的候选状态，以及由该状态得到的候选计划；
先判断计划是否可以原样发布，再对任务相关的目标和物理关系做有限授权复核，
并审计跨感知身份冲突，最后通过重新规划和请求绑定的多重证书决定发布或安全
拒绝。

本目录是一份独立、重新命名后的工作项目。旧实验目录没有被移动或覆盖；这里不再沿用阶段编号，也不延续此前已经放弃的旧方案。

## 方法流程

```text
UniDomain 的两次正常感知
          │
          ▼
候选 problem + 候选 plan
          │
          ▼
物理语义图与因果子图诊断
          │
          ├── 证据充分且全部验证通过 ──► 原样发布
          │
          ├── 状态/目标已锁定 ─────────► 零额外感知重规划
          │
          └── 任务相关关系冲突 ────────► 定向目标/物理复核
                                               │
                                               ▼
                                  目标条件化范围 + 跨 pass 身份审计
                                               │
                                               ▼
                                  受约束状态重建与物理能力重规划
                                               │
                                               ▼
                                  edge-blind 实体区域/支撑面观测
                                               │
                         ordered chain 先做强像素接触认证，并要求
                         对应 full-geometry direct-support PASS；
                                  延迟普通 relation VLM
                                               │
                                               ▼
                        common workspace baseline 仅作为几何假设
                                               │
                         仍有 blocker 时构造 exact-complete 的
                         定向关系请求，并以语义哈希绑定观测；
                         仅精确豁免被请求的 scene-root claim
                                               │
                                               ▼
                           edge-blind visible_contact + scene-root 对账
                                               │
                                     根关系改变时重新规划
                                               │
                                               ▼
                         重建 full request：roster 未变零 region 调用；
                         缺失新实体时做一次无 relation 的 bounded refresh
                                               │
                                               ▼
                              复用/刷新 observation 后重新认证
                                               │
                                               ▼
                    符号回放 + 图回放 + 物理不变量 + full-request 视觉证书
                                               │
                                      通过 ────┴──── 未通过
                                      发布             拒绝
```

方法没有按任务 ID 编写分支，也不使用人工 oracle 物理图。人工判断只用于实验结果复核，不进入在线推理输入。

当前发布策略是 fail-closed：

- ordered chain 会延迟普通 relation VLM。定向 roster 只排除既有完整强像素
  接触、又有对应 full-geometry direct-support `PASS` 的栈内非根成员；塔底
  根、稳定表面和其他任务相关实体仍保留；
- 若相邻边仍有 `competing_rack_membership_unresolved` 等 `UNKNOWN`，相关
  child/parent 必须保留到 edge-blind roster。该问题可由独立 relation review
  消歧，但强像素接触不能直接把它放行为 `PASS`；
- 定向 `RelationGraphRequest` 必须完整覆盖其精确 roster，返回观测不得缺项
  或增项；请求与观测必须通过成对语义哈希绑定；
- scene-root 专用门控只豁免 reconciliation 明确请求的 root
  `direct_support`/`floor_support` claim；其余每个非 `PASS` claim 仍须满足
  普通 relation eligibility，不能使用宽松 OR，也不会因根 claim 本身不满足
  普通 fusion 条件而执行过严的全局拒绝；
- scene-root 重规划后的 full request 若未引入新实体，则零调用复用原 region
  observation；若引入旧 observation 缺失的实体，只做一次
  `run_relation_review=False` 的 bounded region refresh，refresh 失败即拒绝；
- common workspace baseline 只是无语义所有者的几何假设。只有独立、
  edge-blind 的 `visible_contact(root, table)` 才能把它归属为 table；
- 当前没有独立强来源的 floor boundary 证据，因此相关根关系保持不确定并
  拒绝发布；
- 跨感知身份冲突不会被自动猜测，纯 VLM 支撑面不能授权状态修复；
- 任何 physical state change 都要求绑定 `full_request.json` 的严格
  `certificate.json` 为 `PASS`。`projected_certificate.json` 只用于
  instruction/evidence 投影审计，`EvidenceGroundingCertificate` 只用于多源
  证据审计；两者都不能参与 release 或替代 full-request 证书。`UNKNOWN` 也
  不能因已经运行过 physical review 而被豁免。

## 目录

```text
PhySemRepair/
├── configs/
│   ├── experiment/            实验组合：方法、任务、模型、规划器与运行器
│   ├── method/                与任务无关的方法参数
│   └── task/                  冻结任务集及任务选择
├── src/physemrepair/
│   ├── datasets/              冻结 benchmark 的读取与安全路径验证
│   ├── method/                单任务 PhySemRepair 方法接口
│   ├── runner/                并发执行、断点续跑与批量汇总
│   ├── workspace/             Dataset/Method/Runner 的实验装配
│   ├── config/                严格、不可执行的 JSON 配置模型
│   ├── artifacts/             规范 JSON、哈希 receipt 与 attempt 管理
│   └── pipeline.py            现有在线算法的兼容边界
├── src/unidomain/             运行所需的最小 UniDomain 兼容层
├── scripts/                   兼容薄入口与离线结果审计
├── tests/                     独立测试
├── benchmarks/failure15/      15 个冻结输入、图像和 meta-domain
├── outputs/                   新实验运行产物，默认不进入版本控制
├── results/
│   ├── failure15_selected_development/
│   │   ├── selected_results.json
│   │   └── raw_evidence/      被选定开发尝试的原始审计证据
│   └── failure15_human_adjudication_20260728/
│       └── 四个纠正候选及结构化人工裁决
└── reports/                   方法与结果口径说明
```

`src/unidomain/` 只保留 PDDL、规划器调用、LLM 客户端及基础配置等运行依赖，不包含旧在线修复实现。

顶层工程结构借鉴 Diffusion Policy：Dataset 负责输入，Method 负责单任务方法，
Runner 负责执行和指标，Workspace 负责装配和生命周期，Config 决定一次实验的
组合。详细职责、依赖方向和后续拆分边界见
[工程架构说明](docs/architecture.md)。

## 安装

需要 Python 3.10 或更高版本：

```bash
cd PhySemRepair
python -m pip install -e ".[dev]"
```

运行在线实验还需要 Fast Downward，并需要配置与 OpenAI SDK 兼容的模型服务。不要把密钥写入仓库，可使用环境变量或本地 `.env`：

```bash
export VVEAI_KEY="..."
export VVEAI_BASE="..."
```

## 运行 15 个冻结任务

安装后推荐通过 console script 和一份完整实验配置运行：

```bash
physemrepair-failure15 \
  --config configs/experiment/failure15_gpt41.json \
  --fast-downward /path/to/fast-downward.py
```

原脚本路径仍是兼容薄入口，接受相同配置和覆盖参数：

```bash
python scripts/run_failure15.py \
  --config configs/experiment/failure15_gpt41.json \
  --output outputs/my_failure15_run \
  --task-id Combination-38 \
  --fast-downward /path/to/fast-downward.py
```

`--benchmark`、`--model`、`--workers`、`--output` 和重复使用的 `--task-id`
用于显式覆盖配置；未覆盖的值来自 JSON。默认配置把新运行写入
`outputs/failure15_gpt41/`，不会覆盖随项目保存的精选结果。运行器支持断点
续跑，但只会复用模型、方法参数、源码、规划器与全部输入 fingerprint
完全一致，且输出 receipt 未改变的已完成 attempt；完整参数可用
`physemrepair-failure15 --help` 查看。同一输出目录由进程锁保护，避免两个
实验实例并发写入相同 attempt。

配置只接受预先声明的 JSON schema 和封闭 `_target_` 值。加载器不会动态
import `_target_`，不会执行表达式，也拒绝 `${...}`、`eval`、`exec` 等可执行
语法；密钥仍只从配置指定的环境变量读取，不写进配置文件。

离线核对随项目保存的选定结果：

```bash
python scripts/audit_selected_results.py \
  --results results/failure15_selected_development
```

运行测试：

```bash
python -m pytest -q
```

## 当前结果应该怎样表述

随项目保存的结果由每个任务最新的权威开发尝试组成：

- 门控机器口径为 14 个发布、1 个没有发布计划，发布比例 93.3%；
- 选定尝试共使用 26 次额外 VLM 调用；
- 人工复核确认其中 `Combination-18/38/39` 是 false positive；
- `Desktop-20` 的当前 selected attempt 没有计划，但 Week10 存在一份人工
  判定正确的 7 步历史候选。

因此 93.3% 只能称为“选定开发尝试的机器发布率”，不能称为计划正确率或
机器人执行成功率。这些保存结果早于当前的跨 pass 身份审计、scene-root
对账和严格视觉发布策略，也不是当前最终代码的一次全新、单批次干净重跑。
额外 VLM 调用数不包含 UniDomain 原有的两次正常感知。原 100 任务上的冻结
统计只表示路由分布，不能当作新方法的 100 任务成功率。

更严格的结果口径见 [failure15_selected_results.md](reports/failure15_selected_results.md)，实现细节见 [method.md](reports/method.md)。

需要逐项人工判断 15 个最终计划时，使用
[15 个任务门控与计划人工复核报告](reports/failure15_gate_and_plan_human_audit_cn.md)。

## 命名约定

- 项目名：`PhySemRepair`
- Python 包：`physemrepair`
- 主入口：`run_physem_repair`
- 实验入口：`physemrepair-failure15`
- 路由输出：`route_decision.json`
- 最终输出：`result.json`
- 新实验运行产物：`outputs/<experiment>/`
- 精选、经过审计且需要引用的结果：`results/<result_bundle>/`

旧实现与新文件的对应关系见 [MIGRATION_MAP.md](MIGRATION_MAP.md)。
