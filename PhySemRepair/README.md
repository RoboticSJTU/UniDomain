# PhySemRepair

PhySemRepair 是一个面向机器人在线规划的物理语义验证与选择性修复模块。它接收 UniDomain 正常两次感知产生的候选状态，以及由该状态得到的候选计划；先判断计划是否可以原样发布，再只对任务相关且证据冲突的关系调用额外 VLM，最后通过重新规划和多重证书决定发布或安全拒绝。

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
          └── 任务相关关系冲突 ────────► 定向 VLM 复核
                                               │
                                               ▼
                                      受约束状态重建
                                               │
                                               ▼
                                      物理能力约束重规划
                                               │
                                               ▼
                         符号回放 + 图回放 + 物理不变量 + 视觉证据
                                               │
                                      通过 ────┴──── 未通过
                                      发布             拒绝
```

方法没有按任务 ID 编写分支，也不使用人工 oracle 物理图。人工判断只用于实验结果复核，不进入在线推理输入。

## 目录

```text
PhySemRepair/
├── src/physemrepair/          方法实现
├── src/unidomain/             运行所需的最小 UniDomain 兼容层
├── scripts/                   15 任务运行与离线结果审计
├── tests/                     独立测试
├── benchmarks/failure15/      15 个冻结输入、图像和 meta-domain
├── results/
│   ├── failure15_selected_development/
│   │   ├── selected_results.json
│   │   └── raw_evidence/      被选定开发尝试的原始审计证据
│   └── failure15_human_adjudication_20260728/
│       └── 四个纠正候选及结构化人工裁决
└── reports/                   方法与结果口径说明
```

`src/unidomain/` 只保留 PDDL、规划器调用、LLM 客户端及基础配置等运行依赖，不包含旧在线修复实现。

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

```bash
python scripts/run_failure15.py \
  --benchmark benchmarks/failure15/manifest.json \
  --output results/failure15_clean_run \
  --model gpt-4.1 \
  --fast-downward /path/to/fast-downward.py
```

该命令会创建新的输出目录，不会覆盖随项目保存的开发结果。运行器支持断点续跑；详细参数可用：

```bash
python scripts/run_failure15.py --help
```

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
机器人执行成功率。它也不是当前最终代码的一次全新、单批次干净重跑。额外
VLM 调用数不包含 UniDomain 原有的两次正常感知。原 100 任务上的冻结统计
只表示路由分布，不能当作新方法的 100 任务成功率。

更严格的结果口径见 [failure15_selected_results.md](reports/failure15_selected_results.md)，实现细节见 [method.md](reports/method.md)。

需要逐项人工判断 15 个最终计划时，使用
[15 个任务门控与计划人工复核报告](reports/failure15_gate_and_plan_human_audit_cn.md)。

## 命名约定

- 项目名：`PhySemRepair`
- Python 包：`physemrepair`
- 主入口：`run_physem_repair`
- 路由输出：`route_decision.json`
- 最终输出：`result.json`
- 新实验输出建议放在 `results/failure15_clean_run/`

旧实现与新文件的对应关系见 [MIGRATION_MAP.md](MIGRATION_MAP.md)。
