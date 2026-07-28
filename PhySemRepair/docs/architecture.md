# PhySemRepair 工程架构

## 设计目标

PhySemRepair 采用与 Diffusion Policy 相似的研究工程组织方式：把任务数据、
方法实现、批量执行和实验生命周期分开，使新增任务集与新增方法不需要复制整条
实验脚本。同时保留当前在线修复算法的严格证书、fail-closed 发布策略和既有
artifact schema。

这次调整是工程边界重构，不改变物理语义算法、发布条件或已有实验数字。

## 五层映射

| Diffusion Policy 概念 | PhySemRepair 实现 | 职责 |
|---|---|---|
| Dataset | `physemrepair.datasets.FrozenManifestDataset` | 验证 manifest，安全解析冻结输入，按 manifest 顺序选择任务 |
| Policy | `physemrepair.method.PhySemRepairMethod` | 对一个任务调用在线修复方法，管理模型 agent 与单任务 usage |
| EnvRunner | `physemrepair.runner.Failure15Runner` | 分配不可变 attempt，并发执行，断点续跑，生成任务结果与批量汇总 |
| Workspace | `physemrepair.workspace.PhySemRepairWorkspace` | 根据配置装配 Dataset、Method、Runner 和运行环境 |
| Config | `physemrepair.config` 与 `configs/` | 用严格 JSON 描述一次实验组合和允许的命令行覆盖 |

这里使用 `Method` 而不是 Python 包名 `policy`，避免与
`release_policy.py` 的发布策略概念混淆。二者在架构上的角色仍分别对应
Diffusion Policy 的 Policy 和安全发布规则。

## 执行路径

```text
physemrepair-failure15 / scripts/run_failure15.py
                         │
                         ▼
                 load_experiment_config
                         │
                         ▼
              PhySemRepairWorkspace.run()
                         │
              ┌──────────┼──────────┐
              ▼          ▼          ▼
 FrozenManifestDataset  Method  Failure15Runner
              │          │          │
              └──────────┴──────────┘
                         │
                         ▼
                run_physem_repair(...)
                         │
                         ▼
         既有证书、修复、重规划与发布流程
```

入口只负责参数解析、加载配置、创建 Workspace 和输出 summary。它不包含
benchmark 解析、模型创建、线程池或在线修复业务逻辑。

## 配置组合

配置分成三种文件：

- `configs/method/physemrepair_strict.json`：复核次数、置信度阈值、视觉发布
  条件和 packaged policy；
- `configs/task/failure15.json`：manifest、预期任务数和可选任务 ID；
- `configs/experiment/failure15_gpt41.json`：组合 Method 与 Task，并选择模型、
  规划器、Runner、输出目录和 resume 策略。

`_target_` 只用于声明封闭的组件类型，值由 Pydantic `Literal` 白名单验证。
配置加载器不会使用 `importlib` 动态加载目标，不做变量插值，也不执行 Python。
所有配置模型均为 strict、frozen、`extra="forbid"`：

- 未知字段会报错；
- 数字和布尔值不会被静默强制转换；
- 项目路径必须为仓库内的相对 POSIX 路径；
- `..`、绝对路径和越过 project root 的符号链接解析结果会被拒绝；
- `${...}`、`__import__`、`eval(` 和 `exec(` 会被拒绝；
- API key、base URL 和本机 planner 路径通过环境变量或显式 CLI 参数提供。

这种方式保留了 Diffusion Policy 配置驱动的可组合性，同时避免把配置当作
可执行代码。

## 组件职责

### Dataset

`FrozenManifestDataset` 先验证完整冻结 cohort，再应用任务筛选。每个 artifact
路径必须相对 manifest，并且解析后仍位于 benchmark 目录内。返回的
`Benchmark` 和 `TaskInput` 是不可变 dataclass，后续层无需再次理解 manifest
格式。

### Method

`PhySemRepairMethod` 是单任务方法适配器。它接收 `MethodInvocation`，创建
记录 usage 的 review agent，并把严格方法参数传给公开入口
`run_physem_repair`。它不负责批量任务、线程池、resume 或全局 summary。

### Runner

`Failure15Runner` 负责实验执行语义：

- attempt 编号和不可变目录；
- 以模型、方法参数、实现源码、规划器、全部任务输入和 Workspace 配置组成
  invocation fingerprint；
- 只有 fingerprint 完全一致、且已发布产物 receipt 仍匹配时，才复用
  `state == "completed"` 的 attempt；
- 写入 invocation、solution、runner result 和 batch summary；
- 按 manifest 顺序汇总并发任务；
- 记录输入 artifact 与 planner 的 SHA-256 receipt。
- 用输出目录级进程锁和原子 attempt 预留阻止同一路径上的重复执行；
- 写入错误前清理凭据、Authorization/Bearer 值及 URL 查询参数。

Runner 只依赖 `BaseMethod`，因此可以注入假方法进行无网络测试。

### Workspace

`PhySemRepairWorkspace` 是组合根。它解析 CLI 覆盖值、加载 Dataset、配置运行
环境、创建 Method 和 Runner，并管理 run manifest 与输出目录。任务开始前，
Workspace 会生成 `source_manifest.json` 和 `config_resolved.json`，再将其
receipt 绑定到每个 invocation；源码清单也会拒绝解析到项目目录外的符号链接。
运行结束或异常退出时，临时设置的模型和规划器环境变量会恢复到原值。
Workspace 支持依赖注入，因此测试无需访问真实 VLM 或 Fast Downward。

### Artifact store

`physemrepair.artifacts` 统一提供 canonical JSON、原子写入、JSON object
读取、SHA-256 receipt、进程安全输出锁和原子 attempt 分配。JSON 临时文件
使用进程号与 UUID 隔离。所有实验层使用同一种序列化与 provenance 规则，
避免脚本和 pipeline 各自实现近似但不完全相同的逻辑。

## `pipeline.py` 的兼容边界

`physemrepair.run_physem_repair`、`PhySemRepairOutcome` 和
`PhySemRepairReviewRequiredError` 仍保持原有公开导入路径和调用签名。
`PhySemRepairMethod` 当前通过这个边界调用完整在线算法，因此此次架构调整
不会改变：

- route 与发布语义；
- artifact 文件名和 JSON schema；
- VLM 调用计数；
- strict full-request visual certificate；
- 原样发布与安全拒绝行为。

当前 `pipeline.py` 仍包含完整在线编排。后续拆分应逐步把 guarded replanning、
semantic review、scene relation targeting、visual recertification 和 reporting
迁入内部 stage 模块，最后让 `pipeline.py` 变成纯兼容 façade。拆分期间必须：

1. 保留公开 API；
2. 保留测试使用的 planner/VLM 依赖注入边界；
3. 暂时 re-export 已被测试使用的私有 helper；
4. 每次只迁移一个阶段并运行全量测试；
5. 不在同一变更中重命名 artifact 或改变证书 schema。

## `outputs/` 与 `results/`

两个目录具有不同含义：

| 目录 | 内容 | 版本控制 |
|---|---|---|
| `outputs/` | 新运行、调试、中间 attempt、traceback、usage 和批量 summary | 默认忽略 |
| `results/` | 人工选择、审计完成、需要在论文或报告中引用的结果 bundle | 有选择地提交 |

运行完成不代表产物应进入 `results/`。只有在核对配置、代码版本、输入 receipt、
计划正确性和统计口径后，才应把必要的最小证据整理为一个命名明确的 result
bundle。历史结果不应被新运行自动覆盖。

## 扩展方式

新增任务集时，实现一个 Dataset 和对应 Runner 配置；新增方法时，实现
`BaseMethod` 并添加 method config。Workspace 组合两者，CLI 无需复制实验
逻辑。这样多个任务集和多个方法的代码增长接近 `O(N + M)`，而不是为每一种
组合增加一份脚本。
