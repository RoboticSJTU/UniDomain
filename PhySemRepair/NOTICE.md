# Notice

PhySemRepair 从 UniDomain 工作区中抽取了当前实验所需的最小 PDDL、规划器、配置、schema 与 LLM 客户端兼容代码。相关代码继续遵循仓库根目录复制到本项目的 `LICENSE`。

`src/physemrepair/` 是重新命名并独立组织的物理语义验证与选择性修复实现；`src/unidomain/` 仅作为基础运行兼容层。

随项目提供的 `results/failure15_selected_development/raw_evidence/` 是开发阶段选定尝试的不可变审计副本。为避免破坏 provenance，证据内部的历史 schema 名称与来源路径保持原样；这些名称不属于新项目的公开 API。
