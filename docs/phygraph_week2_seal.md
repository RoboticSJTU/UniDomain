# PhyGraph-PDDL 第二周封版说明

## 封版对象

第二周 GPT-4.1 closed-inventory smoke 实验封版为：

```text
release_id:       week2_gpt41_closed_v1
frozen_contract:  raw_vlm_candidates_0.2_sparse_proposals
release manifest: data/phygraph/week2_gpt41_closed_v1_release.json
```

release manifest 锁定了以下 34 个文件的 SHA-256：Week-2 raw Schema、observer、legacy evaluator、关系 prompt、输入 manifest、9 个完整 run 的 candidate/run manifest/evaluation、机器可读汇总和原始实验报告。可通过只读验证确认当前文件仍与封版一致：

```bash
conda run -n unidomain python -c \
  "from unidomain.phygraph.release import load_week2_release, verify_week2_release; m = load_week2_release('data/phygraph/week2_gpt41_closed_v1_release.json'); print(len(verify_week2_release(m, '.')))"
```

预期输出为 `34`。`git_head_at_freeze` 只记录封版时仓库 HEAD；PhyGraph 工作树当时尚未提交，不能声称仅凭该 Git commit 即可恢复实验源码。准确边界以 release manifest 中逐文件哈希为准。

以下路径不属于正式 GPT-4.1 release：

```text
outputs/phygraph_week2/closed_inventory/combination_16/sample_0/
```

它是一次失败的 `qwen-vl-max` 凭据测试，run manifest 为 `status=failed`，没有可评分 candidate。

## 冻结的 sparse-proposal 语义

`RawVLMCandidateScene` 0.2 保存的是 VLM 主动提出的稀疏候选集合，不是对所有可能 triple 的完整分类表。第二周 prompt 明确规定：

- 不得因为某个关系未出现就补一个 `false`；
- 输出中缺少某个 triple 只表示 `not proposed`；
- `not proposed` 既不是 `false`，也不是 `unknown`；
- 只有显式输出的 `false` 或 `unknown` 才能分别计作模型的否定或弃权判断；
- 每个 triple 的 T/F/U 概率只在该 triple 内归一化，不是不同父节点之间的 categorical distribution；
- raw rank 是模型在同一 `location:<subject>` 组中给出的原始顺序，封版后不重排、不投票、不跨 run 合并；
- duplicate、conflict、多候选、自边、环和类型不兼容关系均保留给后续诊断，第二周不会自动修复。

因此，legacy evaluator 中的 `strict ternary accuracy` 实际同时惩罚了未主动提出的 gold triple。它可作为历史 coverage-like 指标复现，但不能解释为模型完成了封闭世界三分类。

## 实验口径

- 日期：2026-07-22。
- 请求模型名：`gpt-4.1`；temperature 为 0。
- 提供方 profile：VVEAI；没有记录可独立验证的官方模型 snapshot。
- 3 个场景：Combination-16、Desktop-16、Kitchen-12。
- 每个场景独立运行 3 次，共 9 个 run；没有跨重复投票或 best-of-N。
- 主轨为 closed inventory：模型得到图像和可见实体的精确 ID/category，不得到 instruction、goal、role、Oracle relation 或 PDDL Domain。
- Desktop 使用 `desktop_16_image_only.json`；不可见 tissue 和 robot 不进入感知评分库存。
- 正式 gold scope 由 `data/phygraph/week2_manifest.json` 中逐场景 `scored_relations` 白名单和 `planning_relevant=true` 共同限定。
- 每次正式评分严格绑定 candidate、run manifest、图像、Oracle、白名单和相应 SHA-256。

## 运行可靠性

这些数字与后续 ontology 解释无关，属于封版事实：

| 项目 | 结果 |
|---|---:|
| 完整 run | 9/9 (100%) |
| relation API calls | 10 |
| 首次尝试 Schema-valid | 8/9 (88.89%) |
| attempt-level Schema-valid | 9/10 (90.00%) |
| invalid JSON / API error | 0 / 0 |

Desktop-16 sample_0 的首次回答在多个关系中使用 `target: null`，构成 Schema error；原始回答被保留，第二次调用合法。all-attempt 统计继续让这个失败 attempt 贡献完整分母和零提案，不会将其隐藏。

## Legacy 指标：为历史复现保留

原始报告采用 exact relation-kind + target 的父节点定义，并把未提出的白名单 triple 计作 strict error：

| 指标 | all-attempt | valid-only |
|---|---:|---:|
| Relation coverage / legacy strict accuracy | 42/76 = 55.26% | 42/72 = 58.33% |
| Covered accuracy | 42/42 = 100% | 42/42 = 100% |
| Exact-kind parent Top-1 | 38/44 = 86.36% | 38/42 = 90.48% |
| Exact-kind parent Recall@3/5 | 42/44 = 95.45% | 42/42 = 100% |
| Exact-kind parent MRR | 40/44 = 90.91% | 40/42 = 95.24% |

这些数字必须继续带有 `legacy` 或 `exact-kind` 限定。尤其不能单独引用 100% covered accuracy：模型没有覆盖全部显式 false，且 covered 子集由模型自己选择。

## Sparse-proposal 指标：推荐解释

`unidomain.phygraph.week2_sparse` 按封版 prompt 的实际契约，将缺失项记作 `not proposed`，并把父实体检索与 relation mode 分开。

### 所有 attempt

| 项目 | 结果 |
|---|---:|
| 显式白名单 gold | 76 = 44 true + 32 false |
| 被主动提出的白名单 triple | 42 |
| 未被提出的白名单 triple | 34 |
| 白名单 true positive | 42/44 = 95.45% recall |
| 在显式 gold-false 上 asserted true | 0 |
| 显式 false 正确输出 | 0/32 = 0% recall |
| Target-only anchor Top-1 | 42/44 = 95.45% |
| 同一 anchor 的多 relation-mode | 4 |
| 具有多个不同 anchor target 的 subject | 0 |

在有显式 true/false 标签的 asserted-true 子集上，precision 为 42/(42+0) = 100%。这是 **whitelist-conditioned positive precision**，不覆盖 20 个白名单外 asserted-true candidate，不能称为全图 precision。

这 20 个白名单外候选包括 16 个非 planning-relevant 的设施关系，以及 4 个同一父实体上的附加关系模式。它们在封版 gold scope 下只能报告为 `unscored`，不能事后自动标成正确或错误。

### 仅最终合法响应

| 项目 | 结果 |
|---|---:|
| 显式白名单 gold | 72 = 42 true + 30 false |
| 被主动提出 / 未被提出 | 42 / 30 |
| 白名单 true positive | 42/42 = 100% recall |
| 在显式 gold-false 上 asserted true | 0 |
| 显式 false 正确输出 | 0/30 = 0% recall |
| Target-only anchor Top-1 | 42/42 = 100% |
| 同一 anchor 的多 relation-mode | 4 |
| 具有多个不同 anchor target 的 subject | 0 |

valid-only 是协议诊断，不能替代包含 Schema error 的 all-attempt 主结果。

## 四个 same-anchor multi-mode 案例

封版候选中有四个 subject 同时提出：

```text
direct_support(subject, bowl)
inside(subject, bowl)
```

它们来自 Combination sample_1/sample_2 的 egg，以及 Kitchen sample_2 的 jujube 和 walnut。旧 evaluator 因两条 relation kind 均为 asserted true，将其记作 `multi_location`，并使 gold `inside` 的 exact-kind rank 变为 2。

后续语义将“父实体”和“关系模式”分开：同一物体可以在 bowl 内并接触 bowl 底部，二者不必表示两个不同物理父节点。因此，封版 raw 输出不变，但推荐诊断改为：

- `same_anchor_multi_mode`：同一 subject/target 上有多个模式；
- `competing_anchor`：同一 subject 指向多个不同 target。

第二周共有 4 个前者、0 个后者。这个 ontology 修订是观察 smoke 结果后形成的探索性结论；不得原地修改 Week-1 Oracle 或 Week-2 gold，再把重评分包装成预先定义的确认性实验。

## 不允许的事后修改

- 不修改封版 raw candidate、raw response、prompt、run manifest 或 evaluation。
- 不修改 `week2_manifest.json` 的 gold 白名单来吸收模型输出。
- 不用 Week-3 resolver 覆盖原有 Week-2 evaluation。
- 不把省略的关系重解释为 `false`。
- 不把三次独立 run 合并成一个更好的 graph。
- 不把 requested model name 写成已验证的官方 GPT-4.1 snapshot。
- 新 evaluator 或 ontology 必须写入新路径、新 schema version 和新报告，并引用封版 candidate SHA-256。

## 局限

- 只有 3 张干净 tabletop 图；9 个 run 不是 9 个独立场景。
- closed inventory 提供 exact ID/category，没有测 open-inventory 检测、bbox identity 或实体匹配。
- 关系阶段虽不接收 instruction/goal，但实体列表由系统提供，不能称为完整端到端 image-only perception。
- 显式 false/unknown 提案不足，不能评价完整三分类能力或概率校准。
- 自报概率没有经过 calibration，也不是 anchor 间归一化分布。
- 当前 Oracle 使用 Week-1 的互斥 location-mode 语义，不能作为新的 multi-mode ontology 的完整 gold。
- 没有遮挡、陌生物体、跨布局、跨 domain 或真实执行变化。
- 没有完成 open-loop planning，更没有实际动作后的视觉失败检测和在线恢复。
- 三个场景只证明采集、审计和评测管线可运行，不构成任何强泛化证据。
