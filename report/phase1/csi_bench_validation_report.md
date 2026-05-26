# CSI-Bench MAML Validation Report

日期：2026-05-26  
基于 Issue: `docs/phase1/issues/dcr-csi-bench-maml-optimization.md`

## 1. 代码改动总结

### Phase 1 (Option B): 评估语义校正

| 文件 | 改动 |
|---|---|
| `src/config/schema.py:52-58` | `DEFAULT_CONFIG["evaluation"]` 新增 `maml_adaptation_steps: 5` 和 `supervised_finetune_steps: 5` |
| `src/cli/evaluate.py:132` | `fine_tune_steps` → `supervised_finetune_steps` |
| `src/cli/evaluate.py:141` | MAML 评估步数从 `config["maml"]["inner_steps"]` 改为 `config["evaluation"]["maml_adaptation_steps"]`（回退到 `maml.inner_steps`） |

**效果：** MAML adaptation steps 与 supervised finetune steps 现在可独立配置，默认均设为 5 步，实现公平的 step-matched 对比。

### Phase 2 (Option C): 二阶 MAML 支持

| 文件 | 改动 |
|---|---|
| `src/models/maml.py:38-47` | `maml_meta_train()` 新增 `first_order: bool = True` 参数 |
| `src/models/maml.py:74-83` | Inner loop: `create_graph=not first_order`，`first_order=False` 时不去 detach 梯度 |
| `src/cli/train_maml.py:46-55` | 从 `config["maml"]["first_order"]` 传入 `first_order` 参数 |

**效果：** `maml.first_order` 从声明变成真正的功能开关，支持全二阶 MAML 训练。

## 2. 验证实验结果

### 2.1 Step-matched 公平对比

使用现有 baseline checkpoint (1000 steps, mb=2, inner_steps=1)，变化评估时的 adaptation/finetune 步数：

| Horizon | MAML 1-step | MAML 5-step | SupFT 1-step | SupFT 5-step | Persistence |
|---:|---:|---:|---:|---:|---:|
| 50ms | 0.592 | **0.587** | 0.088 | 0.086 | 0.315 |
| 100ms | 0.593 | **0.587** | 0.101 | 0.098 | 0.674 |
| 200ms | 0.550 | **0.546** | 0.068 | 0.068 | 1.336 |

**结论：步数匹配不能弥合差距。** MAML 5-step 的 NMSE (0.587) 仍远差于 supervised 1-step (0.101)。评估不公平不是根本原因。

### 2.2 First-order vs Second-order MAML

在相同 budget (outer_steps=5000, mb=4, inner_steps=1) 下，对比 100ms horizon：

| 方法 | NMSE | MAE | Pearson |
|---|---|---|---|
| First-order MAML | 0.562 | 0.826 | 0.626 |
| **Second-order MAML** | **0.554** | **0.815** | **0.641** |
| Supervised Finetuned | 0.098 | 0.330 | 0.949 |
| Persistence | 0.674 | 0.668 | 0.597 |

**结论：二阶梯度有帮助，但改善有限（NMSE 降低 1.4%）。** MAML 与 supervised 的差距仍是 5.7×。

## 3. 综合结论

经过四组实验（预算缩放、步数匹配、few-shot 支持、二阶梯度），形成以下结论：

| 假设 | 验证结果 |
|---|---|
| "预算不足" | 部分成立。增加预算有改善，但回报递减（最佳 NMSE 0.43-0.57，supervised 0.07-0.11） |
| "评估不公平" | **不成立。** 步数匹配后 MAML 差距不变 |
| "一阶近似太弱" | 部分成立。二阶改善 1.4%，远不足以弥合差距 |
| "task 多样性不足" | **最可能的根本原因。** support size 对 MAML 预测无影响，supervised zero-shot 效果已经极强 |

### 根本原因

**CSI-Bench A/B/C 子集的跨环境统计差异不足，无法为 MAML 提供有意义的 task-level domain shift。** Supervised 预训练在 A+B 上学到的映射直接泛化到 C（NMSE=0.10），说明 A/B/C 是同一分布。在这个条件下，meta-learning 的 "快速适应" 假设不成立——因为没有需要 "适应" 的东西。

### 下一步建议

1. **短期（已实现）：** 评估语义已修复，second-order 开关可用
2. **中期（需要设计评审）：** 重新审视 CSI task 构造——混合不同 `history_context_ms`、引入结构化 task family、或使用真实跨建筑/跨频段数据
3. **备选路线：** 评估 MAML 在 synthetic toy data 上的表现，确认 MAML 实现在有真实 meta-learning 信号的场景下能收敛

## 4. 产出文件

| 路径 | 内容 |
|---|---|
| `report/csi_bench_validation_report.md` | 本报告 |
| `report/csi_bench_maml_analysis.md` | 瓶颈分析（前一阶段） |
| `report/csi_bench_multihorizon_results.md` | 多 horizon 基线 |
| `report/csi_bench_100ms_experiment.md` | 初始 100ms 实验 |
| `runs/csi_bench_fair_eval/` | Step-matched 对比指标 |
| `runs/csi_bench_second_order/` | 一阶/二阶对比指标 |
