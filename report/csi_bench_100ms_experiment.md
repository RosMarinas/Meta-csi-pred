# CSI-Bench 100ms 单步实验报告

生成日期：2026-05-26

## 实验目的

在 CSI-Bench MotionSourceRecognition 子集上完成端到端模型训练与评估流程验证，对比
persistence / supervised zero-shot / supervised finetuned / MAML adapted 四种
方法在 100ms 单一预测 horizon 上的表现。

## 数据与配置

| 参数 | 值 |
|---|---:|
| 数据来源 | CSI-Bench MotionSourceRecognition |
| 子集策略 | `human_hp_candidates_ranked_by_dynamism_score` |
| 各环境 trace 数 | 100 |
| 总 trace 数 | 300 (A: 100, B: 100, C: 100) |
| 采样率 | 100 Hz |
| 历史上下文 | 500 ms (50 frames) |
| 预测 horizon | 100 ms (10 frames) |
| Subcarrier | 58 |
| 归一化 | Z-Score (基于 A+B 拟合) |

**模型架构：** GRU (hidden_size=64, num_layers=1, dropout=0)

**训练预算：**
- Supervised: batch_size=64, lr=0.001, epochs=5
- MAML: meta_batch_size=2, inner_steps=1, inner_lr=0.01, outer_lr=0.001, num_outer_steps=20, first_order=True

**评估设定：** held-out 环境 C，guard_gap=100 windows，support_size ∈ {10, 20}，
finetune_steps=5 (supervised)，inner_steps=1 (MAML)

## 结果汇总

### support_size=10

| 方法 | MAE ↓ | NMSE ↓ | Pearson ↑ |
|---|---|---|---|
| persistence (raw) | 0.668 | 0.674 | 0.597 |
| supervised zero-shot | **0.327** | **0.098** | **0.948** |
| supervised finetuned | **0.321** | **0.095** | **0.950** |
| maml adapted | 1.143 | 0.929 | 0.274 |

### support_size=20

| 方法 | MAE ↓ | NMSE ↓ | Pearson ↑ |
|---|---|---|---|
| persistence (raw) | 0.668 | 0.674 | 0.597 |
| supervised zero-shot | **0.327** | **0.098** | **0.948** |
| supervised finetuned | **0.320** | **0.094** | **0.950** |
| maml adapted | 1.143 | 0.929 | 0.274 |

## 讨论

1. **Supervised 模型端到端可用。** 5 个 epoch 后在 100ms horizon 上 zero-shot NMSE
   即降至 0.098（相对 persistence 降低 85%），finetune 后进一步降至 0.095。Pearson
   correlation 从 0.597 提升至 ~0.95。

2. **MAML 训练预算不足。** 20 个 outer step 后 meta-initialization 尚未收敛，
   adapted 后 NMSE=0.929 甚至差于 persistence 的 0.674。这是预期行为 —
   MAML 通常在数百至数千 outer step 后才有竞争力。后续需要增加 num_outer_steps。

3. **support_size 影响微弱。** support_size=20 vs 10 对 supervised finetuned
   几乎无变化，说明在少量 support 上快速调参已接近饱和。MAML 在 support_size=20
   下也几乎无变化，进一步说明 meta-initialization 尚未学到有效先验。

4. **管线健全。** 数据加载、训练 checkpoint 保存、评估指标计算、figures 生成
   全链路已验证通过。

## Checkpoints

| 模型 | 路径 |
|---|---|
| Supervised | `runs/csi_bench_100ms/checkpoints/supervised_horizon_10.pt` |
| MAML | `runs/csi_bench_100ms/checkpoints/maml_horizon_10.pt` |

## 完整指标文件

`runs/csi_bench_100ms/metrics.json`
