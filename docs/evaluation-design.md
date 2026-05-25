# 评估设计文档

## 1. 目标

本文档定义项目第一版的评估协议。评估层需要回答一个核心问题：

```text
在未见过的室内环境中，MAML 使用少量前段 CSI 样本微调后，是否比普通时序预测模型更好地预测后续 CSI 幅度？
```

评估设计服务于机器学习闭环，而不是完整链路级速率控制复现。第一版主指标集中在 CSI 幅度预测误差和 few-shot 适配收益。DeepMIMO 上的物理层 proxy 指标作为辅助解释，不作为第一版验收的硬性条件。

第一版评估还必须回答一个时间尺度问题：

```text
随着 prediction_horizon_ms 从相干时间内增加到相干时间外，
Persistence 何时开始失效，学习模型何时开始有必要？
```

因此，`prediction_horizon_ms` 是核心实验变量，而不是固定配置。

## 2. 评估对象

第一版至少评估以下方法：

1. **Persistence baseline**
   - 不训练模型；
   - 直接使用输入窗口最后一个 CSI 幅度作为未来预测。

2. **Supervised GRU**
   - 在环境 A/B 上普通监督训练；
   - 在环境 C query 上直接评估；
   - 不使用环境 C support 更新参数。

3. **Supervised GRU + fine-tuning**
   - 在环境 A/B 上普通监督训练；
   - 使用环境 C support 微调；
   - 在环境 C query 上评估。

4. **MAML-GRU**
   - 在环境 A/B 的多个 task 上 meta-train；
   - 使用环境 C support 做 few-shot adaptation；
   - 在环境 C query 上评估。

可选评估对象：

- LSTM 版本；
- full MAML；
- Reptile；
- 只微调输出层的消融版本；
- DeepMIMO 物理层 proxy。

## 3. 实验划分

### 3.1 跨环境协议

两条数据线都采用跨环境评估：

```text
环境 A/B：meta-train
环境 C：held-out meta-test
```

环境 C 不参与：

- 训练；
- 训练统计量拟合；
- 模型选择；
- 早停；
- 超参数搜索。

### 3.2 环境 C 时间前后划分

环境 C 按时间顺序划分：

```text
前段 windows：support
中间 windows：guard gap
后段 windows：query
```

默认：

```text
support_size in {10, 20}
guard_gap_windows >= history_window + prediction_horizon
query = support 和 guard gap 之后的所有可用 windows
```

评估时所有方法使用同一份 query，保证可比性。

### 3.3 Meta-training task 划分

MAML 的 meta-training task 来自环境 A/B 中的连续 trace segment。每个 task 内部也按时间顺序划分 support/query。

训练期允许随机采样 task 和 batch，但评估期必须使用固定 manifest 和固定随机种子。

## 4. 主指标

### 4.1 MSE

```text
MSE = mean((y_hat - y) ** 2)
```

用途：

- 与训练损失一致；
- 便于判断训练和评估是否稳定。

### 4.2 MAE

```text
MAE = mean(abs(y_hat - y))
```

用途：

- 对极端误差比 MSE 更不敏感；
- 便于解释平均幅度偏差。

### 4.3 NMSE

推荐作为主要报告指标。

```text
NMSE = sum((y_hat - y) ** 2) / (sum(y ** 2) + eps)
```

可报告线性值，也可报告 dB：

```text
NMSE_dB = 10 * log10(NMSE + eps)
```

约束：

- 同一篇报告中必须统一使用线性 NMSE 或 dB NMSE；
- 若使用 dB，图表标题和表格列名必须明确标注。

### 4.4 Pearson correlation

对每个样本计算预测幅度谱和真实幅度谱之间的相关系数，然后对 query 样本取平均。

```text
corr = pearson(y_hat[sample], y[sample])
```

用途：

- 衡量频域形状是否预测正确；
- 补充 MSE/NMSE 只看数值误差的不足。

若某个样本的真实值或预测值近似常数，correlation 可能不稳定。实现时需要加 `eps` 或跳过无效样本，并在日志中记录数量。

## 5. Few-shot 适配收益

### 5.1 绝对收益

```text
gain_abs = metric_before_adaptation - metric_after_adaptation
```

适用于误差类指标，如 MSE、MAE、NMSE。数值越大表示微调收益越大。

### 5.2 相对收益

```text
gain_rel = (metric_before_adaptation - metric_after_adaptation) / (metric_before_adaptation + eps)
```

报告时建议使用百分比：

```text
gain_rel_percent = 100 * gain_rel
```

### 5.3 MAML 相对 fine-tuning 收益

用于回答 MAML 是否超过普通预训练微调：

```text
maml_advantage = metric_supervised_finetune - metric_maml
```

若使用 NMSE，`maml_advantage > 0` 表示 MAML 更好。

## 6. 推荐主表格

每条数据线至少输出一张按 horizon 展开的主表：

```text
prediction_horizon_ms  method                         support_size  MSE  MAE  NMSE  Pearson
10                     Persistence                    0             ...
10                     Supervised GRU                 0             ...
10                     Supervised GRU + fine-tuning   10            ...
10                     MAML-GRU                       10            ...
100                    Persistence                    0             ...
100                    Supervised GRU                 0             ...
100                    Supervised GRU + fine-tuning   10            ...
100                    MAML-GRU                       10            ...
```

DeepMIMO 和 CSI-Bench 分开报告，不强制合并到同一张表，因为两者子载波维度、采样机制和数值分布可能不同。

## 7. 推荐图表

### 7.1 Horizon degradation curve

这是第一版最重要的图之一。

```text
x-axis: prediction_horizon_ms
y-axis: NMSE 或 MAE
lines: Persistence / Supervised / Fine-tuned / MAML
```

目的：

- 展示相干时间内 Persistence 是否足够强；
- 展示超过相干时间后 Persistence 是否退化；
- 观察 GRU / fine-tuning / MAML 是否在较长 horizon 获得优势；
- 回答“什么 horizon 后值得使用复杂模型”。

推荐 horizon：

```text
prediction_horizon_ms in {10, 20, 50, 100, 200, 500}
```

对于 100 Hz CSI，这对应：

```text
prediction_horizon_frames in {1, 2, 5, 10, 20, 50}
```

若某个数据片段长度不足以支持 500 ms horizon，可以跳过该 horizon，但必须在结果中记录可用 horizon 和 query 数量。

### 7.2 Query 时间序列误差曲线

展示 query 时间上每个 window 的误差：

```text
x-axis: query target time 或 query index
y-axis: per-window NMSE 或 MAE
lines: Persistence / Supervised / Fine-tuned / MAML
```

目的：

- 观察 MAML 是否在整个后续时间段稳定改善；
- 检查是否只在少量点上偶然变好。

### 7.3 支持样本数量消融

```text
x-axis: support_size
y-axis: NMSE 或 MAE
lines: Supervised + fine-tuning / MAML
```

第一版至少包含：

```text
support_size in {10, 20}
```

该图应在至少一个短 horizon 和一个长 horizon 上分别绘制。例如：

```text
prediction_horizon_ms = 20
prediction_horizon_ms = 100 或 200
```

若时间允许，扩展为：

```text
support_size in {5, 10, 20, 50}
```

### 7.4 预测谱对比图

选择少量代表性 query 样本，画真实幅度谱和预测幅度谱：

```text
x-axis: subcarrier index
y-axis: normalized amplitude
lines: ground truth / Persistence / Supervised / MAML
```

目的：

- 直观展示模型是否预测到频域衰落形状；
- 支撑 Pearson correlation 指标解释。

### 7.5 训练曲线

训练过程至少保存：

- supervised train loss；
- supervised validation loss，若有；
- MAML meta-train query loss；
- MAML support loss，若记录方便。

训练曲线不作为最终性能指标，但用于排查训练是否发散。

## 8. DeepMIMO 物理层 proxy

DeepMIMO 线可选加入简化物理层 proxy，用于解释 CSI 预测误差可能如何影响链路决策。

### 8.1 子带平均

将 `S` 个子载波分成 `K` 个子带：

```text
subband_amp[k] = mean(amplitude[subcarrier_group_k])
```

第一版可使用均匀分组，例如：

```text
S = 64
K = 8
group_size = 8
```

如果 `S` 不是 64，则按实际子载波数量均匀分组，或跳过 proxy。

### 8.2 幅度到 SNR 的简化映射

使用简化映射：

```text
gamma_i = abs(H_i) ** 2 * gamma_0
```

其中 `gamma_0` 是参考 SNR。第一版可以固定：

```text
gamma_0 = 20 dB 的线性值
```

### 8.3 EESM proxy

```text
gamma_eff = -beta * log(mean(exp(-gamma_i / beta)))
```

第一版使用固定 `beta` 或经验值，不做每个 MCS 的严格校准。

### 8.4 MCS-like 门限

可定义简化门限表：

```text
mcs_level -> required_snr -> rate
```

该表只用于 proxy goodput，不声称等价于真实 5G NR 链路性能。

### 8.5 Proxy goodput

```text
success = true_snr_eff >= selected_mcs_required_snr
proxy_goodput = selected_mcs_rate if success else 0
```

约束：

- 只在 DeepMIMO 线上使用；
- 明确标注为 proxy；
- 不作为 CSI-Bench 主指标；
- 不替代 MSE、MAE、NMSE 和 Pearson。

## 9. CSI-Bench 评估边界

CSI-Bench 第一版只做 CSI 层预测评估。

明确不评估：

- 真实 ACK/NACK；
- 真实 Minstrel；
- 真实链路 Goodput；
- 真实 BLER；
- 真实 MCS 选择。

如果后续发现 CSI-Bench 子集包含可靠链路层标签，再另行设计扩展实验，不并入第一版核心评估。

## 10. 数据集是否支持多 horizon

CSI-Bench 的公开描述显示，它覆盖 26 个室内环境、35 个真实用户、超过 461 小时有效 CSI 数据，并包含自然室内条件下的信号变化；常规 sensing 任务通常约 100 Hz 采样。这个规模从长度上足以支持 `10-500 ms` 的 horizon sweep。

真正的风险不是数据总量，而是子集选择：

- 如果选到的片段大多平稳，Persistence 会在所有 horizon 上都很强；
- 如果片段缺乏人员进入、走动、遮挡、LoS/NLoS 切换等事件，MAML 很难体现价值；
- 如果 session 太短或断点太多，长 horizon 会显著减少可用 query windows；
- 如果不同设备的子载波数量和采样率差异过大，第一版应先固定设备或固定子载波维度。

因此，CSI-Bench 子集选择应增加一个动态性筛选步骤：

```text
对候选 trace 计算短期/长期幅度变化量、自相关衰减或 rolling variance，
优先选择存在明显非平稳变化的连续片段。
```

第一版不需要人工精确标注事件，但需要避免只抽取过于平稳的片段。

## 11. 统计与重复实验

第一版至少固定一个随机种子跑通完整闭环。若时间允许，每个实验使用多个 seed：

```text
seed in {0, 1, 2}
```

多 seed 报告格式：

```text
mean ± std
```

如果只使用单 seed，报告中必须说明，并避免过度解读微小差异。

## 12. 结果保存格式

每次评估保存一个结果文件：

```text
results/
  <run_id>/
    config.yaml 或 config.toml
    metrics.json
    predictions.npz
    figures/
```

`metrics.json` 至少包含：

```text
method
source
environment_split
support_size
inner_steps
prediction_horizon_ms
prediction_horizon_frames
history_context_ms
MSE
MAE
NMSE
Pearson
num_query_windows
seed
checkpoint_path
```

`predictions.npz` 至少包含：

```text
y_true
y_pred
target_time
window_metadata
```

结果文件不应提交大体积数组到 git。最终报告需要的少量图表可以提交或导出到报告目录，具体在实现阶段决定。

## 13. 成功判定

第一版实验成功不要求 MAML 在所有指标上都绝对最好，但应能清楚回答：

1. 相干时间内 Persistence 是否已经足够强；
2. 随着 `prediction_horizon_ms` 增大，Persistence 是否出现可解释退化；
3. MAML 是否优于 zero-shot supervised GRU；
4. MAML 是否优于 supervised GRU + fine-tuning；
5. MAML 的优势是否在 support size 10 和 20 下都存在；
6. MAML 的优势是否主要出现在超过相干时间的 horizon 上；
7. 若 MAML 没有收益，是否能通过图表和日志判断原因。

若 MAML 没有明显优势，项目仍可成立，但报告需要诚实说明：

- 数据是否过于平稳，使 Persistence 已经很强；
- task 切分是否不足以体现环境差异；
- support 样本是否太少或太多；
- GRU 容量是否不足；
- MAML 训练是否不稳定。

## 14. 评估验收标准

评估层完成后，应能通过以下检查：

1. 任意 `(y_hat, y)` 能计算 MSE、MAE、NMSE 和 Pearson；
2. Persistence、Supervised、Fine-tuned、MAML 四类方法能输出同格式 metrics；
3. 环境 C query 是所有方法的共同评估集；
4. support size 10 和 20 都能独立评估；
5. 至少能评估两个短 horizon 和两个长 horizon；
6. metrics 文件记录配置、seed、checkpoint、horizon 和样本数量；
7. 至少能生成主表格、horizon degradation curve 和一张 query 时间序列误差图；
8. CSI-Bench 评估不依赖 ACK、Minstrel 或 Goodput；
9. DeepMIMO proxy 若启用，结果明确标注为 proxy。
