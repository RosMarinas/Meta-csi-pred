# 项目顶层设计：基于少样本学习的室内 CSI 预测

## 1. 项目定位

本项目研究室内无线信道的主动式预测问题：给定一段历史 CSI 幅度序列，预测未来时刻的 CSI 幅度，并验证少样本学习方法在未知且复杂多变（比如大量人员走动）室内环境中的快速适配能力。

本项目关注的不是相干时间内的“下一帧复制式预测”。在真实室内 Wi-Fi / 5G 信道中，如果采样间隔远小于信道相干时间，连续 CSI 帧通常高度相关，直接使用上一帧 CSI 作为下一帧预测的 Persistence baseline 往往已经足够强。这样的短期预测主要验证的是信道局部平滑性，而不是模型是否理解复杂环境变化。

本项目的核心目的应放在**跳出相干时间后的 CSI 预测**：当人员进入、走动、遮挡 LoS / 强反射路径，或环境发生非平稳变化时，模型需要根据一段历史 CSI 判断未来几十到数百毫秒后的信道演化趋势。对于 5 GHz Wi-Fi，人体步行速度量级下的多普勒变化通常对应几十毫秒量级的相干时间；因此实验中的 `prediction_horizon` 必须结合采样率解释为物理时间，而不能只报告“预测 1 帧后”。如果预测目标仍落在相干时间内，Persistence 等普通方法已经具有很强竞争力，难以体现少样本适配或 MAML 的研究价值。

因此，后续实验设计应明确区分两类任务：

- **短期平滑预测**：目标时间仍在相干时间内，用于 sanity check，预期 Persistence 很强；
- **动态场景预测**：目标时间超过相干时间，覆盖人员走动、遮挡、进入/离开等导致的 CSI 非平稳变化，这是本项目真正要评估的主任务。

项目优先级明确为：

1. **优先保证机器学习 / MAML 实验闭环完整**。
2. 在闭环成立的基础上，保留物理层解释与 MCS 映射作为辅助验证。
3. 避免将项目主线扩展为完整链路级仿真、硬件采集或真实速率控制复现。

因此，项目的核心贡献应落在：

- CSI 幅度层面的时序预测；
- 跨环境泛化；
- 少样本微调；
- DeepMIMO 仿真数据与 CSI-Bench 真实 Wi-Fi 数据上的统一验证。

## 2. 总体技术路线

项目采用两条数据验证线，但共用同一套 CSI 预测和评估接口。

### 2.1 DeepMIMO 5G 仿真线

DeepMIMO 用于构造可控的仿真 CSI trace，主要作用是验证方法在理想、可控环境下是否成立。

该线的目标是：

- 生成或组织多个室内环境 / 区域 / 轨迹变体；
- 构建连续 CSI 幅度序列；
- 训练普通 GRU/LSTM 预测模型和 MAML 预测模型；
- 在未见过的仿真环境或轨迹上进行 few-shot 微调和预测评估；
- 可选地加入简化 EESM / MCS proxy 指标，作为物理层解释辅助。

DeepMIMO 线不要求在第一阶段完成严格链路级 BLER 校准，也不要求精确复现 3GPP 完整速率自适应流程。

### 2.2 CSI-Bench Wi-Fi 真实数据线

CSI-Bench 用于真实 Wi-Fi CSI trace 上的跨环境泛化验证。考虑时间和工程成本，本项目不进行自建硬件采集，而是使用 CSI-Bench 的一部分公开数据。

该线的目标是：

- 选择 CSI-Bench 中若干室内环境作为实验子集；
- 仅使用 CSI 幅度和时间戳构建时序预测数据；
- 以跨环境泛化为核心设置实验；
- 验证 MAML 在未知环境中使用少量前段样本微调后，是否优于普通深度学习模型。

Wi-Fi 线的核心评估目标是 CSI 层预测质量，而不是真实链路层 Goodput、ACK/NACK 或 Minstrel 速率控制性能。

## 3. 核心问题定义

### 3.1 输入与输出

统一的数据样本格式为：

```text
输入：过去 N 个时刻的 CSI 幅度谱，shape = (history_window, num_subcarriers)
标签：未来第 H 个时刻的 CSI 幅度谱，shape = (num_subcarriers,)
```

但 `N` 和 `H` 不应只作为抽象帧数存在。第一版设计必须同时记录物理时间参数：

- `sampling_rate_hz`：CSI trace 的采样率；
- `frame_interval_ms = 1000 / sampling_rate_hz`；
- `history_context_ms`：模型可观察的历史上下文长度；
- `prediction_horizon_ms`：预测目标距离当前时刻的物理时间；
- `history_window = round(history_context_ms / frame_interval_ms)`；
- `prediction_horizon = round(prediction_horizon_ms / frame_interval_ms)`。

推荐第一版实验设置：

- `history_context_ms = 500-1000 ms`；
- `prediction_horizon_ms in {10, 20, 50, 100, 200, 500}`；
- 其中 `10-20 ms` 用于相干时间内 sanity check；
- `50-500 ms` 用于超过相干时间后的动态场景预测主实验。

对于 100 Hz 数据，`frame_interval_ms = 10 ms`，因此：

```text
prediction_horizon_ms = 10  -> prediction_horizon = 1
prediction_horizon_ms = 100 -> prediction_horizon = 10
prediction_horizon_ms = 200 -> prediction_horizon = 20
```

报告中必须优先报告 `prediction_horizon_ms`，帧数只作为实现细节。

其他默认约束：

- 输入特征只使用 CSI 幅度，暂不使用相位

若不同数据源的子载波数量不同，优先在数据适配层处理，使模型训练接口保持一致。具体策略在后续数据设计文档中确定。

### 3.2 学习任务

项目比较两类预测方法：

- **普通 DL baseline**：在训练环境中常规训练 GRU/LSTM，在测试环境直接评估，或使用相同 support 数据进行普通微调。
- **MAML predictor**：在多个训练 task 上学习可快速适配的初始化参数，在未知环境中使用少量 support 样本微调后评估。

模型首选轻量级 GRU/LSTM。Transformer 可作为后续扩展，不作为第一版闭环的必要条件。

## 4. 跨环境泛化设计

### 4.1 环境划分

实验采用跨环境划分：

```text
环境 A/B：meta-train environments
环境 C：held-out meta-test environment
```

DeepMIMO 与 CSI-Bench 都遵循这一逻辑。两条数据线可以使用不同的具体环境来源，但评估语义保持一致。

### 4.2 MAML task 定义

MAML 的 task 不直接等同于整个 environment。原因是可用环境数量有限，如果只把环境作为 task，meta-training task 数量不足。

统一定义为：

```text
一个 task = 某个环境中的一段连续 CSI trace segment
```

因此：

- 在环境 A/B 中切出多个连续 trace segment，作为 meta-training tasks；
- 每个 task 内按时间顺序划分 support/query；
- 环境 C 完全不参与 meta-training，只用于最终 few-shot adaptation 和测试。

### 4.3 场景 C 的 support/query 划分

未知环境 C 按时间前后划分：

```text
前段少量 windows：support，用于 few-shot 微调
中间 guard gap：丢弃，避免滑窗重叠造成数据泄漏
后续 windows：query，用于最终评估
```

默认设置：

- support 使用 10-20 个监督样本；
- guard gap 至少为 `history_window + prediction_horizon`；
- query 使用后续连续时间段。

该划分模拟真实部署：模型进入新环境后，先观察少量 CSI 样本，再预测后续信道变化。

## 5. 评估指标

### 5.1 主指标

主指标服务于 CSI 预测质量：

- `MSE`
- `MAE`
- `NMSE`
- `Pearson correlation`
- few-shot adaptation gain
- horizon degradation curve

few-shot adaptation gain 用于衡量模型微调后的误差下降比例。

horizon degradation curve 用于回答：随着 `prediction_horizon_ms` 从相干时间内增加到相干时间外，Persistence、普通 GRU、fine-tuning 和 MAML 的误差如何变化，以及在哪个 horizon 后复杂模型开始有必要。

### 5.2 对比项

至少包含以下对比：

- **Persistence / Reactive baseline**：使用当前 CSI 作为未来 CSI 预测；
- **普通 GRU/LSTM**：常规监督训练；
- **普通 GRU/LSTM + fine-tuning**：在环境 C support 上微调；
- **MAML-GRU/LSTM**：MAML 预训练后在环境 C support 上微调。

### 5.3 辅助物理层指标

DeepMIMO 线可选实现简化物理层 proxy：

- 子带平均；
- 幅度到 SNR 的简化映射；
- 固定 β 或经验 β 的 EESM；
- 简化 MCS 门限表；
- 基于门限的成功 / 失败或 proxy goodput。

该部分用于解释预测误差对链路决策的潜在影响，不作为第一版核心闭环的验收条件。

## 6. CSI-Bench 使用策略

CSI-Bench 数据规模较大，本项目只使用一个可控子集。

第一版建议：

- 选择 3 个室内环境；
- 环境 A/B 用于 meta-training；
- 环境 C 用于 held-out meta-test；
- 每个环境优先选择连续、时间戳完整、子载波维度一致或易处理的 trace；
- 每个环境先使用固定长度片段，保证解析、训练和评估闭环能快速跑通。

Wi-Fi 数据处理只要求完成：

- 读取 CSI；
- 提取幅度；
- 读取或构造时间戳；
- 检查采样间隔；
- 必要时进行重采样或过滤；
- 生成统一 supervised windows。

暂不要求：

- 使用相位；
- 复现硬件采集流程；
- 实现真实 ACK/NACK 回放；
- 实现真实 Minstrel 速率控制；
- 输出真实链路 Goodput。

## 7. DeepMIMO 使用策略

DeepMIMO 的主要作用是提供可控仿真数据。第一版应优先保证数据生成和预测闭环，而不是追求复杂场景几何修改。

若无法直接修改墙体或散射体，可采用以下方式构造仿真 domain shift：

- 选取不同 UE 区域；
- 选取不同轨迹方向和速度；
- 选取不同 BS/UE 子集；
- 对信道加入不同噪声水平；
- 使用不同连续 trace segment 模拟不同 task。

DeepMIMO 数据最终也应转换为与 CSI-Bench 一致的中间格式：

```text
timestamp
environment_id
segment_id
csi_amplitude
```

## 8. 项目边界

### 8.1 第一版必须完成

- 统一 CSI trace 数据接口；
- DeepMIMO 或可替代仿真 trace 的数据适配；
- CSI-Bench 子集数据适配；
- 时序窗口数据集；
- GRU/LSTM baseline；
- MAML 训练与 few-shot 微调；
- 跨环境预测评估；
- 主要指标和结果图表。

### 8.2 第一版可选完成

- DeepMIMO 上的简化 EESM / MCS proxy；
- 不同 support size 的消融实验；
- 不同 prediction horizon 的消融实验；
- 不同子载波降维方式的对比。

### 8.3 明确不作为第一版目标

- 自建 Wi-Fi 硬件采集；
- 完整 3GPP 链路级仿真；
- 严格 BLER 曲线校准；
- 真实 Minstrel 速率控制复现；
- 真实 ACK/NACK trace-driven goodput 评估；
- 大规模全量 CSI-Bench 训练。

## 9. 后续文档拆分

本文件只作为顶层设计，不承载具体实现细节。顶层设计确认后，应继续拆分为以下文档：

1. **数据设计文档**
   - DeepMIMO 数据格式；
   - CSI-Bench 子集选择；
   - 统一中间数据格式；
   - 时间戳、重采样、归一化和滑窗规则。

2. **模型设计文档**
   - GRU/LSTM baseline；
   - MAML 内外循环；
   - support/query episode 采样；
   - checkpoint 与配置管理。

3. **评估设计文档**
   - 预测误差指标；
   - 跨环境实验协议；
   - few-shot adaptation gain；
   - 可选物理层 proxy 指标。

4. **实现计划文档**
   - 模块划分；
   - 文件结构；
   - 开发顺序；
   - 每一步的验证方式；
   - 最小可运行闭环。

## 10. 验收标准

项目第一版完成时，应能回答以下问题：

1. 在相干时间内，Persistence 是否已经足够强，从而说明复杂模型没有必要？
2. 当 `prediction_horizon_ms` 增加到 50-500 ms，Persistence 是否开始退化？
3. 在超过相干时间的动态预测任务上，MAML 是否比普通 GRU/LSTM 更适合少样本适配？
4. 在 CSI-Bench 未见过的环境 C 上，MAML 使用前 10-20 个 support 样本微调后，是否能降低后续 query 的预测误差？
5. MAML 的收益是否随 support 样本数量和 prediction horizon 变化而稳定存在？
6. 预测误差随 horizon 的变化趋势是否能通过图表和指标清晰展示？
7. 两条数据线是否共用同一套 CSI window、模型训练和评估接口？

只有上述闭环成立后，再考虑扩展物理层 MCS / EESM 细节。
