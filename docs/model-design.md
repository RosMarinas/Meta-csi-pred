# 模型设计文档

## 1. 目标

本文档定义项目第一版的模型层设计。模型层需要基于统一 CSI window 数据，实现普通时序预测 baseline 和 MAML few-shot predictor，用于验证跨环境 CSI 幅度预测能力。

模型层的核心目标是：

- 使用轻量 GRU/LSTM 完成未来 CSI 幅度预测；
- 提供普通监督训练 baseline；
- 提供普通 fine-tuning baseline；
- 提供 MAML 训练与 few-shot adaptation 流程；
- 与 DeepMIMO 和 CSI-Bench 共用同一套输入输出接口；
- 保持第一版实现足够小，避免引入不必要的模型复杂度。

本文档不定义数据解析、物理层 proxy 指标或最终绘图格式。这些内容分别由数据设计文档和评估设计文档负责。

## 2. 输入输出约定

模型输入来自数据层生成的 supervised windows。

```text
X: float tensor, shape = (B, history_window, num_subcarriers)
y: float tensor, shape = (B, num_subcarriers)
```

`history_window` 和 `prediction_horizon` 由物理时间参数派生：

```text
frame_interval_ms = 1000 / sampling_rate_hz
history_window = round(history_context_ms / frame_interval_ms)
prediction_horizon = round(prediction_horizon_ms / frame_interval_ms)
```

模型层不直接决定采样率和 horizon，但必须支持不同 `history_window` 和不同 `prediction_horizon_ms` 对应的数据集。报告和 checkpoint 中必须记录物理时间参数，避免只写“预测 1 帧后”。

模型输出：

```text
y_hat: float tensor, shape = (B, num_subcarriers)
```

约束：

- 输入只使用 CSI 幅度；
- 第一版不使用相位；
- 第一版不要求 DeepMIMO 和 CSI-Bench 共用同一个 checkpoint；
- 每条数据线可以有自己的 `num_subcarriers`，但模型接口保持一致；
- 每个 checkpoint 对应固定的 `history_context_ms` 和 `prediction_horizon_ms`，除非显式实现多 horizon 训练；
- 模型不直接接收 `environment_id`，避免把环境标签变成捷径特征。

## 3. 第一版模型选择

### 3.1 推荐主模型：GRU predictor

第一版主模型使用 GRU。GRU 比 LSTM 参数更少，实现更简单，足以完成 CSI 幅度短期预测闭环。

结构：

```text
Input (B, T, S)
  -> GRU(input_size=S, hidden_size=H, num_layers=L, batch_first=True)
  -> last hidden state (B, H)
  -> Linear(H, S)
  -> y_hat (B, S)
```

默认超参数：

```text
hidden_size = 64
num_layers = 1
dropout = 0.0
```

若 `num_layers > 1`，可启用 dropout。第一版默认不启用 dropout，先降低变量数量。

### 3.2 备选模型：LSTM predictor

LSTM 作为与 GRU 同接口的备选模型。只有在 GRU 结果明显不稳定，或需要报告 GRU/LSTM 对比时才实现。

结构与 GRU 一致：

```text
Input (B, T, S)
  -> LSTM(input_size=S, hidden_size=H, num_layers=L, batch_first=True)
  -> last hidden state (B, H)
  -> Linear(H, S)
  -> y_hat (B, S)
```

第一版不实现 Transformer。Transformer 可作为后续扩展，但不应阻塞 MAML 闭环。

## 4. 损失函数

训练主损失使用 MSE：

```text
loss = mean((y_hat - y) ** 2)
```

原因：

- 与 CSI 幅度回归目标直接对应；
- 易于和 NMSE、MAE 等评估指标配合；
- 对普通 supervised baseline 和 MAML 内外循环都一致。

第一版不引入复合损失、频域平滑损失或物理层损失。若后续需要，可在物理层 proxy 实验中单独讨论。

## 5. Baseline 设计

### 5.1 Persistence baseline

Persistence baseline 不训练模型，直接用输入窗口最后一个时刻作为预测：

```text
y_hat = X[:, -1, :]
```

该 baseline 用于衡量信道短期平稳性。对于相干时间内的短 horizon，Persistence 很强是预期现象，不应被简单视为模型失败；它说明该时间尺度下复杂模型可能没有必要。对于超过相干时间的动态 horizon，Persistence 若明显退化，才是学习模型和 MAML 的主要比较空间。

### 5.2 Supervised GRU baseline

普通监督 baseline 在 meta-train environments 上训练一个 GRU predictor。

训练数据：

```text
环境 A/B 的 train windows
```

测试方式：

```text
直接在环境 C query 上评估，不使用 C support 更新参数
```

该 baseline 衡量普通深度模型在跨环境迁移时的零样本泛化能力。

### 5.3 Supervised GRU + fine-tuning baseline

fine-tuning baseline 使用普通监督训练得到的初始化参数，然后在环境 C support 上做少量梯度更新。

流程：

```text
1. 在环境 A/B 上普通监督训练
2. 复制训练后的参数
3. 用环境 C support 微调 1-5 步
4. 在环境 C query 上评估
```

该 baseline 很重要，因为它回答：MAML 的收益是否超过普通预训练加微调。

默认 fine-tuning 设置：

```text
support_size = 10 或 20
inner_steps = 1 或 5
fine_tune_lr = 1e-3
```

## 6. MAML 设计

### 6.1 Task 定义

MAML task 来自数据设计文档：

```text
一个 task = 某个环境中的一个连续 CSI trace segment
```

meta-training tasks 只来自环境 A/B。环境 C 只用于最终 meta-test。

每个 task 内部包含：

```text
support windows
guard gap
query windows
```

训练时 support 和 query 可以 batch 采样，但必须保持来自同一个 task，且 query 不早于 support。

### 6.2 MAML 目标

MAML 学习一组初始化参数 `theta`，使模型经过少量 support 更新后，在同一 task 的 query 上损失较低。

单个 task 的内循环：

```text
theta_i' = theta - alpha * grad_theta L_support(theta)
```

外循环目标：

```text
min_theta sum_i L_query(theta_i')
```

其中：

- `alpha` 是内循环学习率；
- `theta_i'` 是 task-specific adapted parameters；
- 外循环只根据 query loss 更新原始 `theta`。

### 6.3 First-order MAML

第一版推荐使用 first-order MAML，暂不计算二阶梯度。

原因：

- 实现更简单；
- 显存和计算成本更低；
- 对课程项目的核心问题足够；
- 可以更快完成 DeepMIMO 和 CSI-Bench 双线闭环。

如果第一版结果不稳定，再考虑 full MAML 或 Reptile 风格近似。full MAML 不作为第一版必须目标。

### 6.4 Episode 采样

一个 meta-batch 包含多个 task：

```text
meta_batch_size = number of sampled tasks per outer update
```

每个 task 采样：

```text
support_batch: (K_support, history_window, num_subcarriers)
query_batch: (K_query, history_window, num_subcarriers)
```

默认参数：

```text
meta_batch_size = 4
K_support = 10 或 20
K_query = 32
inner_steps = 1
inner_lr = 1e-2
outer_lr = 1e-3
```

若数据量不足，可以先使用：

```text
meta_batch_size = 2
K_query = 16
```

参数选择原则是优先保证 episode 数量和训练稳定性，不追求大 batch。

### 6.5 内循环更新范围

第一版内循环更新全部模型参数。

可选简化策略：

- 只更新最后一层 Linear；
- 冻结 GRU，仅微调输出层。

上述策略可作为消融实验，但不是第一版主路径。主路径应先实现全参数 few-shot adaptation，避免把 MAML 目标弱化成线性头适配。

### 6.6 Meta-test 流程

环境 C meta-test 流程：

```text
1. 加载 MAML 训练得到的初始化参数 theta
2. 复制 theta
3. 使用环境 C support 做 inner_steps 次更新
4. 固定 adapted parameters
5. 在环境 C query 上评估
```

环境 C query 不参与微调，不参与早停，不参与调参。

默认测试设置：

```text
support_size in {10, 20}
inner_steps in {1, 5}
```

若时间允许，可追加：

```text
support_size in {5, 10, 20, 50}
```

## 7. 训练流程

### 7.1 普通 supervised 训练

普通训练流程：

```text
for epoch in range(num_epochs):
    for batch in train_loader:
        y_hat = model(X)
        loss = mse(y_hat, y)
        optimizer.zero_grad()
        loss.backward()
        clip gradients
        optimizer.step()
```

默认参数：

```text
optimizer = Adam
learning_rate = 1e-3
batch_size = 64
num_epochs = 50
gradient_clip_norm = 1.0
```

训练监控：

- train loss；
- validation loss，如果从环境 A/B 中预留 validation segment；
- best checkpoint based on validation loss。

若没有独立 validation segment，第一版可保存最后一个 checkpoint，但报告中需要说明。

### 7.2 MAML 训练

MAML 训练流程：

```text
for outer_step in range(num_outer_steps):
    sampled_tasks = sample_tasks(meta_batch_size)
    meta_loss = 0

    for task in sampled_tasks:
        fast_params = copy(theta)
        for step in range(inner_steps):
            support_loss = mse(model(X_support, fast_params), y_support)
            fast_params = gradient_update(fast_params, support_loss, inner_lr)

        query_loss = mse(model(X_query, fast_params), y_query)
        meta_loss += query_loss

    meta_loss = meta_loss / meta_batch_size
    outer_optimizer.zero_grad()
    meta_loss.backward()
    clip gradients
    outer_optimizer.step()
```

实现要求：

- inner update 不得直接污染原始 `theta`；
- 每个 task 必须有独立 `fast_params`；
- first-order MAML 可以 detach 二阶梯度；
- query loss 才用于 outer update；
- support/query 的数据来源和时间顺序由 sampler 保证。

默认参数：

```text
num_outer_steps = 2000
meta_batch_size = 4
inner_steps = 1
inner_lr = 1e-2
outer_lr = 1e-3
gradient_clip_norm = 1.0
```

若 CSI-Bench 训练较慢，先使用较小步数跑通闭环：

```text
num_outer_steps = 200
```

## 8. 配置管理

第一版需要显式配置以下内容：

```text
data:
  source
  manifest_path
  sampling_rate_hz
  history_context_ms
  prediction_horizon_ms
  history_window
  prediction_horizon
  num_subcarriers
  normalization

model:
  type: gru
  hidden_size
  num_layers
  dropout

training:
  seed
  batch_size
  learning_rate
  num_epochs
  gradient_clip_norm

maml:
  meta_batch_size
  support_size
  query_size
  inner_steps
  inner_lr
  outer_lr
  first_order

evaluation:
  support_sizes
  inner_steps
  prediction_horizons_ms
```

配置文件格式可以使用 YAML 或 TOML。仓库当前使用 `pyproject.toml` 管理依赖，但实验配置建议使用独立配置文件，避免把训练参数写进项目元数据。

如果配置中同时给出物理时间参数和帧数参数，必须检查二者一致；推荐把物理时间作为用户配置，把帧数作为派生值保存。

## 9. Checkpoint 约定

checkpoint 至少保存：

```text
model_state_dict
optimizer_state_dict
config
normalization_stats_id 或路径
source
environment_split
step 或 epoch
metric_snapshot
history_context_ms
prediction_horizon_ms
sampling_rate_hz
```

普通 supervised checkpoint 和 MAML checkpoint 应分开命名：

```text
checkpoints/
  supervised/
  maml/
```

checkpoint 不应提交到 git。后续实现时应在 `.gitignore` 中排除。

## 10. 随机性与复现

训练脚本必须接收并记录随机种子。

需要固定：

- Python random seed；
- NumPy random seed；
- PyTorch random seed；
- data loader shuffle seed；
- episode sampler seed。

若使用 GPU，需记录 PyTorch、CUDA 和设备信息。第一版可以允许少量非确定性，但同一配置下结果趋势应稳定。

## 11. 实现边界

### 11.1 第一版必须实现

- Persistence baseline；
- GRU predictor；
- supervised training loop；
- supervised + fine-tuning baseline；
- first-order MAML training loop；
- environment C few-shot adaptation；
- 单 horizon 训练与评估；
- 多 `prediction_horizon_ms` 的重复实验入口；
- checkpoint 保存和加载；
- 随机种子记录；
- 训练日志输出。

### 11.2 第一版可选实现

- LSTM predictor；
- full MAML；
- Reptile；
- 只微调输出层的消融实验；
- 单模型同时预测多个 horizon；
- 多模型 ensemble。

### 11.3 第一版不实现

- Transformer；
- 复数神经网络；
- 相位预测；
- online continual learning；
- Minstrel 或 ACK/NACK 驱动模型；
- 物理层 BLER 反向传播损失。

## 12. 模型验收标准

模型层完成后，应能通过以下检查：

1. Persistence baseline 能在任意合法 window batch 上输出 `(B, S)`；
2. GRU predictor 能完成一次 forward、loss、backward；
3. supervised 训练能在小数据子集上使训练 loss 下降；
4. supervised checkpoint 能保存并重新加载，加载后输出 shape 一致；
5. fine-tuning baseline 能只使用环境 C support 更新参数，并在 C query 上评估；
6. MAML episode sampler 能提供同一 task 的 support/query batch；
7. MAML inner update 不污染原始 meta-parameters；
8. MAML 外循环能运行多个 step 且 meta-loss 为有限值；
9. meta-test 能用 support size 10 和 20 分别评估；
10. DeepMIMO 和 CSI-Bench 数据线能复用同一个模型训练入口。
