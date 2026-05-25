# 实现计划文档

## 1. 目标

本文档把顶层设计、数据设计、模型设计和评估设计拆成第一版可执行的实现步骤。第一版目标是打通最小完整闭环：

```text
CSI trace -> physical-time windows -> GRU baseline -> MAML -> 环境 C few-shot evaluation -> horizon sweep 结果表格/图
```

实现优先级：

1. 先用小数据和 synthetic trace 验证接口；
2. 先完成 `prediction_horizon_ms` 多 horizon sweep；
3. 再接入 DeepMIMO 或 DeepMIMO-like 仿真 trace；
4. 再接入 CSI-Bench 子集；
5. 最后补充可选 DeepMIMO 物理层 proxy。

第一版不追求复杂模型、大规模训练或完整链路级仿真。

## 2. 建议目录结构

建议新增源码目录：

```text
src/
  data/
    traces.py
    windows.py
    normalization.py
    synthetic.py
    deepmimo_adapter.py
    csi_bench_adapter.py
    manifests.py
  models/
    predictors.py
    baselines.py
    maml.py
  training/
    supervised.py
    finetune.py
    meta_train.py
    checkpoints.py
    seed.py
  evaluation/
    metrics.py
    protocols.py
    plots.py
    physical_proxy.py
  config/
    schema.py
  cli/
    prepare_data.py
    train_supervised.py
    train_maml.py
    evaluate.py
```

建议测试目录：

```text
tests/
  test_windows.py
  test_normalization.py
  test_metrics.py
  test_predictors.py
  test_maml_step.py
  test_protocols.py
```

建议配置目录：

```text
configs/
  synthetic_smoke.yaml
  deepmimo_smoke.yaml
  csi_bench_subset.yaml
```

后续可根据实际代码规模合并文件。第一版允许比上述结构更少，但不应把数据、模型、训练和评估全部塞进一个脚本。

## 3. 依赖策略

当前 `pyproject.toml` 已包含：

- `torch`
- `scipy`
- `h5py`
- `matplotlib`
- `deepmimo`
- `tqdm`

第一版优先使用已有依赖。

若需要新增依赖，建议只考虑：

- `pyyaml`：读取 YAML 配置；
- `pytest`：测试；

若不新增 `pyyaml`，也可以使用 TOML 或 Python 字典配置。新增依赖必须通过 `pyproject.toml`，并使用 `uv` 更新。

## 4. 开发阶段

### 阶段 0：项目骨架

目标：

- 建立 `src/`、`tests/`、`configs/`；
- 增加基础配置；
- 增加 `.gitignore` 中的数据、checkpoint、result 排除规则。

验收：

```text
uv run python -m compileall src
uv run pytest
```

若暂未添加 pytest，则至少运行：

```text
uv run python -m compileall src
```

### 阶段 1：数据核心接口

实现：

- `CsiTrace`；
- trace metadata；
- `.npz` 保存和读取；
- manifest 读取；
- 基础合法性检查。

关键文件：

```text
src/data/traces.py
src/data/manifests.py
```

验收：

- 能创建一个内存中的 `CsiTrace`；
- 能保存到 `.npz`；
- 能从 `.npz` 读回；
- 时间戳单调、shape、NaN/inf 检查能工作。

测试：

```text
uv run pytest tests/test_windows.py tests/test_normalization.py
```

如果测试拆分尚未完成，可先建立 `tests/test_data.py`。

### 阶段 2：滑窗与归一化

实现：

- supervised window 构造；
- window metadata；
- `sampling_rate_hz` / `history_context_ms` / `prediction_horizon_ms` 到帧数的换算；
- 按子载波 z-score 统计；
- 用训练环境 A/B 统计量变换 A/B/C；
- support/query guard gap 划分。

关键文件：

```text
src/data/windows.py
src/data/normalization.py
src/evaluation/protocols.py
```

验收：

- 对长度 `T` 的 trace，窗口数量等于 `T - history_window - prediction_horizon + 1`；
- 对 100 Hz 数据，`prediction_horizon_ms = 100` 能正确换算为 `prediction_horizon = 10`；
- `X[i]` 和 `y[i]` index 正确；
- 环境 C 不参与统计量拟合；
- support 和 query 之间存在 guard gap。

### 阶段 3：Synthetic smoke 数据

实现一个小型 synthetic trace 生成器，用于不依赖 DeepMIMO/CSI-Bench 时测试训练闭环。

建议生成：

```text
csi[t, s] = base_env_pattern[s] + temporal_component[t] + noise
```

环境 A/B/C 使用不同 `base_env_pattern` 或 temporal 参数，模拟跨环境差异。

Synthetic 数据需要包含两类模式：

- 短时间平滑模式：相邻帧高度相关，Persistence 应该很强；
- 中长期事件模式：在 50-500 ms 范围内出现趋势变化、遮挡式衰落或事件转折，用于测试学习模型是否能利用历史趋势。

关键文件：

```text
src/data/synthetic.py
configs/synthetic_smoke.yaml
```

验收：

- 能生成 A/B/C 三个环境；
- 每个环境能切出多个 segment；
- 能构造 MAML task；
- 能在 `prediction_horizon_ms in {10, 20, 50, 100, 200}` 上生成 window；
- 能在数秒到数十秒内跑完小规模训练。

Synthetic 数据只用于工程 smoke test，不作为最终科研结论。

### 阶段 4：模型和 baseline

实现：

- Persistence baseline；
- GRU predictor；
- MSE loss；
- supervised training loop；
- checkpoint 保存和加载。

关键文件：

```text
src/models/predictors.py
src/models/baselines.py
src/training/supervised.py
src/training/checkpoints.py
```

验收：

- Persistence 输出 shape 为 `(B, S)`；
- GRU forward 输出 shape 为 `(B, S)`；
- 小 synthetic 数据上 supervised train loss 下降；
- checkpoint 读回后输出 shape 一致。

### 阶段 5：Fine-tuning baseline

实现：

- 从 supervised checkpoint 复制模型；
- 使用环境 C support 微调；
- 在环境 C query 评估；
- 支持 `support_size = 10, 20`。

关键文件：

```text
src/training/finetune.py
src/evaluation/protocols.py
```

验收：

- 微调只使用环境 C support；
- query 不参与微调；
- 同一 query 上可比较 supervised zero-shot 与 fine-tuned。

### 阶段 6：MAML first-order 闭环

实现：

- episode sampler；
- first-order inner update；
- outer loop；
- MAML checkpoint；
- meta-test adaptation。

关键文件：

```text
src/models/maml.py
src/training/meta_train.py
src/training/finetune.py
```

验收：

- 每个 episode 的 support/query 来自同一 task；
- inner update 不污染原始 meta-parameters；
- meta-loss 是有限值；
- synthetic smoke 上 MAML 能跑完整训练和 meta-test；
- support size 10 和 20 均可评估。

### 阶段 7：评估指标与图表

实现：

- MSE；
- MAE；
- NMSE；
- Pearson；
- few-shot gain；
- horizon degradation curve；
- metrics JSON 保存；
- query 时间序列误差图；
- 主表格导出。

关键文件：

```text
src/evaluation/metrics.py
src/evaluation/plots.py
src/evaluation/protocols.py
```

验收：

- 四类方法输出统一 `metrics.json`；
- 至少生成主表格；
- 至少生成一张 `prediction_horizon_ms -> NMSE` 曲线；
- 至少生成一张 query 时间序列误差图；
- CSI-Bench 评估不依赖 ACK、Minstrel 或 Goodput。

### 阶段 7.5：物理时间 horizon 重构验收

在接入真实数据前，必须完成这一阶段。

实现：

- 配置支持 `sampling_rate_hz`；
- 配置支持 `history_context_ms`；
- 配置支持 `prediction_horizons_ms`；
- 自动派生 `history_window` 和 `prediction_horizon`；
- evaluation 按多个 horizon 循环训练或评估；
- 结果文件记录 horizon 的 ms 和 frame 两种表示。

验收：

- synthetic smoke 能分别跑短 horizon 和长 horizon；
- Persistence 在短 horizon 明显强于长 horizon，或至少能画出退化曲线；
- 结果表格包含 `prediction_horizon_ms`；
- 旧的单一 `prediction_horizon = 1` 不再是主实验默认。

### 阶段 8：DeepMIMO 适配

实现：

- DeepMIMO 数据读取或生成；
- 提取 CSI 幅度；
- 构造 environment/segment；
- 保存为统一 `CsiTrace`；
- 运行 supervised 和 MAML 闭环。

关键文件：

```text
src/data/deepmimo_adapter.py
configs/deepmimo_smoke.yaml
```

验收：

- 至少一个 DeepMIMO 或 DeepMIMO-like trace 能转换为 `CsiTrace`；
- 能生成 supervised windows；
- 能跑完 supervised、fine-tuning 和 MAML；
- 输出 DeepMIMO 主指标。

如果 DeepMIMO 场景数据下载或生成受阻，允许先用 synthetic trace 作为工程替代，并把 DeepMIMO 接入列为待解决问题。

### 阶段 9：CSI-Bench 子集适配

实现：

- 下载或放置 CSI-Bench 子集到 `data/raw/csi_bench/`；
- 编写字段探查脚本；
- 选择 3 个环境；
- 对候选片段计算动态性指标，避免只选平稳片段；
- 提取 CSI 幅度和时间戳；
- 保存为统一 `CsiTrace`；
- 运行同一套训练和评估。

关键文件：

```text
src/data/csi_bench_adapter.py
configs/csi_bench_subset.yaml
```

验收：

- 至少 3 个环境可加载；
- A/B/C split 由 manifest 固定；
- 环境 C 按时间前后切 support/query；
- 至少支持 `prediction_horizon_ms in {20, 100, 200}` 中的多个 horizon；
- 输出 CSI-Bench 主指标；
- 不依赖 ACK、Minstrel 或 Goodput。

### 阶段 10：可选 DeepMIMO 物理层 proxy

实现：

- 子带平均；
- 幅度到 SNR 简化映射；
- 固定 beta EESM；
- 简化 MCS-like threshold；
- proxy goodput。

关键文件：

```text
src/evaluation/physical_proxy.py
```

验收：

- 只在 DeepMIMO 线启用；
- 输出文件和图表明确标注 `proxy`；
- 不影响 CSI 主指标计算。

## 5. 推荐最小闭环顺序

实际开发时不要等所有数据源准备好再训练。推荐最小闭环：

```text
1. synthetic trace
2. windows + normalization + split
3. Persistence + GRU supervised
4. metrics
5. horizon sweep
6. fine-tuning
7. MAML
8. DeepMIMO
9. CSI-Bench
```

这样能尽早暴露接口问题和 MAML 实现问题。

## 6. 配置文件建议

### 6.1 synthetic smoke

```text
data:
  source: synthetic
  sampling_rate_hz: 100
  history_context_ms: 500
  prediction_horizons_ms: [10, 20, 50, 100, 200]
  num_subcarriers: 64
  environments: [A, B, C]

model:
  type: gru
  hidden_size: 64
  num_layers: 1
  dropout: 0.0

training:
  seed: 0
  batch_size: 64
  learning_rate: 1e-3
  num_epochs: 5
  gradient_clip_norm: 1.0

maml:
  meta_batch_size: 2
  support_size: 10
  query_size: 16
  inner_steps: 1
  inner_lr: 1e-2
  outer_lr: 1e-3
  num_outer_steps: 100
  first_order: true

evaluation:
  support_sizes: [10, 20]
  inner_steps: [1, 5]
  primary_horizons_ms: [20, 100, 200]
```

### 6.2 real data configs

DeepMIMO 和 CSI-Bench 配置应复用同样字段，只替换：

- `source`；
- `manifest_path`；
- `sampling_rate_hz` 或时间戳推导方式；
- `num_subcarriers`；
- 数据适配器参数。

## 7. CLI 约定

第一版建议提供以下命令入口：

```text
uv run python -m src.cli.prepare_data --config configs/synthetic_smoke.yaml
uv run python -m src.cli.train_supervised --config configs/synthetic_smoke.yaml
uv run python -m src.cli.train_maml --config configs/synthetic_smoke.yaml
uv run python -m src.cli.evaluate --config configs/synthetic_smoke.yaml
```

如果模块路径不适合 `python -m`，也可以改成脚本入口，但所有命令应在 README 或实现文档中固定。

## 8. 测试策略

第一版测试重点是防止 silent bug。

### 8.1 单元测试

必须覆盖：

- window index；
- physical time 到 frame 的换算；
- normalization 不使用环境 C；
- guard gap；
- metrics 数值；
- GRU forward shape；
- MAML inner update 不污染原参数。

### 8.2 Smoke 测试

必须覆盖：

- synthetic 数据准备；
- supervised 训练 1-2 epoch；
- MAML 训练少量 outer steps；
- evaluation 输出多个 horizon 的 metrics。

### 8.3 不要求的测试

第一版不要求：

- 大规模性能测试；
- GPU 专用测试；
- DeepMIMO 全量场景测试；
- CSI-Bench 全量数据测试。

## 9. 结果目录

建议输出：

```text
runs/
  <run_id>/
    config.yaml
    logs.txt
    checkpoints/
    metrics.json
    predictions.npz
    figures/
```

`runs/` 不提交 git。

## 10. Git 忽略规则

实现阶段需要确保以下路径不提交：

```text
data/raw/
data/processed/
runs/
checkpoints/
*.npz
*.h5
*.pt
*.pth
```

如果需要提交极小 synthetic fixture，应放在 `tests/fixtures/`，并明确体积很小。

## 11. 风险与处理

### 11.1 CSI-Bench 字段不确定

风险：

- 文件格式、字段名、CSI shape 与预期不同；
- 时间戳缺失或不稳定。

处理：

- 先写字段探查脚本；
- 只选字段完整的子集；
- 不把全量 CSI-Bench 接入作为第一版前置条件。

### 11.2 CSI-Bench 子集过于平稳

风险：

- 随机抽取的片段可能没有人员运动或遮挡事件；
- Persistence 在所有 horizon 上都很强；
- 学习模型没有展示空间。

处理：

- 对候选 trace 计算 rolling variance、自相关衰减、长期幅度变化量；
- 优先选择动态性较强的连续片段；
- 同时保留平稳片段作为 sanity check；
- 报告中明确区分平稳片段和动态片段。

### 11.3 DeepMIMO 连续轨迹不自然

风险：

- DeepMIMO 数据更像空间网格快照；
- 真实时间连续性需要人为构造。

处理：

- 在 metadata 中记录等效轨迹规则；
- 报告中说明 DeepMIMO 是可控仿真验证；
- 真实时间序列验证交给 CSI-Bench。

### 11.4 MAML 不优于普通 fine-tuning

风险：

- task 差异不足；
- support size 不合适；
- first-order MAML 不稳定；
- Persistence baseline 太强。

处理：

- 保留 supervised + fine-tuning 作为必要对照；
- 画 support size 消融；
- 检查 task 切分；
- 报告负结果，不强行调参制造优势。

### 11.5 训练时间过长

风险：

- CSI-Bench 子集仍然偏大；
- MAML 外循环慢。

处理：

- 先 synthetic smoke；
- 降低 `meta_batch_size` 和 `num_outer_steps`；
- 固定小子集；
- 第一版只做 support size 10 和 20。

## 12. 第一版完成定义

第一版实现完成应满足：

1. synthetic smoke 全流程可运行；
2. synthetic smoke 能完成多 `prediction_horizon_ms` sweep；
3. 至少一条真实或仿真数据线可运行 supervised、fine-tuning、MAML；
4. CSI-Bench 子集能转换为统一 trace，或明确记录阻塞原因；
5. 环境 C support/query 时间划分和 guard gap 已验证；
6. 四类方法能输出统一 metrics；
7. support size 10 和 20 能评估；
8. 至少生成主表格、horizon degradation curve 和一张误差曲线；
9. 所有数据、checkpoint、run 产物不进入 git。

## 13. Review 检查清单

进入实现前，建议 review 以下问题：

1. 是否接受第一版先用 synthetic smoke 验证工程闭环；
2. DeepMIMO 是否必须在第一版完整接入，还是可作为仿真 trace 接口先保留；
3. CSI-Bench 子集的下载、存放和选择规则是否明确；
4. 是否同意将 `prediction_horizon_ms` sweep 作为主实验；
5. 是否同意平稳片段用于证明 Persistence 足够强，动态片段用于检验模型价值；
6. 是否同意 first-order MAML 作为第一版主路径；
7. 是否同意 Transformer、相位预测、Minstrel、真实 Goodput 都不进入第一版；
8. 是否需要在实现前补充具体文件命名和 CLI 参数细节。
