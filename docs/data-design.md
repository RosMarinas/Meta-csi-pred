# 数据设计文档

## 1. 目标

本文档定义项目第一版的数据层设计。数据层需要同时支持 DeepMIMO 仿真 CSI 和 CSI-Bench 真实 Wi-Fi CSI，并向模型层暴露一致的时序预测样本。

数据层的核心目标是：

- 将不同来源的 CSI 转换为统一 trace 格式；
- 只使用 CSI 幅度作为第一版模型输入；
- 支持跨环境 meta-train / meta-test 划分；
- 支持按时间顺序构造 support/query；
- 避免滑窗重叠导致的 few-shot 评估泄漏；
- 为 GRU/LSTM baseline 和 MAML 共用同一套数据接口。

本文档不定义模型结构、MAML 优化细节或最终评估图表格式，这些内容分别放入模型设计文档和评估设计文档。

## 2. 数据源

### 2.1 DeepMIMO

DeepMIMO 用于构造可控仿真 trace。第一版不依赖复杂几何修改，而是优先从可获得的 DeepMIMO 信道结果中组织出连续 CSI 幅度序列。

DeepMIMO 适配器需要输出：

- `environment_id`：仿真环境或区域标识；
- `segment_id`：连续 trace 片段标识；
- `timestamp`：样本时间戳或等效离散时刻；
- `csi`：复数 CSI，若原始数据可用；
- `csi_amplitude`：CSI 幅度，作为模型输入。

若 DeepMIMO 无法直接提供真实时间连续轨迹，第一版允许用 UE 网格上的有序采样点构造等效 trace。轨迹速度、采样间隔和空间步长的物理解释应记录在数据配置中。

### 2.2 CSI-Bench

CSI-Bench 用于真实 Wi-Fi CSI trace 上的跨环境泛化验证。第一版只使用可控子集，不使用全量数据。

#### 2.2.1 数据集验证结果

对 Kaggle 公开数据集 version 11 的验证结果：

| CSI-Bench 子集 | 状态 | 说明 |
|---------------|------|------|
| **MotionSourceRecognition** | **已验证可用** | 10 环境、仅 HP 设备、100 Hz、58 子载波，含明确人体运动场景；作为动态预测主实验数据源 |
| **RawContinuousRecording** | **Kaggle 中存在** | 连续原始 CSI，适合验证自然连续 trace 和平稳/非平稳片段对照；作为辅助连续性数据源 |
| **FallDetection** | **已验证可用** | 6 环境含 HP 设备、100 Hz、5 GHz；作为辅助压力测试 |
| Multitask | 待探索 | 含 HAR / Proximity / UserID |
| Localization | 待探索 | 多设备混用 |
| BreathingDetection | **不推荐** | 30 Hz、准周期，与本项目目标不匹配 |

#### 2.2.2 MotionSourceRecognition（动态主实验）

MotionSourceRecognition 与本项目的动态场景预测主任务更一致。它虽然是 5 秒预切片数据，不如 RawContinuousRecording 自然连续，但具备明确的人体运动场景、统一设备、统一采样率和清晰环境标签，适合作为 `50-500 ms` horizon 下检验 Persistence 退化、GRU/fine-tuning/MAML 价值的第一真实数据源。

第一版使用时，motion label 只用于筛选、分层和诊断，不作为模型输入。

| 属性 | 值 |
|------|-----|
| 样本数 | 60,858 |
| 设备 | 仅 HP (NXP 88W8997) — 硬件完全统一 |
| 环境 | 10 个 (E11–E20) |
| 采样率 | 100 Hz |
| 子载波 | 58 (2×2 MIMO × 58 = 232 特征，可平均为 58) |
| 频段 | 5 GHz |
| 每个样本帧数 | 500 帧 (5 秒) |
| 人类活动样本 | 28,154 (Walking, Sneaking, Running, Intrusion 等) |

人类活动环境详情：

| 环境 | 人类样本数 | 用户数 | 主要活动 |
|------|-----------|--------|---------|
| E13 | 16,195 | 11 | Walking, Sneaking, Running |
| E19 | 2,634 | 1 | Human (自然活动) |
| E18 | 1,925 | 3 | Combined, Jogging, Sneaking |
| E16 | 1,922 | 5 | Walking, Fast_Walking, Sneaking |
| E17 | 1,919 | 6 | Intrusion, Walking, Sneaking |
| E14 | 1,717 | 5 | Walking, Sneaking, Running |
| E11 | 1,344 | 4 | Walking, Sneaking, Fast_Walking |
| E15 | 498 | 3 | Walking, Sneaking |

E12 和 E20 无人活动数据。

#### 2.2.3 RawContinuousRecording（辅助连续性实验）

RawContinuousRecording 的优势是原始、连续、自然，适合验证数据管线在长 trace 上是否成立，并作为平稳/自然背景对照。如果 inspect 后能筛出明显人员进入、走动、遮挡或 LoS/NLoS 切换片段，也可以纳入动态主实验；否则不应把它作为第一版证明 MAML 价值的主要数据源。

优势：

| 维度 | RawContinuousRecording | 任务子集（MotionSourceRecognition 等） |
|------|----------------------|--------------------------------------|
| 时间连续性 | 连续录制，可长达数分钟 | 预切割为 5 秒固定片段 |
| 任务构造 | 一段连续 trace 直接作为一个 MAML task | 每个 5 秒样本作为独立 task |
| 物理时间 | 完整的连续时间戳可用 | 需重建时间戳 |
| support/query 划分 | 自然按时间前后划分 | 需在 5 秒内划分 |
| 动态覆盖 | 完整记录全过程的信道变化 | 只覆盖事件周围 5 秒 |

目录结构（需在配置 Kaggle API key 后确认）：

```
RawContinuousRecording/
├── env_E01/
│   ├── user_U01/
│   │   ├── session_timestamp.h5
│   │   └── ...
│   ├── user_U02/
│   └── ...
├── env_E02/
├── ...
```

HDF5 内部 key 和 shape 需要在下载后通过 inspect 确认。若符合 CSI-Bench 常见约定，优先使用 `"CSI_amps"`，并预期 shape 可能为 `(T, F, 1)`；若实际字段不同，适配器必须显式记录字段映射，不得静默套用默认 key。

#### 2.2.4 FallDetection（辅助压力测试）

用于验证模型在突发动态事件（摔倒）下的预测能力。仅使用 HP 设备数据。

| 环境 | HP 样本数 |
|------|----------|
| E23 | 3,679 |
| E22 | 1,237 |
| E24 | 699 |
| E21 | 441 |
| E25 | 124 |
| E26 | 26 |

#### 2.2.5 数据源优先级

```
第一优先:  MotionSourceRecognition
           └─ 仅人类活动 × HP 设备 × 100 Hz × 58 subcarriers
           └─ 3 环境 × 每环境先取 50-100 个 5 秒样本

第二优先:  RawContinuousRecording
           └─ 若能筛出明显动态片段 → 纳入动态主实验
           └─ 否则作为连续性和平稳背景对照

第三优先:  FallDetection (辅助压力测试)
           └─ 可用于验证突发动态事件下的预测能力
```

#### 2.2.6 CSI-Bench 适配器输出

CSI-Bench 适配器需要输出：

- `environment_id`：室内环境标识；
- `session_id`：原始采集 session 或文件标识；
- `segment_id`：从 session 中切出的连续 trace 片段；
- `timestamp`：原始时间戳或重建后的等间隔时间戳；
- `csi`：复数 CSI，若原始数据可用；
- `csi_amplitude`：CSI 幅度，作为模型输入。

CSI-Bench 的实际文件组织、字段名和 CSI shape 需要在下载子集后验证。适配器不得假设所有文件都有完全一致的字段；第一版只要求选取字段完整、时间连续、子载波维度一致或容易统一的子集。

## 3. 统一中间格式

所有数据源统一转换为 `CsiTrace` 语义对象。实现时可使用 dataclass、字典或保存为 `.npz` / `.h5`，但字段语义必须一致。

```text
CsiTrace
  source: "deepmimo" | "csi_bench"
  environment_id: str
  session_id: str | None
  segment_id: str
  timestamps: float array, shape = (T,)
  csi_amplitude: float array, shape = (T, S)
  metadata: dict
```

字段约束：

- `T` 表示时间长度；
- `S` 表示子载波或子带数量；
- `timestamps` 必须单调递增；
- `csi_amplitude[t]` 必须对应 `timestamps[t]`；
- `csi_amplitude` 中不得包含 NaN 或 inf；
- 幅度值统一为线性幅度或 dB 幅度中的一种，第一版推荐线性幅度，并在归一化前保留原始数值。

`metadata` 至少应记录：

- 原始文件路径；
- 原始 CSI shape；
- 是否经过重采样；
- 是否经过子载波裁剪或 padding；
- 归一化参数来源；
- 采样率或等效采样间隔；
- DeepMIMO 轨迹构造方式，若适用。

## 4. 子集选择

### 4.1 跨环境划分

第一版使用 3 个环境：

```text
环境 A：meta-train
环境 B：meta-train
环境 C：held-out meta-test
```

环境 C 不得参与模型训练、归一化统计拟合或超参数选择。若需要调试代码，可以使用更小的调试环境或 synthetic trace，但不能把调试结果作为最终实验结论。

### 4.2 环境筛选标准

#### 硬性过滤条件

```text
✅ 采样率 = 100 Hz
✅ 频段 = 5 GHz
✅ 设备 = NXP 88W8997 (HP) 2×2 MIMO
✅ 子载波 = 58
✅ 每个环境含连续、多人、多样活动
✅ 3 个环境互不交集
```

#### CSI-Bench 子集选择优先级

1. 环境标签清晰；
2. trace 连续时间足够长（每个环境至少 500 帧 × 500-1000 样本）；
3. 时间戳可用或采样率明确；
4. CSI 子载波维度一致；
5. 缺失值、零幅度异常和极端跳变较少；
6. 文件体积适合本地快速迭代。

第一版建议每个环境先选择固定长度连续片段，而不是混合大量 session。这样能降低解析复杂度，并使 support/query 时间划分更清楚。

任务 B 的实际执行只使用一个很小的 CSI-Bench 子集。推荐先按以下规模验收数据管线：

```text
MotionSourceRecognition: 3 个环境 × 每环境 50-100 个 5 秒样本
RawContinuousRecording auxiliary: 3 个环境 × 每环境 1-3 个连续 session
```

只有在转换、窗口构造、horizon sweep 和泄漏检查都通过后，才扩大到每环境 500-1000 个样本。

### 4.3 推荐环境组合

#### 方案 A：MotionSourceRecognition 主实验

```
MotionSourceRecognition / 仅人类活动 / 仅 HP 设备：
  Meta-train A: E13 (16,195 样本, 11 用户, 活动多样)
  Meta-train B: E18 (1,925 样本, 3 用户, 活动分布不同)
  Meta-test  C: E16 (1,922 样本, 5 用户, 含 Walking / Fast_Walking / Sneaking)
```

该组合优先服务于动态场景预测主任务。若 E16 的活动类型不够接近目标叙事，可在 inspect 后将 held-out 环境替换为 E17（含 Intrusion / Walking / Sneaking），但环境 C 一旦确定，不应用 query 结果反复调参。

#### 方案 B：RawContinuousRecording 辅助连续性实验

```
RawContinuousRecording 中选择：
  Meta-train A: 一个动态或中等动态的连续环境
  Meta-train B: 另一个不同布局的连续环境
  Meta-test  C: 完全 held-out 连续环境
```

具体环境编号在下载后根据 session 长度、动态性指标和数据质量确定。若候选片段过于平稳，该线用于说明 Persistence 在自然平稳 trace 上的强势，而不是作为 MAML 主证据。

### 4.4 DeepMIMO 子集原则

DeepMIMO 子集选择优先级：

1. 能稳定生成或读取 CSI；
2. 能构造多个环境或区域变体；
3. 每个环境能切出多个连续 trace segment；
4. 子载波数量与模型输入约定一致，或容易裁剪到一致维度；
5. 轨迹构造规则可复现。

若 DeepMIMO 场景变体不足，允许用不同 UE 区域、轨迹方向、速度、噪声水平构造 domain shift，但必须在 `metadata` 中记录。

### 4.5 决策树

```text
配置 Kaggle API key
        │
        ▼
下载或放置 MotionSourceRecognition 小子集
        │
        ▼
仅保留人类活动、HP 设备、E13/E18/E16
        │
        ▼
inspect .h5 字段与 shape
        │
        ├── 字段清晰，质量可用 ──→ 每个 .h5 → 1 个 CsiTrace → horizon sweep
        │
        └── 动态不足或解析受阻 ──→ inspect RawContinuousRecording
                                     │
                                     ▼
                              筛选 3 环境连续 session
                                     │
                                     ▼
                              切分为 CsiTrace → 辅助连续性实验
```

## 5. 预处理规则

### 5.1 幅度提取

若原始 CSI 为复数：

```text
csi_amplitude = abs(csi)
```

第一版不使用相位。相位清洗、CFO/SFO 校正和复数网络不进入第一版范围。

### 5.2 MIMO 通道平均

CSI-Bench 中 HP 设备 (NXP 88W8997) 为 2×2 MIMO，单个时间点的 CSI 特征维度为 232 (4 通道 × 58 子载波)。适配器需将多通道平均为子载波维度：

```python
# csi shape: (T, 232, 1) → squeeze → (T, 232) → reshape (T, 4, 58) → mean → (T, 58)
csi = csi.squeeze(-1)                        # (T, 232)
csi = csi.reshape(T, -1, 58).mean(axis=1)    # (T, 58)
```

若 `csi.shape[1]` 不能被 58 整除（如非 HP 设备），在 metadata 中记录原始 shape 并跳过平均，保持原样输出。

### 5.3 时间戳检查与重建

每个 trace 需要检查：

- 时间戳是否单调递增；
- 是否存在重复时间戳；
- 相邻时间间隔的均值、标准差、最大值；
- 是否存在明显断点（> 50 ms 间隔视为断点）。

若数据源已提供固定采样率且时间戳缺失，可用采样率重建：

```text
timestamp[t] = t / sampling_rate
```

重建时间戳必须在 `metadata` 中标记。

对于 RawContinuousRecording：优先使用原始时间戳，仅在缺失时重建。
对于 MotionSourceRecognition 等任务子集：每个 5 秒样本重建时间戳 `t/100.0`，不跨样本拼接。

### 5.4 重采样

若时间间隔抖动较小，可保留原始采样点。若时间间隔明显不均匀，第一版使用线性插值对齐到固定时间网格。

重采样策略：

- 每个 trace segment 单独重采样；
- 不跨越大断点插值；
- 对每个子载波独立插值；
- 重采样后重新检查 NaN、inf 和长度。

若 trace 中存在大断点，应先切分成多个 segment，而不是跨断点插值。

### 5.5 异常过滤

过滤规则：

- 删除包含 NaN 或 inf 的时间点；
- 删除所有子载波幅度全为 0 的时间点；
- 对明显孤立的极端跳变做标记，第一版优先丢弃所在短片段；
- 过滤后若 segment 长度不足以构造窗口，则丢弃该 segment。

第一版不做复杂异常修复，优先选择干净子集。

### 5.6 子载波维度统一

模型输入需要固定 `num_subcarriers = S_model`。第一版推荐按以下优先级处理：

1. 优先选择同一数据源内子载波数一致的 trace；
2. 若 DeepMIMO 和 CSI-Bench 的 `S` 不同，分别训练数据源内模型，评估接口保持一致；
3. 若必须共用同一模型结构，使用中心裁剪或均匀下采样到固定 `S_model`；
4. padding 只作为最后选择，并且需要 mask 支持；第一版不推荐。

为了降低实现复杂度，第一版不强制 DeepMIMO 和 CSI-Bench 使用同一个 checkpoint。两条数据线共享数据接口、训练流程和评估逻辑即可。

### 5.7 归一化

归一化只能使用训练环境 A/B 的统计量。环境 C 的 support/query 不参与全局统计拟合。

推荐第一版使用按子载波 z-score：

```text
x_norm[:, s] = (x[:, s] - mean_train[s]) / (std_train[s] + eps)
```

约束：

- `mean_train` 和 `std_train` 只从 meta-train traces 计算；
- 同一组统计量用于 support 和 query；
- 预测结果评估时可以在归一化空间计算误差，也可以反归一化后计算，具体由评估设计文档确定；
- 统计量必须保存，保证训练和评估复现。

## 6. 滑窗样本构造

### 6.1 物理时间参数

第一版不再把 `history_window` 和 `prediction_horizon` 只当作抽象帧数。每个 trace 必须记录或推导采样率，并把窗口参数绑定到物理时间。

核心参数：

```text
sampling_rate_hz
frame_interval_ms = 1000 / sampling_rate_hz
history_context_ms
prediction_horizon_ms
history_window = round(history_context_ms / frame_interval_ms)
prediction_horizon = round(prediction_horizon_ms / frame_interval_ms)
stride = 1
```

报告和结果文件必须优先记录 `history_context_ms` 和 `prediction_horizon_ms`。`history_window` 和 `prediction_horizon` 是实现派生值。

推荐第一版参数：

```text
history_context_ms in {500, 1000}
prediction_horizon_ms in {10, 20, 50, 100, 200, 500}
```

其中：

- `10-20 ms` 用于相干时间内短期平滑预测 sanity check；
- `50-500 ms` 用于超过相干时间后的动态场景预测主实验；
- 具体边界需要结合数据源频段、采样率和人员移动速度解释。

对于 100 Hz CSI：

```text
frame_interval_ms = 10
history_context_ms = 500  -> history_window = 50
prediction_horizon_ms = 100 -> prediction_horizon = 10
```

对于 20 Hz CSI：

```text
frame_interval_ms = 50
history_context_ms = 500  -> history_window = 10
prediction_horizon_ms = 100 -> prediction_horizon = 2
```

如果换算后 `prediction_horizon < 1`，必须设为 1，并在 metadata 中记录该 horizon 实际只能达到一个采样间隔。

### 6.2 基本定义

给定换算后的帧数参数：

```text
history_window = round(history_context_ms / frame_interval_ms)
prediction_horizon = round(prediction_horizon_ms / frame_interval_ms)
```

对长度为 `T` 的 trace，窗口样本定义为：

```text
X[i] = csi_amplitude[i : i + history_window]
y[i] = csi_amplitude[i + history_window + prediction_horizon - 1]
```

shape：

```text
X: (num_windows, history_window, num_subcarriers)
y: (num_windows, num_subcarriers)
```

可构造窗口数量：

```text
num_windows = T - history_window - prediction_horizon + 1
```

若 `num_windows <= 0`，该 trace 不参与训练或评估。

### 6.3 窗口元数据

每个 window 需要保留：

- `source`
- `environment_id`
- `session_id`
- `segment_id`
- `window_start_index`
- `target_index`
- `window_start_time`
- `target_time`
- `sampling_rate_hz`
- `frame_interval_ms`
- `history_context_ms`
- `prediction_horizon_ms`
- `history_window`
- `prediction_horizon`

这些字段用于检查数据泄漏、复现实验 split 和绘制时间序列结果。

### 6.4 多 horizon 数据组织

同一个 trace 可以为多个 `prediction_horizon_ms` 生成多套 window。不同 horizon 的 window 必须在 manifest 或结果文件中显式区分，不能混在同一个无标识的数据集中。

推荐组织方式：

```text
window_set_id = source / environment_id / segment_id / history_context_ms / prediction_horizon_ms
```

多 horizon 实验要求：

- 每个 horizon 使用相同的环境 A/B/C 划分；
- 每个 horizon 独立构造 window；
- 每个 horizon 独立评估 Persistence、Supervised、Fine-tuned 和 MAML；
- 不同 horizon 的 query 长度可能不同，报告时必须记录 `num_query_windows`。

## 7. MAML episode 数据组织

### 7.1 Task 构造

一个 task 定义为某个环境中的一个连续 trace segment。

```text
task_id = source / environment_id / segment_id
```

task 必须满足：

- 来自单一环境；
- 来自单一连续 segment；
- 可构造足够数量的 windows；
- support 和 query 按时间顺序划分。

数据量估算（以 `history_window=50, prediction_horizon=50, stride=1` 为例）：

```
每个 500 帧样本 → (500 - 50 - 50 + 1) = 401 个监督窗口
每个环境 1000 个样本 → ~400K 个窗口
每个 task 内: support=10, guard=100, query≈291
```

### 7.2 Meta-training tasks

meta-training 只使用环境 A/B。

每个 task 内部划分：

```text
前段 windows：support
中间 guard gap：丢弃
后段 windows：query
```

训练时可以从 task 的 support/query 区间中随机采样 batch，但不能打破 support 早于 query 的时间顺序约束。

### 7.3 Meta-test task

环境 C 只用于 meta-test。

默认划分：

```text
前 10-20 个 windows：support
中间 history_window + prediction_horizon 个 windows：guard gap
后续 windows：query
```

不同 support size 的消融实验可以使用：

```text
support_size in {5, 10, 20, 50}
```

第一版至少需要支持 `support_size = 10` 和 `support_size = 20`。

## 8. 数据泄漏控制

必须避免以下泄漏：

- 环境 C 参与训练环境统计量计算；
- 环境 C query 参与微调；
- support/query 滑窗高度重叠；
- 同一原始连续 segment 同时以不同身份出现在 train 和 test；
- 用全量数据拟合归一化、PCA 或子载波选择规则；
- 根据环境 C query 结果反复挑选子集或调参。

guard gap 的最小值：

```text
guard_gap_windows >= history_window + prediction_horizon
```

若按原始时间点划分，gap 应至少覆盖一个完整输入窗口和预测步长。

在物理时间配置下，还应记录：

```text
guard_gap_ms = guard_gap_windows * frame_interval_ms
```

guard gap 的目的不是模拟真实等待时间，而是避免 support/query 滑窗重叠和目标泄漏。

## 9. 保存格式

第一版推荐保存预处理后的中间数据为 `.npz`，便于快速实现和调试。

每个 trace 文件包含：

```text
timestamps
csi_amplitude
metadata_json
```

训练 split 可以单独保存为一个 manifest：

```text
manifest.json
  traces:
    - trace_path
      source
      environment_id
      session_id
      segment_id
      split_role: meta_train | meta_test
      sampling_rate_hz
      available_horizons_ms
```

如果 CSI-Bench 子集文件较大，后续可以切换到 HDF5，但第一版不把 HDF5 作为强制要求。

## 10. 目录约定

建议数据目录结构：

```text
data/
  raw/
    deepmimo/
    csi_bench/
      motion/         # MotionSourceRecognition (动态主实验)
      rcr/            # RawContinuousRecording (连续性辅助)
      fall/           # FallDetection (辅助)
  processed/
    deepmimo/
    csi_bench/
  manifests/
    deepmimo_subset.json
    csi_bench_subset.json
```

`data/raw/` 和 `data/processed/` 不应提交大文件到 git。后续实现时需要在 `.gitignore` 中排除数据产物。

## 11. CSI-Bench 数据处理管线

### 11.1 CSI-Bench Adapter

通用 CSI-Bench HDF5 → CsiTrace 转换：

```python
def convert_csi_bench_to_trace(h5_path: str, env_id: str) -> CsiTrace:
    """
    通用 CSI-Bench HDF5 → CsiTrace 转换。

    HDF5 内部结构（在 Kaggle API key 配齐后确认）:
        key: "CSI_amps"  # 需由 inspect 结果确认
        shape: (T, C×K, 1) → 转为 (T, S) 其中 S 为子载波数
    """
    with h5py.File(h5_path, 'r') as f:
        csi_data = f['CSI_amps'][:]          # (T, features, 1)
        timestamps = None
        if 'timestamps' in f:
            timestamps = f['timestamps'][:]

    csi_data = csi_data.squeeze(-1)           # (T, features)
    T = csi_data.shape[0]

    # 若 features = 4×58 = 232, 平均 MIMO 通道
    if csi_data.shape[1] % 58 == 0:
        n_chan = csi_data.shape[1] // 58
        csi_amp = csi_data.reshape(T, n_chan, 58).mean(axis=1)
    else:
        csi_amp = csi_data

    # 若 HDF5 中存有原始时间戳，优先使用；否则按 100 Hz 重建
    if timestamps is None:
        timestamps = np.arange(T, dtype=float) / 100.0

    return CsiTrace(
        source='csi_bench',
        environment_id=env_id,
        session_id=...,       # 从文件名或 HDF5 attr 提取
        segment_id=...,       # 按需切分
        timestamps=timestamps,
        csi_amplitude=csi_amp.astype(np.float32),
        metadata={'h5_path': str(h5_path)},
    )
```

### 11.2 环境筛选

```python
def filter_csi_bench_traces(
    traces: list[CsiTrace],
    *,
    target_envs: set[str],
    min_trace_length: int = 500,          # 至少 5 秒
    max_gap_ms: float = 50.0,             # 最大允许采样间隔
) -> list[CsiTrace]:
    """
    根据环境 ID 和数据质量过滤 CSI-Bench trace。
    若存在大断点，在断点处切分并保留最长子段。
    """
    filtered = []
    for trace in traces:
        if trace.environment_id not in target_envs:
            continue
        if len(trace.timestamps) < min_trace_length:
            continue
        gaps = np.diff(trace.timestamps) * 1000
        if np.any(gaps > max_gap_ms):
            segments = split_at_gaps(trace, max_gap_ms)
            filtered.extend(segments)
            continue
        filtered.append(trace)
    return filtered
```

### 11.3 连续 trace 切分

若 RawContinuousRecording 中单个 .h5 文件包含超长录制（数分钟），需切分为多个 CsiTrace：

```python
CONTINUOUS_SESSION_TIMESTEPS = 500   # 按 500 帧切为一段
OVERLAP_TIMESTEPS = 0                # 不重叠
```

每个 CsiTrace 作为一个 MAML task。

### 11.4 与现有训练管线集成

适配后的 CsiTrace 直接接入现有数据管线：

```
csi_bench_adapter
  → CsiTrace
    → make_supervised_windows (src/data/windows.py)
      → train_supervised.py / train_maml.py
        → evaluate.py
```

不需要修改 windows.py、models、training 或 evaluation 模块。

配置文件需要与子集选择保持一致。若 CSI-Bench 第一版使用 HP 设备并将 2×2 MIMO 平均为 58 个子载波，则 `configs/csi_bench_subset.yaml` 中 `data.num_subcarriers` 应为 `58`。若使用 `history_context_ms = 500` 且最大 `prediction_horizon_ms = 500`，在 100 Hz 下最小 guard gap 为：

```text
history_window + prediction_horizon = 50 + 50 = 100
```

因此 CSI-Bench 配置应显式设置 `evaluation.guard_gap: 100`，避免回落到 synthetic 默认值。

## 12. 下载与实施

### 12.1 前置条件

- [ ] Kaggle API key 配置到 `~/.kaggle/kaggle.json`
- [ ] Kaggle dataset 版本确认

### 12.2 下载后确认项

配置 API key 后，按以下顺序执行：

1. **定位 MotionSourceRecognition 小子集** — 只保留人类活动、HP 设备、E13/E18/E16
2. **读取一个 .h5 文件** — 确认 HDF5 内部 key、shape、字段
3. **验证 CSI amplitude 字段** — 确认字段名、数值范围、是否含 NaN
4. **检查采样率与时间戳** — MotionSourceRecognition 可按 100 Hz 重建时间戳
5. **确认每环境样本数量** — 先取每环境 50-100 个样本跑通闭环

若 MotionSourceRecognition 解析失败或动态性不足，再切换到 RawContinuousRecording 做连续性辅助实验。

### 12.3 下载内容

**MotionSourceRecognition 主路径：**

```bash
# MotionSourceRecognition: 仅人类活动、HP 设备、3 环境
MotionSourceRecognition/sub_Human/*/env_E13/device_HP/*.h5
MotionSourceRecognition/sub_Human/*/env_E16/device_HP/*.h5
MotionSourceRecognition/sub_Human/*/env_E18/device_HP/*.h5
```

**RawContinuousRecording 辅助路径：**

```bash
# 依据确认后的目录结构下载 3 个环境的连续 session
# 具体路径在 directory listing 后确定
```

### 12.4 开放性决策

以下决策需在配置 API key 后完成：

1. **MotionSourceRecognition 字段映射** — CSI amplitude 的 key 和 shape 是否符合预期？
2. **三环境分配** — 默认 E13/E18 为 meta-train，E16 为 meta-test；是否因动态性筛选改用 E17？
3. **样本筛选规则** — motion label 是否限定为 Walking / Sneaking / Running / Intrusion 等人体动态类别？
4. **RawContinuousRecording 辅助线** — 是否能筛出明显动态片段，还是只作为平稳连续 trace 对照？
5. **时间戳策略** — MotionSourceRecognition 是否统一按 100 Hz 重建，RawContinuousRecording 是否优先使用原始 timestamps？

## 13. 数据验收标准

数据层完成后，应能通过以下检查：

1. 至少能加载一个 DeepMIMO 或仿真 trace，并生成 supervised windows；
2. 至少能加载 CSI-Bench 的 3 个环境子集，并生成 supervised windows；
3. 环境 A/B/C 的 split 可由 manifest 复现；
4. 环境 C 没有参与训练统计量计算；
5. support/query 之间存在 guard gap；
6. `sampling_rate_hz`、`history_context_ms`、`prediction_horizon_ms` 能正确换算为帧数；
7. 同一 trace 能生成多个 horizon 对应的 window set；
8. 每个 window 都能追踪回原始 trace、时间戳、target index 和 horizon；
9. 同一套 window 输出能被普通 GRU/LSTM 和 MAML episode sampler 使用。
