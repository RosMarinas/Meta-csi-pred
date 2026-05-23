# 项目任务清单 (Task List)

> **数据源架构**：两条独立验证线——DeepMIMO 5G 仿真（理论验证）+ 公开 Wi-Fi CSI 数据集（真实数据验证）。两者的评估框架共用同一套代码。

---

## 阶段一：5G 仿真与 MAML 预测模型开发

### 1.1 DeepMIMO 场景搭建
- [ ] 选定 DeepMIMO 室内场景参数（建议 O1 场景，3.5GHz，带宽 100MHz，64 子载波，BS 1-1，UE 网格覆盖室内区域）
- [ ] 生成 3 个室内变体（场景 A/B 用于 MAML 预训练，场景 C 用于少样本微调测试），通过调整散射体/墙体位置区分
- [ ] 定义多条用户移动轨迹：静止（基线）、慢走（v ≈ 1 m/s）、快走（v ≈ 3 m/s），每条轨迹覆盖足够长的连续时隙
- [ ] 从 DeepMIMO 导出 CFR 复数矩阵，提取幅度谱并叠加 AWGN（默认 SNR = 20 dB）

### 1.2 时序数据集构建
- [ ] 将连续的 CFR 幅度谱组织为 `(history_window, num_subcarriers)` 的监督学习格式：
  - 输入：时刻 `t-N` 到 `t` 的 CSI 幅度（建议 N=10）
  - 标签：时刻 `t+1` 的 CSI 幅度（预测步长 = 1，对应 Δt）
- [ ] 数据集划分：场景 A/B 合并为 Meta-Training Set，场景 C 的 80% 轨迹为 Meta-Test Support Set（10-20 样本用于微调），20% 为 Meta-Test Query Set（评估泛化性能）

### 1.3 时序预测模型
- [ ] 实现轻量级 LSTM/GRU 预测器（输入 `(B, N, 64)` → 输出 `(B, 64)` 即未来幅度谱）
- [ ] 损失函数：MSE（预测幅度 vs 真实幅度）
- [ ] 注意：模型仅预测幅度，忽略相位（为后续 Wi-Fi 数据集迁移预留兼容性）

### 1.4 MAML 元学习
- [ ] **Task 定义**：每条移动轨迹为一个 task（同一场景不同轨迹 = 不同 task），MAML 学习跨轨迹的泛化初始权重
- [ ] **Episode 采样**：每个 episode 随机采样一个 task 的两个不相交子集（support set 用于内循环梯度更新，query set 用于外循环 meta-loss）
- [ ] **内循环**：support set 上 1-2 步梯度下降（学习率 α ≈ 0.01）
- [ ] **外循环**：query set 上计算 meta-loss 并反向传播更新 meta-参数（学习率 β ≈ 0.001）
- [ ] 预训练完成后，在场景 C 的 support set（10-20 样本）上微调 1-2 步，在 query set 上评估

---

## 阶段二：物理层规则结合与 5G 仿真评估

### 2.1 子带降维与 EESM 映射
- [ ] 子带分组：将 64 子载波按相干带宽分为若干子带（建议 8 子带 × 8 子载波/组），组内取平均幅度作为该子带特征
- [ ] 每个子带的预测幅度 → 子带 SNR：$\gamma_i = |\hat{H}_i|^2 \cdot \gamma_0$（$\gamma_0$ 为参考 SNR）
- [ ] **EESM β 校准**：对每个 MCS 在 AWGN 仿真中拟合 β 值，使 EESM 折算的等效 SNR 与 BLER 曲线匹配
- [ ] EESM 折算：$\gamma_{eff} = -\beta \cdot \ln\left(\frac{1}{K}\sum_{i=1}^{K} e^{-\gamma_i/\beta}\right)$

### 2.2 MCS 查表
- [ ] 建立 MCS 表：引用 5G NR CQI 表（3GPP 38.214），含 MCS index → 调制方式 + 码率 + 所需 SNR 门限（BLER < 10%）
- [ ] 查表逻辑：输入 $\gamma_{eff}$，从表中选出满足 BLER < 10% 的最高速率 MCS

### 2.3 评估基线（5G 仿真环境）
> 此处的评估器代码与阶段四共用同一个 `Evaluator` 框架。

- [ ] **Baseline 1 — Ideal（理论上限）**：直接使用真实未来 $t+\Delta t$ 的 CSI 幅度计算 EESM 并选 MCS
- [ ] **Baseline 2 — Reactive（传统反应式）**：使用当前 $t$ 时刻的 CSI 为 $t+\Delta t$ 选 MCS（暴露信道老化损失）
- [ ] **Baseline 3 — DL Proactive（纯深度学习，无元学习）**：在场景 A 上常规训练（无 MAML）的 LSTM，直接在场景 C 测试（不做微调），展示领域偏移导致的性能下降
- [ ] **Baseline 4 — MAML Proactive（本方案）**：MAML 预训练后在场景 C 用 10-20 样本微调

### 2.4 评估指标
- [ ] **Goodput（有效吞吐量）**：$\text{Goodput} = \text{选定 MCS 的数据速率} \times (1 - \text{BLER})$，仅在预测 SNR ≥ MCS 门限时计为成功传输
- [ ] **BLER（误块率）**：滑动窗口内（窗口 = 100 时隙）的传输失败比例
- [ ] **累计吞吐量曲线**：随时间推移的累积 Goodput 对比
- [ ] 在三个轨迹类型（静止/慢走/快走）下分别报告上述指标

---

## 阶段三：公开 Wi-Fi CSI 数据集适配

> 不再自建硬件采集。使用公开数据集替代，大幅降低工程复杂度并规避 2.4GHz 干扰问题。

### 3.1 数据集选型与获取
- [ ] **首选**：CSI-Bench（26 个室内环境，100Hz 采样率，35 用户，461+ 小时）
- [ ] **备选**：WiMANS（1000Hz，可下采样至 100Hz）或 EHUNAM（8 环境，30 子载波）
- [ ] 下载并验证数据集完整性（校验文件哈希、检查缺失值）

### 3.2 数据解析与预处理
- [ ] 编写数据集解析器，从原始格式（HDF5/npz/mat）提取：CSI 幅度矩阵、精确时间戳、每包 SNR/RSSI
- [ ] 检查时间戳均匀性：若已有固定采样率（如 CSI-Bench 的 100Hz），无需重采样；若有抖动，使用线性插值对齐至 100Hz 固定网格
- [ ] 过滤异常值（幅度为 0 的无效包、SNR 极端跳变的包）
- [ ] 按阶段一相同的 `(history_window, num_subcarriers)` 格式构建时序数据集
- [ ] 注意：Wi-Fi CSI 子载波数可能与 DeepMIMO 不同（CSI-Bench 通常在 30-114 之间），模型输入层需适配或统一 padding

### 3.3 场景划分
- [ ] 从数据集的多个环境中选取 3 个差异明显的室内环境（场景 A/B 预训练，场景 C 测试）
- [ ] 每个环境按轨迹/时间分段划分 train/support/query set（与阶段一划分策略一致）

---

## 阶段四：Trace-driven 评估与最终报告

> 评估器与阶段二共用 `Evaluator` 基类，仅数据源和 MCS 表不同。

### 4.1 统一评估框架
- [ ] 实现 `Evaluator` 类：接收（历史 CSI, 真实未来 SNR, 模型预测）→ EESM 折算 → 查表选 MCS → 判定成功/失败 → 累计 Goodput/BLER
- [ ] 该 Evaluator 同时用于阶段二的 5G 评估和阶段四的 Trace-driven 评估

### 4.2 Minstrel 基线（Wi-Fi 环境特有）
- [ ] 实现经典 Minstrel 速率控制算法：
  - EWMA 平滑因子 = 0.75
  - 最大重试次数 = 4，4 次连续失败触发降速
  - 探测帧比例 = 5%（每 20 次传输中随机选 1 次做 lookaround 探测）
  - 输入：历史每包 ACK/失败状态 → 输出：选定 MCS
- [ ] Minstrel 不依赖 SNR 预测，纯基于历史成功率统计——与 AI Proactive 形成方法论对照

### 4.3 Trace-driven 回放评估
- [ ] 按时间戳顺序逐包回放 CSI 测试序列
- [ ] 对比项：Minstrel（统计方法）vs MAML Proactive（预测方法）vs Reactive（使用 t 时刻 CSI）
- [ ] 输出：累计吞吐量随时间变化曲线、实时 BLER 曲线、各场景下的最终 Goodput 对比表

### 4.4 报告
- [ ] 整理 5G 仿真和 Wi-Fi Trace-driven 的双线实验结果
- [ ] 撰写最终项目报告与 PPT
