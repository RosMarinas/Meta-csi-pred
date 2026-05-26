# CSI-Bench Persistence-only Baseline

生成日期：2026-05-26

## 数据范围与选择策略

本报告基于以下两个产物：

- `data/processed/csi_bench_subset/manifest.json`
- `data/processed/csi_bench_subset/horizon_sweep.json`

数据来自 CSI-Bench 的 `MotionSourceRecognition`，选择策略为
`human_hp_candidates_ranked_by_dynamism_score`。本子集从 3 个 raw
environment 中各选 100 条 trace，共 300 条：

| Role | Split role | Raw environment | Trace count |
|---|---:|---:|---:|
| A | meta_train | E13 | 100 |
| B | meta_train | E18 | 100 |
| C | meta_test | E16 | 100 |

选择配置中 `per_environment_limit=100`，`max_candidates_per_environment=1000`。
每条 trace 均为 500 个 timestep、58 个 subcarrier。

## 数据质量核验

| Item | Value |
|---|---:|
| Total traces | 300 |
| Meta-train traces | 200 |
| Meta-test traces | 100 |
| Skipped traces | 0 |
| Traces with removed nonfinite or zero frames | 0 |
| Removed nonfinite frames | 0 |
| Removed zero frames | 0 |
| Removed frame fraction | 0.0 |

活动分布如下：

| Activity | Trace count |
|---|---:|
| Walking | 73 |
| Sneaking | 71 |
| Running | 59 |
| Combined | 32 |
| Jogging | 27 |
| Fast_Walking | 25 |
| Sneaking_With_Metronome | 7 |
| Intrusion | 6 |

## Dynamism 标签解释

`manifest.json` 中同时记录了 absolute `is_dynamic` 和 adaptive
`is_dynamic_adaptive`：

| Label | False | True |
|---|---:|---:|
| absolute `is_dynamic` | 299 | 1 |
| adaptive `is_dynamic_adaptive` | 150 | 150 |

absolute `is_dynamic` 对这批真实数据偏严格：300 条 trace 中只有 1 条被判为
dynamic，因此它更适合当作保守质量/动态性标记，而不适合直接拿来做均衡分层。
adaptive label 则按候选内的相对动态分数做分层，每个环境各 50 条 dynamic、50
条 non-dynamic，更适合后续分析中做相对难度或动态性分层。

## Persistence Horizon Sweep

方法为 persistence-only baseline。`history_window=50`，对应 500 ms 历史上下文；
held-out trace 数为 100。

| Horizon (ms) | Horizon (frames) | Guard gap windows | Query windows | MAE | NMSE | Pearson corr |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 1 | 51 | 37,900 | 0.0806 | 0.0148 | 0.9773 |
| 20 | 2 | 52 | 37,700 | 0.1431 | 0.0353 | 0.9452 |
| 50 | 5 | 55 | 37,100 | 0.3146 | 0.1179 | 0.8127 |
| 100 | 10 | 60 | 36,100 | 0.5200 | 0.2521 | 0.5964 |
| 200 | 20 | 70 | 34,100 | 0.8618 | 0.4999 | 0.1937 |
| 500 | 50 | 100 | 28,100 | 1.4065 | 0.9342 | -0.3709 |

## 初步结论

结果符合“horizon 越长 persistence 退化越明显”的预期。MAE 从 10 ms 的
0.0806 单调升至 500 ms 的 1.4065，NMSE 从 0.0148 单调升至 0.9342；
Pearson correlation 也从 0.9773 持续下降到 -0.3709。短 horizon 下 persistence
非常强，说明 CSI 序列局部连续性明显；长 horizon 下误差快速增大，说明该子集
仍然能提供非平凡预测难度。

需要注意的是，query windows 会随 horizon 增大而减少，原因是更长预测间隔和
guard gap 会压缩可用窗口数。因此跨 horizon 比较应主要看退化趋势，而不是把
窗口数完全视为相同样本量。

## 下一步建议

1. 在任务 2 中将学习模型与同一 held-out C 环境、同一 horizon 设置对齐比较。
2. 报告模型结果时同时给出 persistence baseline，避免只看绝对 MAE/NMSE。
3. 后续分层分析优先使用 adaptive dynamic label；absolute `is_dynamic` 可作为
   保守标记单独报告，但不宜作为主分层依据。
4. 若要比较 support size，应保持 C query window 不变，只改变 support prefix，
   避免把查询窗口变化误当成模型效果。

## 复现命令

```bash
uv run python - <<'PY'
import json
from pathlib import Path

for path in [
    Path("data/processed/csi_bench_subset/manifest.json"),
    Path("data/processed/csi_bench_subset/horizon_sweep.json"),
]:
    obj = json.loads(path.read_text())
    print(path, list(obj.keys()))
PY
```

```bash
uv run python - <<'PY'
import json
from collections import Counter
from pathlib import Path

manifest = json.loads(Path("data/processed/csi_bench_subset/manifest.json").read_text())
sweep = json.loads(Path("data/processed/csi_bench_subset/horizon_sweep.json").read_text())
traces = manifest["traces"]

print("total_traces", len(traces))
print("env_counts", Counter(t["environment_id"] for t in traces))
print("raw_env_map", manifest["selection"]["environment_role_map"])
print("activity_counts", Counter(t["activity"] for t in traces))
print("absolute_is_dynamic", Counter(t["dynamism"]["is_dynamic"] for t in traces))
print("adaptive_is_dynamic", Counter(t["dynamism"]["is_dynamic_adaptive"] for t in traces))
print("skipped_traces", len(manifest["skipped_traces"]))
print(
    "removed_nonfinite_or_zero_frames",
    sum(t["dynamism"]["removed_nonfinite_or_zero_frames"] for t in traces),
)

for horizon in sorted(sweep, key=lambda x: int(x)):
    row = sweep[horizon]
    print(
        horizon,
        row["prediction_horizon_frames"],
        row["mae"],
        row["nmse"],
        row["num_query_windows"],
    )
PY
```
