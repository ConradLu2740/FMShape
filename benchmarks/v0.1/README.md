# FMShape Benchmark v0.1

v0.1 冻结两组参考场景、公共基线、评价指标和复现协议。后续方法应在这张表上比较，避免每个课题重新定义场景和指标。

## 场景

| 场景 | 信道后端 | 入口 | 主要检查 |
|---|---|---|---|
| `leo-reference` | `analytic-free-space` | `source_code/isac_sat/verify_sat.py` | 轨道、多普勒、自由空间幅度与相位 |
| `indoor-near-field` | `sionna-ris-indoor-rt` | `source_code/isac_sat/verify_sionna_ris_backend.py` | 路径张量、近场 Friis 口径、相位优化功率 |

## 公共基线

- 相位：随机相位、室内闭式对齐、坐标上升。
- 感知：2D-CFAR、MUSIC、DDPM、Flow Matching。
- 资源：固定分配、贪心、基于优化的分配。

## 指标

- 通信：BLER、BER、接收功率、可达速率。
- 感知：CD、F-Score、IoU、定位 RMSE、检测 F1。
- 优化：目标间隙、运行时间、可行性、相位重构次数。

## 复现协议

1. 所有样本启用 `deterministic=True`。
2. train/test 按场景 ID 和 seed 划分，同一几何的不同帧不得跨集合。
3. 每次训练写入 `run_manifest.json`。
4. 新方法至少与一个公共基线做配对比较。
5. 结果同时报告均值、置信区间和运行环境。

机器可读规格见 [`manifest.json`](manifest.json)。加载和校验：

```python
from ris_core import load_benchmark

spec = load_benchmark("benchmarks/v0.1/manifest.json")
errors = spec.validate(".")
assert not errors, errors
```
