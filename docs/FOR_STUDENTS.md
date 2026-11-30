# 给学生和研究者的平台指南

FMShape Platform 是面向 ISAC 与 6G 研究场景的标准化实验平台。它把场景、信道、RIS 相位、波形和感知模型拆成可替换模块。你只实现一个接口，就能在同一套物理契约、数据协议和验证体系下比较方法。

平台坚持三条原则：

1. **通用模块可复用。** 信道、相位优化、感知模型、数据划分和运行清单都有公共实现。
2. **接口可替换。** 新方法实现 `ChannelBackend`、`PhaseOptimizer` 或 `SensingModel` 就能接入。
3. **参考实现公开可读。** `ris_core/` 中的代码可以直接阅读、修改和扩展。没有隐藏 wrapper。

## 30 分钟上手路径

```bash
make setup
make platform-smoke
make platform-backend-smoke
make platform-repro-smoke
make smoke-sim
make verify
```

想跑室内真实 RT：

```bash
make verify-sionna-ris
```

想训练生成式感知模型：

```bash
python source_code/isac_sat/train_fm.py --modes sat --deterministic --manifest
```

公共接口说明见 [`PLATFORM_API.md`](PLATFORM_API.md)，基准规格见 [`benchmarks/v0.1/manifest.json`](../benchmarks/v0.1/manifest.json)。

## 模块地图

| 模块 | 作用 | 入口 |
|---|---|---|
| `CoreScenario` | 描述场景、帧序列和物理契约 | `ris_core/api.py` |
| `ChannelBackend` | 产生解析或真实 RT 信道 | `ris_core/backends/` |
| `PhaseOptimizer` | 从信道产生 RIS 相位表 | `ris_core/optimizers/` |
| `SensingModel` | 从观测产生分类、定位、距离像或点云 | `source_code/legacy/models.py` |
| `IndoorScenario` | 描述房间、AP、目标、面板和遮挡 | `ris_core/scenarios/indoor.py` |
| `RunManifest` | 记录配置、seed、git commit 和环境 | `ris_core/manifest.py` |
| `BenchmarkSpec` | 加载公共基准和基线 | `ris_core/benchmark.py` |

## 可以开发的方向

下面这些方向都可以在现有接口上扩展。每项都给出最小实验和评价指标。

### 1. 真实 Sionna RT 与数字孪生

**能做什么**：把房间、家具、墙体材料、人体遮挡和 AP 布局接入真实光线追踪。比较 LOS、镜面反射、漫散射和绕射对 ISAC 的影响。

**改哪里**：`ris_core/scenarios/indoor.py`、`ris_core/backends/sionna_ris.py`。

**最小实验**：同一房间分别使用吸波墙和混凝土墙，比较非 RIS 路径数、RIS 存活腿和接收功率。

**指标**：路径数、CIR 时延扩展、BLER、接收功率、RT 运行时间。

### 2. ISAC 感知

**能做什么**：做目标检测、定位、HRRP/ISAR 成像、微多普勒识别、点云或形状重建。

**改哪里**：`SensingModel`、`source_code/isac_sat/data_sat.py` 的 HRRP/ISAR 分支、`source_code/legacy/models.py`。

**最小实验**：用 `CIR_RIS_*` 和 `CIR_NON_RIS_*` 生成距离像，比较 2D-CFAR、MUSIC 和学习式检测器。

**指标**：检测 F1、定位 RMSE、CD、F-Score、IoU。

### 3. RIS 作用与相位优化

**能做什么**：研究连续相位、相位量化、校准误差、近场波束、多面板协同、级联 RIS 和 RIS-RIS 路径。

**改哪里**：`ris_core/optimizers/`、`ris_core/backends/sionna_ris.py`、`PhaseSchedule`。

**最小实验**：比较随机相位、闭式对齐、坐标上升和神经相位预测器。

**指标**：接收功率、目标间隙、BLER、相位重构次数、量化损失。

### 4. ISAC 网络资源协调

**能做什么**：联合分配功率、带宽、时间、AP 关联、RIS 相位表和感知任务，处理多用户干扰与公平性。

**改哪里**：新增 `ResourceAllocator` 接口，扩展 `IndoorScenario` 到多用户和多 AP。

**最小实验**：两个用户共享一个 RIS，比较固定分配、贪心和加权和速率优化。

**指标**：和速率、最差用户速率、BLER、公平性指数、迭代时间。

### 5. AP 分布与部署优化

**能做什么**：优化 AP 数量、位置、高度、天线方向和 RIS 面板位置，做覆盖、容量和部署成本联合设计。

**改哪里**：`IndoorScenario.ap_positions_m`、`PanelConfig`，新增部署优化器。

**最小实验**：在固定房间内随机采样 20 组 AP 布局，比较覆盖盲区、和速率与部署成本。

**指标**：覆盖率、覆盖率分位数、和速率、部署成本、Pareto 前沿。

### 6. 神经网络与生成式 AI

**能做什么**：用神经网络预测相位、信道、HRRP、点云或资源分配；复用 PointVAE、DDPM 和 Flow Matching。

**改哪里**：`SensingModel`、`PhaseOptimizer`、`source_code/legacy/models.py`、`fm_utils.py`。

**最小实验**：用 `ChannelFrame` 预测最优相位，或把 HRRP 条件模型换成 CNN/Transformer。

**指标**：相位误差、CD、F-Score、推理延迟、参数量。

### 7. 强化学习与智能优化

**能做什么**：把相位、功率、AP 关联和资源分配建模为序贯决策，使用 PPO、DQN、多智能体 RL、PSO、遗传算法或贝叶斯优化。

**改哪里**：新增 RL environment 和 optimizer，复用 `coherent_received_power` 作为奖励函数。

**最小实验**：单目标相位控制，比较随机、闭式、PPO 和 PSO。

**指标**：累计奖励、目标间隙、收敛速度、样本复杂度、可行性。

### 8. AI Agent 网络

**能做什么**：让 Agent 调用平台 API 完成场景配置、信道仿真、相位优化、指标评估和报告生成。多 Agent 可以分别负责 AP、RIS、用户和感知任务。

**改哪里**：在 `ris_core` 外增加工具封装层，把 `CoreScenario`、`ChannelBackend`、`PhaseOptimizer` 和 `BenchmarkSpec` 暴露为 Agent 工具。

**最小实验**：一个 Agent 根据自然语言需求选择场景、seed、后端和基线，并运行验证脚本。

**指标**：任务完成率、工具调用错误率、端到端运行时间、结果可复现性。

### 9. 未来 6G 与新型场景

**能做什么**：扩展星地一体化、亚 THz、室内外连续覆盖、移动用户、多 RIS、智能超表面辅助感知和通感一体化波形。

**改哪里**：新增 `CoreScenario` 和 `ChannelBackend` 实现，复用相位优化、感知模型和基准协议。

**最小实验**：把一个新场景接入 v0.1 基准，先跑物理验证，再比较公共基线。

**指标**：覆盖、速率、感知精度、多普勒鲁棒性、计算开销。

## 如何加入自己的方法

### 第一步：实现一个接口

新信道后端：

```python
class MyBackend:
    name = "my-backend"

    def sample_frame(self, scenario, frame_index):
        return ChannelFrame(
            scenario_id=scenario.scenario_id,
            frame_index=frame_index,
            paths={"H_TX_RX": my_channel},
            scalars={"carrier_hz": 30e9},
            conventions=scenario.conventions,
        )
```

新相位优化器：

```python
class MyOptimizer:
    name = "my-optimizer"

    def optimize(self, frame, context):
        return my_phase_solver(frame.paths, context)
```

### 第二步：加一条确定性测试

测试固定 seed、输出形状、有限值和参考实现一致性。目录：`tests/`。

### 第三步：加一条验证入口

脚本输出 JSON，包含 PASS/FAIL、关键指标和运行环境。目录：`source_code/isac_sat/`。

### 第四步：加入基准

在 `benchmarks/v0.1/manifest.json` 登记新后端、基线或指标。新方法至少和一个公共基线做配对比较。

## 复现清单

每次实验至少记录：

1. 场景 ID 和 seed。
2. 信道后端与物理契约。
3. train/test 划分。
4. 基线、超参数和计算预算。
5. `run_manifest.json`。
6. 均值、置信区间和运行环境。

平台接口是项目级开放接口，用于统一实验和复现。它不替代 3GPP 规范，也不声称是官方标准化接口。
