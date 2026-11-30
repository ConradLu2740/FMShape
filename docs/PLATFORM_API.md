# FMShape Platform API

FMShape Platform 是面向 ISAC 与 6G 研究场景的标准化实验平台。它把场景、信道、RIS 相位、波形和感知模型拆成可替换模块。研究者实现一个接口，就能在同一套物理契约、数据协议和验证体系下比较方法。

平台提供四类公共接口：

| 接口 | 责任 | 输入 | 输出 |
|---|---|---|---|
| `CoreScenario` | 描述场景与帧序列 | 场景 ID、seed、帧几何、物理契约 | 不可变场景对象 |
| `ChannelBackend` | 产生真实或合成信道 | `CoreScenario`、帧号 | `ChannelFrame` |
| `PhaseOptimizer` | 产生 RIS 相位表 | `ChannelFrame`、任务上下文 | 相位弧度 |
| `SensingModel` | 产生感知结果 | 观测、条件、模型上下文 | 分类、定位、距离像或点云 |

所有接口使用 SI 单位：米、秒、赫兹。链路方向、相位符号、幅度口径、时延参考和场区都写入 `PhysicsConventions`。旧卫星脚本的数值口径保持不变，新后端通过适配器显式转换。

## 最小后端示例

```python
from ris_core import ChannelFrame, CoreScenario, PhysicsConventions

class MyBackend:
    name = "my-channel"

    def sample_frame(self, scenario: CoreScenario, frame_index: int) -> ChannelFrame:
        frame = scenario.frames[frame_index]
        return ChannelFrame(
            scenario_id=scenario.scenario_id,
            frame_index=frame_index,
            paths={"H_BS_UE": frame["H_BS_UE"]},
            scalars={"delay_s": frame["delay_s"]},
            conventions=scenario.conventions,
            metadata={"backend": self.name},
        )
```

## 参考解析后端

`ris_core.backends.AnalyticFreeSpaceBackend` 是旧卫星链路的标准化实现。它输出六个路径矩阵，数值口径与 `data_sat.get_channel_mat` 一致。`SatelliteScenarioAdapter` 负责把旧 ECEF 千米帧转换为米制 `CoreScenario`。

```python
from ris_core.adapters import SatelliteScenarioAdapter
from ris_core.backends import AnalyticFreeSpaceBackend

scenario = SatelliteScenarioAdapter(
    legacy_frames,
    irs_mode="sat",
    roi_res=16,
    voxel_size_m=5.0,
    carrier_hz=30e9,
).build()
backend = AnalyticFreeSpaceBackend(carrier_hz=30e9)
frame = backend.sample_frame(scenario, 0)
```

`SatScenarioChannels(..., backend=backend)` 可以在旧训练脚本中直接启用标准后端。默认 `backend=None` 时保留旧路径，既有实验行为不变。

## 路径分解契约

卫星参考后端输出六个矩阵：

```text
H_BS_ROI    [BS, ROI]
H_ROI_UE    [ROI, UE]
H_BS_IRS    [BS, RIS]
H_ROI_IRS   [ROI, RIS]
H_IRS_ROI   [RIS, ROI]
H_IRS_UE    [RIS, UE]
```

`PhaseOptimizerSat` 从这些矩阵构造 `y(v) = d + M v`。因此外部后端必须保留路径分解，只提供一个固定相位下的端到端 `H_total` 无法继续优化 RIS 相位。

室内后端可以增加 CIR、多径路径和遮挡掩码。新增键必须在 dataset schema 中登记，数组形状和 dtype 在同一数据集内保持固定。

## 物理契约

默认契约与旧卫星参考实现一致：

```text
length_unit      m
time_unit        s
frequency_unit   Hz
link_direction   uplink
phase            exp(+j*phi)
amplitude        normalized_1_over_d
delay_reference  absolute
field_region     auto
```

室内 Sionna RT 后端使用 `friis` 幅度口径，并在 metadata 中记录近场判定。1 m RIS 在 30 GHz 的 Fraunhofer 距离约为 `2D²/λ ≈ 200 m`，房间内通常属于近场。

## 室内 Sionna RT 后端

`SionnaRISBackend` 把 `sionna-ris` 的逐阵元两跳信道、球/Mesh 遮挡和 Sionna PathSolver 多径合并为标准 `ChannelFrame`。所有输出采用 Friis 幅度口径和 `exp(+j*phi)` 相位约定，场区标记为 `near`。

```python
from ris_core.backends import SionnaRISBackend
from ris_core.scenarios import IndoorScenario

scenario = IndoorScenario(samples_per_src=20_000, max_depth=1)
core = scenario.to_core_scenario()
backend = SionnaRISBackend(scenario, max_paths=64)
frame = backend.sample_frame(core, 0)
```

室内后端输出：

```text
H_TX_RX          [AP, RX]       非 RIS 多径合成信道
H_TX_RIS         [AP, RIS]      TX→RIS 腿，已乘 sqrt(CAL)
H_RIS_RX         [RIS, RX]      RIS→RX 腿，已乘 sqrt(CAL)
CIR_RIS_TAU      [AP, RX, RIS]  RIS 两跳时延
CIR_RIS_AMP      [AP, RX, RIS]  RIS 两跳幅度，已乘 CAL
CIR_NON_RIS_A    [AP, RX, P]    非 RIS 多径幅度，零填充
CIR_NON_RIS_TAU  [AP, RX, P]    非 RIS 多径时延，零填充
CIR_NON_RIS_MASK [AP, RX, P]    有效路径掩码
```

`CAL=(λ/4π)²`。把 `sqrt(CAL)` 分配到两条 RIS 腿后，`H_TX_RIS` 与 `H_RIS_RX` 的乘积就是 Friis 口径的两跳信道。`IndoorCoherentPhaseOptimizer` 可直接消费该帧并输出相位表。

验证命令：

```bash
python source_code/isac_sat/verify_sionna_ris_backend.py --samples-per-src 20000 --max-depth 1
```

## 确定性数据与运行清单

`SatROIDataset` 默认保留旧行为。设置 `deterministic=True` 后，每个样本由 `seed + split + index` 派生独立随机种子。访问顺序不影响样本，train/test 也不会在相同索引上生成同一个目标。

```python
dataset = SatROIDataset(
    n_samples=64,
    channels=channels,
    deterministic=True,
    seed=42,
    split="train",
)
```

训练脚本支持：

```bash
python train_fm.py --deterministic --manifest
python train_sat.py --deterministic --manifest
```

`--manifest` 会在模型目录写入 `run_manifest.json`，记录 git commit、完整配置、数据划分、cond 维度、信道后端、Python/NumPy/Torch 版本和 CUDA 状态。

## 验证要求

每个新后端至少提供：

1. 一个确定性单帧样本。
2. 一条与解析参考实现的数值对拍。
3. 一个相位优化前后功率检查。
4. 一条数据集 schema 检查。
5. 一条 CI 冒烟测试。

平台接口是项目级开放接口，用于统一实验和复现。它不替代 3GPP 规范，也不声称是官方标准化接口。
