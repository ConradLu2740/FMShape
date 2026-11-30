"""FMShape 平台公共接口。

接口只约束数据契约，不绑定具体算法。ChannelBackend 负责产生逐帧路径
分解信道；PhaseOptimizer 负责从信道与任务上下文产生相位；SensingModel
负责从观测产生感知结果。卫星、室内和城市场景共用同一套类型。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Protocol, Sequence, Tuple, runtime_checkable

from .conventions import PhysicsConventions


@dataclass(frozen=True)
class CoreScenario:
    """标准化场景。

    frames 中每个元素是一帧几何与任务上下文。新 backend 应把位置统一为
    米、时间为秒、频率为赫兹；旧卫星帧的千米坐标先由适配器转换。
    """

    scenario_id: str
    seed: int
    frames: Tuple[Mapping[str, Any], ...]
    conventions: PhysicsConventions = field(default_factory=PhysicsConventions)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.scenario_id:
            raise ValueError("scenario_id 不能为空")
        if not self.frames:
            raise ValueError("frames 不能为空")


@dataclass(frozen=True)
class ChannelFrame:
    """标准化逐帧信道。

    paths 保存路径分解矩阵。卫星参考实现使用 H_BS_ROI、H_ROI_UE、
    H_BS_IRS、H_ROI_IRS、H_IRS_ROI、H_IRS_UE 六个键。室内后端可以增加
    CIR 键，但必须保持键名和形状在同一个 dataset 内一致。
    """

    scenario_id: str
    frame_index: int
    paths: Mapping[str, Any]
    scalars: Mapping[str, float]
    conventions: PhysicsConventions
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.frame_index < 0:
            raise ValueError("frame_index 不能为负数")
        if not self.paths:
            raise ValueError("paths 不能为空")

    def to_dict(self) -> Dict[str, Any]:
        """导出可序列化元数据；张量仍保留在 paths 中。"""
        return {
            "scenario_id": self.scenario_id,
            "frame_index": self.frame_index,
            "path_keys": sorted(self.paths),
            "scalars": dict(self.scalars),
            "conventions": self.conventions.to_dict(),
            "metadata": dict(self.metadata),
        }


@runtime_checkable
class ChannelBackend(Protocol):
    """信道后端协议。"""

    name: str

    def sample_frame(self, scenario: CoreScenario, frame_index: int) -> ChannelFrame:
        """返回一帧路径分解信道，不得在调用时修改 scenario。"""
        ...


@runtime_checkable
class PhaseOptimizer(Protocol):
    """RIS 相位优化器协议。"""

    name: str

    def optimize(self, frame: ChannelFrame, context: Mapping[str, Any]) -> Any:
        """返回相位弧度数组或张量；无 RIS 时返回空数组。"""
        ...


@runtime_checkable
class SensingModel(Protocol):
    """感知模型协议。"""

    name: str

    def infer(self, observation: Mapping[str, Any]) -> Mapping[str, Any]:
        """从观测产生感知结果，例如分类、定位、距离像或点云。"""
        ...


def sequence_frame(
    scenario: CoreScenario,
    backend: ChannelBackend,
) -> Sequence[ChannelFrame]:
    """按固定顺序采样整个场景，便于确定性数据集和验证脚本复用。"""
    return tuple(backend.sample_frame(scenario, i) for i in range(len(scenario.frames)))


__all__ = [
    "ChannelBackend",
    "ChannelFrame",
    "CoreScenario",
    "PhaseOptimizer",
    "SensingModel",
    "sequence_frame",
]
