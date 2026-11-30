"""公共物理契约。

所有新 backend 必须使用 SI 单位，并在 ChannelFrame 中显式声明链路方向、
相位符号、幅度口径、时延参考和场区。旧脚本继续保留原有数值口径，迁移时
通过适配器转换，不静默改变既有实验结果。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from enum import Enum
from typing import Any, Dict, Mapping

C_LIGHT_M_S = 299_792_458.0
STANDARD_SCHEMA_VERSION = "0.1"


class LinkDirection(str, Enum):
    """链路方向。UPLINK 表示 UE 发、BS 收。"""

    UPLINK = "uplink"
    DOWNLINK = "downlink"


class PhaseConvention(str, Enum):
    """RIS 阵元相位到复数因子的映射。"""

    EXP_POSITIVE = "exp(+j*phi)"
    EXP_NEGATIVE = "exp(-j*phi)"


class AmplitudeConvention(str, Enum):
    """幅度口径。NORMALIZED_1_OVER_D 保留旧卫星脚本的 sqrt(0.1)/d。"""

    NORMALIZED_1_OVER_D = "normalized_1_over_d"
    FRIIS = "friis"
    RELATIVE = "relative"


class DelayReference(str, Enum):
    """CIR 时延参考。ABSOLUTE 为绝对传播时延，RELATIVE 为参考路径差分时延。"""

    ABSOLUTE = "absolute"
    RELATIVE = "relative"


class FieldRegion(str, Enum):
    """场区判定。AUTO 由 backend 根据几何和载频计算并写入 metadata。"""

    FAR = "far"
    NEAR = "near"
    AUTO = "auto"


@dataclass(frozen=True)
class PhysicsConventions:
    """一次实验的物理口径契约。

    默认值与旧卫星参考实现一致：米、秒、赫兹、上行、exp(+j*phi)、
    normalized_1_over_d、绝对时延。室内 Sionna 适配器必须显式覆盖为
    Friis 口径，并在 metadata 中记录近场判定。
    """

    length_unit: str = "m"
    time_unit: str = "s"
    frequency_unit: str = "Hz"
    link_direction: LinkDirection = LinkDirection.UPLINK
    phase: PhaseConvention = PhaseConvention.EXP_POSITIVE
    amplitude: AmplitudeConvention = AmplitudeConvention.NORMALIZED_1_OVER_D
    delay_reference: DelayReference = DelayReference.ABSOLUTE
    field_region: FieldRegion = FieldRegion.AUTO
    schema_version: str = STANDARD_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.length_unit != "m":
            raise ValueError("ris_core 只接受米作为长度单位")
        if self.time_unit != "s":
            raise ValueError("ris_core 只接受秒作为时间单位")
        if self.frequency_unit != "Hz":
            raise ValueError("ris_core 只接受赫兹作为频率单位")
        if not isinstance(self.link_direction, LinkDirection):
            raise ValueError("link_direction 必须是 LinkDirection")
        if not isinstance(self.phase, PhaseConvention):
            raise ValueError("phase 必须是 PhaseConvention")
        if not isinstance(self.amplitude, AmplitudeConvention):
            raise ValueError("amplitude 必须是 AmplitudeConvention")
        if not isinstance(self.delay_reference, DelayReference):
            raise ValueError("delay_reference 必须是 DelayReference")
        if not isinstance(self.field_region, FieldRegion):
            raise ValueError("field_region 必须是 FieldRegion")

    def to_dict(self) -> Dict[str, Any]:
        """转成可写入 JSON 的字典。"""
        out = asdict(self)
        for key, value in tuple(out.items()):
            if isinstance(value, Enum):
                out[key] = value.value
        return out

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "PhysicsConventions":
        """从 JSON 字典恢复契约。"""
        data = dict(values)
        for key, enum_type in (
            ("link_direction", LinkDirection),
            ("phase", PhaseConvention),
            ("amplitude", AmplitudeConvention),
            ("delay_reference", DelayReference),
            ("field_region", FieldRegion),
        ):
            if key in data and not isinstance(data[key], enum_type):
                data[key] = enum_type(data[key])
        return cls(**data)

    def with_updates(self, **updates: Any) -> "PhysicsConventions":
        """返回覆盖指定字段后的新契约。"""
        return replace(self, **updates)
