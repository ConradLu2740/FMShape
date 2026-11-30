"""FMShape 科研平台的公共类型与物理契约。"""

from .api import (
    ChannelBackend,
    ChannelFrame,
    CoreScenario,
    PhaseOptimizer,
    SensingModel,
    sequence_frame,
)
from .conventions import (
    C_LIGHT_M_S,
    STANDARD_SCHEMA_VERSION,
    AmplitudeConvention,
    DelayReference,
    FieldRegion,
    LinkDirection,
    PhaseConvention,
    PhysicsConventions,
)

__all__ = [
    "C_LIGHT_M_S",
    "STANDARD_SCHEMA_VERSION",
    "AmplitudeConvention",
    "ChannelBackend",
    "ChannelFrame",
    "CoreScenario",
    "DelayReference",
    "FieldRegion",
    "LinkDirection",
    "PhaseConvention",
    "PhaseOptimizer",
    "PhysicsConventions",
    "SensingModel",
    "sequence_frame",
]
