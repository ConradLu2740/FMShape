"""ris_core 公共 API 与物理契约测试。"""

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from ris_core import (
    AmplitudeConvention,
    ChannelBackend,
    ChannelFrame,
    CoreScenario,
    DelayReference,
    FieldRegion,
    LinkDirection,
    PhaseConvention,
    PhysicsConventions,
    sequence_frame,
)


class _TinyBackend:
    name = "tiny"

    def sample_frame(self, scenario, frame_index):
        return ChannelFrame(
            scenario_id=scenario.scenario_id,
            frame_index=frame_index,
            paths={"H_BS_UE": np.ones((1, 1), dtype=np.complex64)},
            scalars={"delay_s": float(frame_index) * 1e-9},
            conventions=scenario.conventions,
        )


def test_default_conventions_match_legacy_satellite_reference():
    conv = PhysicsConventions()
    assert conv.link_direction is LinkDirection.UPLINK
    assert conv.phase is PhaseConvention.EXP_POSITIVE
    assert conv.amplitude is AmplitudeConvention.NORMALIZED_1_OVER_D
    assert conv.delay_reference is DelayReference.ABSOLUTE
    assert conv.field_region is FieldRegion.AUTO


def test_conventions_json_roundtrip():
    conv = PhysicsConventions(
        link_direction=LinkDirection.DOWNLINK,
        amplitude=AmplitudeConvention.FRIIS,
        field_region=FieldRegion.NEAR,
    )
    restored = PhysicsConventions.from_dict(conv.to_dict())
    assert restored == conv


@pytest.mark.parametrize(
    "updates",
    [
        {"length_unit": "km"},
        {"time_unit": "ms"},
        {"frequency_unit": "GHz"},
    ],
)
def test_conventions_reject_non_si_units(updates):
    with pytest.raises(ValueError):
        PhysicsConventions(**updates)


def test_scenario_requires_frames_and_id():
    with pytest.raises(ValueError):
        CoreScenario(scenario_id="", seed=1, frames=({"t": 0.0},))
    with pytest.raises(ValueError):
        CoreScenario(scenario_id="empty", seed=1, frames=())


def test_backend_protocol_and_sequence_are_deterministic():
    scenario = CoreScenario(scenario_id="toy", seed=7, frames=({"t": 0.0}, {"t": 1.0}))
    backend = _TinyBackend()
    assert isinstance(backend, ChannelBackend)
    first = sequence_frame(scenario, backend)
    second = sequence_frame(scenario, backend)
    assert len(first) == 2
    assert [f.frame_index for f in first] == [0, 1]
    assert [f.to_dict() for f in first] == [f.to_dict() for f in second]


def test_channel_frame_metadata_is_serializable():
    frame = ChannelFrame(
        scenario_id="toy",
        frame_index=0,
        paths={"H_BS_UE": np.ones((1, 1), dtype=np.complex64)},
        scalars={"delay_s": 0.0},
        conventions=PhysicsConventions(),
        metadata={"source": "unit-test"},
    )
    meta = frame.to_dict()
    assert meta["path_keys"] == ["H_BS_UE"]
    assert meta["conventions"]["schema_version"] == "0.1"
    assert meta["metadata"]["source"] == "unit-test"


def test_with_updates_returns_new_contract():
    base = PhysicsConventions()
    updated = base.with_updates(amplitude=AmplitudeConvention.FRIIS)
    assert updated is not base
    assert base.amplitude is AmplitudeConvention.NORMALIZED_1_OVER_D
    assert updated.amplitude is AmplitudeConvention.FRIIS
