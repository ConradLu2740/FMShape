"""ChannelBackend 与旧卫星解析链路的一致性测试。"""

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "source_code" / "isac_sat"))
sys.path.insert(0, str(_REPO / "source_code" / "legacy"))

from ris_core import AmplitudeConvention, CoreScenario, PhysicsConventions
from ris_core.adapters import SatelliteScenarioAdapter
from ris_core.backends import AnalyticFreeSpaceBackend
from ris_core.geometry import fraunhofer_distance_m, panel_positions

import setup_sat as ss
from data_sat import SatScenarioChannels


def test_analytic_backend_matches_legacy_satellite_channels():
    frames = ss.SatISACScenario(tau=2).build_frames()
    legacy = SatScenarioChannels(frames, irs_mode="sat", roi_res=4, device="cpu")
    backend = AnalyticFreeSpaceBackend(carrier_hz=ss.FC_HZ)
    standard = SatScenarioChannels(
        frames,
        irs_mode="sat",
        roi_res=4,
        device="cpu",
        backend=backend,
    )

    assert standard.backend_name == "analytic-free-space"
    assert len(standard.channels_per_frame) == len(legacy.channels_per_frame)
    for old, new in zip(legacy.channels_per_frame, standard.channels_per_frame):
        assert old.keys() == new.keys()
        for key in old:
            if key.startswith("H_"):
                np.testing.assert_allclose(
                    old[key].numpy(), new[key].numpy(), rtol=2e-6, atol=1e-12
                )
            else:
                assert np.isclose(old[key], new[key], rtol=2e-6, atol=1e-12)


def test_satellite_adapter_converts_kilometers_to_meters():
    frames = ss.SatISACScenario(tau=1).build_frames()
    scenario = SatelliteScenarioAdapter(frames, irs_mode="sat", roi_res=4).build()
    frame = scenario.frames[0]
    assert frame["bs_pos_m"].shape == (4, 3)
    assert frame["roi_pos_m"].shape == (64, 3)
    assert frame["ris_pos_m"].shape == (16, 3)
    assert np.isclose(frame["distance_m"], frames[0]["dist_sat_target"] * 1000.0)
    assert scenario.conventions == PhysicsConventions()


def test_analytic_backend_rejects_wrong_amplitude_convention():
    scenario = CoreScenario(
        scenario_id="toy",
        seed=1,
        frames=(
            {
                "bs_pos_m": np.zeros((1, 3)),
                "ue_pos_m": np.ones((1, 3)),
                "roi_pos_m": np.ones((1, 3)),
            },
        ),
        conventions=PhysicsConventions().with_updates(
            amplitude=AmplitudeConvention.FRIIS
        ),
    )
    with pytest.raises(ValueError):
        AnalyticFreeSpaceBackend().sample_frame(scenario, 0)


def test_panel_positions_reject_non_square_element_count():
    with pytest.raises(ValueError):
        panel_positions([0.0, 0.0, 0.0], n=15, panel_m=0.1)


def test_fraunhofer_distance_for_one_meter_panel_at_30ghz():
    wl = 299_792_458.0 / 30e9
    assert np.isclose(fraunhofer_distance_m(1.0, wl), 2.0 / wl)
