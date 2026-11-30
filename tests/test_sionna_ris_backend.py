"""sionna-ris 室内后端测试。可选依赖缺失时跳过。"""

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

pytest.importorskip("sionna_ris")
pytest.importorskip("sionna.rt")

from ris_core.backends import SionnaRISBackend
from ris_core.optimizers import IndoorCoherentPhaseOptimizer, coherent_received_power
from ris_core.scenarios import IndoorScenario, PanelConfig, SphereConfig


@pytest.fixture(scope="module")
def indoor_frame():
    scenario = IndoorScenario(
        ap_positions_m=((-3.2, 2.6, 1.3),),
        target_positions_m=((2.8, -0.4, 0.8),),
        panels=(PanelConfig("ris-0", (1.8, 1.6, 2.3), layout=(2, 2, 0.1)),),
        spheres=(SphereConfig("occluder", (0.8, 0.1, 1.05), 1.0),),
        samples_per_src=5_000,
        max_depth=1,
        seed=7,
    )
    core = scenario.to_core_scenario()
    backend = SionnaRISBackend(scenario, max_paths=32)
    return backend.sample_frame(core, 0)


def test_indoor_frame_schema_and_conventions(indoor_frame):
    assert indoor_frame.paths["H_TX_RX"].shape == (1, 1)
    assert indoor_frame.paths["H_TX_RIS"].shape == (1, 4)
    assert indoor_frame.paths["H_RIS_RX"].shape == (4, 1)
    assert indoor_frame.paths["CIR_NON_RIS_A"].shape == (1, 1, 32)
    assert indoor_frame.conventions.amplitude.value == "friis"
    assert indoor_frame.conventions.field_region.value == "near"
    for value in indoor_frame.paths.values():
        assert np.isfinite(value).all()


def test_indoor_phase_optimizer_improves_power(indoor_frame):
    optimizer = IndoorCoherentPhaseOptimizer()
    phase = optimizer.optimize(indoor_frame, {"tx_index": 0, "rx_index": 0})
    power_zero = coherent_received_power(indoor_frame, np.zeros_like(phase))
    power_opt = coherent_received_power(indoor_frame, phase)
    assert power_opt > power_zero * 1.01
