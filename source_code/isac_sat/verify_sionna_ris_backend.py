"""sionna-ris 室内后端验证：路径张量、相位优化与 Friis 口径。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from ris_core.backends import SionnaRISBackend
from ris_core.optimizers import IndoorCoherentPhaseOptimizer, coherent_received_power
from ris_core.scenarios import IndoorScenario


def run_verification(samples_per_src: int = 20_000, max_depth: int = 1) -> dict:
    scenario = IndoorScenario(
        samples_per_src=samples_per_src,
        max_depth=max_depth,
        seed=7,
    )
    core = scenario.to_core_scenario()
    backend = SionnaRISBackend(scenario, max_paths=64)
    frame = backend.sample_frame(core, 0)

    expected_shapes = {
        "H_TX_RX": (3, 1),
        "H_TX_RIS": (3, 32),
        "H_RIS_RX": (32, 1),
        "CIR_RIS_TAU": (3, 1, 32),
        "CIR_RIS_AMP": (3, 1, 32),
        "CIR_NON_RIS_A": (3, 1, 64),
        "CIR_NON_RIS_TAU": (3, 1, 64),
        "CIR_NON_RIS_MASK": (3, 1, 64),
    }
    for key, shape in expected_shapes.items():
        if frame.paths[key].shape != shape:
            raise AssertionError(f"{key} 形状错误: {frame.paths[key].shape} != {shape}")
        if not np.isfinite(frame.paths[key]).all():
            raise AssertionError(f"{key} 含非有限值")

    optimizer = IndoorCoherentPhaseOptimizer()
    phase = optimizer.optimize(frame, {"tx_index": 0, "rx_index": 0})
    zero_phase = np.zeros_like(phase)
    power_zero = coherent_received_power(frame, zero_phase)
    power_opt = coherent_received_power(frame, phase)
    if power_opt <= power_zero * 1.01:
        raise AssertionError(
            f"相位优化未提升功率: zero={power_zero:.6e}, optimized={power_opt:.6e}"
        )

    return {
        "status": "PASS",
        "backend": backend.name,
        "carrier_hz": scenario.carrier_hz,
        "wavelength_m": scenario.wavelength_m,
        "field_region": frame.conventions.field_region.value,
        "amplitude_convention": frame.conventions.amplitude.value,
        "path_shapes": {key: list(value.shape) for key, value in frame.paths.items()},
        "non_ris_path_counts": frame.metadata["non_ris_path_counts"],
        "ris_elements": int(frame.paths["H_TX_RIS"].shape[1]),
        "power_zero": power_zero,
        "power_optimized": power_opt,
        "power_gain_db": float(10.0 * np.log10(power_opt / power_zero)),
    }


def main():
    parser = argparse.ArgumentParser(description="sionna-ris 室内后端验证")
    parser.add_argument("--samples-per-src", type=int, default=20_000)
    parser.add_argument("--max-depth", type=int, default=1)
    parser.add_argument("--out", default=str(Path(__file__).parent / "isac_demo" / "sionna_ris_backend.json"))
    args = parser.parse_args()

    result = run_verification(args.samples_per_src, args.max_depth)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"ALL PASS: {out}")


if __name__ == "__main__":
    main()
