"""解析自由空间信道后端。

数值口径与旧 source_code/isac_sat/data_sat.py 一致：
H = sqrt(0.1) * exp(j*2*pi*d/λ) / d。位置输入为米，输出为 complex64。
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ..api import ChannelBackend, ChannelFrame, CoreScenario
from ..conventions import C_LIGHT_M_S, PhysicsConventions


def link_matrix(
    a_pos_m: np.ndarray,
    b_pos_m: np.ndarray,
    wavelength_m: float,
    b_gain: float = 1.0,
    a_gain: float = 1.0,
) -> np.ndarray:
    """返回 a→b 的复增益矩阵 [Na, Nb]。"""
    a = np.asarray(a_pos_m, dtype=float)
    b = np.asarray(b_pos_m, dtype=float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != 3 or b.shape[1] != 3:
        raise ValueError("位置数组形状必须为 [N, 3]")
    if wavelength_m <= 0:
        raise ValueError("wavelength_m 必须为正数")
    d_m = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    h = np.sqrt(0.1) * np.exp(1j * 2.0 * np.pi * d_m / wavelength_m)
    h = h / np.maximum(d_m, 1e-6)
    h = h * np.sqrt(b_gain) * np.sqrt(a_gain)
    return h.astype(np.complex64)


class AnalyticFreeSpaceBackend:
    """旧卫星链路的标准化解析后端。"""

    name = "analytic-free-space"

    def __init__(self, carrier_hz: float = 30e9, ris_gain: float = 100.0):
        if carrier_hz <= 0:
            raise ValueError("carrier_hz 必须为正数")
        if ris_gain < 0:
            raise ValueError("ris_gain 不能为负数")
        self.carrier_hz = float(carrier_hz)
        self.wavelength_m = C_LIGHT_M_S / self.carrier_hz
        self.ris_gain = float(ris_gain)

    def sample_frame(self, scenario: CoreScenario, frame_index: int) -> ChannelFrame:
        frame = scenario.frames[frame_index]
        bs = np.asarray(frame["bs_pos_m"], dtype=float)
        ue = np.asarray(frame["ue_pos_m"], dtype=float)
        roi = np.asarray(frame["roi_pos_m"], dtype=float)
        ris = frame.get("ris_pos_m")
        wl = self.wavelength_m

        paths: dict[str, Any] = {
            "H_BS_ROI": link_matrix(bs, roi, wl),
            "H_ROI_UE": link_matrix(roi, ue, wl),
        }
        if ris is not None:
            ris = np.asarray(ris, dtype=float)
            paths.update(
                {
                    "H_BS_IRS": link_matrix(bs, ris, wl, b_gain=self.ris_gain),
                    "H_ROI_IRS": link_matrix(roi, ris, wl, b_gain=self.ris_gain),
                    "H_IRS_ROI": link_matrix(ris, roi, wl, a_gain=self.ris_gain),
                    "H_IRS_UE": link_matrix(ris, ue, wl, a_gain=self.ris_gain),
                }
            )

        scalars = {
            "f_d_bs_roi": float(frame.get("doppler_hz", 0.0)),
            "f_d_bs_irs": float(frame.get("ris_doppler_hz", 0.0)),
            "d_sat_target": float(frame.get("distance_m", 0.0)) / 1000.0,
            "d_target_ground": float(frame.get("target_ground_distance_m", 0.0)) / 1000.0,
            "elevation_deg": float(frame.get("elevation_deg", 0.0)),
            "delay_s": float(frame.get("delay_s", 0.0)),
        }
        conventions = scenario.conventions
        if conventions.amplitude.value != "normalized_1_over_d":
            raise ValueError("AnalyticFreeSpaceBackend 只支持 normalized_1_over_d 幅度口径")
        return ChannelFrame(
            scenario_id=scenario.scenario_id,
            frame_index=frame_index,
            paths=paths,
            scalars=scalars,
            conventions=conventions,
            metadata={
                "backend": self.name,
                "carrier_hz": self.carrier_hz,
                "wavelength_m": wl,
                "ris_gain": self.ris_gain,
                "field_region": "far",
            },
        )


__all__ = ["AnalyticFreeSpaceBackend", "link_matrix"]
