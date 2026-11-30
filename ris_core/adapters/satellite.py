"""旧卫星帧与 ris_core 标准场景之间的适配器。"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ..api import ChannelFrame, CoreScenario
from ..conventions import C_LIGHT_M_S, PhysicsConventions
from ..geometry import ant_positions, make_roi_local, panel_positions


class SatelliteScenarioAdapter:
    """把 data_sat 的 ECEF 千米帧转换为 ris_core 的米制场景。"""

    def __init__(
        self,
        frames: Sequence[Mapping[str, Any]],
        irs_mode: str = "sat",
        roi_res: int = 16,
        voxel_size_m: float = 5.0,
        bs_ant: int = 4,
        ue_ant: int = 4,
        irs_elements: int = 16,
        carrier_hz: float = 30e9,
        seed: int = 42,
    ):
        if irs_mode not in {"none", "sat", "ground"}:
            raise ValueError("irs_mode 必须是 none、sat 或 ground")
        self.frames = frames
        self.irs_mode = irs_mode
        self.roi_res = roi_res
        self.voxel_size_m = voxel_size_m
        self.bs_ant = bs_ant
        self.ue_ant = ue_ant
        self.irs_elements = irs_elements
        self.carrier_hz = carrier_hz
        self.seed = seed
        self.roi_local_m = make_roi_local(roi_res, voxel_size_m)

    def _convert_frame(self, frame: Mapping[str, Any]) -> dict[str, Any]:
        target_km = np.asarray(frame["target_pos"], dtype=float)
        roi_m = target_km[None, :] * 1000.0 + self.roi_local_m
        bs_m = ant_positions(np.asarray(frame["sat_pos"]) * 1000.0, self.bs_ant)
        ue_m = ant_positions(np.asarray(frame["ground_pos"]) * 1000.0, self.ue_ant)

        ris_m = None
        ris_doppler_hz = 0.0
        if self.irs_mode == "sat":
            ris_m = panel_positions(
                np.asarray(frame["sat_ris_pos"]) * 1000.0,
                self.irs_elements,
                panel_m=10.0,
            )
            offset = np.asarray(frame["sat_ris_pos"]) - np.asarray(frame["sat_pos"])
            offset /= np.linalg.norm(offset) + 1e-12
            v_rel = float(np.dot(frame["sat_vel"], offset) * 1000.0)
            ris_doppler_hz = v_rel / (C_LIGHT_M_S / self.carrier_hz)
        elif self.irs_mode == "ground":
            ris_m = panel_positions(
                np.asarray(frame["ground_ris_pos"]) * 1000.0,
                self.irs_elements,
                panel_m=1.0,
            )

        return {
            "bs_pos_m": bs_m,
            "ue_pos_m": ue_m,
            "roi_pos_m": roi_m,
            "ris_pos_m": ris_m,
            "doppler_hz": float(frame.get("f_d_hz", 0.0)),
            "ris_doppler_hz": ris_doppler_hz,
            "distance_m": float(frame.get("dist_sat_target", 0.0)) * 1000.0,
            "target_ground_distance_m": float(frame.get("dist_target_ground", 0.0)) * 1000.0,
            "elevation_deg": float(frame.get("elevation_deg", 0.0)),
            "delay_s": float(frame.get("delay_s", 0.0)),
            "t_sec": float(frame.get("t_sec", 0.0)),
        }

    def build(self, scenario_id: str = "satellite-reference") -> CoreScenario:
        converted = tuple(self._convert_frame(frame) for frame in self.frames)
        return CoreScenario(
            scenario_id=scenario_id,
            seed=self.seed,
            frames=converted,
            conventions=PhysicsConventions(),
            metadata={
                "adapter": "satellite-legacy-km-to-si",
                "irs_mode": self.irs_mode,
                "roi_res": self.roi_res,
                "voxel_size_m": self.voxel_size_m,
                "carrier_hz": self.carrier_hz,
            },
        )


def channel_frame_to_legacy_dict(frame: ChannelFrame, device: str = "cpu") -> dict[str, Any]:
    """把标准 ChannelFrame 转回旧脚本使用的 torch 字典。"""
    import torch

    out: dict[str, Any] = {}
    for key, value in frame.paths.items():
        array = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
        out[key] = torch.as_tensor(array, dtype=torch.complex64, device=device)
    out.update(dict(frame.scalars))
    return out


__all__ = ["SatelliteScenarioAdapter", "channel_frame_to_legacy_dict"]
