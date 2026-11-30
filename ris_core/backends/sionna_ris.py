"""sionna-ris 室内 RT 信道后端。"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ..api import ChannelBackend, ChannelFrame, CoreScenario
from ..conventions import C_LIGHT_M_S
from ..scenarios import IndoorScenario


class SionnaRISBackend:
    """把室内几何、遮挡和非 RIS 多径输出为标准 ChannelFrame。

    RIS 两跳使用 sionna-ris 的逐阵元信道，并乘 sqrt(CAL) 分解到两条腿，
    因此 H_TX_RIS 与 H_RIS_RX 的乘积已经处于 Friis 幅度口径。非 RIS 路径
    使用 Sionna 的 module 约定，即 e^{+j2πfτ}，与 RIS 相位符号一致。
    """

    name = "sionna-ris-indoor-rt"

    def __init__(self, scenario: IndoorScenario, scene=None, max_paths: int = 64):
        if max_paths <= 0:
            raise ValueError("max_paths 必须为正数")
        try:
            from sionna_ris import PanelSpec, Sphere
            from sionna_ris.backend import SionnaRTBackend
        except ImportError as exc:
            raise RuntimeError(
                "SionnaRISBackend 需要 sionna-ris。请先安装该模块。"
            ) from exc

        self.scenario = scenario
        self.core_scenario = scenario.to_core_scenario()
        self.max_paths = int(max_paths)
        self.panels = [
            PanelSpec(
                center=np.asarray(panel.center_m, dtype=np.float64),
                normal=np.asarray(panel.normal, dtype=np.float64),
                layout=panel.layout,
            )
            for panel in scenario.panels
        ]
        self.spheres = [
            Sphere(center=sphere.center_m, radius=sphere.radius_m)
            for sphere in scenario.spheres
        ]
        self.scene = scene if scene is not None else scenario.build_sionna_scene()
        self._backend = SionnaRTBackend(scene=self.scene)
        self.wavelength_m = C_LIGHT_M_S / scenario.carrier_hz
        self.ris_calibration = (self.wavelength_m / (4.0 * np.pi)) ** 2
        self._ris_leg_scale = float(np.sqrt(self.ris_calibration))

    def _non_ris_cir(self, frame_index: int, n_ap: int, n_rx: int):
        a_pad = np.zeros((n_ap, n_rx, self.max_paths), dtype=np.complex64)
        tau_pad = np.zeros((n_ap, n_rx, self.max_paths), dtype=np.float64)
        mask_pad = np.zeros((n_ap, n_rx, self.max_paths), dtype=np.float32)
        h_total = np.zeros((n_ap, n_rx), dtype=np.complex64)
        counts = []
        for i in range(n_ap):
            for j in range(n_rx):
                paths = self._backend.non_ris_paths(
                    f"ap{i}",
                    f"rx{j}",
                    max_depth=self.scenario.max_depth,
                    samples_per_src=self.scenario.samples_per_src,
                    seed=self.scenario.seed + frame_index * 100 + i * 10 + j,
                    convention="module",
                )
                a = np.asarray(paths["a"], dtype=np.complex128).reshape(-1)
                tau = np.asarray(paths["tau"], dtype=np.float64).reshape(-1)
                keep = np.abs(a) > 1e-30
                a, tau = a[keep], tau[keep]
                order = np.argsort(tau)
                a, tau = a[order], tau[order]
                if len(a) > self.max_paths:
                    raise ValueError(
                        f"ap{i}->rx{j} 返回 {len(a)} 条路径，超过 max_paths={self.max_paths}"
                    )
                if len(a):
                    a_pad[i, j, : len(a)] = a.astype(np.complex64)
                    tau_pad[i, j, : len(a)] = tau
                    mask_pad[i, j, : len(a)] = 1.0
                    h_total[i, j] = np.sum(a)
                counts.append(int(len(a)))
        return a_pad, tau_pad, mask_pad, h_total, counts

    def sample_frame(self, scenario: CoreScenario, frame_index: int) -> ChannelFrame:
        frame = scenario.frames[frame_index]
        aps = np.asarray(frame["ap_pos_m"], dtype=np.float64)
        targets = np.asarray(frame["target_pos_m"], dtype=np.float64)
        if aps.ndim != 2 or targets.ndim != 2:
            raise ValueError("ap_pos_m 和 target_pos_m 必须为 [N,3]")

        tx_legs, rx_legs, ris_delays, ris_amps = [], [], [], []
        for panel in self.panels:
            channel = self._backend.per_element_channels(
                aps,
                targets,
                panel,
                self.wavelength_m,
                occluders=self.spheres,
            )
            delays, amps = channel.cir()
            tx_legs.append(channel.h_tx * self._ris_leg_scale)
            rx_legs.append(channel.h_rx * self._ris_leg_scale)
            ris_delays.append(delays)
            ris_amps.append(amps * self.ris_calibration)

        h_tx_ris = np.concatenate(tx_legs, axis=1).astype(np.complex64)
        h_ris_rx = np.concatenate(rx_legs, axis=0).astype(np.complex64)
        cir_ris_tau = np.concatenate(ris_delays, axis=-1).astype(np.float64)
        cir_ris_amp = np.concatenate(ris_amps, axis=-1).astype(np.complex64)
        a_nris, tau_nris, mask_nris, h_tx_rx, counts = self._non_ris_cir(
            frame_index, len(aps), len(targets)
        )

        paths = {
            "H_TX_RX": h_tx_rx,
            "H_TX_RIS": h_tx_ris,
            "H_RIS_RX": h_ris_rx,
            "CIR_RIS_TAU": cir_ris_tau,
            "CIR_RIS_AMP": cir_ris_amp,
            "CIR_NON_RIS_A": a_nris,
            "CIR_NON_RIS_TAU": tau_nris,
            "CIR_NON_RIS_MASK": mask_nris,
        }
        scalars = {
            "carrier_hz": float(self.scenario.carrier_hz),
            "wavelength_m": float(self.wavelength_m),
            "ris_calibration": float(self.ris_calibration),
        }
        return ChannelFrame(
            scenario_id=scenario.scenario_id,
            frame_index=frame_index,
            paths=paths,
            scalars=scalars,
            conventions=scenario.conventions,
            metadata={
                "backend": self.name,
                "panel_count": len(self.panels),
                "ris_elements": int(h_tx_ris.shape[1]),
                "non_ris_path_counts": counts,
                "max_paths": self.max_paths,
                "max_depth": self.scenario.max_depth,
                "samples_per_src": self.scenario.samples_per_src,
                "ris_leg_scale": self._ris_leg_scale,
                "field_region": "near",
            },
        )


__all__ = ["SionnaRISBackend"]
