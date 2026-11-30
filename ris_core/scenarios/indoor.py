"""室内 RIS 场景与标准 CoreScenario 转换。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Sequence, Tuple

import numpy as np

from ..api import CoreScenario
from ..conventions import (
    C_LIGHT_M_S,
    AmplitudeConvention,
    FieldRegion,
    PhaseConvention,
    PhysicsConventions,
)


@dataclass(frozen=True)
class PanelConfig:
    """面板配置。layout 为 (nx, ny, spacing_m)。"""

    name: str
    center_m: Tuple[float, float, float]
    normal: Tuple[float, float, float] = (0.0, 1.0, 0.0)
    layout: Tuple[int, int, float] = (4, 4, 0.1)


@dataclass(frozen=True)
class SphereConfig:
    """球形遮挡物配置。"""

    name: str
    center_m: Tuple[float, float, float]
    radius_m: float


@dataclass(frozen=True)
class IndoorScenario:
    """室内 RIS-ISAC 场景。

    默认几何来自房间端到端链路脚本：8×8×3 m 房间、3 个 AP、1 个目标、
    2 块 4×4 面板和 1 个球遮挡。所有位置单位为米。
    """

    room_m: Tuple[float, float, float, float, float, float] = (-4, 4, -4, 4, 0, 3)
    ap_positions_m: Tuple[Tuple[float, float, float], ...] = (
        (-3.2, 2.6, 1.3),
        (-1.2, 3.6, 2.0),
        (-3.7, 0.6, 0.5),
    )
    target_positions_m: Tuple[Tuple[float, float, float], ...] = ((2.8, -0.4, 0.8),)
    panels: Tuple[PanelConfig, ...] = (
        PanelConfig("ris-0", (1.8, 1.6, 2.3)),
        PanelConfig("ris-1", (3.3, -2.4, 2.3)),
    )
    spheres: Tuple[SphereConfig, ...] = (SphereConfig("occluder", (0.8, 0.1, 1.05), 1.0),)
    wall_material: Dict[str, float] = field(
        default_factory=lambda: {"relative_permittivity": 1.0, "conductivity": 0.0}
    )
    carrier_hz: float = 30e9
    max_depth: int = 2
    samples_per_src: int = 1_000_000
    seed: int = 7
    scenario_id: str = "indoor-reference"

    @property
    def wavelength_m(self) -> float:
        return C_LIGHT_M_S / self.carrier_hz

    def to_core_scenario(self) -> CoreScenario:
        """转换为平台标准场景，当前输出一帧静态几何。"""
        conventions = PhysicsConventions(
            phase=PhaseConvention.EXP_POSITIVE,
            amplitude=AmplitudeConvention.FRIIS,
            field_region=FieldRegion.NEAR,
        )
        frame = {
            "ap_pos_m": np.asarray(self.ap_positions_m, dtype=np.float64),
            "target_pos_m": np.asarray(self.target_positions_m, dtype=np.float64),
            "panel_positions_m": tuple(
                np.asarray(panel.center_m, dtype=np.float64) for panel in self.panels
            ),
            "carrier_hz": self.carrier_hz,
            "wavelength_m": self.wavelength_m,
        }
        return CoreScenario(
            scenario_id=self.scenario_id,
            seed=self.seed,
            frames=(frame,),
            conventions=conventions,
            metadata={
                "scenario_type": "indoor",
                "room_m": self.room_m,
                "panel_count": len(self.panels),
                "sphere_count": len(self.spheres),
                "max_depth": self.max_depth,
                "samples_per_src": self.samples_per_src,
            },
        )

    def build_sionna_scene(self):
        """构建 Sionna RT 场景。依赖缺失时给出明确安装提示。"""
        try:
            import mitsuba as mi
            import sionna.rt as sionna_rt
            from sionna.rt import Receiver, Transmitter
            from sionna_ris import PanelSpec, Sphere
            from sionna_ris.scene import add_sphere_occluder, build_scene
        except ImportError as exc:
            raise RuntimeError(
                "室内 RT 后端需要 sionna、mitsuba 和 sionna-ris。"
                "请先安装 sionna-ris 的 sionna extra。"
            ) from exc

        try:
            mi.set_variant("cuda_ad_mono_polarized")
        except (RuntimeError, ImportError):
            mi.set_variant("llvm_ad_mono_polarized")

        panel_specs = [
            PanelSpec(
                center=np.asarray(panel.center_m, dtype=np.float64),
                normal=np.asarray(panel.normal, dtype=np.float64),
                layout=panel.layout,
            )
            for panel in self.panels
        ]
        scene = build_scene(panel_specs, self.carrier_hz)

        xmin, xmax, ymin, ymax, zmin, zmax = self.room_m
        thickness = 0.05
        boxes = [
            ("floor", [0, 0, zmin - thickness], [xmax - xmin, ymax - ymin, thickness]),
            ("ceiling", [0, 0, zmax + thickness], [xmax - xmin, ymax - ymin, thickness]),
            ("wall-xmin", [xmin - thickness, 0, (zmin + zmax) / 2],
             [thickness, ymax - ymin, zmax - zmin]),
            ("wall-xmax", [xmax + thickness, 0, (zmin + zmax) / 2],
             [thickness, ymax - ymin, zmax - zmin]),
            ("wall-ymin", [0, ymin - thickness, (zmin + zmax) / 2],
             [xmax - xmin, thickness, zmax - zmin]),
            ("wall-ymax", [0, ymax + thickness, (zmin + zmax) / 2],
             [xmax - xmin, thickness, zmax - zmin]),
        ]
        for name, center, scale in boxes:
            mesh = mi.load_dict(
                {
                    "type": "cube",
                    "to_world": mi.ScalarTransform4f.translate(center)
                    @ mi.ScalarTransform4f.scale(scale),
                }
            )
            scene.edit(
                add=sionna_rt.SceneObject(
                    mi_mesh=mesh,
                    name=name,
                    radio_material=sionna_rt.RadioMaterial(
                        f"{name}-mat", **self.wall_material
                    ),
                )
            )

        for sphere in self.spheres:
            add_sphere_occluder(
                scene,
                Sphere(center=sphere.center_m, radius=sphere.radius_m),
                name=sphere.name,
            )

        scene.tx_array = sionna_rt.PlanarArray(
            num_rows=1, num_cols=1, pattern="iso", polarization="V"
        )
        scene.rx_array = sionna_rt.PlanarArray(
            num_rows=1, num_cols=1, pattern="iso", polarization="V"
        )
        for i, position in enumerate(self.ap_positions_m):
            scene.add(
                Transmitter(
                    f"ap{i}",
                    position=[float(v) for v in position],
                    power_dbm=0,
                )
            )
        for i, position in enumerate(self.target_positions_m):
            scene.add(Receiver(f"rx{i}", position=[float(v) for v in position]))
        return scene


__all__ = ["IndoorScenario", "PanelConfig", "SphereConfig"]
