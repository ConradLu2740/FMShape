"""平台几何工具。所有输入输出使用米。"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np


def make_roi_local(res: int, voxel_size_m: float) -> np.ndarray:
    """返回以 ROI 中心为原点的体素中心坐标 [res^3, 3]，单位米。"""
    if res <= 0 or voxel_size_m <= 0:
        raise ValueError("res 和 voxel_size_m 必须为正数")
    half = res * voxel_size_m / 2.0
    centers = (np.arange(res) + 0.5) * voxel_size_m - half
    gx, gy, gz = np.meshgrid(centers, centers, centers, indexing="ij")
    return np.vstack([gx.ravel(), gy.ravel(), gz.ravel()]).T.astype(np.float64)


def ant_positions(center_m: Sequence[float], n: int, offset_m: float = 0.5) -> np.ndarray:
    """围绕中心生成 n 个天线位置，保持旧卫星实现的排列方式。"""
    center = np.asarray(center_m, dtype=float)
    if center.shape != (3,):
        raise ValueError("center_m 必须是长度 3 的向量")
    if n <= 0 or offset_m < 0:
        raise ValueError("n 必须为正数，offset_m 不能为负数")
    offs = np.zeros((n, 3), dtype=float)
    for i in range(n):
        offs[i, 1] = (i % 2 - 0.5) * 2 * offset_m
        offs[i, 2] = (i // 2 - 0.5) * 2 * offset_m
    return center[None, :] + offs


def panel_positions(
    center_m: Sequence[float],
    n: int,
    panel_m: float,
    axis: Tuple[int, int] = (0, 1),
) -> np.ndarray:
    """生成方阵 RIS 元素位置 [n, 3]，单位米。

    panel_m 是阵元间距，不是面板总边长。非平方元素数直接报错，避免旧实现
    静默截断阵元导致相位与信道维度不一致。
    """
    side = math.isqrt(n)
    if side * side != n:
        raise ValueError(f"RIS 元素数必须为完全平方数，收到 {n}")
    center = np.asarray(center_m, dtype=float)
    if center.shape != (3,):
        raise ValueError("center_m 必须是长度 3 的向量")
    if panel_m <= 0:
        raise ValueError("panel_m 必须为正数")
    pos = []
    for i in range(side):
        for j in range(side):
            delta = np.zeros(3, dtype=float)
            delta[axis[0]] = (i - (side - 1) / 2.0) * panel_m
            delta[axis[1]] = (j - (side - 1) / 2.0) * panel_m
            pos.append(center + delta)
    return np.asarray(pos)


def fraunhofer_distance_m(aperture_m: float, wavelength_m: float) -> float:
    """方阵孔径的常用远场边界 2D^2/λ。"""
    if aperture_m <= 0 or wavelength_m <= 0:
        raise ValueError("aperture_m 和 wavelength_m 必须为正数")
    return 2.0 * aperture_m * aperture_m / wavelength_m
