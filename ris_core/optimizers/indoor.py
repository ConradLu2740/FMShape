"""室内 RIS 的参考相位优化器。"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from ..api import ChannelFrame, PhaseOptimizer


class IndoorCoherentPhaseOptimizer:
    """单目标、恒模相位的闭式对齐。

    目标为 |d + Σ_i m_i v_i|²，其中 d 是非 RIS 直达/多径合成信道，
    m_i 是第 i 个 RIS 阵元的两跳系数。闭式解为 v_i = conj(d^H m_i)/|d^H m_i|。
    """

    name = "indoor-coherent-closed-form"

    def optimize(
        self,
        frame: ChannelFrame,
        context: Mapping[str, Any],
    ) -> np.ndarray:
        tx_index = int(context.get("tx_index", 0))
        rx_index = int(context.get("rx_index", 0))
        direct = np.asarray(frame.paths["H_TX_RX"])[tx_index, rx_index]
        h_tx = np.asarray(frame.paths["H_TX_RIS"])[tx_index]
        h_rx = np.asarray(frame.paths["H_RIS_RX"])[:, rx_index]
        coeff = h_tx * h_rx
        if len(coeff) == 0:
            return np.zeros(0, dtype=np.float32)
        alignment = np.conj(direct) * coeff
        phase = -np.angle(alignment)
        return phase.astype(np.float32)


def coherent_received_power(
    frame: ChannelFrame,
    phase: np.ndarray,
    tx_index: int = 0,
    rx_index: int = 0,
) -> float:
    """计算给定室内相位表的接收功率，便于验证和消融。"""
    direct = np.asarray(frame.paths["H_TX_RX"])[tx_index, rx_index]
    h_tx = np.asarray(frame.paths["H_TX_RIS"])[tx_index]
    h_rx = np.asarray(frame.paths["H_RIS_RX"])[:, rx_index]
    coeff = h_tx * h_rx
    received = direct + np.sum(coeff * np.exp(1j * np.asarray(phase)))
    return float(np.abs(received) ** 2)


__all__ = ["IndoorCoherentPhaseOptimizer", "coherent_received_power"]
