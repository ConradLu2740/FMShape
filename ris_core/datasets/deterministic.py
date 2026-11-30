"""确定性数据集工具。"""

from __future__ import annotations

import hashlib
import random
from contextlib import contextmanager
from typing import Iterator

import numpy as np
import torch


def sample_seed(base_seed: int, split: str, index: int) -> int:
    """由基础 seed、数据划分和样本索引派生稳定 seed。

    使用 SHA-256 避免 train/test 在相同索引上生成同一个样本。
    """
    payload = f"{int(base_seed)}:{split}:{int(index)}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], byteorder="little", signed=False)


@contextmanager
def seeded_rng(seed: int) -> Iterator[None]:
    """临时固定 Python、NumPy、Torch RNG，退出后恢复全局状态。"""
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        random.seed(int(seed))
        np.random.seed(int(seed) % (2**32))
        torch.manual_seed(int(seed))
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


__all__ = ["sample_seed", "seeded_rng"]
