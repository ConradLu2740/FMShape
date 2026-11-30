"""确定性数据集与运行清单测试。"""

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "source_code" / "isac_sat"))
sys.path.insert(0, str(_REPO / "source_code" / "legacy"))

import setup_sat as ss
from data_sat import SatROIDataset, SatScenarioChannels
from ris_core.datasets import sample_seed
from ris_core.manifest import capture_run_manifest


def _dataset(split="train", seed=123):
    frames = ss.SatISACScenario(tau=1).build_frames()
    channels = SatScenarioChannels(frames, irs_mode="sat", device="cpu")
    return SatROIDataset(
        n_samples=2,
        channels=channels,
        num_points=32,
        device="cpu",
        tau=1,
        deterministic=True,
        seed=seed,
        split=split,
    )


def _assert_sample_equal(a, b):
    assert len(a) == len(b)
    for left, right in zip(a, b):
        if isinstance(left, torch.Tensor):
            assert torch.equal(left, right)
        else:
            assert left == right


def test_deterministic_dataset_is_order_independent():
    ds = _dataset()
    first = ds[0]
    _ = ds[1]
    second = ds[0]
    _assert_sample_equal(first, second)


def test_deterministic_dataset_separates_train_and_test():
    train = _dataset(split="train")
    test = _dataset(split="test")
    assert not torch.equal(train[0][0], test[0][0])
    assert sample_seed(123, "train", 0) != sample_seed(123, "test", 0)


def test_seeded_rng_restores_global_state():
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    _ = _dataset()[0]
    assert random.getstate() == py_state
    current_np = np.random.get_state()
    assert current_np[0] == np_state[0]
    assert np.array_equal(current_np[1], np_state[1])
    assert current_np[2:] == np_state[2:]
    assert torch.equal(torch.random.get_rng_state(), torch_state)


def test_run_manifest_roundtrip(tmp_path):
    manifest = capture_run_manifest(
        seed=7,
        config={"epochs": 1, "modes": ["sat"], "deterministic": True},
        dataset={"name": "SatROIDataset", "train_samples": 2},
        repo_root=_REPO,
        metadata={"purpose": "unit-test"},
    )
    path = manifest.write(tmp_path / "run_manifest.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["seed"] == 7
    assert data["config"]["epochs"] == 1
    assert data["dataset"]["train_samples"] == 2
    assert data["environment"]["python"]
    assert data["git_commit"] != "unknown"
    assert data["schema_version"] == "0.1"
