"""实验运行清单。"""

from __future__ import annotations

import json
import platform
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import numpy as np
import torch


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _git_commit(repo_root: Optional[Path] = None) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root) if repo_root else None,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


@dataclass(frozen=True)
class RunManifest:
    """一次实验的可复现元数据。"""

    run_id: str
    seed: int
    git_commit: str
    created_at: str
    config: Mapping[str, Any]
    dataset: Mapping[str, Any]
    environment: Mapping[str, Any]
    schema_version: str = "0.1"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(
            {
                "schema_version": self.schema_version,
                "run_id": self.run_id,
                "seed": self.seed,
                "git_commit": self.git_commit,
                "created_at": self.created_at,
                "config": self.config,
                "dataset": self.dataset,
                "environment": self.environment,
                "metadata": self.metadata,
            }
        )

    def write(self, path: Union[str, Path]) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return target


def capture_run_manifest(
    seed: int,
    config: Mapping[str, Any],
    dataset: Optional[Mapping[str, Any]] = None,
    run_id: Optional[str] = None,
    repo_root: Optional[Union[str, Path]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
) -> RunManifest:
    """采集当前 git、Python、NumPy 和 Torch 信息。"""
    now = datetime.now(timezone.utc)
    run_id = run_id or now.strftime("run-%Y%m%dT%H%M%SZ") + f"-seed{seed}"
    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    return RunManifest(
        run_id=run_id,
        seed=int(seed),
        git_commit=_git_commit(Path(repo_root) if repo_root else None),
        created_at=now.isoformat(),
        config=dict(config),
        dataset=dict(dataset or {}),
        environment=environment,
        metadata=dict(metadata or {}),
    )


__all__ = ["RunManifest", "capture_run_manifest"]
