"""机器可读的基准规格加载与校验。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Mapping, Tuple, Union


@dataclass(frozen=True)
class BenchmarkSpec:
    """v0.1 基准规格。"""

    schema_version: str
    name: str
    scenarios: Tuple[Mapping[str, Any], ...]
    splits: Mapping[str, Any]
    baselines: Mapping[str, Any]
    metrics: Mapping[str, Any]
    reproducibility: Mapping[str, Any]
    description: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "BenchmarkSpec":
        target = Path(path)
        data = json.loads(target.read_text(encoding="utf-8"))
        return cls(
            schema_version=str(data["schema_version"]),
            name=str(data["name"]),
            scenarios=tuple(data["scenarios"]),
            splits=dict(data["splits"]),
            baselines=dict(data["baselines"]),
            metrics=dict(data["metrics"]),
            reproducibility=dict(data["reproducibility"]),
            description=str(data.get("description", "")),
            metadata=dict(data.get("metadata", {})),
        )

    def validate(self, repo_root: Union[str, Path]) -> List[str]:
        """返回问题列表；空列表表示基准可运行。"""
        root = Path(repo_root)
        errors: List[str] = []
        if self.schema_version != "0.1":
            errors.append(f"schema_version 应为 0.1，收到 {self.schema_version}")
        if not self.scenarios:
            errors.append("scenarios 不能为空")
        seen = set()
        for scenario in self.scenarios:
            scenario_id = str(scenario.get("id", ""))
            if not scenario_id:
                errors.append("场景缺少 id")
                continue
            if scenario_id in seen:
                errors.append(f"场景 id 重复: {scenario_id}")
            seen.add(scenario_id)
            for key in ("backend", "entry", "seed", "required_metrics"):
                if key not in scenario:
                    errors.append(f"{scenario_id} 缺少 {key}")
            entry = root / str(scenario.get("entry", ""))
            if not entry.is_file():
                errors.append(f"{scenario_id} 入口不存在: {entry}")
        if not self.reproducibility.get("deterministic"):
            errors.append("基准必须启用 deterministic")
        if not self.reproducibility.get("manifest"):
            errors.append("基准必须写入 run manifest")
        return errors


def load_benchmark(path: Union[str, Path]) -> BenchmarkSpec:
    """加载基准规格。"""
    return BenchmarkSpec.load(path)


__all__ = ["BenchmarkSpec", "load_benchmark"]
