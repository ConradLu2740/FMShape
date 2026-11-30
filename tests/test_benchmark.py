"""v0.1 基准规格测试。"""

from pathlib import Path

from ris_core import load_benchmark

_REPO = Path(__file__).resolve().parents[1]


def test_benchmark_manifest_loads_and_validates():
    spec = load_benchmark(_REPO / "benchmarks" / "v0.1" / "manifest.json")
    assert spec.schema_version == "0.1"
    assert {s["id"] for s in spec.scenarios} == {"leo-reference", "indoor-near-field"}
    assert spec.validate(_REPO) == []


def test_benchmark_requires_deterministic_manifest():
    spec = load_benchmark(_REPO / "benchmarks" / "v0.1" / "manifest.json")
    broken = type(spec)(
        schema_version=spec.schema_version,
        name=spec.name,
        scenarios=spec.scenarios,
        splits=spec.splits,
        baselines=spec.baselines,
        metrics=spec.metrics,
        reproducibility={"deterministic": False, "manifest": ""},
    )
    errors = broken.validate(_REPO)
    assert any("deterministic" in error for error in errors)
    assert any("manifest" in error for error in errors)
