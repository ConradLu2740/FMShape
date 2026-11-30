"""校验 benchmarks/v0.1/manifest.json 与仓库入口。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from ris_core import load_benchmark


def main():
    path = _REPO / "benchmarks" / "v0.1" / "manifest.json"
    spec = load_benchmark(path)
    errors = spec.validate(_REPO)
    result = {
        "status": "PASS" if not errors else "FAIL",
        "benchmark": spec.name,
        "schema_version": spec.schema_version,
        "scenario_count": len(spec.scenarios),
        "errors": errors,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
