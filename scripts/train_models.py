from __future__ import annotations

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from credit_fraud_ml import get_model_hub


def main() -> None:
    hub = get_model_hub()
    output = ROOT / "reports"
    output.mkdir(exist_ok=True)
    metrics_path = output / "metrics.json"
    metrics_path.write_text(json.dumps(hub.overview(), indent=2), encoding="utf-8")
    print(f"Wrote {metrics_path}")


if __name__ == "__main__":
    main()
