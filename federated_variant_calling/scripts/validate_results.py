#!/usr/bin/env python3
import json, sys
from pathlib import Path
root = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs"); summary = root / "summary" / "experiment_summary.json"
required = [summary, root / "rounds" / "global_metrics.csv", root / "summary" / "comparison.csv"] + [root / "clients" / f"site_{i}_metrics.csv" for i in range(3)]
missing = [str(p) for p in required if not p.exists()]
if missing: raise SystemExit("Missing artifacts: " + ", ".join(missing))
if not json.loads(summary.read_text()).get("completed"): raise SystemExit("Experiment is not marked completed")
print(json.dumps(json.loads(summary.read_text()), indent=2))
