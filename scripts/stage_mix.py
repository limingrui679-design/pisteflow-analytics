"""Rebuild the empirical stage-mix replay from the published Elo model card."""

import json
from math import isclose
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def stage_mix(card: dict[str, Any]) -> dict[str, Any]:
    test = card["test"]
    stages = test["by_stage"]
    total = sum(row["bouts"] for row in stages.values())
    if total != card["test_bouts"]:
        raise ValueError("Stage counts must cover the full chronological holdout")
    for model in ("elo", "uninformative_baseline"):
        for metric in ("log_loss", "brier_score"):
            pooled = sum(row["bouts"] * row[model][metric] for row in stages.values()) / total
            if not isclose(pooled, test[model][metric], abs_tol=1e-10):
                raise ValueError(f"Stage-weighted {model} {metric} fails to reproduce the holdout")
    return {"stages": stages, "test_bouts": total}


if __name__ == "__main__":
    source = ROOT / "reports/model-cards/competition-elo.json"
    result = stage_mix(json.loads(source.read_text()))
    (ROOT / "docs/showcase/stage-mix.json").write_text(json.dumps(result, indent=2) + "\n")
