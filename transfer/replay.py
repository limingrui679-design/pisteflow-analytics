"""Calendar transfer using aggregate results only. Fixed US coefficient, daily batch updates."""

import csv
import hashlib
import json
import sys
from collections import defaultdict
from datetime import date
from math import exp
from pathlib import Path
from random import Random
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from validation.replay import rebuild, result  # noqa: E402

LOCK = [
    "81ed3b9b09c3a8fa82acf977d1a60129b9f15a9394eb79c627c4c85f08a5403c",
    "a2428386043435b948d627db008970e92fb1f902b3f0e99bd2e916b42238f49b",
]


def panel(source, digest, k, division):
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise ValueError("Input ledger changed")
    contests = defaultdict(list)
    unique = set()
    tied = 0
    with source.open() as f:
        for r in csv.DictReader(f):
            a, b = r["fencer_ID"], r["opp_ID"]
            key = (r["tournament_ID"], r["pool_ID"], *sorted((a, b)))
            assert a != b and key not in unique
            unique.add(key)
            va, vb = int(r["fencer_score"]), int(r["opp_score"])
            # The archive assigns a side even on equal scores. Never score an ambiguous result.
            if va == vb:
                tied += 1
                continue
            w, loser = (a, b) if va > vb else (b, a)
            assert r["winner_ID"] == w
            contests[date.fromisoformat(r["date"])].append(
                (("international", division, w), ("international", division, loser))
            )
    dates = sorted(contests)
    split = date(2019, 1, 1)
    days = [(d >= split, contests[d]) for d in dates]
    scored = rebuild(days, k)
    check = rebuild([(s, b[::-1]) for s, b in days], k)
    assert max(abs(x - y) for x, y in zip(result(scored), result(check), strict=True)) < 1e-10

    # Reconstruct the probability of the winning side for a proper, symmetric Brier score.
    def report(rows):
        return {
            "n": len(rows),
            "loss": [round(v, 6) for v in result(rows)],
            "brier": [
                round(mean((1 - exp(-v)) ** 2 for v in col), 6)
                for col in zip(*(values for _, values in rows), strict=True)
            ],
        }

    by_year = defaultdict(list)
    batches = []
    idx = 0
    for d in dates:
        if d >= split:
            n = len(contests[d])
            sample = scored[idx : idx + n]
            batches.append((n, result(sample)))
            by_year[d.year].extend(sample)
            idx += n
    assert idx == len(scored)
    # Paired contiguous four-date resampling. Predictions stay fixed, so this measures
    # sensitivity to date composition, not full retraining uncertainty.
    rng = Random(20261213)
    deltas = []
    for _ in range(3000):
        drawn = []
        while len(drawn) < len(batches):
            start = rng.randrange(len(batches))
            drawn.extend(batches[(start + j) % len(batches)] for j in range(4))
        draw = drawn[: len(batches)]
        deltas.append(sum(n * (v[0] - v[3]) for n, v in draw) / sum(n for n, _ in draw))
    return {
        "division": division,
        "raw": len(unique),
        "tied": tied,
        "train": len(unique) - tied - idx,
        "dates": len(batches),
        "all": report(scored),
        "known": report([s for s in scored if s[0]]),
        "new": report([s for s in scored if not s[0]]),
        "years": {str(y): report(v) for y, v in by_year.items()},
        "day_mean": [round(mean(v[i] for _, v in batches), 6) for i in range(5)],
        "gain_band": [round(sorted(deltas)[i], 6) for i in (75, 2924)],
    }


def compute(args):
    k = json.loads((ROOT / "reports/model-cards/competition-elo.json").read_text())[
        "selected_k_factor"
    ]
    assert k == 32
    panels = [
        panel(path, digest, k, division)
        for path, digest, division in zip(
            [args.men, args.women], LOCK, ["Men", "Women"], strict=True
        )
    ]
    return {
        "methods": ["Elo", "Smoothed odds", "Half mix", "Delayed blend", "Coin flip"],
        "k": k,
        "sha256": LOCK,
        "rows": panels,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("men", type=Path)
    parser.add_argument("women", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    value = compute(args)
    path = Path(__file__).resolve().parent / "results.json"
    body = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if args.check:
        if json.loads(path.read_text()) != value:
            raise ValueError("Computed results differ from the archive")
    else:
        path.write_text(body)
    print("Verified", len(value["rows"]), "comparisons")
