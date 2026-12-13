"""Rebuild the whole pre-day rating history under participant deletions."""

import hashlib
import json
from collections import Counter, defaultdict
from math import exp, log
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import pandas as pd

from pisteflow.analysis.nz_elo import TEST_START, prepare_bouts
from pisteflow.sources.fencingstatsnz import EXPECTED_SHA256, prepare

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def rebuild(days, k, skip=None):
    elo = defaultdict(float)
    wins = Counter()
    losses = Counter()
    debt = 0.0
    rows = []
    for test, batch in days:
        change = defaultdict(float)
        today = []
        # Discount excess *daily mean* loss. Each date gets one vote regardless of size.
        w = 1 / (1 + exp(max(-20, min(20, debt))))
        for a, b in batch:
            if a[2] == skip or b[2] == skip:
                continue
            p = 1 / (1 + 10 ** max(-8, min(8, (elo[b] - elo[a]) / 400)))
            odd_a = (wins[a] + 2) / (losses[a] + 2)
            odd_b = (wins[b] + 2) / (losses[b] + 2)
            q = odd_a / (odd_a + odd_b)
            change[a] += k * (1 - p)
            change[b] -= k * (1 - p)
            seen = min(wins[a] + losses[a], wins[b] + losses[b]) > 0
            today.append(
                (a, b, seen, [-log(v) for v in (p, q, (p + q) / 2, w * p + (1 - w) * q, 0.5)])
            )
        if not today:
            continue
        for key, v in change.items():
            elo[key] += v
        debt = (0.5 ** (1 / 12)) * debt + sum(x[0] - x[1] for _, _, _, x in today) / len(today)
        for a, b, seen, values in today:
            wins[a] += 1
            losses[b] += 1
            if test:
                rows.append((seen, values))
    return rows


def result(rows):
    return [mean(v) for v in zip(*(r[1] for r in rows), strict=True)]


def compute(source: Path):
    if hashlib.sha256(source.read_bytes()).hexdigest() != EXPECTED_SHA256:
        raise ValueError("NZ ledger digest changed")
    with TemporaryDirectory() as tmp:
        ledger = Path(tmp) / "bouts.parquet"
        prepare(source, ledger, Path(tmp) / "source.json")
        bouts, _ = prepare_bouts(pd.read_parquet(ledger))
    previous = json.loads((ROOT / "docs/showcase/elo-transfer.json").read_text())
    k = json.loads((ROOT / "reports/model-cards/competition-elo.json").read_text())[
        "selected_k_factor"
    ]
    days = []
    counts = Counter()
    for day, group in bouts.groupby("date", sort=True):
        batch = []
        for r in group.itertuples(index=False):
            a, b = [
                (str(r.weapon), str(r.gender), str(person))
                for person in (r.fencer_a_id, r.fencer_b_id)
            ]
            batch.append((a, b) if r.winner_side == "a" else (b, a))
            if day < TEST_START:
                counts.update([a[2], b[2]])
        days.append((day >= TEST_START, batch))
    rows = rebuild(days, k)
    assert all(
        abs(x - y) < 1e-10
        for x, y in zip(
            result(rows), result(rebuild([(test, b[::-1]) for test, b in days], k)), strict=True
        )
    )
    # Activity is ranked entirely before the test. No identities leave this function.
    excluded = sorted(counts, key=lambda key: (-counts[key], key))[:40]
    repeats = [rebuild(days, k, key) for key in excluded]
    out = []
    for mask, reference in zip((None, True, False), previous["rows"], strict=True):

        def subset(x, mask=mask):
            return [r for r in x if mask is None or r[0] == mask]

        original = subset(rows)
        metrics = result(original)
        assert len(original) == reference["bouts"]
        assert abs(metrics[0] - reference["loss"]["elo_p"]) < 1e-7
        assert abs(metrics[1] - reference["loss"]["win_rate_p"]) < 1e-7
        refits = [result(subset(s)) for s in repeats]
        out.append(
            {
                "name": reference["group"],
                "n": len(original),
                "loss": [round(x, 7) for x in metrics],
                "over_elo": [
                    [round(f(row[0] - row[j] for row in refits), 7) for f in (min, max)]
                    for j in range(len(metrics))
                ],
                "wins": [sum(row[j] < row[0] for row in refits) for j in range(len(metrics))],
            }
        )
    return {
        "rows": out,
        "methods": ["Elo", "Record", "Half mix", "Date mix", "Even odds"],
        "k": k,
        "refits": len(repeats),
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare with the committed result")
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    out = HERE / "results.json"
    result = json.dumps(compute(args.file), indent=2, allow_nan=False, sort_keys=True) + "\n"
    if args.check:
        if out.read_text() != result:
            raise SystemExit("Results differ from the committed replay")
        print("Reproduced", out.name)
    else:
        out.write_text(result)
