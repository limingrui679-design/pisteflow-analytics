"""Carry a scoring rule across divisions without using the current season's points."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from transfer.check_hosts import sources

HERE = Path(__file__).resolve().parent
OUT = HERE / "season_points.json"
DIGEST = {
    "men": "a51319d5c8728aa8933c4b1ea4d982c32d607e774b82a37baa85bd853243e2b6",
    "women": "0d87c6d73931e634c95b6716b40404ebd497a6ba3c6419795acf27ca066b68d7",
}
TEMPERATURES = tuple(i / 8 for i in range(4, 13))
WEIGHTS = tuple(i / 20 for i in range(21))


def prior_points(rows):
    values = defaultdict(set)
    n = 0
    for r in rows:
        if r["weapon"] != "Foil":
            continue
        start, end = map(int, r["season"].split("/"))
        value = float(r["points"])
        if end != start + 1 or not math.isfinite(value) or value < 0:
            raise ValueError("Invalid season or points")
        values[r["id"], r["category"], end].add(value)
        n += 1
    lookup = {k: next(iter(v)) for k, v in values.items() if len(v) == 1}
    return lookup, dict(foil=n, keys=len(values), conflicts=len(values) - len(lookup))


def replay(calendar, category, ranks, lag):
    """One immutable forecast per match. Credit updates after the end day's predictions."""
    ratings = defaultdict(float)
    pending = defaultdict(list)
    features = []
    for date, events in calendar:
        year = int(date[:4])
        for end, host, event, bouts in events:
            level = category[event]
            for a, b, y in bouts:
                z = (ratings[a] - ratings[b]) * math.log(10) / 400
                pa = ranks.get((a, level, year - lag))
                pb = ranks.get((b, level, year - lag))
                # Save winner-oriented logits only for scoring. A swapped pair negates both logits.
                sign = 2 * y - 1
                points = math.log1p(pa or 0) - math.log1p(pb or 0)
                if year >= 2017:
                    features.append(
                        (
                            year,
                            event,
                            host,
                            sign * z,
                            sign * points,
                            int(pa is not None) + int(pb is not None),
                        )
                    )
                step = 32 * (y - 1 / (1 + math.exp(-z)))
                pending[end].extend(((a, step), (b, -step)))
        for i, v in pending.pop(date, []):
            ratings[i] += v
    if pending:
        raise ValueError("Missing event end day")
    return features


def parts(items):
    return [np.array([r[i] for r in items]) for i in (3, 4, 5)]


def fit(data, zero):
    e, p, n = parts(data)
    if len(data) == 0 or any(r[0] not in (2017, 2018) for r in data):
        raise ValueError("Calibration dates")
    scale = min(TEMPERATURES, key=lambda t: np.logaddexp(0, -t * e).sum())
    keep = n == 2 if not zero else np.ones(len(n), dtype=bool)
    a = scale * e[keep]
    weight = min(WEIGHTS, key=lambda w: np.logaddexp(0, -((1 - w) * a + w * p[keep])).sum())
    return dict(fitted=len(e), eligible=int(keep.sum()), scale=scale, weight=weight)


def aggregates(records):
    e, p, n = parts(records)
    raw = np.logaddexp(0, -e)
    base = np.logaddexp(0, -p)
    changed = np.logaddexp(0, -n)
    gains = base - changed

    def brier(z):
        return ((1 / (1 + np.exp(z))) ** 2).mean()

    bucket = defaultdict(list)
    countries = defaultdict(list)
    for r, d in zip(records, gains, strict=True):
        bucket[r[1]].append(d)
        countries[r[2]].append(d)
    means = [np.mean(v) for v in countries.values()]
    delete = [
        (gains.sum() - sum(v)) / (len(gains) - len(v))
        for v in countries.values()
        if len(v) < len(gains)
    ]
    flip = ((p * n) < 0) & (np.abs(p) > 1e-12) & (np.abs(n) > 1e-12)
    return dict(
        bouts=len(e),
        events=len(bucket),
        hosts=len(countries),
        raw=float(raw.mean()),
        base=float(base.mean()),
        points=float(changed.mean()),
        brier_base=float(brier(p)),
        brier_points=float(brier(n)),
        gain=float(gains.mean()),
        equal_event=float(np.mean([np.mean(v) for v in bucket.values()])),
        equal_country=float(np.mean(means)),
        host_wtl=[
            sum(float(x) > 1e-12 for x in means),
            sum(abs(float(x)) <= 1e-12 for x in means),
            sum(float(x) < -1e-12 for x in means),
        ],
        drop_host=[float(min(delete)), float(max(delete))] if delete else None,
        correct_flips=int(np.sum(flip & (n > 0))),
        wrong_flips=int(np.sum(flip & (n < 0))),
    )


def scenarios(data):
    choices = []
    for lag in [1, 2]:
        for zero in [False, True]:
            settings = {}
            rows = []
            for name, train in [("women", "men"), ("men", "women")]:
                policy = fit([r for r in data[lag, train] if r[0] < 2019], zero)
                settings[name] = {"trained_on": train, **policy}
                for year, event, host, e, p, available in data[lag, name]:
                    if year < 2019:
                        continue
                    base = policy["scale"] * e
                    w = policy["weight"] if zero or available == 2 else 0
                    rows.append(
                        (year, event, host, e, base, (1 - w) * base + w * p, available, name)
                    )
            groups = {"all": rows}
            groups.update({k: [r for r in rows if r[7] == k] for k in DIGEST})
            groups.update(
                {
                    k: [r for r in rows if r[6] == i]
                    for i, k in enumerate(["neither", "one", "both"])
                }
            )
            groups.update({str(y): [r for r in rows if r[0] == y] for y in (2019, 2020, 2021)})
            choices.append(
                dict(
                    lag=lag,
                    missing="zero" if zero else "keep",
                    policies=settings,
                    views={k: aggregates(g) for k, g in groups.items()},
                )
            )
    return choices


def generate(folder):
    info = json.loads((HERE / "hosts.json").read_text())["sources"]
    data = {}
    counts = {}
    for name, lock in DIGEST.items():
        calendar = sources(folder, name, info[name])
        with (folder / f"{name}-events.csv").open(encoding="utf8") as src:
            levels = {name + "/" + r["unique_ID"]: r["category"] for r in csv.DictReader(src)}
        path = folder / f"{name}s-rank.csv"
        if hashlib.sha256(path.read_bytes()).hexdigest() != lock:
            raise ValueError("Ranking source changed")
        with path.open(encoding="utf8") as f:
            points, counts[name] = prior_points(csv.DictReader(f))
        for lag in [1, 2]:
            data[lag, name] = replay(calendar, levels, points, lag)

    def trim(x):
        if isinstance(x, float):
            return round(x, 9)
        if isinstance(x, list):
            return list(map(trim, x))
        if isinstance(x, dict):
            return {k: trim(v) for k, v in x.items()}
        return x

    return trim(dict(rank_sha256=DIGEST, joins=counts, scenarios=scenarios(data)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = generate(args.folder)
    if args.check:
        from transfer.hosts import verify_archive

        verify_archive(json.loads(OUT.read_text()), report)
    else:
        OUT.write_text(json.dumps(report, indent=2) + "\n")
    for s in report["scenarios"]:
        print(s["lag"], s["missing"], s["policies"], s["views"]["all"])


if __name__ == "__main__":
    main()
