"""Verify the complete points replay by a second event engine and probability-space grid search."""

import csv
import hashlib
import json
import sys
from collections import defaultdict
from math import log
from pathlib import Path

import numpy as np

from transfer.hosts import read_sources, verify_archive


def independently_join(folder, div, stream, receipt):
    def rows(file):
        with (folder / file).open(encoding="utf-8") as handle:
            yield from csv.DictReader(handle)

    numbers = {}
    for r in rows(div + ".csv"):
        if r["fencer_score"] == r["opp_score"]:
            continue
        winner = r["winner_ID"]
        other = r["opp_ID"] if winner == r["fencer_ID"] else r["fencer_ID"]
        for person in [winner, other]:
            numbers.setdefault(person, len(numbers))
    ranks = {}
    conflict = set()
    total = 0
    filename = div + "s-rank.csv"
    if hashlib.sha256((folder / filename).read_bytes()).hexdigest() != receipt["rank_sha256"][div]:
        raise ValueError("Ranking digest")
    for r in rows(filename):
        if r["weapon"] != "Foil":
            continue
        total += 1
        identity = r["id"], r["season"], r["category"]
        pts = float(r["points"])
        if ranks.setdefault(identity, pts) != pts:
            conflict.add(identity)
    verify_archive(
        receipt["joins"][div], {"foil": total, "keys": len(ranks), "conflicts": len(conflict)}
    )
    points = {
        (numbers[k[0]], k[1], k[2]): v
        for k, v in ranks.items()
        if k not in conflict and k[0] in numbers
    }
    categories = {r["unique_ID"]: r["category"] for r in rows(div + "-events.csv")}
    rating = np.zeros(len(numbers))
    future = []
    output = defaultdict(list)
    for event in stream:
        for finish, change in future:
            if finish < event.start:
                rating += change
        future = [pair for pair in future if pair[0] >= event.start]
        a, b = event.bouts.T
        z = (rating[a] - rating[b]) * (log(10) / 400)
        step = 32 / (1 + np.exp(z))
        future.append(
            (event.end, np.bincount(a, step, len(numbers)) - np.bincount(b, step, len(numbers)))
        )
        if event.start.year < 2017:
            continue
        for lag in (1, 2):
            y = event.start.year - lag
            season = f"{y - 1}/{y}"
            level = categories[event.key]
            for (winner, loser), e in zip(event.bouts, z, strict=True):
                u = points.get((winner, season, level))
                v = points.get((loser, season, level))
                output[lag].append(
                    (
                        event.start.year,
                        event.uid,
                        event.host,
                        div,
                        e,
                        log((1 + (u or 0)) / (1 + (v or 0))),
                        2 - [u, v].count(None),
                    )
                )
    return output


def loss(z):
    return -np.log(1 / (1 + np.exp(-z)))


def tune(rows, abstain):
    train = [r for r in rows if r[0] <= 2018]
    e, p, n = np.array([r[4:] for r in train]).T
    grid = np.linspace(0.5, 1.5, 9)
    scale = float(grid[loss(np.outer(grid, e)).mean(axis=1).argmin()])
    valid = n == 2 if abstain else n >= 0
    a = e[valid] * scale
    w = np.arange(21) / 20
    candidates = a + np.outer(w, p[valid] - a)
    return dict(
        fitted=len(train),
        eligible=len(a),
        scale=scale,
        weight=float(w[loss(candidates).mean(axis=1).argmin()]),
    )


def summary(rows):
    raw, base, new = np.array([r[1:] for r in rows]).T
    gain = loss(base) - loss(new)

    def by(i):
        result = defaultdict(list)
        for (r, *_), d in zip(rows, gain, strict=True):
            result[r[i]].append(d)
        return result

    events, hosts = by(1), by(2)
    means = np.array([np.mean(s) for s in hosts.values()])
    deletions = [
        np.mean([v for h, group in hosts.items() if h != c for v in group])
        for c in hosts
        if len(hosts) > 1
    ]

    def brier(z):
        return float(np.mean((1 - 1 / (1 + np.exp(-z))) ** 2))

    return dict(
        bouts=len(rows),
        hosts=len(hosts),
        events=len(events),
        raw=float(np.mean(loss(raw))),
        base=float(np.mean(loss(base))),
        points=float(np.mean(loss(new))),
        gain=float(np.mean(gain)),
        brier_base=brier(base),
        brier_points=brier(new),
        equal_event=float(np.mean([np.mean(q) for q in events.values()])),
        equal_country=float(np.mean(means)),
        host_wtl=[
            int((means > 1e-12).sum()),
            int((np.abs(means) <= 1e-12).sum()),
            int((means < -1e-12).sum()),
        ],
        drop_host=[float(min(deletions)), float(max(deletions))] if deletions else None,
        correct_flips=int(((base < -1e-12) & (new > 1e-12)).sum()),
        wrong_flips=int(((base > 1e-12) & (new < -1e-12)).sum()),
    )


def check(folder):
    doc = json.loads(Path(__file__).with_name("season_points.json").read_text())
    streams, _ = read_sources(folder)
    names = ["men", "women"]
    inputs = {n: independently_join(folder, n, r, doc) for n, r in zip(names, streams, strict=True)}
    if [(s["lag"], s["missing"]) for s in doc["scenarios"]] != [
        (i, j) for i in [1, 2] for j in ["keep", "zero"]
    ]:
        raise ValueError("Incomplete grid")
    for case in doc["scenarios"]:
        keep = case["missing"] == "keep"
        lag = case["lag"]
        views = defaultdict(list)
        for i, source in enumerate(names):
            target = names[1 - i]
            policy = tune(inputs[source][lag], keep)
            verify_archive(case["policies"][target], {"trained_on": source, **policy})
            for r in inputs[target][lag]:
                if r[0] < 2019:
                    continue
                e, p, n = r[4:]
                base = policy["scale"] * e
                trial = base if keep and n != 2 else base + policy["weight"] * (p - base)
                for key in ("all", str(r[0]), target, ["neither", "one", "both"][n]):
                    views[key].append((r, e, base, trial))
        if len(views["all"]) != 33359:
            raise ValueError("Test support changed")
        verify_archive(case["views"], {key: summary(val) for key, val in views.items()})
    print("Six input files, eight transferred policies and 36 matched panels verified.")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
