"""Hold a host out of rating history and model selection through the entire replay."""

import argparse
import csv
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DIVISIONS = ("men", "women")
METADATA = (
    "49098d2abf81f4576a3447fb8fb873a390aeabfcbbf81a000626abc44a2347f0",
    "6d09df55b0fdf05ce9f011f3c6e38f9804c2733c7b941758f6ec998fadffe57f",
)
VALID, TEST = date(2017, 1, 1), date(2019, 1, 1)
GRID = (8, 16, 32, 64)
METHODS = ("elo32", "tuned_elo", "route", "frozen_route", "local_route")
DECAY = 0.5 ** (1 / 12)


@dataclass
class Event:
    division: str
    key: str
    host: str
    start: date
    end: date
    bouts: np.ndarray  # local integer codes, winner then loser

    @property
    def uid(self):
        return f"{self.division}/{self.key}"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load_csv(path, expected):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, "Source digest mismatch")
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def prepare(division, bouts, metadata):
    """Join each pool result to exactly one verified tournament in this division."""
    index = {}
    for m in metadata:
        key = m["unique_ID"]
        require(key not in index, "Ambiguous event")
        index[key] = m
    codes, seen, groups = {}, set(), defaultdict(list)
    ties = 0
    for r in bouts:
        key = r["tournament_ID"]
        require(key in index, "Unmapped event")
        m = index[key]
        require(
            m["gender"].lower() == division + "s"
            and m["weapon"] == "Foil"
            and m["start_date"] == r["date"]
            and m["country"].strip(),
            "Incorrect event join",
        )
        a, b = r["fencer_ID"], r["opp_ID"]
        match = key, r["pool_ID"], *sorted((a, b))
        require(a and b and a != b and match not in seen, "Invalid or duplicated bout")
        seen.add(match)
        x, y = int(r["fencer_score"]), int(r["opp_score"])
        if x == y:
            ties += 1
            continue
        if x < y:
            a, b = b, a
        require(r["winner_ID"] == a, "Score mismatch")
        groups[key].append([codes.setdefault(s, len(codes)) for s in (a, b)])
    events, bad = [], {}
    for key, values in groups.items():
        m = index[key]
        start, end = (date.fromisoformat(m[k]) for k in ("start_date", "end_date"))
        if end < start:
            bad[key] = len(values)
            continue
        require(start >= TEST or end < TEST, "Tournament crosses model selection cutoff")
        events.append(Event(division, key, m["country"], start, end, np.array(values)))
    events.sort(key=lambda e: (e.start, e.key))
    return events, dict(ties=ties, invalid_duration=bad, events=len(events))


def replay(events, host=None, freeze=False):
    """Accumulate event-level loss sums over the four K values and three history states."""
    require(all(a.start <= b.start for a, b in itertools.pairwise(events)), "Order")
    size = 1 + max(int(e.bouts.max()) for e in events)
    ratings = np.zeros((len(GRID), size))
    wins, losses = np.zeros(size), np.zeros(size)
    debt = np.zeros(len(GRID))
    pairs = set()
    pending = defaultdict(list)
    validation = np.zeros((len(GRID), 3, 2, 2))
    count = np.zeros(3, dtype=int)
    test = {}

    for event in events:
        target = event.start >= TEST and (host is None or host == event.host)
        update = event.host != host and (not freeze or event.start < TEST)
        if not target and not update:
            continue
        # Earlier end dates only. All events ending on the same day update debt together.
        for day in sorted(d for d in pending if d < event.start):
            total, gap = 0, np.zeros(len(GRID))
            for a, b, step, excess, opponents in pending.pop(day):
                np.add.at(ratings.T, a, step.T)
                np.subtract.at(ratings.T, b, step.T)
                np.add.at(wins, a, 1)
                np.add.at(losses, b, 1)
                pairs.update(opponents)
                total += len(a)
                gap += excess
            debt = DECAY * debt + gap / total

        a, b = event.bouts.T
        opponents = (np.minimum(a, b) * size + np.maximum(a, b)).tolist()
        experienced = (wins[a] + losses[a] > 0) & (wins[b] + losses[b] > 0)
        cell = experienced.astype(int) + np.array([key in pairs for key in opponents])
        diff = (ratings[:, b] - ratings[:, a]) / 400
        p = 1 / (1 + 10 ** np.clip(diff, -8, 8))
        odds = (wins + 2) / (losses + 2)
        q = odds[a] / (odds[a] + odds[b])
        w = 1 / (1 + np.exp(np.clip(debt, -20, 20)))
        blend = w[:, None] * p + (1 - w[:, None]) * q
        if update:
            step = np.asarray(GRID)[:, None] * (1 - p)
            excess = (np.log(q) - np.log(p)).sum(axis=1)
            pending[event.end].append((a, b, step, excess, opponents))
        if event.start >= VALID and (target or event.start < TEST):
            probabilities = np.stack([p, blend], axis=-1)
            scores = np.stack([-np.log(probabilities), (1 - probabilities) ** 2], axis=-1)
            sums = np.stack([scores[:, cell == c].sum(axis=1) for c in range(3)], axis=1)
            n = np.bincount(cell, minlength=3)
            if target:
                test[event.uid] = (n, sums)
            else:
                validation += sums
                count += n
    return count, validation, test


def select(histories):
    counts = sum(x[0] for x in histories)
    require(np.all(counts > 0), "Missing history state")
    table = sum(x[1] for x in histories)[:, :, :, 0]
    best = int(table[:, :, 0].sum(axis=1).argmin())
    # Same tuned K for both competitors. Elo wins within-cell ties.
    route = "".join("EB"[i] for i in table[best].argmin(axis=1))
    return {
        "validation": counts.tolist(),
        "elo_loss": (table[:, :, 0].sum(axis=1) / counts.sum()).round(9).tolist(),
        "by_state": (table[best] / counts[:, None]).round(9).tolist(),
        "k": GRID[best],
        "rule": route,
    }


def score(table, k, rule):
    return sum(table[GRID.index(k), i, int(c == "B")] for i, c in enumerate(rule))


def summary(rows):
    sizes = np.array([r["bouts"] for r in rows])
    metrics = np.array([r["totals"] for r in rows])
    avg = metrics.sum(axis=0) / sizes.sum()
    return dict(
        bouts=int(sizes.sum()),
        events=len(rows),
        log_loss=avg[:, 0].round(9).tolist(),
        brier=avg[:, 1].round(9).tolist(),
    )


def shift_to_tie(counts, gains):
    """Minimise total variation of the host mix needed to erase the starting lead."""
    total = sum(counts.values())
    margin = sum(gains[h] * n for h, n in counts.items()) / total
    if margin == 0:
        return {"mass": 0, "moves": []}
    signed = {h: (g if margin > 0 else -g) for h, g in gains.items()}
    worst = min(signed, key=signed.get)
    if signed[worst] > 0:
        return None
    remaining, mass, moves = abs(margin), 0.0, []
    for host in sorted(signed, key=signed.get, reverse=True):
        slope = signed[host] - signed[worst]
        if remaining <= 1e-15 or slope == 0:
            break
        moved = min(remaining / slope, counts[host] / total)
        mass += moved
        remaining -= moved * slope
        moves.append([host, worst, round(moved, 9)])
    require(remaining <= 1e-12, "Failed to construct a tie")
    return {"mass": round(mass, 9), "moves": moves}


def compare(rows, ref, alt):
    """Exact sensitivity to host weighting and removing whole hosts, with scores fixed."""
    totals = defaultdict(float)
    counts = Counter()
    for r in rows:
        totals[r["host"]] += r["totals"][ref][0] - r["totals"][alt][0]
        counts[r["host"]] += r["bouts"]
    n = sum(counts.values())
    gap = sum(totals.values())
    removed = [(gap - v) / (n - counts[h]) for h, v in totals.items()]
    gains = {h: v / counts[h] for h, v in totals.items()}
    return {
        "per_bout": round(gap / n, 9),
        "per_event": round(
            float(
                np.mean([(r["totals"][ref][0] - r["totals"][alt][0]) / r["bouts"] for r in rows])
            ),
            9,
        ),
        "per_host": round(float(np.mean([v / counts[h] for h, v in totals.items()])), 9),
        "hosts": len(counts),
        "wins": sum(v > 0 for v in totals.values()),
        "ties": sum(v == 0 for v in totals.values()),
        "omit_one_host": [round(min(removed), 9), round(max(removed), 9)],
        "bout_to_tie": shift_to_tie(counts, gains),
        "host_to_tie": shift_to_tie(dict.fromkeys(counts, 1), gains),
    }


def study(streams):
    baseline = {key: val for s in streams for key, val in replay(s)[2].items()}
    test = {e.uid: e for s in streams for e in s if e.start >= TEST}
    require(test.keys() == baseline.keys(), "Test key mismatch")
    folds, rows = {}, []
    for host in sorted({e.host for e in test.values()}):
        history = [replay(s, host) for s in streams]
        cfg = folds[host] = select(history)
        k, rule = cfg["k"], cfg["rule"]
        for stream, (_, _, results) in zip(streams, history, strict=True):
            if not results:
                continue
            frozen = replay(stream, host, freeze=True)[2]
            for uid, (n, table) in results.items():
                e = test[uid]
                require(n.sum() == len(e.bouts), "Incomplete fold")
                values = [
                    score(table, 32, "EEE"),
                    score(table, k, "EEE"),
                    score(table, k, rule),
                    score(frozen[uid][1], k, rule),
                    score(baseline[uid][1], k, rule),
                ]
                rows.append(
                    {
                        "event": uid,
                        "host": host,
                        "start": str(e.start),
                        "end": str(e.end),
                        "bouts": len(e.bouts),
                        "cells": n.tolist(),
                        "totals": np.array(values).round(9).tolist(),
                    }
                )
    require(len(rows) == len(test) == len({r["event"] for r in rows}), "Duplicated event")
    panels = {}
    for name in ("all", *DIVISIONS, "outside_usa"):
        if name == "all":
            selected = rows
        elif name == "outside_usa":
            selected = [r for r in rows if r["host"] != "USA"]
        else:
            selected = [r for r in rows if r["event"].startswith(name + "/")]
        panels[name] = {
            **summary(selected),
            "route_over_tuned": compare(selected, 1, 2),
            "tuned_over_32": compare(selected, 0, 1),
            "rolling_over_frozen": compare(selected, 3, 2),
            "local_over_purged": compare(selected, 2, 4),
        }
    return dict(
        grid=GRID,
        methods=METHODS,
        metrics=["log_loss", "brier"],
        panels=panels,
        folds=folds,
        events=rows,
    )


def read_sources(folder):
    locks = json.loads((HERE / "results.json").read_text())["sha256"]
    streams, audit = [], {}
    for div, original, other in zip(DIVISIONS, locks, METADATA, strict=True):
        stream, counts = prepare(
            div,
            load_csv(folder / f"{div}.csv", original),
            load_csv(folder / f"{div}-events.csv", other),
        )
        streams.append(stream)
        audit[div] = {**counts, "bouts_sha256": original, "events_sha256": other}
    return streams, audit


def verify_archive(expected, fresh, path="root"):
    """Allow one final rounding unit on scores across CPU math libraries."""
    require(type(expected) is type(fresh), f"Type drift at {path}")
    if isinstance(expected, dict):
        require(expected.keys() == fresh.keys(), f"Keys changed at {path}")
        for key, value in expected.items():
            verify_archive(value, fresh[key], f"{path}/{key}")
    elif isinstance(expected, list):
        for i, (left, right) in enumerate(zip(expected, fresh, strict=True)):
            verify_archive(left, right, f"{path}/{i}")
    elif isinstance(expected, float):
        require(abs(expected - fresh) <= 1.01e-9, f"Score drift at {path}")
    else:
        require(expected == fresh, f"Mismatch at {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    records, audit = read_sources(args.folder)
    report = {"sources": audit, **study(records)}
    path = HERE / "hosts.json"
    if args.write:
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    else:
        verify_archive(
            json.loads(path.read_text()), json.loads(json.dumps(report, allow_nan=False))
        )
    print(report["panels"]["all"])
