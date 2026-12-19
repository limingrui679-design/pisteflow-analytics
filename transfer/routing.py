"""Select a pre-day Elo / blend rule on earlier dates and replay it in three archives."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import date
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from validation.replay import (  # noqa: E402
    EXPECTED_SHA256,
    TEST_START,
    prepare,
    prepare_bouts,
    rebuild,
)

CELLS = ("debut", "first_meeting", "rematch")
CAMPAIGNS = ("men", "women", "nz")
RULES = tuple("".join(t) for t in product("EB", repeat=3))
DRAWS = 5000
START = date(2017, 1, 1)
SPLIT = date(2019, 1, 1)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def fie(path, expected):
    require(sha256(path.read_bytes()).hexdigest() == expected, "Foil source changed")
    days = defaultdict(list)
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            a, b = row["fencer_ID"], row["opp_ID"]
            key = (row["tournament_ID"], row["pool_ID"], *sorted((a, b)))
            require(a != b and key not in seen, "Bad match identity")
            seen.add(key)
            left, right = int(row["fencer_score"]), int(row["opp_score"])
            if left == right:
                continue
            winner, loser = (a, b) if left > right else (b, a)
            require(row["winner_ID"] == winner, "Score mismatch")
            days[date.fromisoformat(row["date"])].append(
                (("foil", "FIE", winner), ("foil", "FIE", loser))
            )
    return dict(sorted(days.items()))


def nz(path):
    require(sha256(path.read_bytes()).hexdigest() == EXPECTED_SHA256, "NZ source changed")
    with TemporaryDirectory() as tmp:
        ledger = Path(tmp) / "bouts.parquet"
        prepare(path, ledger, Path(tmp) / "source.json")
        frame, _ = prepare_bouts(pd.read_parquet(ledger))
    days = defaultdict(list)
    for r in frame.itertuples(index=False):
        a, b = [(str(r.weapon), str(r.gender), str(f)) for f in (r.fencer_a_id, r.fencer_b_id)]
        days[r.date.date()].append((a, b) if r.winner_side == "a" else (b, a))
    return dict(sorted(days.items()))


def history_cells(batches):
    """Freeze identities at the start of a date, including same-day repeats."""
    players, pairs = set(), set()
    for batch in batches:
        keys = [tuple(sorted(bout)) for bout in batch]
        yield [
            0 if a not in players or b not in players else 1 + int((a, b) in pairs) for a, b in keys
        ]
        players.update(player for pair in keys for player in pair)
        pairs.update(keys)


def replay(days, start, k):
    """Return per-date, per-cell counts and sums of log loss and Brier loss."""
    require(list(days) == sorted(days), "Dates out of order")
    scores = iter(rebuild([(d >= start, batch) for d, batch in days.items()], k))
    by_day = {}
    for d, cells in zip(days, history_cells(days.values()), strict=True):
        if d < start:
            continue
        # Columns: bouts, Elo / blend log loss, Elo / blend Brier score.
        table = np.zeros((3, 5))
        for cell in cells:
            known, values = next(scores)
            require(known == (cell > 0), "Pre-day eligibility mismatch")
            z = np.array([values[0], values[3]])
            table[cell, 0] += 1
            table[cell, 1:3] += z
            table[cell, 3:5] += np.square(-np.expm1(-z))
        by_day[d] = table
    require(next(scores, None) is None, "Unassigned forecast")
    return by_day


def choose(validation):
    """Select by pooled per-bout log loss. Ties prefer Elo in each cell."""
    aggregate = np.sum(validation, axis=0)
    require(np.all(aggregate[:, 0] > 0), "Empty selection group")
    losses = {
        rule: sum(aggregate[j, 1 + int(c == "B")] for j, c in enumerate(rule))
        / aggregate[:, 0].sum()
        for rule in RULES
    }
    return min(RULES, key=losses.get), {key: round(float(v), 8) for key, v in losses.items()}


def aggregate(daily, rule):
    require(rule in RULES and daily.shape[1:] == (3, 5), "Invalid route or cell array")
    raw = daily[:, :, 1:].reshape(len(daily), 3, 2, 2)
    gate = np.stack([raw[:, j, :, int(letter == "B")] for j, letter in enumerate(rule)], axis=1)
    metrics = np.concatenate([raw, gate[:, :, :, None]], axis=-1)
    return daily[:, :, 0], metrics


def intervals(totals, n, days):
    """Paired circular date blocks. Keep all bouts on a sampled date together."""
    starts = np.random.default_rng(20261219 + days).integers(
        len(n), size=(DRAWS, (len(n) + days - 1) // days)
    )
    idx = ((starts[:, :, None] + np.arange(days)) % len(n)).reshape(DRAWS, -1)[:, : len(n)]
    gain = totals[:, :, 0] - totals[:, :, 2]
    volume = n[idx].sum(axis=1)
    require(np.all(volume > 0), "Date-block draw with no eligible bouts")
    dist = gain[idx].sum(axis=1) / volume[:, None]
    return np.quantile(dist, [0.025, 0.975], axis=0).T.round(8).tolist()


def evaluate(dates, rule):
    n, losses = aggregate(np.stack(list(dates.values())), rule)
    summary = {}
    for col, label in enumerate((*CELLS, "all")):
        if label == "all":
            count, total = n.sum(axis=1), losses.sum(axis=1)
        else:
            count, total = n[:, col], losses[:, col]
        size = int(count.sum())
        require(size > 0, "No bouts for " + label)
        estimates = total.sum(axis=0) / size
        row = {
            "bouts": size,
            "dates": int((count > 0).sum()),
            "log_loss": estimates[0].round(8).tolist(),
            "brier": estimates[1].round(8).tolist(),
            "gain_over_elo": (estimates[:, 0] - estimates[:, 2]).round(8).tolist(),
        }
        row["gain_intervals"] = {
            str(length): intervals(total, count, length) for length in (1, 4, 8)
        }
        summary[label] = row
    require(
        sum(summary[key]["bouts"] for key in CELLS) == summary["all"]["bouts"], "Overlapping cells"
    )
    return {"from": str(min(dates)), "through": str(max(dates)), **summary}


def verify_original(sample, original, international):
    """Reconcile each existing experience stratum, including the pooled 'both seen' group."""
    refs = (
        [original[k] for k in ("all", "new", "known")]
        if international
        else [original[i] for i in (0, 2, 1)]
    )
    for cells, ref in zip((("all",), ("debut",), ("first_meeting", "rematch")), refs, strict=True):
        size = sum(sample[c]["bouts"] for c in cells)
        require(size == ref["n"], "Published denominator changed")
        for metric in ("log_loss", "brier") if international else ("log_loss",):
            estimate = sum(sample[c]["bouts"] * np.asarray(sample[c][metric]) for c in cells) / size
            released = np.array(ref["loss" if metric == "log_loss" else metric])[[0, 3]]
            require(np.allclose(estimate[:2], released, atol=5.1e-7, rtol=0), "Baseline drift")


def compute(men, women, local):
    prior = json.loads((HERE / "results.json").read_text())
    prev = json.loads((ROOT / "validation/results.json").read_text())
    k = prior["k"]
    require(k == prev["k"] == 32, "Expected fixed US coefficient")
    panels = [fie(p, h) for p, h in zip((men, women), prior["sha256"], strict=True)]
    # Cut the source streams before running the selector. NZ cannot enter selection.
    valid = [replay({d: b for d, b in panel.items() if d < SPLIT}, START, k) for panel in panels]
    validation = [batch for history in valid for batch in history.values()]
    rule, scores = choose(validation)
    selection = {
        "from": str(START),
        "through": "2018-12-31",
        "rule": rule,
        "log_loss": scores,
        "bouts": int(sum(batch[:, 0].sum() for batch in validation)),
    }
    cohorts = {}
    for key, stream, original in zip(CAMPAIGNS[:2], panels, prior["rows"], strict=True):
        result = evaluate(replay(stream, SPLIT, k), rule)
        verify_original(result, original, True)
        cohorts[key] = result
    result = evaluate(replay(nz(local), TEST_START.date(), k), rule)
    verify_original(result, prev["rows"], False)
    cohorts["nz"] = result
    return {
        "k": k,
        "sha256": [*prior["sha256"], EXPECTED_SHA256],
        "selection": selection,
        "methods": ["Elo", "Delayed blend", "Routed"],
        "cells": list(CELLS),
        "metric_order": ["log_loss", "brier"],
        "draws": DRAWS,
        "cohorts": cohorts,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in CAMPAIGNS:
        cli.add_argument(key, type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = cli.parse_args()
    evidence = compute(args.men, args.women, args.nz)
    encoded = json.dumps(evidence, indent=2, allow_nan=False) + "\n"
    for output in (HERE / "routing.json", ROOT / "docs/showcase/routing.json"):
        if args.write:
            output.write_text(encoded)
        else:
            require(output.read_text() == encoded, f"Routing evidence differs: {output.name}")
    print(evidence["selection"])
    for name, rows in evidence["cohorts"].items():
        print(name, rows["all"])
