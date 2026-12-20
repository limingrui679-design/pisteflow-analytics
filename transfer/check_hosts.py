"""Independent scalar replay of the published host folds and linear-program check."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from math import exp, log
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent


def check(ok, context):
    if not ok:
        raise ValueError(context)


def sources(folder, name, proof):
    def read(path, digest):
        check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, "Digest")
        with path.open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    records = read(folder / f"{name}.csv", proof["bouts_sha256"])
    tournaments = read(folder / f"{name}-events.csv", proof["events_sha256"])
    meta = {t["unique_ID"]: t for t in tournaments}
    events = defaultdict(list)
    skipped = Counter()
    draws = 0
    for row in records:
        if int(row["fencer_score"]) == int(row["opp_score"]):
            draws += 1
            continue
        tid = row["tournament_ID"]
        m = meta[tid]
        if m["start_date"] > m["end_date"]:
            skipped[tid] += 1
            continue
        # Use the published winner and a fixed identity order, independent of score orientation.
        a, b = sorted((row["opp_ID"], row["fencer_ID"]))
        key = row["date"], m["end_date"], m["country"], name + "/" + tid
        events[key].append((a, b, int(a == row["winner_ID"])))
    check(draws == proof["ties"] and skipped == proof["invalid_duration"], "Source exclusions")
    check(len(events) == proof["events"], "Event count")
    calendar = defaultdict(list)
    for (begin, end, host, key), matches in events.items():
        calendar[begin].append((end, host, key, matches))
        calendar[end]
    return sorted(calendar.items())


def simulate(calendar, excluded, k, frozen=False):
    """Recompute Elo from ordered player IDs. Flush results after each calendar date."""
    rating, won, lost = defaultdict(float), Counter(), Counter()
    met = set()
    history, pending = {}, defaultdict(list)
    valid = np.zeros((3, 3))
    gap = 0.0
    for day, starts in calendar:
        test = day >= "2019"
        if k != 32 and test:
            break
        for end, host, uid, bouts in starts:
            if excluded == host and not test:
                continue
            train = excluded != host and (not test or not frozen)
            target = test and (host == excluded or excluded is None)
            if not train and not target:
                continue
            ratio = exp(max(-20, min(20, gap)))
            contributions, losses, cells = [], [[], []], [0, 0, 0]
            for a, b, y in bouts:
                logit = min(8, max(-8, (rating[a] - rating[b]) / 400))
                p = 1 / (1 + exp(-log(10) * logit))
                left = (won[a] + 2) * (lost[b] + 2)
                right = (lost[a] + 2) * (won[b] + 2)
                q = left / (left + right)
                if train:
                    cost = log((q if y else 1 - q) / (p if y else 1 - p))
                    contributions.append((a, b, y, k * (y - p), cost))
                if day < "2017" or (test and not target):
                    continue
                cell = 0
                if won[a] + lost[a] and won[b] + lost[b]:
                    cell = 1 + int((a, b) in met)
                cells[cell] += 1
                mix = (p + q * ratio) / (1 + ratio)
                if test:
                    for dest, prob in zip(losses, (p, mix if cell else p), strict=True):
                        dest.append((-log(prob if y else 1 - prob), (prob - y) ** 2))
                else:
                    valid[cell, 0] += 1
                    valid[cell, 1] -= log(p if y else 1 - p)
                    valid[cell, 2] -= log(mix if y else 1 - mix)
            if target:
                history[uid] = (cells, np.sum(losses, axis=1))
            if train:
                pending[end].extend(contributions)
        # A result closing today cannot enter any of today's forecasts.
        if day in pending:
            observations = pending.pop(day)
            total = 0.0
            for a, b, y, change, cost in observations:
                rating[a] += change
                rating[b] -= change
                winner, loser = (a, b) if y else (b, a)
                won[winner] += 1
                lost[loser] += 1
                met.add((a, b))
                total += cost
            gap = exp(-log(2) / 12) * gap + total / len(observations)
    return valid, history


def verify_scores(folder, result):
    calendars = [sources(folder, name, proof) for name, proof in result["sources"].items()]
    local = {i: v for c in calendars for i, v in simulate(c, None, 32)[1].items()}
    events = {r["event"]: r for r in result["events"]}
    checked = set()
    for host, config in result["folds"].items():
        ledgers = [simulate(c, host, 32) for c in calendars]
        valid = sum(x[0] for x in ledgers)
        check(valid[:, 0].tolist() == config["validation"], "Validation volumes")
        losses = []
        for k in result["grid"]:
            sums = valid if k == 32 else sum(simulate(c, host, k)[0] for c in calendars)
            losses.append(sums[:, 1].sum() / sums[:, 0].sum())
        np.testing.assert_allclose(losses, config["elo_loss"], atol=1e-9, rtol=0)
        chosen = result["grid"][int(np.argmin(losses))]
        gate = "".join("EB"[i] for i in valid[:, 1:].argmin(axis=1))
        check(chosen == 32 == config["k"] and gate == "EBB" == config["rule"], "Rule")
        for calendar, (_, scores) in zip(calendars, ledgers, strict=True):
            if not scores:
                continue
            frozen = simulate(calendar, host, 32, frozen=True)[1]
            for uid, (cells, pair) in scores.items():
                ref = events[uid]
                check(uid not in checked and ref["host"] == host, "Host coverage")
                check(cells == ref["cells"] and sum(cells) == ref["bouts"], "History cells")
                target = [pair[0], pair[0], pair[1], frozen[uid][1][1], local[uid][1][1]]
                np.testing.assert_allclose(target, ref["totals"], atol=2e-9, rtol=0)
                checked.add(uid)
    check(len(checked) == len(events) == len(result["events"]) == 117, "Incomplete check")
    print(f"Verified {len(checked)} tournament score vectors in {len(result['folds'])} host folds.")


def optimum(weights, gains):
    """Choose new probabilities x with zero gain. Minimise half the L1 displacement."""
    n = len(gains)
    eye = np.eye(n)
    lp = linprog(
        np.r_[np.zeros(n), np.full(n, 0.5)],
        A_ub=np.block([[eye, -eye], [-eye, -eye]]),
        b_ub=np.r_[weights, -weights],
        A_eq=np.c_[np.vstack([np.ones(n), gains]), np.zeros((2, n))],
        b_eq=[1.0, 0.0],
        method="highs",
    )
    if lp.status == 2:
        return None
    check(lp.success, lp.message)
    return lp.fun


def verify_mix(report):
    pairs = {
        "route_over_tuned": (1, 2),
        "rolling_over_frozen": (3, 2),
        "local_over_purged": (2, 4),
        "tuned_over_32": (0, 1),
    }
    total = 0
    for panel, expected in report["panels"].items():
        rows = [
            r
            for r in report["events"]
            if panel == "all"
            or r["event"].startswith(panel + "/")
            or (panel == "outside_usa" and r["host"] != "USA")
        ]
        hosts = sorted({r["host"] for r in rows})
        n = np.array([sum(r["bouts"] for r in rows if r["host"] == h) for h in hosts])
        check(n.sum() == expected["bouts"] and len(rows) == expected["events"], "Mix coverage")
        for name, (a, b) in pairs.items():
            observed = [
                sum(r["totals"][a][0] - r["totals"][b][0] for r in rows if r["host"] == h)
                for h in hosts
            ]
            gains = np.array(observed) / n
            for label, size in (("bout", n), ("host", np.ones(len(n)))):
                start = size / size.sum()
                answer = optimum(start, gains)
                proof = expected[name][label + "_to_tie"]
                check((answer is None) == (proof is None), "Tie feasibility")
                total += 1
                if proof is not None:
                    check(abs(answer - proof["mass"]) < 1e-8, "Minimum reweighting")
                    end = start.copy()
                    for src, dst, amount in proof["moves"]:
                        end[hosts.index(src)] -= amount
                        end[hosts.index(dst)] += amount
                    check(end.min() > -1e-8 and abs(end @ gains) < 1e-8, "Tie certificate")
                    check(abs(np.abs(end - start).sum() / 2 - answer) < 1e-8, "Distance")
    print(f"Verified {total} host-mix thresholds with linear programming.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    proof = json.loads((HERE / "hosts.json").read_text())
    verify_mix(proof)
    verify_scores(args.folder, proof)
