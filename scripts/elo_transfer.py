"""Compare a US-selected Elo update with a win-record baseline in New Zealand."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

import numpy as np
import pandas as pd

from pisteflow.analysis.nz_elo import TEST_START, prepare_bouts, replay
from pisteflow.sources.fencingstatsnz import EXPECTED_SHA256, prepare

ROOT = Path(__file__).resolve().parents[1]


def score(raw: Path) -> dict[str, Any]:
    if hashlib.sha256(raw.read_bytes()).hexdigest() != EXPECTED_SHA256:
        raise ValueError("Unexpected NZ ledger")
    with TemporaryDirectory() as tmp:
        ledger = Path(tmp) / "bouts.parquet"
        prepare(raw, ledger, Path(tmp) / "source.json")
        bouts, _ = prepare_bouts(pd.read_parquet(ledger))
    card = json.loads((ROOT / "reports/model-cards/competition-elo.json").read_text())
    k = card["selected_k_factor"]
    preds, _ = replay(bouts, k_factor=k, split_streams=False)
    wins: Counter[tuple[str, str, str]] = Counter()
    losses: Counter[tuple[str, str, str]] = Counter()
    leaders = []
    for day, group in bouts.groupby("date", sort=True):
        for row in group.itertuples(index=False):
            a = (str(row.weapon), str(row.gender), str(row.fencer_a_id))
            b = (str(row.weapon), str(row.gender), str(row.fencer_b_id))
            winner, loser = (a, b) if row.winner_side == "a" else (b, a)
            if cast(pd.Timestamp, day) >= TEST_START:
                # Symmetric Beta(2,2) smoothing. Fixed before computing the replay.
                odds_w = (wins[winner] + 2) / (losses[winner] + 2)
                odds_l = (wins[loser] + 2) / (losses[loser] + 2)
                leaders.append(
                    (
                        row.bout_id,
                        min(wins[a] + losses[a], wins[b] + losses[b]) > 0,
                        odds_w / (odds_w + odds_l),
                    )
                )
        for row in group.itertuples(index=False):
            a = (str(row.weapon), str(row.gender), str(row.fencer_a_id))
            b = (str(row.weapon), str(row.gender), str(row.fencer_b_id))
            winner, loser = (a, b) if row.winner_side == "a" else (b, a)
            wins[winner] += 1
            losses[loser] += 1
    paired = preds.loc[preds.date >= TEST_START].merge(
        pd.DataFrame(leaders, columns=["bout_id", "both_seen", "win_rate_p"]),
        on="bout_id",
        validate="one_to_one",
    )
    paired["elo_p"] = np.where(
        paired.target_left_win == 1, paired.probability_left_win, 1 - paired.probability_left_win
    )
    rows = []
    for label, x in [
        ("All bouts", paired),
        ("Both seen before", paired[paired.both_seen]),
        ("At least one new", paired[~paired.both_seen]),
    ]:
        rates = {m: float(-np.log(x[m]).mean()) for m in ["elo_p", "win_rate_p"]}
        rates["even"] = float(np.log(2))
        days = (
            x.assign(gain=np.log(x.elo_p / x.win_rate_p)).groupby("date").gain.agg(["sum", "count"])
        )
        gen = np.random.default_rng(50321)
        draw = gen.integers(0, len(days), size=(4000, len(days)))
        gains = days["sum"].to_numpy()[draw].sum(axis=1) / days["count"].to_numpy()[draw].sum(
            axis=1
        )
        rows.append(
            dict(
                group=label,
                bouts=len(x),
                dates=len(days),
                loss=rates,
                elo_gain_interval=np.quantile(gains, [0.025, 0.975]).tolist(),
            )
        )
    nz = json.loads((ROOT / "reports/model-cards/fencingstatsnz-elo.json").read_text())
    assert (
        len(paired) == nz["test_bouts"]
        and abs(rows[0]["loss"]["elo_p"] - nz["test"]["elo"]["log_loss"]) < 1e-10
    )
    return dict(frozen_k=k, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = score(args.source)
    for row in result["rows"]:
        row["loss"] = {k: round(v, 8) for k, v in row["loss"].items()}
        row["elo_gain_interval"] = [round(v, 8) for v in row["elo_gain_interval"]]
    dest = ROOT / "docs/showcase/elo-transfer.json"
    text = json.dumps(result, indent=2) + "\n"
    if args.write:
        dest.write_text(text)
    elif dest.read_text() != text:
        raise SystemExit("Transferred model replay differs")
