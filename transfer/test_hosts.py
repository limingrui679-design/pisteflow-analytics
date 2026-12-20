"""Counterfactual checks for event timing, held-out hosts and changing host mixtures."""

import json
import unittest
from dataclasses import replace
from datetime import date

import numpy as np

from transfer import hosts as h
from transfer.check_hosts import verify_mix


def fixture(key, host, begin, end, bouts=((0, 1),)):
    return h.Event(
        "men", key, host, date.fromisoformat(begin), date.fromisoformat(end), np.array(bouts)
    )


class HostReplayTests(unittest.TestCase):
    def test_closing_day_embargo_and_frozen_history(self):
        events = [
            fixture("old", "A", "2019-01-01", "2019-01-04"),
            fixture("early", "B", "2019-01-02", "2019-01-02"),
            fixture("same", "B", "2019-01-04", "2019-01-04"),
            fixture("after", "B", "2019-01-05", "2019-01-05"),
        ]
        live = h.replay(events, "B")[2]
        locked = h.replay(events, "B", freeze=True)[2]
        for key in ("men/early", "men/same"):
            np.testing.assert_array_equal(live[key][0], [1, 0, 0])
            np.testing.assert_array_equal(live[key][1], locked[key][1])
        np.testing.assert_array_equal(live["men/after"][0], [0, 0, 1])
        np.testing.assert_array_equal(locked["men/after"][0], [1, 0, 0])
        p = 1 / (1 + 10 ** (-32 / 400))
        self.assertAlmostEqual(live["men/after"][1][2, 2, 0, 0], -np.log(p))

    def test_permanently_hold_host_out_of_training_and_selection(self):
        events = [
            fixture("past", "B", "2017-03-01", "2017-03-01"),
            fixture("valid", "A", "2018-01-01", "2018-01-01"),
            fixture("first", "B", "2019-01-01", "2019-01-02"),
            fixture("away", "A", "2019-05-02", "2019-05-03"),
            fixture("last", "B", "2021-03-01", "2021-03-05"),
        ]
        altered = [
            replace(e, bouts=e.bouts[:, ::-1]) if e.host == "B" and e.key != "last" else e
            for e in events
        ]
        counts, table, scores = h.replay(events, "B")
        alt, changed, out = h.replay(altered, "B")
        np.testing.assert_array_equal(counts, [1, 0, 0])
        np.testing.assert_array_equal(counts, alt)
        np.testing.assert_array_equal(table, changed)
        np.testing.assert_array_equal(scores["men/last"][1], out["men/last"][1])
        self.assertFalse(np.array_equal(scores["men/first"][1], out["men/first"][1]))
        with self.assertRaisesRegex(ValueError, "Order"):
            h.replay(events[::-1], "B")

    def test_calendar_and_identity_guards(self):
        sample = dict(
            unique_ID="abc",
            start_date="2018-03-01",
            end_date="2017-03-01",
            gender="Mens",
            weapon="Foil",
            country="A",
        )
        row = dict(
            tournament_ID="abc",
            date="2018-03-01",
            pool_ID="1",
            fencer_ID="x",
            opp_ID="y",
            fencer_score="3",
            opp_score="5",
            winner_ID="y",
        )
        stream, audit = h.prepare("men", [row], [sample])
        self.assertEqual(stream, [])
        self.assertEqual(audit["invalid_duration"], {"abc": 1})
        for meta in (
            [],
            [sample, sample],
            [{**sample, "weapon": "Sabre"}],
            [{**sample, "end_date": "2019-01-01"}],
        ):
            with self.assertRaises(ValueError):
                h.prepare("men", [row], meta)
        with self.assertRaisesRegex(ValueError, "duplicated"):
            h.prepare("men", [row, row], [sample])

    def test_shift_both_directions_and_infeasible(self):
        for lead in (-1, 1):
            move = h.shift_to_tie({"a": 3, "b": 1}, {"a": lead, "b": -lead})
            self.assertEqual(move, {"mass": 0.25, "moves": [["a", "b", 0.25]]})
        self.assertIsNone(h.shift_to_tie({"a": 1, "b": 1}, {"a": 1, "b": 2}))
        self.assertEqual(h.shift_to_tie({"a": 3, "b": 1}, {"a": 1, "b": 0})["mass"], 0.75)

    def test_release(self):
        report = json.loads((h.HERE / "hosts.json").read_text())
        self.assertEqual(len(report["folds"]), 32)
        self.assertEqual(len({e["event"] for e in report["events"]}), 117)
        self.assertEqual(sum(e["bouts"] for e in report["events"]), 33359)
        results = report["panels"]["all"]
        gain = results["route_over_tuned"]
        self.assertGreater(gain["per_bout"], 0)
        self.assertLess(gain["per_host"], 0)
        self.assertEqual(results["rolling_over_frozen"]["wins"], 30)
        verify_mix(report)


if __name__ == "__main__":
    unittest.main()
