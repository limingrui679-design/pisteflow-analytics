"""Independent invariants for pre-day routing and the published aggregate tables."""

import json
import unittest
from datetime import date

import numpy as np

from transfer import routing as r


class RoutingTests(unittest.TestCase):
    def test_history_frozen_through_day(self):
        days = [
            [("A", "B"), ("C", "D"), ("B", "A")],
            [("A", "C"), ("C", "A"), ("D", "B"), ("A", "B"), ("E", "A")],
            [("C", "A"), ("E", "B")],
        ]
        self.assertEqual(list(r.history_cells(days)), [[0, 0, 0], [1, 1, 1, 2, 0], [2, 1]])

    def test_identity_is_scoped_to_competition_stream(self):
        a, b, c = ("foil", "m", "1"), ("foil", "m", "2"), ("epee", "m", "1")
        self.assertEqual(list(r.history_cells([[(a, b)], [(b, c)]])), [[0], [0]])

    def test_selection_ties_and_missing_groups(self):
        x = np.ones((3, 5))
        rule, outcomes = r.choose([x])
        self.assertEqual(rule, "EEE")
        self.assertEqual(len(outcomes), 8)
        x[1, 1] = 2
        x[2, 2] = 0.5
        self.assertEqual(r.choose([x])[0], "EBB")
        with self.assertRaises(ValueError):
            r.choose([np.zeros((3, 5))])

    def test_no_same_day_or_future_rating_leakage(self):
        a, b, c = [("foil", "m", p) for p in "abc"]
        d1, d2, d3 = [date(2019, 1, day) for day in (1, 2, 3)]
        panel = {d1: [(a, b), (a, c)], d2: [(a, b), (b, c), (a, c)], d3: [(c, b)]}
        initial = r.replay(panel, d2, 32)
        change = {d1: panel[d1], d2: panel[d2][::-1], d3: [(a, b)]}
        altered = r.replay(change, d2, 32)
        np.testing.assert_allclose(initial[d2], altered[d2], rtol=0, atol=1e-12)
        self.assertEqual(initial[d2][:, 0].tolist(), [0, 1, 2])
        with self.assertRaises(ValueError):
            r.replay({d3: panel[d3], d1: panel[d1]}, d1, 32)

    def test_weighted_paired_intervals_keep_equal_predictions(self):
        n = np.array([1, 10, 8, 31])
        scores = np.zeros((4, 2, 3))
        scores[:, :, 0] = np.column_stack([n, -n]) / 10
        for width in (1, 4, 8):
            self.assertEqual(r.intervals(scores, n, width), [[0.1, 0.1], [-0.1, -0.1]])
        # A block that covers every day once returns the exact pooled difference.
        scores[0, 0, 0] += 1
        self.assertEqual(r.intervals(scores, n, 4)[0], [0.12, 0.12])

    def test_published_counts_intervals_and_invariance(self):
        data = json.loads((r.HERE / "routing.json").read_text())
        self.assertEqual(data, json.loads((r.ROOT / "docs/showcase/routing.json").read_text()))
        self.assertEqual(data["selection"]["bouts"], 38091)
        self.assertEqual(data["selection"]["rule"], "EBB")
        for name, expected in zip(
            r.CAMPAIGNS, [(2751, 12885, 2974), (1909, 9863, 2977), (1118, 1537, 2051)], strict=True
        ):
            group = data["cohorts"][name]
            self.assertEqual(tuple(group[c]["bouts"] for c in r.CELLS), expected)
            self.assertEqual(sum(expected), group["all"]["bouts"])
            for j, metric in enumerate(data["metric_order"]):
                for cell, index in zip(r.CELLS, [0, 1, 1], strict=True):
                    self.assertEqual(group[cell][metric][2], group[cell][metric][index])
                avg = np.average([group[c][metric] for c in r.CELLS], axis=0, weights=expected)
                np.testing.assert_allclose(avg, group["all"][metric], atol=1.1e-8, rtol=0)
                lo, hi = group["all"]["gain_intervals"]["4"][j]
                self.assertLess(lo, hi)
                if name == "nz":
                    self.assertLess(lo, 0)
                    self.assertGreater(hi, 0)
                else:
                    self.assertGreater(lo, 0)


if __name__ == "__main__":
    unittest.main()
