import unittest

from transfer.season_points import aggregates, fit, prior_points, replay


class TestSeasons(unittest.TestCase):
    def test_duplicates(self):
        def row(person, points, tag="Foil"):
            return {
                "weapon": tag,
                "points": points,
                "season": "2018/2019",
                "category": "Senior",
                "id": person,
            }

        index, counts = prior_points(
            [row("a", 4), row("a", 6), row("b", 0), row("b", 0), row("c", 22, "Epee")]
        )
        self.assertEqual(index, {("b", "Senior", 2019): 0})
        self.assertEqual(counts, {"foil": 4, "keys": 2, "conflicts": 1})

    def test_end_is_not_visible_at_start(self):
        match = [("a", "b", 1)]
        days = [
            ("2019-01-01", [("2019-01-02", "UK", "A", match)]),
            ("2019-01-02", [("2019-01-02", "UK", "B", match)]),
            ("2019-01-03", [("2019-01-03", "FR", "C", match)]),
        ]
        points = {("a", "S", 2019): 999, ("a", "S", 2018): 0, ("b", "J", 2018): 111}
        rows = replay(days, dict.fromkeys("ABC", "S"), points, 1)
        self.assertEqual([x[3] for x in rows[:2]], [0, 0])
        self.assertGreater(rows[-1][3], 0)
        self.assertEqual([x[4:] for x in rows], [(0, 1)] * 3)
        self.assertEqual(replay(days, dict.fromkeys("ABC", "S"), points, 2)[0][5], 0)

    def test_no_future_labels(self):
        with self.assertRaises(ValueError):
            fit([(2019, "a", "USA", 1, 1, 2)], False)
        train = [(2018, "a", "USA", 0, 3, 1)]
        self.assertEqual(fit(train, False)["weight"], 0)
        self.assertGreater(fit(train, True)["weight"], 0)

    def test_ties_are_not_flips(self):
        x = [(2020, "Q", "IT", 0, 0, 1), (2020, "Q", "IT", 0, 2e-15, -1)]
        scores = aggregates(x)
        self.assertEqual((scores["correct_flips"], scores["wrong_flips"]), (0, 0))
        self.assertIsNone(scores["drop_host"])
