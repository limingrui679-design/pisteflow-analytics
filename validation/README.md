# Could a few regulars explain the result?

19 held-out dates · 40 history refits

Elo scored 0.543 log loss across 4,706 later results, against 0.571 for the win-record model. Its advantage survived all 40 participant deletions, including a complete refit of both histories each time.

![Prediction loss on later dates, Log loss · lower is better](comparison.svg)

The adaptive mixture comes close when both participants have a history. With a newcomer, it falls further behind Elo. Keep the simpler rating as the reference.

[Interactive comparison](https://limingrui679-design.github.io/pisteflow-analytics/stress.html) · [Pinned NZ results](https://github.com/nolanpetersonnz/FencingStatsNZ/tree/3f944038a171533836fb2034194308920f338993) · [Replay](replay.py) · [All results](results.json)

## How the comparison works

1. Use the published US-selected K of 32 and the New Zealand history before each competition date. Reproduce all three previously reported Elo and smoothed record comparisons from the pinned ledger. Score from January 2026 onward.
2. Compare a 50/50 probability mixture with an online blend. Set its daily odds for Elo to exp(−D), where D is the discounted difference in daily mean log losses. Update after the whole day with a 12-date half-life. Reversing within-date order must preserve the metrics.
3. Rank participants on activity before the test starts. For each of the first 40, remove their full history, including all test events, then replay from the beginning. Rebuild both eligibility groups. The ranges are deletion diagnostics. No names or event-level derivatives are published.

Install the repository with its data dependencies. The pinned hash is checked before parsing the input.

Run from the repository root.

```sh
curl -fLsS https://raw.githubusercontent.com/nolanpetersonnz/FencingStatsNZ/3f944038a171533836fb2034194308920f338993/ingest/bouts.csv -o /tmp/nz-bouts.csv
python validation/replay.py --check /tmp/nz-bouts.csv
```

## Results by condition

### All bouts

4,706 paired outcomes. A positive deletion gain favours that method over Elo. The last column counts refits beating Elo.

| Comparison | Log loss | Deletion gain | Wins / 40 |
|---|---:|---:|---:|
| Elo | 0.5429 | +0.0000 to +0.0000 | 0 |
| Record | 0.5713 | -0.0296 to -0.0271 | 0 |
| Half mix | 0.5515 | -0.0091 to -0.0080 | 0 |
| Date mix | 0.5498 | -0.0074 to -0.0065 | 0 |
| Even odds | 0.6931 | -0.1517 to -0.1457 | 0 |

### Both seen before

3,588 paired outcomes. A positive deletion gain favours that method over Elo. The last column counts refits beating Elo.

| Comparison | Log loss | Deletion gain | Wins / 40 |
|---|---:|---:|---:|
| Elo | 0.5152 | +0.0000 to +0.0000 | 0 |
| Record | 0.5295 | -0.0155 to -0.0132 | 0 |
| Half mix | 0.5167 | -0.0021 to -0.0010 | 0 |
| Date mix | 0.5158 | -0.0011 to -0.0002 | 0 |
| Even odds | 0.6931 | -0.1802 to -0.1728 | 0 |

### At least one new

1,118 paired outcomes. A positive deletion gain favours that method over Elo. The last column counts refits beating Elo.

| Comparison | Log loss | Deletion gain | Wins / 40 |
|---|---:|---:|---:|
| Elo | 0.6320 | +0.0000 to +0.0000 | 0 |
| Record | 0.7055 | -0.0753 to -0.0712 | 0 |
| Half mix | 0.6633 | -0.0321 to -0.0302 | 0 |
| Date mix | 0.6592 | -0.0280 to -0.0262 | 0 |
| Even odds | 0.6931 | -0.0634 to -0.0587 | 0 |
