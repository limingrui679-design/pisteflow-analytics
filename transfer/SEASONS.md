# Do earlier season points improve a bout forecast?

**Older points helped on average over 33,359 bouts, but the gain was small and changed sign in later years.** The first question is what the extra information adds after recalibrating Elo. The second is how often that information was available for both opponents.

[Compare the seasons](https://limingrui679-design.github.io/pisteflow-analytics/seasons.html) · [All scores](season_points.json) · [Replay](season_points.py) · [Independent reconstruction](check_season_points.py)

## One decision before seeing the next division

Use the two foil divisions in the [six frozen tables](https://github.com/amichaelsen/fie-fencing-dataset/tree/4b0511eba35eafd85c9be48ededaa1ff1bd546eb/final_output). Each division has a bout file, a tournament calendar and an annual ranking archive. Draws and a tournament with an impossible end date follow the [same exclusions](HOSTS.md). Compute Elo separately in each division with K = 32. A match changes ratings only after its tournament has finished. Every event starting on the closing date still sees the older ratings.

For an event starting in calendar year Y, join only the exact season ending in Y−1, matching division, fencer ID, foil and category. Exclude other weapons. Collapse repeats when points agree. Discard the one conflicting key in the men's file. A reported zero is a usable value. The ranking files are historical snapshots and contain no publication timestamps. This reconstruction measures the value of archived information under an explicit lag assumption. It cannot establish availability on any particular day. Training and scoring can include the same athletes and hosts. [Excluding a host](HOSTS.md) answers a different question.

1. In 2017–18 choose a multiplier for the Elo log odds from 0.5 to 1.5 in increments of 0.125 by minimum log loss. Keep the underlying Elo updates unchanged.
2. Use a second grid from 0 to 1 in increments of 0.05. Blend the scaled log odds with the difference of the two log(1 + points) values. Choose the weight by log loss on the eligible calibration bouts. Both grids prefer the smaller value on ties.
3. Transfer the two coefficients learned from men to women's events in 2019–21 and vice versa. Never carry individual ratings between divisions. Both directions select 1.125 and 0.10 under the primary rule. All 21,746 men's and 16,249 women's calibration bouts inform the scale. The mix uses 6,251 and 4,494 complete pairs respectively.

## Coverage changes the answer

The primary rule keeps calibrated Elo whenever one or both point totals are missing. Of 33,359 later bouts, 13,003 have both values, 13,836 have one, and 6,520 have neither. Every comparison uses the same test bouts. Log loss is 0.542833 for raw Elo, 0.542359 for calibrated Elo and 0.542013 after adding older points. Brier score falls from 0.182859 to 0.182713 against calibrated Elo. Across all 117 tournaments, 213 strict favorite changes corrected an error and 196 introduced one. Near ties within 10⁻¹² of zero log odds are excluded from both counts.

| Scope | Bouts | Calibrated Elo loss less blended loss |
|---|---:|---:|
| 2019 | 23,365 | +0.000945 |
| 2020 | 8,031 | −0.000857 |
| 2021, partial | 1,963 | −0.001865 |
| All, weighted by bout | 33,359 | +0.000346 |
| Both point totals available | 13,003 | +0.000887 |

Giving each tournament equal weight yields +0.000257. At equal weight for each host country the difference is −0.000044, with 16 countries on either side. Dropping one host at a time from the **score** leaves the per-bout difference between +0.000235 and +0.000430. These omissions keep the fitted forecasts fixed. No independence between bouts is assumed.

A two-year lag reduces the primary per-bout gain to +0.000147. With a one-year lag, replacing missing entries with zero leaves +0.000118, and omitting one country can reverse that sign. The zero and longer-lag settings each repeat the two-stage selection on the same earlier periods. The later years show why a pooled gain alone is a poor reason to add a new feed.

## Reproduce

Use the four bout and event files and the download commands in [HOSTS.md](HOSTS.md#reproduce). Keep the same `base` and `dir` shell variables.

```sh
curl -fsSL --retry 3 "$base/all_mens_foil/all_mens_foil_fencer_rankings_data_May_12_2021.csv" -o "$dir/mens-rank.csv"
curl -fsSL --retry 3 "$base/all_womens_foil/all_womens_foil_fencer_rankings_data_May_13_2021.csv" -o "$dir/womens-rank.csv"
python -m unittest transfer.test_season_points
python -m transfer.season_points "$dir" --check
python -m transfer.check_season_points "$dir"
node seasons-page.test.cjs
```

The second implementation reconstructs winner-oriented arrays, updates ratings by event using vector counts and searches the calibration grids separately in probability space. It checks all eight transferred policies and 36 panels. The published files contain aggregate scores only.
