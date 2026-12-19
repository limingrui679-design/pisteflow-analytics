# Which bouts benefit from a change of forecast?

A fencer can have a long record without ever having faced today's opponent. We separated those first meetings from rematches and replayed a rule that uses Elo for newcomers and a delayed blend for established fencers. It lowered log loss in both international foil divisions. In New Zealand, it helped on rematches and lost more on first meetings.

[Interactive comparison](https://limingrui679-design.github.io/pisteflow-analytics/transfer.html#routing) · [Aggregate data](routing.json) · [Implementation](routing.py) · [Checks](test_routing.py)

## Choice on earlier competition dates

Use the [original US-selected Elo coefficient](../reports/model-cards/competition-elo.json) of 32. Rebuild the two international divisions separately from 2014. The [pre-day replay](../validation/replay.py) computes a smoothed win-record probability and blends it with Elo using discounted differences in earlier daily mean log loss. Update only after the whole date finishes. The base forecasts keep learning as dates pass.

For each bout, record one of three mutually exclusive states at the start of the competition date.

| State | Evidence available before the date | Selected forecast |
|---|---|---|
| New | At least one fencer lacks any earlier result in the stream | Elo |
| First meeting | Both have earlier results, with none against each other | Delayed blend |
| Rematch | The pair met on an earlier date, in either order | Delayed blend |

The two-forecast, three-state design gives eight possible rules. Each candidate assigns one forecast per state. We compared the candidates using **38,091** bouts in 2017–18, pooling log loss by bout across the two international streams. Earlier dates supplied rating history. The selection function receives streams cut off on 31 December 2018. Equal scores favour Elo at the first differing state. The selected rule (`EBB` in table order) scored 0.556289, compared with 0.557919 for Elo throughout and 0.560439 for the blend throughout. The selection scores for all eight rules appear in the [JSON](routing.json).

This is a retrospective follow-up. The earlier five-model report helped motivate the rule family. The historical date cutoff isolates parameter selection, while a future competition would offer an untouched test of that research choice.

## Later results

Lower losses are better. Gain equals Elo loss minus the selected rule's loss. Intervals use paired competition dates.

| Test archive | Bouts / dates | Elo | Delayed blend | Rule | Log loss gain [95% interval] |
|---|---:|---:|---:|---:|---:|
| Men's international foil, 2019–21 | 18,610 / 57 | 0.54685 | 0.54726 | 0.54396 | +0.00289 [+0.00118, +0.00450] |
| Women's international foil, 2019–21 | 14,749 / 54 | 0.53761 | 0.53869 | 0.53572 | +0.00188 [+0.00062, +0.00293] |
| New Zealand, 2026 | 4,706 / 19 | 0.54295 | 0.54982 | 0.54338 | −0.00043 [−0.00289, +0.00147] |

The original [international](README.md) and [New Zealand](../validation/README.md) comparisons keep their original denominators. The replay checks the old forecast scores again after combining first meetings and rematches into their previous “both seen” group. The new ledger holds aggregate scores only.

| Archive | New | First meetings | Rematches | First-meeting gain | Rematch gain |
|---|---:|---:|---:|---:|---:|
| Men's international foil | 2,751 | 12,885 | 2,974 | +0.00241 | +0.00762 |
| Women's international foil | 1,909 | 9,863 | 2,977 | +0.00178 | +0.00345 |
| New Zealand | 1,118 | 1,537 | 2,051 | −0.00662 | +0.00398 |

**New Zealand as a separate source.** Apply the same rule without selecting on the New Zealand results. Start the rating histories afresh from that ledger's earlier dates and keep identities separate by weapon and gender. Across 1,537 first meetings the rule lost 0.00662 per bout. Its 0.00398 gain on 2,051 rematches covered only part of that loss. On Brier score the overall ranking switched, with the rule at 0.18321 and Elo at 0.18347. Both aggregate intervals include zero. The histories describe appearances in these archives, so a new entrant may have competed elsewhere.

**Uncertainty.** Keep the pre-day scores and selected rule fixed. For each archive, sample 5,000 sets of circular four-date blocks with replacement. Truncate to the original date count and sum paired loss differences over the same bouts, divided by the resampled bout count. The 2.5th and 97.5th percentiles describe sensitivity to date composition. Preserve the same date draws for every state and metric. One- and eight-date alternatives are available in the interactive view. Recurring fencers and overlapping histories limit independence. The intervals condition on selection and training. A zero interval for newcomers follows directly from assigning Elo in that state.

## Reproduce

Use Python 3.12 from the repository root. The script verifies all three source hashes before parsing their files. Retain the source data locally. The New Zealand [source permissions](../src/pisteflow/sources/fencingstatsnz.py) and the two [international source locks](results.json) apply.

```sh
python -m pip install -e .
dir=$(mktemp -d)
base=https://raw.githubusercontent.com/amichaelsen/fie-fencing-dataset/4b0511eba35eafd85c9be48ededaa1ff1bd546eb/final_output
curl -fsSL --retry 3 "$base/all_mens_foil/all_mens_foil_bout_data_May_12_2021.csv" -o "$dir/men.csv"
curl -fsSL --retry 3 "$base/all_womens_foil/all_womens_foil_bout_data_May_13_2021.csv" -o "$dir/women.csv"
curl -fsSL --retry 3 https://raw.githubusercontent.com/nolanpetersonnz/FencingStatsNZ/3f944038a171533836fb2034194308920f338993/ingest/bouts.csv -o "$dir/nz.csv"
python -m unittest transfer.test_routing
python transfer/routing.py "$dir/men.csv" "$dir/women.csv" "$dir/nz.csv" --check
```

The check recomputes the study and compares both archived copies byte for byte. The separate `--write` mode rebuilds just those two aggregate files. Its tests cover repeated same-day opponents, identity scopes, time order, empty cells, exact rule ties, date-level weighting and the three archive totals.
