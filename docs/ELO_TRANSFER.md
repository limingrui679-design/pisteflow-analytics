# Rating transfer and the win-record baseline

The US-selected update constant (K = 32, scale 400) starts the separate New Zealand ledger with fresh 1,500 ratings for each weapon, gender and athlete. Freeze ratings and the win/loss records at the beginning of each competition date. The comparator gives each athlete two prior wins and two prior losses. Divide the two athletes’ smoothed win odds to form match odds. This symmetric rule uses prior results without using opponent rating. Even odds supplies a second comparator. Predictions are evaluated on bouts from 2026 using athletes’ accumulated earlier history. The US-selected setting also happens to match the previously selected local NZ update.

The reader can distinguish matches with two previously observed fencers from those with at least one newcomer. A 4,000-draw bootstrap samples competition dates with replacement, retaining all bouts of a sampled date. The reported paired improvement is win-record log loss minus Elo log loss. It describes variability across observed dates and does not account for repeated athletes across dates.

[Raw public ledger at the pinned revision](https://raw.githubusercontent.com/nolanpetersonnz/FencingStatsNZ/3f944038a171533836fb2034194308920f338993/ingest/bouts.csv) · [Preparation and exclusions](../src/pisteflow/sources/fencingstatsnz.py) · [Grouped scores](showcase/elo-transfer.json)

Install the project, save the source CSV locally and run `python scripts/elo_transfer.py bouts.csv`. The script verifies the original SHA-256, replays all prior days, checks the existing full-panel Elo score and compares the published aggregates. Source identities and individual bout rows are kept out of the published output.
