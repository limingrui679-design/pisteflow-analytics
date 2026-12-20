# PisteFlow Analytics

How much can earlier competition results tell us about the next bout? PisteFlow orders results by date, sets Elo ratings before each competition day and evaluates their predictions on later results.

[**Change the bout mix and replay the scores**](https://limingrui679-design.github.io/pisteflow-analytics/) · [Browse 15 cases](docs/CASE_STUDIES.md) · [Project guide](PROJECT_GUIDE.md)

**[Do last season’s points improve Elo?](https://limingrui679-design.github.io/pisteflow-analytics/seasons.html)** Adding older ranking data improved average log loss over 33,359 bouts. The result changed direction with equal weight per host country. [Rebuild the six-file comparison](transfer/SEASONS.md).

**[What happens in a host country with no local history?](transfer/HOSTS.md)** Across 117 international tournaments in 32 host countries, the forecast combining Elo and win records beat tuned Elo by 0.00186 log loss per bout. Giving each host country equal weight put Elo ahead by 0.00007. Keeping results from other countries up to date helped in 30 of the 32 countries, a more consistent gain than changing models.

![Held-out Elo and even-odds log losses by competition stage](docs/showcase/stage-loss.png)

On 16,365 held-out bouts, pre-day Elo reached log loss 0.526, compared with 0.693 for even odds. The measured losses differed between pool bouts (0.529) and direct elimination (0.512). The explorer recomputes log loss and Brier score under different stage proportions. [Model card](reports/model-cards/competition-elo.json)

**[Inspect 40 history refits ↗](https://limingrui679-design.github.io/pisteflow-analytics/stress.html)** · 19 held-out dates · 40 history refits

Elo scored 0.543 log loss across 4,706 later results, against 0.571 for the win-record model. Its advantage survived all 40 participant deletions, including a complete refit of both histories each time. [Methods and results](validation/README.md)

**[Test international results ↗](https://limingrui679-design.github.io/pisteflow-analytics/transfer.html)** · 2 international divisions · 33,359 held-out results

Elo led the five original methods on log loss in both international divisions. The gap to the delayed blend was under 0.0011 in each. A different scoring rule changes the men’s ordering. [Methods and results](transfer/README.md)

**[Compare first meetings with rematches ↗](https://limingrui679-design.github.io/pisteflow-analytics/transfer.html#routing)** · 38,091 earlier bouts to select a rule, 38,065 later bouts to evaluate it

Use Elo when either fencer has no earlier result in the archive. Otherwise use the delayed blend. This rule reduced log loss by 0.00289 in men's international foil and 0.00188 in women's. In New Zealand it improved rematch forecasts but lost more on first meetings. [Selection, uncertainty and independent replay](transfer/ROUTING.md)

## How does the rating compare with a fencer’s win record?

With K = 32 fixed from the US study, pre-day Elo scored **0.543 log loss** on 4,706 New Zealand bouts across 19 dates. A smoothed win-record baseline scored 0.571 and even odds scored 0.693. The paired improvement over win records was 0.028, with a date-block bootstrap interval of 0.020–0.038. Split the results by pre-day experience to see the different sizes of the advantage. [Inspect the New Zealand transfer](https://limingrui679-design.github.io/pisteflow-analytics/#follow-up) · [Reproduction and assumptions](docs/ELO_TRANSFER.md)

## Reproduce

```bash
python scripts/stage_mix.py
python -m pip install -e .
pisteflow showcase list
```

## Public evidence

The access study links 54,608 memberships across 101 in-scope departments to French club data. Membership rate and active-establishment density had Spearman ρ 0.580 (95% department-bootstrap interval 0.425–0.707). [Data atlas](docs/DATA_ATLAS.md) · [Ranking and other cases](docs/REPRODUCIBILITY.md) · [Evidence contract](PROJECT_GUIDE.md#evidence-contract)
