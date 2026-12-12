# PisteFlow Analytics

How much can earlier competition results tell us about the next bout? PisteFlow orders results by date, sets Elo ratings before each competition day and evaluates their predictions on later results.

[**Change the bout mix and replay the scores**](https://limingrui679-design.github.io/pisteflow-analytics/) · [Browse 15 cases](docs/CASE_STUDIES.md) · [Project guide](PROJECT_GUIDE.md)

![Held-out Elo and even-odds log losses by competition stage](docs/showcase/stage-loss.png)

On 16,365 held-out bouts, pre-day Elo reached log loss 0.526, compared with 0.693 for even odds. The measured losses differed between pool bouts (0.529) and direct elimination (0.512). The explorer recomputes log loss and Brier score under different stage proportions. [Model card](reports/model-cards/competition-elo.json)

## Reproduce

```bash
python scripts/stage_mix.py
python -m pip install -e .
pisteflow showcase list
```

## Public evidence

The access study links 54,608 memberships across 101 in-scope departments to French club data. Membership rate and active-establishment density had Spearman ρ 0.580 (95% department-bootstrap interval 0.425–0.707). [Data atlas](docs/DATA_ATLAS.md) · [Ranking and other cases](docs/REPRODUCIBILITY.md) · [Evidence contract](PROJECT_GUIDE.md#evidence-contract)
