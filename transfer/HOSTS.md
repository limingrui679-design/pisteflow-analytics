# Can a forecast travel to a country with no local results?

**The choice of model depends on whose forecast counts most.** In 33,359 bouts across 117 international foil tournaments, switching between Elo and a blend of Elo and win records improved mean log loss by **0.00186 per bout**. Giving every host country equal weight put Elo ahead by **0.00007**. Updating the forecasts with results from other countries produced a larger, more consistent improvement in 30 of the 32 hosts.

[Event scores and selection records](hosts.json) · [Replay](hosts.py) · [Independent implementation](check_hosts.py) · [Tests](test_hosts.py) · [Previous date-based comparison](ROUTING.md)

## Where to invest in a new deployment

The same 2019–21 bouts receive five forecasts. Log loss and Brier score both reward lower values. The first two rows coincide because every training fold selected K = 32.

| Information available before the tournament | Log loss | Brier |
|---|---:|---:|
| Elo with the original US coefficient, no host history | 0.548812 | 0.185544 |
| Elo tuned on other hosts, no host history | 0.548812 | 0.185544 |
| Same coefficient, route by experience, no host history | 0.546952 | 0.184532 |
| Same route, history from other hosts frozen at the end of 2018 | 0.568231 | 0.193436 |
| Same route, rolling history from all hosts including local events | 0.540378 | 0.181731 |

An operator with access to overseas results gains **0.02128** in average log loss by keeping them current. Adding earlier local results supplies another **0.00657** on average, helping in 23 hosts, tying in four and hurting in five. These are paired replays on the same events. A host identifies the location of a competition. Athletes can travel and reappear in multiple countries.

## Why the comparison changes sign

The table reports tuned Elo log loss minus routed log loss, with a positive value favouring the route. Compute a mean within each tournament or country before giving those units equal weight. The pooled country calculation combines both divisions within a country first.

| Panel | Bouts | Tournaments | Hosts | Per bout | Per tournament | Per host |
|---|---:|---:|---:|---:|---:|---:|
| Full archive | 33,359 | 117 | 32 | +0.001860 | +0.001499 | −0.000070 |
| Men | 18,610 | 59 | 30 | +0.002235 | +0.001341 | −0.000359 |
| Women | 14,749 | 58 | 31 | +0.001387 | +0.001659 | −0.000951 |
| Outside the US | 32,150 | 113 | 31 | +0.002045 | +0.001610 | +0.000026 |

Host sizes ranged from 60 bouts in Costa Rica to 4,628 in Italy. Routing won in 18 countries. Omitting any single country left the per-bout gain between +0.001594 and +0.002045. The equal-host lead was fragile. Excluding US tournaments, a useful check given the original US coefficient choice, changed the sign again.

**How much would the mix have to change?** Hold every within-country score fixed and reassign probability mass among observed hosts until the two policies tie. For the observed bout mix, at least **6.707%** of the total weight must move. For equal host weights, **0.176%** suffices. Those are sensitivity thresholds for these scores. The Ghana estimate, which sets one extreme, comes from just 66 bouts.

For a starting distribution p and host gains g, minimise half the sum of absolute weight changes subject to nonnegative weights summing to one and a zero weighted gain. Give the incumbent leader's gain a positive sign, then transfer weight from the highest remaining gain to the lowest. Each unit moved this way reduces the lead as much as possible. The ledger records every transfer. An independent linear programme checks the minimum and the resulting tie across four panels, four comparisons and two starting distributions. The optimisation keeps the existing hosts and their outcomes fixed. Sampling uncertainty, repeated fencers and changes within a country remain separate questions.

## How the host exclusion works

1. Join both [bout and tournament archives](https://github.com/amichaelsen/fie-fencing-dataset/tree/4b0511eba35eafd85c9be48ededaa1ff1bd546eb/final_output) within division by tournament ID. Check the start date, weapon, gender, unique pool pair and winner. Exclude 1,606 tied scorelines as in the earlier study. Women's event 2018-1377 in Denmark has a recorded end one year before its start. Quarantine its 96 decisive training bouts. All 33,359 later bouts remain eligible.
2. For each of 32 test hosts, remove **all** its tournaments from history and validation across both divisions. This exclusion continues during testing. Maintain independent rating and opponent histories for each division. A separate full-history comparator restores local results while holding the host-excluded model choice fixed.
3. Use earlier results starting in 2014 to forecast each event on its start date. A tournament's outcomes become available only after its end date. Apply Elo changes using the opening forecast, accumulate wins and losses and record past matchups. Events closing together get one shared debt update. This convention guards against overlaps. The archive has calendar dates and lacks actual feed timestamps.
4. Select K from 8, 16, 32 and 64 by pooled non-host Elo log loss in 2017–18. At that same K choose the lower-loss forecast in each of three experience groups. Break exact ties in favour of smaller K and Elo. All 32 folds select Elo on debuts and the delayed blend on first meetings between known athletes and on rematches. Each fold uses 33,184 to 37,995 validation bouts. The rule family builds on the previous retrospective study.
5. Start Elo ratings equal. Form each athlete's win odds with two prior wins and losses, then normalise the pair of odds. The blend gives Elo weight 1 / (1 + exp(D)), with D the sum of daily mean Elo loss minus win-record loss, discounted with a half-life of 12 closing dates. Clip D to [−20, 20] for the weight. A frozen comparator stops all updates after 2018. Route selection remains fixed during testing.

## Reproduce

Use Python 3.12 and the project dependencies. The two scripts read four hash-locked CSVs and keep individual results local. The second computes probabilities for one fixed player order per bout, processes openings and closings separately and checks the selected K, rule and both scores for all 117 events. In the ledger, each event contains **sums** in method order, with log loss followed by Brier score. Divide by its bout count for means.

```sh
python -m pip install -e .
dir=$(mktemp -d)
base=https://raw.githubusercontent.com/amichaelsen/fie-fencing-dataset/4b0511eba35eafd85c9be48ededaa1ff1bd546eb/final_output
for kind in bout tournament; do
  suffix=""
  if [ "$kind" = tournament ]; then suffix="-events"; fi
  curl -fsSL --retry 3 "$base/all_mens_foil/all_mens_foil_${kind}_data_May_12_2021.csv" -o "$dir/men$suffix.csv"
  curl -fsSL --retry 3 "$base/all_womens_foil/all_womens_foil_${kind}_data_May_13_2021.csv" -o "$dir/women$suffix.csv"
done
python -m unittest transfer.test_hosts
python transfer/hosts.py "$dir" --check
python transfer/check_hosts.py "$dir"
```
