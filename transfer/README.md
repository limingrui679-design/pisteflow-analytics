# Does a rating advantage travel?

2 international divisions · 33,359 held-out results

Elo led the five original methods on average log loss in both international divisions. The gap to the delayed blend was under 0.0011 in each. A different scoring rule changes the men’s ordering.

**[Follow-up on first meetings and rematches](ROUTING.md)** · A rule selected on earlier competition dates lowered loss in both international divisions. Its advantage disappeared in the New Zealand replay. The five-method comparison below remains available in full.

![Predicting results before the day starts, Mean log loss](comparison.svg)

Resampling four consecutive dates at a time gives ranges that include zero for the blend’s advantage over Elo. The histories start in 2014. Competitors can recur across dates.

[Interactive comparison](https://limingrui679-design.github.io/pisteflow-analytics/transfer.html) · [Competition archive](https://github.com/amichaelsen/fie-fencing-dataset/tree/4b0511eba35eafd85c9be48ededaa1ff1bd546eb) · [Replay](replay.py) · [All results](results.json)

## How the comparison works

1. Use the original US-selected K of 32. Start ratings afresh in each division and warm up through 2018. Reject duplicate match keys and remove 1,606 tied scorelines whose winner field is ambiguous.
2. Predict all 2019–21 results before updating any ratings that day. The delayed blend weights Elo and smoothed odds using earlier daily losses. Reversing rows within a day must leave mean loss unchanged.
3. Compare all matches, matches where both fencers have prior results, debut exposure and individual years. Resample circular four-date blocks 3,000 times with scores held fixed. The central 95% range describes date composition.

Install PisteFlow with the analysis dependencies. Save [men’s data](https://raw.githubusercontent.com/amichaelsen/fie-fencing-dataset/4b0511eba35eafd85c9be48ededaa1ff1bd546eb/final_output/all_mens_foil/all_mens_foil_bout_data_May_12_2021.csv) as `men.csv` and [women’s data](https://raw.githubusercontent.com/amichaelsen/fie-fencing-dataset/4b0511eba35eafd85c9be48ededaa1ff1bd546eb/final_output/all_womens_foil/all_womens_foil_bout_data_May_13_2021.csv) as `women.csv`. Both SHA-256 digests are verified. The report retains aggregate scores only. Returning means both individuals had at least one previous date of competition, even if they never met each other.

Select the 40 most active entrants in each division using pre-2019 appearances, with ID as tie-breaker. Remove each entrant separately from all dates, then rebuild both rating histories and the blend. Compare against original predictions restricted to the identical surviving test matches. Propagation is the change in blend advantage after holding the test set fixed. Elo has lower mean log loss in all 80 refits.

Run from the repository root.

```sh
python transfer/replay.py men.csv women.csv --check
```

## Results by condition

### Men · All

18,610 held-out results. Lower is better. Full-panel range for Elo loss minus blend loss spans -0.00365 to 0.00219.

| Comparison | Log loss | Brier score |
|---|---:|---:|
| Elo | 0.54685 | 0.18483 |
| Smoothed odds | 0.56378 | 0.19157 |
| Half mix | 0.54899 | 0.18544 |
| Delayed blend | 0.54726 | 0.18479 |
| Coin flip | 0.69315 | 0.25000 |

### Men · Both seen

15,859 held-out results. Lower is better. Only earlier dates inform each prediction.

| Comparison | Log loss | Brier score |
|---|---:|---:|
| Elo | 0.53518 | 0.17975 |
| Smoothed odds | 0.54176 | 0.18205 |
| Half mix | 0.53231 | 0.17821 |
| Delayed blend | 0.53179 | 0.17809 |
| Coin flip | 0.69315 | 0.25000 |

### Men · At least one new

2,751 held-out results. Lower is better. Only earlier dates inform each prediction.

| Comparison | Log loss | Brier score |
|---|---:|---:|
| Elo | 0.61415 | 0.21411 |
| Smoothed odds | 0.69071 | 0.24648 |
| Half mix | 0.64519 | 0.22713 |
| Delayed blend | 0.63642 | 0.22341 |
| Coin flip | 0.69315 | 0.25000 |

### Men · 2019

13,014 held-out results. Lower is better. Only earlier dates inform each prediction.

| Comparison | Log loss | Brier score |
|---|---:|---:|
| Elo | 0.54483 | 0.18392 |
| Smoothed odds | 0.56610 | 0.19249 |
| Half mix | 0.54893 | 0.18532 |
| Delayed blend | 0.54664 | 0.18444 |
| Coin flip | 0.69315 | 0.25000 |

### Men · 2020

4,545 held-out results. Lower is better. Only earlier dates inform each prediction.

| Comparison | Log loss | Brier score |
|---|---:|---:|
| Elo | 0.54742 | 0.18499 |
| Smoothed odds | 0.54976 | 0.18572 |
| Half mix | 0.54267 | 0.18291 |
| Delayed blend | 0.54275 | 0.18300 |
| Coin flip | 0.69315 | 0.25000 |

### Men · 2021

1,051 held-out results. Lower is better. Only earlier dates inform each prediction.

| Comparison | Log loss | Brier score |
|---|---:|---:|
| Elo | 0.56942 | 0.19537 |
| Smoothed odds | 0.59569 | 0.20554 |
| Half mix | 0.57706 | 0.19791 |
| Delayed blend | 0.57443 | 0.19692 |
| Coin flip | 0.69315 | 0.25000 |

### Women · All

14,749 held-out results. Lower is better. Full-panel range for Elo loss minus blend loss spans -0.00354 to 0.00069.

| Comparison | Log loss | Brier score |
|---|---:|---:|
| Elo | 0.53761 | 0.18062 |
| Smoothed odds | 0.55576 | 0.18772 |
| Half mix | 0.54054 | 0.18150 |
| Delayed blend | 0.53869 | 0.18081 |
| Coin flip | 0.69315 | 0.25000 |

### Women · Both seen

12,840 held-out results. Lower is better. Only earlier dates inform each prediction.

| Comparison | Log loss | Brier score |
|---|---:|---:|
| Elo | 0.53046 | 0.17759 |
| Smoothed odds | 0.53931 | 0.18065 |
| Half mix | 0.52900 | 0.17655 |
| Delayed blend | 0.52829 | 0.17636 |
| Coin flip | 0.69315 | 0.25000 |

### Women · At least one new

1,909 held-out results. Lower is better. Only earlier dates inform each prediction.

| Comparison | Log loss | Brier score |
|---|---:|---:|
| Elo | 0.58571 | 0.20102 |
| Smoothed odds | 0.66642 | 0.23526 |
| Half mix | 0.61816 | 0.21481 |
| Delayed blend | 0.60861 | 0.21073 |
| Coin flip | 0.69315 | 0.25000 |

### Women · 2019

10,351 held-out results. Lower is better. Only earlier dates inform each prediction.

| Comparison | Log loss | Brier score |
|---|---:|---:|
| Elo | 0.52958 | 0.17713 |
| Smoothed odds | 0.54921 | 0.18484 |
| Half mix | 0.53340 | 0.17831 |
| Delayed blend | 0.53135 | 0.17753 |
| Coin flip | 0.69315 | 0.25000 |

### Women · 2020

3,486 held-out results. Lower is better. Only earlier dates inform each prediction.

| Comparison | Log loss | Brier score |
|---|---:|---:|
| Elo | 0.56226 | 0.19139 |
| Smoothed odds | 0.57354 | 0.19564 |
| Half mix | 0.56175 | 0.19101 |
| Delayed blend | 0.56073 | 0.19067 |
| Coin flip | 0.69315 | 0.25000 |

### Women · 2021

912 held-out results. Lower is better. Only earlier dates inform each prediction.

| Comparison | Log loss | Brier score |
|---|---:|---:|
| Elo | 0.53454 | 0.17911 |
| Smoothed odds | 0.56224 | 0.19007 |
| Half mix | 0.54050 | 0.18140 |
| Delayed blend | 0.53770 | 0.18032 |
| Coin flip | 0.69315 | 0.25000 |

### Men · deletion

18,475–18,610 retained results. Blend wins 0 of 40 refits. Positive gaps favour the blend. The chart shows the maximum absolute gap in each row.

| Comparison | Min × 10⁴ | Mean × 10⁴ | Max × 10⁴ |
|---|---:|---:|---:|
| Refit | -5.6170 | -4.1665 | -2.8814 |
| Matched | -5.5668 | -4.1646 | -2.5883 |
| Propagation | -0.6337 | -0.0019 | 0.6330 |

### Women · deletion

14,631–14,737 retained results. Blend wins 0 of 40 refits. Positive gaps favour the blend. The chart shows the maximum absolute gap in each row.

| Comparison | Min × 10⁴ | Mean × 10⁴ | Max × 10⁴ |
|---|---:|---:|---:|
| Refit | -12.0774 | -10.9765 | -10.0228 |
| Matched | -12.4610 | -10.9837 | -9.7653 |
| Propagation | -1.0686 | 0.0071 | 0.6648 |
