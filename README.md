# soccer-futures-model

Prices season outcomes for Major League Soccer: who wins the Supporters' Shield, who makes the playoffs, who lifts the cup. The live version runs every morning and keeps a record of how its prices compare with the market. This repository holds the engine, the ratings, and the backtests.

![2025 season: forecast against the final table](docs/demo_2025.png)

## What it does

1. Rates every club with a Kalman filter fed by bookmaker closing lines, blended 85/15 with expected goals.
2. Simulates the rest of the season with the real tiebreakers and playoff bracket. The live run uses 200,000 seasons.
3. Turns the simulated seasons into a probability for each market.
4. Scores those probabilities against what happened.

## Why I built it

Futures markets are thin and slow to move. I wanted to know whether a simple, well calibrated model could price them as well as the market does, and where it falls short.

## Results

**You can reproduce these.** `scripts/demo.py` prices a past season from the middle of the year, using only data from before that date, then compares with the final table.

| Season | Priced on | Points error per club | Playoff log loss | Flat guess |
|---|---|---|---|---|
| 2021 | Aug 8 | 7.7 | 0.699 | 0.692 |
| 2022 | Jul 4 | 5.0 | 0.401 | 0.693 |
| 2023 | Jun 14 | 5.6 | 0.341 | 0.664 |
| 2024 | Jun 19 | 6.2 | 0.344 | 0.664 |
| 2025 | Jun 14 | 5.5 | 0.302 | 0.673 |

Lower is better. "Flat guess" gives every club the same playoff chance.

2021 is the failure. The model gave Vancouver a 1% chance of the playoffs and LAFC 95%. Vancouver made it and LAFC missed. It was too confident that mid-season form would hold, and one 1% miss costs more than a dozen good calls earn.

The ratings themselves track the market closely. Over 2024 and 2025 (1,003 games), the rating gap a week before kickoff sat within 0.23 goals of the closing line. A plain least squares fit on the same data managed 0.26. Run `scripts/close_track.py` to check.

One caveat: the settings were tuned on 2012 to 2025, so these seasons are not fully out of sample. The ratings at each date use only earlier data.

**From the live system, which needs data I cannot share:**

* On 43 MLS matches priced before kickoff in late 2026, the model's log loss was 0.9506 and the closing line's was 0.9523. That is a tie, not a win. Matching the close with public inputs was the goal.
* Ratings landed within 0.21 goals of the closing line a week ahead of each game.
* Porting the model to Liga MX, with a different season format and bracket, took three weeks.

## How to run it

You need Python 3.11 or newer on macOS or Linux.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 scripts/demo.py                                  # 2025 from matchweek 17, about 20 seconds the first time
python3 scripts/demo.py --season 2023 --matchweek 10 --chart
python3 tests/run_tests.py                               # 153 checks on synthetic data
```

Longer runs:

```bash
python3 scripts/close_track.py --name track --seasons 2024,2025 --lags 7   # how closely the ratings follow the closing line
python3 scripts/backtest_season.py ratings --name grid --seasons 2025     # rest of season backtest
```

## Layout

* `sim/`: goal model, Kalman filter, season engine, standings, playoffs, markets
* `scripts/`: the demo, the full run, ratings, and the two backtests
* `tests/`: one script, synthetic inputs only
* `config.json`: every setting, each with a dated note on the evidence behind its value
* `docs/METHOD.md`: the full method
* `data/`: schedule, results, 15 seasons of closing lines, and expected goals

## What is not here

The live system also pulls licensed odds, applies my weekly hand adjustments, and publishes a page. None of that is in this repository. The code here runs end to end on public data.

## Data

Historical results and closing odds come from football-data.co.uk. Expected goals come from American Soccer Analysis. Results and schedule come from ESPN.

## How it was built

I wrote the spec, chose the method, and made every modeling decision. Claude Code wrote most of the code. Each setting in `config.json` records the test I ran and the date I set it.
