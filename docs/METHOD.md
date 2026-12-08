# The method

This describes the full system as it runs each morning. This repository holds the engine, the ratings and the backtests.
The live odds feeds, the hand adjustments and the web page it publishes are not included, so some files named below are
absent here. `config.json` is the source of truth for every setting, and each one carries a dated note.

## 1. Ratings (`scripts/refresh_ratings.py`, `sim/kalman.py`, `sim/ratings.py`)
A rating is a club's strength in goals of expected margin against a league-average side on a neutral pitch, centred at zero
over the 30 clubs.

- **Market source (85%)**: a Kalman filter over every Pinnacle close on file, 2012-2026 (`rating_method kalman`). Each close's
  target `gd_fit` is the expected margin implied by the devigged three-way price at the match's own total (the main Asian
  handicap wins where it exists), net of the league home edge as fitted month by month (90-day half-life) and the home club's
  delta (`data/ratings/home_edges.csv`, `club_home_edge_enabled`). One random-walk strength per club: process sd
  `kalman_q_day` 0.03 per day (gaps capped at 30 days), close sd `kalman_s` 0.25. Any league-wide gap of 45 days or more is
  treated as an off-season: strengths revert 25% toward the mean (`kalman_off_shrink` 0.75) and variance grows by
  `kalman_q_off` 0.10. The 2026 World Cup pause (53 days) triggered this on Jul 16; measured 2026-10-19, that tracks the
  close better afterwards than not shrinking (0.278 v 0.291 goals rmse a week out), so it stays.
- **Full-health ratings** (`factors_enabled`, ON since 2026-10-19, `sim/factors.py`): every close and posted line
  enters the filter net of the match-day factors it was pricing (missing regulars' value x `factor_abs` -0.40, rest difference
  x +0.005, short week -0.031, eliminated -0.19), so a rating is the club's full-strength level; each remaining fixture gets its
  own factors added back (absences from the live injury list valued in `data/ratings/absence_values.csv`; an undated short "out"
  counts 1.0 / 0.84 / 0.63 of its cost in the club's 1st / 2nd / 3rd+ game after the run, `still_out_curve`, since 2026-11-23; rest from the
  schedule, eliminated status as of the run date). The injury tier layer stays off (it would count absences twice).
- **Results nudge** (`kalman_nudge_k` 0.01, since 2026-11-23): after each league close, both clubs' filter states move by 0.01 x
  clip(actual margin - the close's expected margin, -3, +3); playoff results do not nudge (scripts/studies/nudge).
- **Posted lines in the fit** (`posted_in_fit`): the current round's Pinnacle lines fetched within 3 days enter as
  measurements with sd 0.40 (`kalman_s_posted`, 0.22 until 2026-10-28). Closes for the same fixture replace them once captured.
- **xG source (15%)**: weighted least squares on ASA match xG difference (half-life 45 days, ridge `ridge_lambda` 0.5),
  rescaled to the market source's spread (`sim.ratings.xg_fit`).
- **Blend**: `data/ratings/source_config.csv` weights (0.85 / 0.15), re-centred. Regenerated every run, never edited.
- **Hand adjustments**: in goals, on top of the blend, in `data/ratings/hand_log.csv` (weeks Tuesday to Monday ET,
  a week carries the previous week's values until saved). `adjustments.csv` is only for dated fixture-window rows; an
  open-ended row there would be added on top of the log.
- **Expansion prior**: a club with fewer than 10 closes is blended toward -0.25 (`expansion_prior_rating`), which is also
  the filter's prior mean for a new club.
- Order of precedence for one match's close: OpticOdds Pinnacle close > the 10-minute capture (`pinnacle_last`) >
  football-data's market-average close (`avg_close`). 34 games of 2026 (Aug 16 to Oct 1) have only the average close.

## 2. Match engine (`sim/engine.py`)
g = R_home - R_away + home_edge_goals (0.44) + club delta + fixture hand + layers + the fixture's full-health factors. A fixture with a fresh posted Pinnacle line
is priced off the line (`posted_line_shrink` 1.0: g = g_pinnacle), but only from 2 days before the game (`posted_line_lead_days` 2,
since 2026-12-07; before that the line is shown and the game is priced off the ratings, and the line does not enter the ratings). Total T: the posted total, else the league base plus both
clubs' offsets (`team_totals_enabled`, half-life 30, ridge 0.25, clipped to 2.0-4.5). Home mean = max(T/2 + g/2, 0.15),
away mean = max(T/2 - g/2, 0.15); a shared Poisson component (mean 0.10) is added to both sides; Dixon-Coles rho -0.05 on the
four low scorelines (draws). Knockouts: a level Wild Card or Round One game is a coin flip (straight to penalties); a level semi, conference
final or MLS Cup plays 30 minutes of extra time first (a mini-match at a third of the goal means, no Dixon-Coles), then the coin; best-of-three = majority of three.

## 3. Season engine (`sim/season.py`, `sim/standings.py`, `sim/playoffs.py`, `sim/markets.py`)
200,000 seasons, seed 20260. Per season one rating draw per club ~ N(rating, `rating_sd` 0.15; 0.10 until 2026-10-28); every unplayed fixture in date
order with real results locked in; after each simulated match both ratings move by clip(0.01 x surprise, ±0.10)
(`drift_k_sim`, `drift_cap`), surprise = actual margin minus the margin the dice used; real results never feed drift.
**Dead-club dock**: once a club is mathematically out of the playoffs inside a simulated season its rating drops 0.5 goals
(`dead_dock_goals`), except clubs already under 2% playoff odds entering the run (`dead_dock_min_odds`, a quick pre-pass).
**Standings**: points, wins, goal difference, goals for, head-to-head inside the conference (`tiebreak_h2h`), fewest
disciplinary points (`disc_points_enabled`, `data/discipline/`), away gd, away gf, home gd, home gf, coin toss.
**Playoffs**: 9 per conference; 8 v 9 Wild Card hosted by the 8 seed; Round One best-of-three 1 v WC, 2 v 7, 3 v 6, 4 v 5
(higher seed hosts games 1 and 3); single-match semis and finals hosted by the higher seed; MLS Cup hosted by the better
regular-season record. Every playoff match is played at the two clubs' team total (base + both offsets, clipped 2.0-4.5, as
in the regular season) with the league home edge; a drawn Wild Card or Round One game is a coin flip, a drawn semi, final or Cup goes to
extra time then the coin (since 2026-10-25). A playoff match already played is locked to its
real winner (results.csv rows "MLS Cup Playoffs" with ESPN's `winner`), so eliminated clubs show nothing. Markets from the archive; the shade (`shade`, `sim/markets.py`) is 1.0, i.e. off, and `prob_raw` is
always kept. Settings that live only in code: `playoff_spots` 9, `rating_sd_top`, `spread_sd` (unused).

## 4. Layers (`sim/layers.py`), all off unless noted
Injuries and call-ups (`injury_layer_enabled`, `callup_layer_enabled`: off; measured every run as `layer_full`). Scenarios
(`scenarios.csv`, empty): points or availability rows. Rest and congestion: measured, no knob.

## 5. Yardsticks and the frozen-knob rule
- **Ratings**: how closely they track Pinnacle's close a week out (`scripts/close_track.py`; the current recipe scores 0.243
  goals rmse over 15 seasons). The Risk tab shows the same number for the last 30 days.
- **Variance and sim knobs** (rating_sd, drift, dock, shade): the rest-of-season backtest (`scripts/backtest_season.py`).
- Frozen for the season: rating_sd, drift_k_sim, drift_cap, shared_goals_mean, home_edge_goals, avg_total_goals. A re-set
  needs the backtest, the evidence in the config note, a date, and a row in `method_log.csv`.
- What-ifs: `scripts/what_if.py` (futures under other knobs, writes nothing).

## 6. Pipeline (`scripts/weekly.py`, run by the "MLS morning 8:30 ET" routine section 9)
schedule (ESPN, from the day after Decision Day) -> results -> Pinnacle lines -> capture slots -> absence refresh (ASA minutes,
`absences.py build`, the MLS Player Status Report and Transfermarkt via `fetch_psr.py`, `absence_values.py`); then, every
morning (the match-day gate was retired 2026-10-19): apply saved site settings -> xG -> Opta anchor -> `run_sim.py` (ratings, 200k seasons, archive in
`outputs/runs/<stamp>/`) -> `risk.py` (Risk tab) -> `edges.py` -> `ledger.py` (forecast-of-record report) -> `site_data.py` ->
`build_site.py`, then publish `outputs/latest/site.html`. The routine also does the news (results, injuries, news scan) that the
retired 7:40 ET task did; one-shot tasks capture Pinnacle's line ten minutes before each kickoff (`scripts/close_capture.py`:
`fetch_pinnacle.py --close`, then the page rebuild and republish).
