#!/usr/bin/env python3
"""Full run: ratings -> fixtures with layers and posted-line shrink -> N seasons -> archive -> markets -> forecast check -> CLV log.
Outputs outputs/latest/{seasons.npz, markets.json, predictions.csv, games.csv, run_summary.json}, copied to outputs/runs/<stamp>/.
Usage: python3 scripts/run_sim.py [--asof YYYY-MM-DD] [--n 200000] [--quick]"""
from __future__ import annotations
import argparse, datetime as dt, json, os, shutil, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from sim import data
from sim.knobs import load_config, knobs
from sim.teams import teams, conference_of, ROOT
from sim.season import SeasonInputs, Fixture, run_seasons, empty_played, dock_exempt_from_prepass
from sim.playoffs import real_playoff_results
from sim.markets import Archive, all_markets
from sim.engine import hda
from sim.layers import team_penalty, hand_adjustment, scenarios_for_engine
from sim.ratings import gd_fit_row, home_edge_for
from scripts.refresh_ratings import live_home_edge, ratings_without_lines, build_ratings, closes_with_targets, team_totals, fixture_total, with_posted_lines
from scripts.common import today_et, now_utc, utc_iso

LATEST = os.path.join(ROOT, "outputs", "latest")
RUNS = os.path.join(ROOT, "outputs", "runs")


PLAYOFF_COMP = "MLS Cup Playoffs"


def playoff_round(date: str, po: dict) -> str:
    """Round name from the config's playoff dates (mls.playoffs): Wild Card / Round One / Conf semi / Conf final / MLS Cup."""
    d = str(date)
    if d == str(po.get("mls_cup", "")):
        return "MLS Cup"
    for key, name in (("round_one", "Round One"), ("conf_semis", "Conf semi"), ("conf_finals", "Conf final")):
        rng = po.get(key) or []
        if len(rng) == 2 and rng[0] <= d <= rng[1]:
            return name
    if d == str(po.get("wild_card", "")):
        return "Wild Card"
    return "Playoffs"


def playoff_schedule(sched: pd.DataFrame, res: pd.DataFrame, asof: str, po: dict) -> list[dict]:
    """The playoff fixtures on the schedule (every status but cancelled / postponed), each with `k` = its meeting index for the pair
    (the k-th playoff game between the two clubs by kickoff, as locked_tables counts real results), `round`, and `played`."""
    if not len(sched) or "competition" not in sched.columns:
        return []
    rows = sched[(sched["competition"] == PLAYOFF_COMP) & (~sched["status"].isin(["canceled", "cancelled", "postponed"]))]
    rows = rows.sort_values(["kickoff_utc", "home"]).to_dict("records")
    played = set(zip(res["date"], res["home"], res["away"])) if len(res) else set()
    from scripts.common import decided_pairs
    over = decided_pairs(res, PLAYOFF_COMP, str(asof)[:4]) if len(res) else set()
    seen = {}
    out = []
    for x in rows:
        pair = frozenset((x["home"], x["away"])); k = seen.get(pair, 0); seen[pair] = k + 1
        if pair in over and (x["date"], x["home"], x["away"]) not in played:
            continue   # game 3 of a series already won 2-0: not played, whatever the feed still lists (2026-11-29)
        out.append({**x, "k": k, "round": playoff_round(x["date"], po), "played": (x["date"], x["home"], x["away"]) in played})
    return out


def next_playoff_dates(pfx: list, asof: str) -> dict:
    """club -> the date of its next unplayed playoff game on the schedule (from `playoff_schedule`), on or after asof."""
    nxt = {}
    for x in sorted(pfx, key=lambda x: (x["date"], x.get("kickoff_utc", ""))):
        if not x["played"] and x["date"] >= asof:
            for t in (x["home"], x["away"]):
                nxt.setdefault(t, x["date"])
    return nxt


def round_dates(pfx: list, po: dict):
    """(club, round) -> the date of the club's conference semi / conference final / Cup game: its fixture on the schedule once
    the feed has drawn it, else the first date of the round in config. Rounds: "Conf semi", "Conf final", "MLS Cup"."""
    base = {"Conf semi": str((po.get("conf_semis") or [""])[0]), "Conf final": str((po.get("conf_finals") or [""])[0]), "MLS Cup": str(po.get("mls_cup") or "")}
    own = {}
    for x in sorted(pfx, key=lambda x: (x["date"], x.get("kickoff_utc", ""))):
        if x["round"] in base and not x["played"]:
            for t in (x["home"], x["away"]):
                own.setdefault((t, x["round"]), x["date"])
    return lambda t, rnd: own.get((t, rnd)) or base[rnd]


def played_factors(kn: dict):
    """(date, home, away) -> goals on the home margin that a played game's close priced for its own match-day factors (sim/factors.py
    x_actual: the lineups' missing value, rest, short week, eliminated), or None when the factors are off."""
    from sim.factors import factors, factor_vector, betas_from_knobs
    b = betas_from_knobs(kn) if kn.get("factors_enabled", False) else None
    if not b:
        return None
    F = factors()
    return lambda d, h, a: factor_vector(b, F.x_actual(d, h, a))


def series_carry(pfx: list, lines: list, R, R_nl, he_of, pf, idx: dict, kn: dict, closes=None, short=None, fx_played=None) -> list:
    """Series carry (2026-11-11, scripts/series_carry.py): for each unplayed playoff game with no line of its own, the goals to add to
    the ratings' price, from the pair's newest lined meeting. A posted reference line (host H): d = c x (line - price from the ratings
    without the lines) - (what the ratings with the lines already moved), so the game lands at ratings-without-lines + c x gap. A played
    reference (its close is in the ratings): d = c_played x (close - today's ratings price). Mirrored when the other club hosts.
    Returns [(home, away, k, d)] in team indices."""
    c = float(kn.get("series_carry", 0.0) or 0.0); cp = float(kn.get("series_carry_played", 0.0) or 0.0)
    if c <= 0 and cp <= 0:
        return []
    lined = {(h, a, k): g for h, a, k, g, _ in lines}
    pfd = (lambda h, a: float(pf[h] - pf[a])) if pf is not None else (lambda h, a: 0.0)
    # short: the undated short outs the bracket now charges along the still-out curve (2026-11-24); the reference meeting's line or
    # close already priced them, so they come out of the gap (else a carried game would count them twice)
    sd = (lambda h, a, d: float(short(h, d) - short(a, d))) if short is not None else (lambda h, a, d: 0.0)
    cl = {}
    if closes is not None and len(closes):
        cl = {(r.date, r.home, r.away): float(r.gd_fit) for r in closes[closes["date"] >= min((x["date"] for x in pfx), default="9999")].itertuples() if np.isfinite(r.gd_fit)}
    by_pair = {}
    for x in pfx:
        if x["home"] in idx and x["away"] in idx:
            by_pair.setdefault(frozenset((x["home"], x["away"])), []).append(x)
    out = []
    for games in by_pair.values():
        if len(games) < 2:
            continue
        ref = None   # (host index, d on the host's margin), newest lined meeting
        for x in sorted(games, key=lambda x: x["k"]):
            h, a = idx[x["home"]], idx[x["away"]]
            if not x["played"] and (h, a, x["k"]) in lined:
                gap = lined[(h, a, x["k"])] - (float(R_nl[h] - R_nl[a]) + he_of(x["home"]) + pfd(h, a) + sd(h, a, x["date"]))
                ref = (h, c * gap - float((R[h] - R[a]) - (R_nl[h] - R_nl[a])))
            elif x["played"] and (x["date"], x["home"], x["away"]) in cl:
                # the played close net of that game's own factors (absences as the lineups were, rest, short week, eliminated), as every
                # close enters the ratings (2026-11-24): the bracket adds the next game's absences itself
                fxp = fx_played(x["date"], x["home"], x["away"]) if fx_played is not None else sd(h, a, x["date"])
                ref = (h, cp * (cl[(x["date"], x["home"], x["away"])] - (float(R[h] - R[a]) + he_of(x["home"]) + fxp)))
            elif not x["played"] and ref is not None and abs(ref[1]) >= 0.0005:
                out.append((h, a, int(x["k"]), float(ref[1] if h == ref[0] else -ref[1])))
    return out


def playoff_inputs(kn: dict, rat: dict, T: list, LF=None, cfg: dict | None = None, asof: str | None = None, posted: dict | None = None, R_nl=None, closes=None) -> dict:
    """The playoff-only inputs (review 2026-10-27, proposal 7; playoff readiness 2026-11-03, proposals 1-2): each club's home delta
    for the games it hosts; the goals its live absences take off its rating in the bracket (absence value on the club's NEXT playoff
    date, from the schedule, else the Wild Card date or today if later, x factor_abs); and the posted Pinnacle lines of the unplayed
    playoff games [(home, away, k, g, T)], which the bracket prices outright (the current-round rule)."""
    from sim.knobs import load_config
    cfg = cfg or load_config()
    po = cfg.get("mls", {}).get("playoffs", {})
    asof = asof or today_et().isoformat()
    deltas = rat.get("club_deltas") or {}
    che = np.array([float(deltas.get(t, 0.0)) for t in T]) if deltas else None
    sched = data.load("schedule"); res = data.load("results")
    pfx = playoff_schedule(sched, res, asof, po)
    pf = None; pshort = None; curve = []; pa = None
    if LF is not None and kn.get("factors_enabled", False):
        d0 = max(str(po.get("wild_card") or ""), asof)
        nxt = next_playoff_dates(pfx, asof)
        beta = float(kn.get("factor_abs", 0.0) or 0.0)
        # a club's next playoff date: its next fixture on the schedule; with none drawn yet (through to a round the feed has
        # not listed), the first coming round date in config, not the run date (2026-11-29)
        rdate = round_dates(pfx, po)
        ahead = [d for d in (str((po.get("conf_semis") or [""])[0]), str((po.get("conf_finals") or [""])[0]), str(po.get("mls_cup") or "")) if d and d >= d0]
        base_d = {t: nxt.get(t) or (ahead[0] if ahead else d0) for t in T}
        pf = np.array([beta * LF.playoff_mv(t, base_d[t]) for t in T]) if d0 else None
        if d0 and pf is not None:   # each later round on its own date: a dated absence that ends before the round is not charged in it (audit 2026-11-29)
            pa = np.array([[beta * LF.playoff_mv(t, max(rdate(t, rnd), base_d[t])) if rdate(t, rnd) else pf[i] for i, t in enumerate(T)]
                           for rnd in ("Conf semi", "Conf final", "MLS Cup")]) - pf[None, :]
            pa = pa if np.any(np.abs(pa) > 1e-12) else None
        curve = [float(x) for x in (LF.curve or [])]
        if d0 and curve:   # undated short outs along the still-out curve (2026-11-24); goals on the rating at weight 1
            ps = np.array([[beta * LF.playoff_mv_short(t, nxt.get(t, d0), o) for t in T] for o in (0, 1, 2)])   # by games already played since each row was confirmed
            pshort = ps if np.any(np.abs(ps) > 1e-12) else None
    lines = []
    if posted is None:
        posted = latest_posted(data.load("current_round_odds"), asof=asof, lead_days=kn.get("posted_line_lead_days"))
    idx = {t: i for i, t in enumerate(T)}
    for x in pfx:
        if x["played"] or x["home"] not in idx or x["away"] not in idx:
            continue
        line = posted.get((x["date"], x["home"], x["away"]))
        if not line:
            continue
        gf = gd_fit_row(line.get("h"), line.get("d"), line.get("a"), line.get("ah_line") or None, line.get("ah_home"), line.get("ah_away"),
                        line.get("total_line") or None, line.get("over"), line.get("under"), kn["avg_total_goals"], kn["goal_floor"], kn["shared_goals_mean"], float(kn.get("dc_rho", 0.0) or 0.0))
        if np.isfinite(gf["gd_fit"]):
            lines.append((idx[x["home"]], idx[x["away"]], int(x["k"]), float(gf["gd_fit"]), float(gf["T_fit"]) if np.isfinite(gf["T_fit"]) else float(kn["avg_total_goals"])))
    carry = []
    if float(kn.get("series_carry", 0.0) or 0.0) > 0 or float(kn.get("series_carry_played", 0.0) or 0.0) > 0:
        if R_nl is None:
            R_nl = ratings_without_lines(asof, cfg, closes=closes)["ratings"] if kn.get("posted_in_fit") else rat["ratings"]
        if closes is None and any(x["played"] for x in pfx):
            closes = closes_with_targets(cfg)
        carry = series_carry(pfx, lines, rat["ratings"], R_nl, lambda t: home_edge_for(t, kn["home_edge_goals"], deltas), pf, idx, kn, closes, short=((lambda i, d: beta * LF.playoff_mv_short(T[i], d)) if pshort is not None else None),
                             fx_played=played_factors(kn))
    return {"club_home_deltas": che, "playoff_adj": pf, "playoff_adj_rounds": pa, "playoff_lines": lines, "playoff_carry": carry, "playoff_rest": semi_rest(pfx, kn, T, po),
            "playoff_short": pshort, "playoff_curve": curve if pshort is not None else None}


def semi_rest(pfx: list, kn: dict, T: list, po: dict) -> dict | None:
    """Rest before the conference semis: each Round One club's days from its scheduled game 2 and game 3 to the
    semis and the short-week flag (3 days or fewer), both averaged over the two semi dates in config (which conference plays first is
    not known until Round One ends); sim/playoffs.rest_adj picks game 2 or game 3 by the simulated series length and prices the
    difference at the full-health factors (factor_rest per day, cap 10; factor_short per flag). None with the factors off or no dates."""
    if not kn.get("factors_enabled", False) or not po.get("conf_semis"):
        return None
    semis = [dt.date.fromisoformat(d) for d in po["conf_semis"]]
    idx = {t: i for i, t in enumerate(T)}
    own = {}   # a club's own semi date once the feed lists the fixture (2026-11-29: until then both dates, averaged)
    for x in pfx:
        if x.get("round") == "Conf semi" and not x["played"]:
            for t in (x["home"], x["away"]):
                own.setdefault(t, dt.date.fromisoformat(x["date"]))
    g2, g3 = {}, {}
    for x in pfx:
        if x["k"] == 1:
            for t in (x["home"], x["away"]): g2[t] = dt.date.fromisoformat(x["date"])
        elif x["k"] == 2:
            for t in (x["home"], x["away"]): g3[t] = dt.date.fromisoformat(x["date"])
    if not g2:
        return None
    n = len(T)
    d2, d3, s2, s3 = np.full(n, 7.0), np.full(n, 7.0), np.zeros(n), np.zeros(n)
    for t, i in idx.items():
        sd_ = [own[t]] if t in own else semis
        if t in g2:
            r = [(s - g2[t]).days for s in sd_]; d2[i] = float(np.mean(r)); s2[i] = float(np.mean([x <= 3 for x in r]))
        if t in g3:
            r = [(s - g3[t]).days for s in sd_]; d3[i] = float(np.mean(r)); s3[i] = float(np.mean([x <= 3 for x in r]))
        elif t in g2:
            d3[i], s3[i] = d2[i], s2[i]
    return {"rest": float(kn.get("factor_rest", 0.0) or 0.0), "short": float(kn.get("factor_short", 0.0) or 0.0), "d2": d2, "d3": d3, "s2": s2, "s3": s3}


def played_stats(results: pd.DataFrame, T: list) -> dict:
    idx = {t: i for i, t in enumerate(T)}
    st = empty_played(len(T))
    for r in results.itertuples(index=False):
        if r.home not in idx or r.away not in idx:
            continue
        h, a = idx[r.home], idx[r.away]
        try:
            hg, ag = int(float(r.hg)), int(float(r.ag))
        except (TypeError, ValueError):
            continue
        m = hg - ag
        st["points"][h] += 3 if m > 0 else (1 if m == 0 else 0); st["points"][a] += 3 if m < 0 else (1 if m == 0 else 0)
        st["wins"][h] += m > 0; st["wins"][a] += m < 0
        st["gd"][h] += m; st["gd"][a] -= m; st["gf"][h] += hg; st["gf"][a] += ag
        st["home_gd"][h] += m; st["home_gf"][h] += hg; st["away_gd"][a] -= m; st["away_gf"][a] += ag
    return st


def played_h2h(results: pd.DataFrame, T: list) -> tuple[np.ndarray, np.ndarray]:
    """(T,T) points and goal difference of i against j in the real matches so far, for the head-to-head tiebreaker."""
    idx = {t: i for i, t in enumerate(T)}
    P = np.zeros((len(T), len(T)), dtype=np.int16); G = np.zeros((len(T), len(T)), dtype=np.int16)
    for r in results.itertuples(index=False):
        if r.home not in idx or r.away not in idx:
            continue
        try:
            hg, ag = int(float(r.hg)), int(float(r.ag))
        except (TypeError, ValueError):
            continue
        h, a = idx[r.home], idx[r.away]; m = hg - ag
        P[h, a] += 3 if m > 0 else (1 if m == 0 else 0); P[a, h] += 3 if m < 0 else (1 if m == 0 else 0)
        G[h, a] += m; G[a, h] -= m
    return P, G


def disc_points(T: list, season, enabled: bool) -> np.ndarray:
    """(T,) disciplinary points to date from data/discipline/disc_points_<season>.csv (zeros when off or missing)."""
    out = np.zeros(len(T))
    if not enabled:
        return out
    p = os.path.join(ROOT, "data", "discipline", f"disc_points_{season}.csv")
    if os.path.exists(p):
        d = pd.read_csv(p).set_index("team")["points"]
        out = np.array([float(d.get(t, 0.0)) for t in T])
    return out


def lead_ok(fixture_date, asof, lead_days) -> bool:
    """Is a posted line close enough to its game to be used? True when the fixture's date is at most lead_days calendar days (ET) after asof, or no lead is set."""
    if lead_days is None or str(lead_days) == "":
        return True
    try:
        return (pd.Timestamp(fixture_date) - pd.Timestamp(asof or dt.date.today())).days <= float(lead_days)
    except Exception:
        return True


def latest_posted(odds: pd.DataFrame, fresh_days: float = 3.0, asof=None, lead_days=None) -> dict:
    """Latest Pinnacle posted line per (date, home, away), fetched within fresh_days of asof. With lead_days (the knob
    posted_line_lead_days) only the lines the model may USE: fixtures at most that many days out; without it every line (display)."""
    if len(odds) == 0:
        return {}
    o = odds[odds["book"].str.lower().isin(["pinnacle", "pinnacle_last", "pinnacle_close"])].copy()
    o = o.sort_values("fetched_at").drop_duplicates(["date", "home", "away"], keep="last")
    out = {}
    cutoff = (pd.Timestamp(asof or dt.date.today()) - pd.Timedelta(days=fresh_days))
    for r in o.to_dict("records"):
        try:
            f = pd.Timestamp(r["fetched_at"]).tz_localize(None)
        except Exception:
            continue
        if f >= cutoff and lead_ok(r["date"], asof, lead_days):
            out[(r["date"], r["home"], r["away"])] = r
    return out


def bracket_slots(out: dict, T: list, conf) -> dict:
    """Per conference: P(seed k) for k 1..9 and 'out' per club, and the share of seasons each club fills each bracket slot
    (Round One winners by pairing 1/WC, 2/7, 3/6, 4/5; semi winners by branch {1,WC,4,5} and {2,7,3,6}; conference final winner),
    plus the MLS Cup winner share. Keys: seeds {team: [p1..p9, p_out]}, r1 [4 x {team: p}], semi [2 x {team: p}],
    final {team: p}, wc {team: p} (the Wild Card winner, 2026-10-24); cup {team: p}. Values under 0.001 are dropped."""
    from sim.playoffs import STAGE
    seed = out["conf_seed"]; stage = out["stage"]; N = seed.shape[0]
    res = {}
    for cname, cval in (("East", 0), ("West", 1)):
        idx = [i for i, t in enumerate(T) if int(conf[i]) == cval]
        seeds = {}
        for i in idx:
            ps = [float((seed[:, i] == k).mean()) for k in range(1, 10)]
            seeds[T[i]] = [round(x, 4) for x in ps] + [round(1 - sum(ps), 4)]
        def slot(min_stage, seed_set):
            d = {}
            for i in idx:
                p = float(((stage[:, i] >= min_stage) & np.isin(seed[:, i], list(seed_set))).mean())
                if p >= 0.001:
                    d[T[i]] = round(p, 4)
            return dict(sorted(d.items(), key=lambda kv: -kv[1]))
        res[cname] = {"seeds": seeds,
                      "wc": slot(STAGE["round_one"], {8, 9}),
                      "r1": [slot(STAGE["conf_semi"], {1, 8, 9}), slot(STAGE["conf_semi"], {2, 7}), slot(STAGE["conf_semi"], {3, 6}), slot(STAGE["conf_semi"], {4, 5})],
                      "semi": [slot(STAGE["conf_final"], {1, 8, 9, 4, 5}), slot(STAGE["conf_final"], {2, 7, 3, 6})],
                      "final": slot(STAGE["cup_final"], set(range(1, 10)))}
    res["cup"] = dict(sorted({T[i]: round(float((stage[:, i] >= STAGE["cup_winner"]).mean()), 4) for i in range(len(T)) if (stage[:, i] >= STAGE["cup_winner"]).mean() >= 0.001}.items(), key=lambda kv: -kv[1]))
    res["pairs"] = bracket_pairs(out, T, conf)
    oc = res["pairs"].pop("oc", None)   # every season's bracket as rows, for the page's conditional what-if prices (only once the seeds are settled)
    if oc:
        res["oc"] = oc
    return res


def bracket_pairs(out: dict, T: list, conf, min_share: float = 0.002, top: int = 8) -> dict:
    """The pairings behind every bracket slot (Bracket tab matchup cards, 2026-11-09): for each tie the list of pairings seen in the
    seasons, each as {a, b, share, pa} where a is the host (the higher seed; the Wild Card's 8 seed; the MLS Cup's better regular-season
    record), share = the pairing's share of seasons and pa = P(a advances | that pairing). Keys per conference: wc, r1 [4], semi [2],
    final; and cup. The winner of a tie is read off the stage array (the club of the pair that reached the next stage), so real locked
    results and forced what-ifs are in it. Pairings under min_share are dropped; at most `top` per slot."""
    from sim.playoffs import STAGE
    seed = out["conf_seed"]; stage = out["stage"]; lp = out["league_pos"]; N = seed.shape[0]; nT = len(T)
    def summarise(a, b, win_stage):
        """a, b: global team indices per season (host first); the winner is whichever reached win_stage."""
        wa = stage[np.arange(N), a] >= win_stage
        key = a * nT + b
        ks, cnt = np.unique(key, return_counts=True)
        na = np.bincount(key, weights=wa, minlength=nT * nT)
        rows = []
        for k, c in zip(ks, cnt):
            sh = c / N
            if sh < min_share:
                continue
            rows.append({"a": T[int(k) // nT], "b": T[int(k) % nT], "share": round(float(sh), 4), "pa": round(float(na[k] / c), 4)})
        rows.sort(key=lambda r: -r["share"])
        return rows[:top]
    def host(x, y):
        """the higher seed hosts (both in one conference)"""
        sx = seed[np.arange(N), x]; sy = seed[np.arange(N), y]
        return np.where(sx < sy, x, y), np.where(sx < sy, y, x)
    res = {}
    champs = []
    oc_cols = []; oc_r1 = {}   # the joint outcome of the bracket per season (2026-11-29), for the page's conditional what-if prices
    for cname, cval in (("East", 0), ("West", 1)):
        idx = np.array([i for i, t in enumerate(T) if int(conf[i]) == cval])
        sub = seed[:, idx]                                      # (N, 15) seeds of the conference's clubs
        order = idx[np.argsort(sub, axis=1, kind="stable")]     # (N, 15) global index of the club at seed 1..15
        s = [order[:, k] for k in range(9)]                     # s[k] = club seeded k+1
        wc = np.where(stage[np.arange(N), s[7]] >= STAGE["round_one"], s[7], s[8])
        r1p = [(s[0], wc), (s[1], s[6]), (s[2], s[5]), (s[3], s[4])]
        r1w = [np.where(stage[np.arange(N), a] >= STAGE["conf_semi"], a, b) for a, b in r1p]
        sa = host(r1w[0], r1w[3]); sb = host(r1w[1], r1w[2])
        sw = [np.where(stage[np.arange(N), a] >= STAGE["conf_final"], a, b) for a, b in (sa, sb)]
        fh = host(sw[0], sw[1])
        ch = np.where(stage[np.arange(N), fh[0]] >= STAGE["cup_final"], fh[0], fh[1])
        champs.append(ch)
        oc_cols += [*r1w, *sw, ch]; oc_r1[cname] = [[a, b] for a, b in r1p]
        res[cname] = {"wc": summarise(s[7], s[8], STAGE["round_one"]),
                      "r1": [summarise(a, b, STAGE["conf_semi"]) for a, b in r1p],
                      "semi": [summarise(a, b, STAGE["conf_final"]) for a, b in (sa, sb)],
                      "final": summarise(fh[0], fh[1], STAGE["cup_final"])}
    e, w = champs
    eh = lp[np.arange(N), e] < lp[np.arange(N), w]
    H = np.where(eh, e, w); V = np.where(eh, w, e)
    res["cup"] = summarise(H, V, STAGE["cup_winner"])
    # Every season's bracket as one row once the seeds are settled (the same in every season): the winners of the four Round One
    # ties, the two semis and the final per conference (East then West), then the Cup winner, with the number of seasons. The page
    # filters these rows for a what-if pick, so a picked club reads 100% and every other price is the run's own conditional price
    # (audit 2026-11-29 item 9; until then a pick was the run plus a 20k-season difference and could leave 95.5% for a picked club).
    if N and bool((seed == seed[0]).all()) and bool((lp == lp[0]).all()):
        cupw = np.where(stage[np.arange(N), H] >= STAGE["cup_winner"], H, V)
        M = np.stack(oc_cols + [cupw], axis=1).astype(np.int64)
        rows, cnt = np.unique(M, axis=0, return_counts=True)
        order = np.argsort(-cnt, kind="stable")
        if len(rows) <= 6000:   # early in the playoffs there are too many distinct brackets to ship; the page then prices picks with its own engine
            res["oc"] = {"n": int(N), "cols": ["e_r1_0", "e_r1_1", "e_r1_2", "e_r1_3", "e_semi_0", "e_semi_1", "e_final", "w_r1_0", "w_r1_1", "w_r1_2", "w_r1_3", "w_semi_0", "w_semi_1", "w_final", "cup"],
                         "r1": {c: [[int(a[0]), int(b[0])] for a, b in v] for c, v in oc_r1.items()},   # [higher seed, lower seed] per Round One tie (team indices)
                         "seed": [int(x) for x in seed[0]], "pos": [int(x) for x in lp[0]],
                         "rows": ";".join(",".join(str(int(x)) for x in rows[i]) + "," + str(int(cnt[i])) for i in order)}   # one string (15 winners and the count per season pattern): markets.json is written indented
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default=today_et().isoformat())
    ap.add_argument("--n", type=int, default=None); ap.add_argument("--quick", action="store_true", help="20k seasons, no archive copy")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    cfg = load_config(); kn = knobs(cfg)
    if a.quick:
        kn["n_seasons"] = 20000
    if a.n:
        kn["n_seasons"] = a.n
    T = teams(); conf_map = conference_of(); conf = np.array([0 if conf_map[t] == "East" else 1 for t in T]); idx = {t: i for i, t in enumerate(T)}
    asof = a.asof
    closes = closes_with_targets(cfg)
    rat = build_ratings(asof, cfg, closes=closes, write=not a.no_write)
    R = rat["ratings"]
    kn["home_edge_goals"] = live_home_edge(rat, kn)   # one home edge (review 11): the monthly fit the state was netted with, fixtures and playoffs alike
    print(f"home edge {kn['home_edge_goals']:.3f} (monthly fit the ratings were netted with; config {knobs(cfg)['home_edge_goals']:.2f})")
    # the ratings WITHOUT this round's lines score the forecast check and the CLV log: with posted_in_fit on, the live ratings carry
    # the very lines they are checked against
    R_nl = ratings_without_lines(asof, cfg, closes=closes)["ratings"] if kn.get("posted_in_fit") else R
    sched_all = data.load("schedule"); res_all = data.load("results")
    res = res_all[res_all["competition"].isin(["MLS", ""])]
    sched = sched_all[sched_all["competition"] == "MLS"] if len(sched_all) else sched_all
    played_keys = set(zip(res["date"], res["home"], res["away"]))
    played = played_stats(res, T)
    unplayed = [r for r in sched.to_dict("records") if (r["date"], r["home"], r["away"]) not in played_keys]
    unplayed.sort(key=lambda r: (r["kickoff_utc"], r["home"]))
    inj, cal, adj = data.load("injuries"), data.load("callups"), data.load("adjustments")
    posted = latest_posted(data.load("current_round_odds"), asof=asof)   # every fresh line: shown beside ours
    # the lines the model USES (2026-12-07): only fixtures at most posted_line_lead_days out; an earlier line is shown, never priced off
    usable = {k: v for k, v in posted.items() if lead_ok(k[0], asof, kn.get("posted_line_lead_days"))}
    season_closes = closes[closes["season"].astype(str) == str(cfg["season"])]
    if kn.get("posted_in_fit"):  # the layer's absorption counts the current round's posted lines too (they are in the ratings since 2026-10-15)
        pl = with_posted_lines(closes, asof, kn); season_closes = pd.concat([season_closes, pl[pl["season"].astype(str) == "posted"]], ignore_index=True)
    tiers = kn["injury_tiers"]; s_knob = kn["posted_line_shrink"]
    tt = team_totals(closes, T, asof, kn)
    from sim.factors import betas_from_knobs, factor_vector, live_factors
    betas = betas_from_knobs(kn); LF = live_factors(asof, kn) if betas else None   # full-health ratings: each fixture's own factors added back
    if tt:
        print(f"team totals: league base {tt['base']:.2f}, offsets " + ", ".join(f"{t} {u:+.2f}" for t, u in sorted(tt["offsets"].items(), key=lambda x: -x[1])[:3]) + " ... " + ", ".join(f"{t} {u:+.2f}" for t, u in sorted(tt["offsets"].items(), key=lambda x: x[1])[:3]))
    fixtures, preds = [], []
    for r in unplayed:
        h, aw = r["home"], r["away"]
        if h not in idx or aw not in idx:
            continue
        ph = team_penalty(h, r["date"], inj, cal, season_closes, asof, kn["half_life_days"], tiers, True, True)
        pa = team_penalty(aw, r["date"], inj, cal, season_closes, asof, kn["half_life_days"], tiers, True, True)
        hand = hand_adjustment(h, r["date"], adj) - hand_adjustment(aw, r["date"], adj)
        layer_raw = (ph["injury"] - pa["injury"]) * (1 if kn["injury_layer_enabled"] else 0) + (ph["callup"] - pa["callup"]) * (1 if kn["callup_layer_enabled"] else 0)
        layer_full = (ph["injury"] + ph["callup"]) - (pa["injury"] + pa["callup"])  # what the layers would apply if both were on (measured every run)
        layer = layer_raw
        fac = factor_vector(betas, LF.x(r["date"], h, aw)) if betas else 0.0
        adj_total = home_edge_for(h, kn["home_edge_goals"], rat.get("club_deltas")) + hand + layer + fac
        g_model = float(R[idx[h]] - R[idx[aw]] + adj_total)
        g_model_nl = float(R_nl[idx[h]] - R_nl[idx[aw]] + adj_total)
        line = posted.get((r["date"], h, aw))
        s, g_pinn, Tt = 0.0, float("nan"), fixture_total(tt, h, aw, kn["avg_total_goals"])
        if line:
            gf = gd_fit_row(line.get("h"), line.get("d"), line.get("a"), line.get("ah_line") or None, line.get("ah_home"), line.get("ah_away"),
                            line.get("total_line") or None, line.get("over"), line.get("under"), kn["avg_total_goals"], kn["goal_floor"], kn["shared_goals_mean"], float(kn.get("dc_rho", 0.0) or 0.0))
            if np.isfinite(gf["gd_fit"]):
                g_pinn = float(gf["gd_fit"])
                if (r["date"], h, aw) in usable:
                    s, Tt = s_knob, float(gf["T_fit"]) if np.isfinite(gf["T_fit"]) else Tt
        g_used = (1 - s) * g_model + s * g_pinn if s > 0 else g_model
        fixtures.append(Fixture(idx[h], idx[aw], r["date"], adj=adj_total, s=s, g_pinn=g_pinn if s > 0 else 0.0, T=Tt))
        mh, md, ma = hda(g_used, Tt, kn["goal_floor"], kn["shared_goals_mean"], float(kn.get("dc_rho", 0.0) or 0.0))
        preds.append({"date": r["date"], "kickoff_utc": r["kickoff_utc"], "home": h, "away": aw, "g_model": round(g_model, 3), "g_model_nl": round(g_model_nl, 3), "g_pinn": round(g_pinn, 3) if np.isfinite(g_pinn) else "",   # the line's margin whenever one is posted; "shrink" says whether the run used it
                      "T_pinn": round(float(gf["T_fit"]), 2) if line and np.isfinite(gf["gd_fit"]) and np.isfinite(gf["T_fit"]) else "",
                      "g_used": round(g_used, 3), "T": round(Tt, 2), "p_home": round(mh, 4), "p_draw": round(md, 4), "p_away": round(ma, 4),
                      "layer_goals": round(layer, 3), "layer_full": round(layer_full, 3), "hand_goals": round(hand, 3), "factor_goals": round(fac, 3), "shrink": s,
                      "pinn_h": round(gf["ph"], 4) if line and np.isfinite(gf["ph"]) else "", "pinn_d": round(gf["pd"], 4) if line and np.isfinite(gf["pd"]) else "", "pinn_a": round(gf["pa"], 4) if line and np.isfinite(gf["pa"]) else "",
                      "competition": "MLS", "round": "", "k": ""})
    scen = scenarios_for_engine(data.load("scenarios"), T)
    hp, hg_ = played_h2h(res, T)
    pin = playoff_inputs(kn, rat, T, LF, cfg, asof=asof, posted=usable, R_nl=R_nl, closes=closes)
    po_cfg = cfg.get("mls", {}).get("playoffs", {})
    _pfx_open = [y for y in playoff_schedule(sched_all, res_all, asof, po_cfg) if not y["played"]]
    for x in playoff_schedule(sched_all, res_all, asof, po_cfg):   # the playoff fixtures on the schedule: our price and Pinnacle's for the Games tab and the morning report
        if x["played"] or x["home"] not in idx or x["away"] not in idx:
            continue
        h, aw = x["home"], x["away"]
        pfv = pin["playoff_adj"]
        if pin.get("playoff_short") is not None:   # 2026-11-26: plus the undated short outs along the still-out curve, by the club's unplayed playoff game, as the bracket charges them (the shown price left them out)
            cv = pin["playoff_curve"]; pfv = (pfv if pfv is not None else np.zeros(len(T))).copy()
            for t_ in (h, aw):
                kg = sum(1 for y in _pfx_open if t_ in (y["home"], y["away"]) and (y["date"], y.get("kickoff_utc", "")) <= (x["date"], x.get("kickoff_utc", "")))
                for o_, row_ in enumerate(np.atleast_2d(pin["playoff_short"])):
                    pfv[idx[t_]] += float(cv[min(max(kg, 1) + o_, len(cv)) - 1]) * float(row_[idx[t_]])
        adj_total = home_edge_for(h, kn["home_edge_goals"], rat.get("club_deltas")) + (float(pfv[idx[h]] - pfv[idx[aw]]) if pfv is not None else 0.0)
        g_model = float(R[idx[h]] - R[idx[aw]] + adj_total); g_model_nl = float(R_nl[idx[h]] - R_nl[idx[aw]] + adj_total)
        ln = next((l for l in pin["playoff_lines"] if l[0] == idx[h] and l[1] == idx[aw] and l[2] == x["k"]), None)
        line = posted.get((x["date"], h, aw))   # shown whenever posted; priced off only when usable (ln)
        gf = gd_fit_row(line.get("h"), line.get("d"), line.get("a"), line.get("ah_line") or None, line.get("ah_home"), line.get("ah_away"), line.get("total_line") or None, line.get("over"), line.get("under"),
                        kn["avg_total_goals"], kn["goal_floor"], kn["shared_goals_mean"], float(kn.get("dc_rho", 0.0) or 0.0)) if line else None
        s = 1.0 if ln else 0.0; g_pinn = ln[3] if ln else (float(gf["gd_fit"]) if gf is not None else float("nan")); Tt = ln[4] if ln else fixture_total(tt, h, aw, kn["avg_total_goals"])
        cy = next((c[3] for c in pin["playoff_carry"] if c[0] == idx[h] and c[1] == idx[aw] and c[2] == x["k"]), 0.0)   # series carry on an unlined later game
        g_used = g_pinn if ln else g_model + cy
        mh, md, ma = hda(g_used, Tt, kn["goal_floor"], kn["shared_goals_mean"], float(kn.get("dc_rho", 0.0) or 0.0))
        preds.append({"date": x["date"], "kickoff_utc": x["kickoff_utc"], "home": h, "away": aw, "g_model": round(g_model, 3), "g_model_nl": round(g_model_nl, 3), "g_pinn": round(g_pinn, 3) if np.isfinite(g_pinn) else "",
                      "T_pinn": round(float(gf["T_fit"]), 2) if gf is not None and np.isfinite(gf["gd_fit"]) and np.isfinite(gf["T_fit"]) else "",
                      "g_used": round(g_used, 3), "T": round(Tt, 2), "p_home": round(mh, 4), "p_draw": round(md, 4), "p_away": round(ma, 4),
                      "layer_goals": 0.0, "layer_full": 0.0, "hand_goals": 0.0, "factor_goals": round(float(pfv[idx[h]] - pfv[idx[aw]]) if pfv is not None else 0.0, 3), "shrink": s, "carry_goals": round(0.0 if ln else cy, 3),
                      "pinn_h": round(gf["ph"], 4) if gf is not None and np.isfinite(gf["ph"]) else "", "pinn_d": round(gf["pd"], 4) if gf is not None and np.isfinite(gf["pd"]) else "", "pinn_a": round(gf["pa"], 4) if gf is not None and np.isfinite(gf["pa"]) else "",
                      "competition": PLAYOFF_COMP, "round": x["round"] + (f" game {x['k'] + 1}" if x["round"] == "Round One" else ""), "k": x["k"]})
    if pin["playoff_carry"]:
        print("series carry (goals on the host's margin): " + ", ".join(f"{T[c[0]]} v {T[c[1]]} g{c[2] + 1} {c[3]:+.2f}" for c in pin["playoff_carry"]))
    if pin["playoff_lines"]:
        print(f"playoff lines: {len(pin['playoff_lines'])} unplayed playoff game(s) priced off Pinnacle's posted line")
    if pin["playoff_adj"] is not None and np.any(pin["playoff_adj"] != 0):
        print("playoff absences (goals off the rating in the bracket): " + ", ".join(f"{T[i]} {pin['playoff_adj'][i]:+.3f}" for i in np.argsort(pin["playoff_adj"]) if abs(pin["playoff_adj"][i]) >= 0.005))
    if pin.get("playoff_adj_rounds") is not None:
        _pa = pin["playoff_adj_rounds"]
        print("playoff absences back by a later round (goals v the next game): " + ", ".join(f"{T[i]} {lab} {_pa[k][i]:+.3f}" for k, lab in enumerate(("semi", "final", "Cup")) for i in range(len(T)) if abs(_pa[k][i]) >= 0.005))
    inp = SeasonInputs(T, conf, R, fixtures, played, scen, disc=disc_points(T, cfg["season"], kn.get("disc_points_enabled", False)),
                       h2h_pts=hp if kn.get("tiebreak_h2h", False) else None, h2h_gd=hg_ if kn.get("tiebreak_h2h", False) else None,
                       totals=tt, playoff_results=real_playoff_results(data.load("results"), T, cfg["season"]), **pin)
    dock_info = {}
    if float(kn.get("dead_dock_goals", 0.0) or 0.0) > 0:
        inp.dock_exempt = dock_exempt_from_prepass(inp, kn)
        dock_info["exempt"] = [T[i] for i in np.where(inp.dock_exempt)[0]]
    out = run_seasons(inp, kn)
    if out.get("docked_share") is not None and float(np.max(out["docked_share"])) > 0:
        dock_info["docked_share"] = {T[i]: round(float(out["docked_share"][i]), 3) for i in np.argsort(-out["docked_share"]) if out["docked_share"][i] >= 0.005}
        print("  dock: exempt " + ", ".join(dock_info.get("exempt", [])) + "; docked share " + ", ".join(f"{t} {v*100:.0f}%" for t, v in dock_info["docked_share"].items()))
    arc = Archive(out)
    exempt = {s["team"] for s in scen}
    markets = all_markets(arc, kn["shade"], exempt)
    markets["bracket"] = bracket_slots(out, T, conf)   # seed and bracket-slot distributions for the page's Bracket tab (2026-10-23)
    # forecast check: the ratings without this round's lines vs today's posted lines (out of sample)
    fc = [(p["g_model_nl"], float(p["g_pinn"]), p["layer_full"] - p["layer_goals"]) for p in preds if p["g_pinn"] != ""]
    forecast = {"n": len(fc)}
    if fc:
        d = np.array([m - p for m, p, _ in fc]); forecast.update(rmse=float(np.sqrt((d ** 2).mean())), bias=float(d.mean()))
        d2 = np.array([m + extra - p for m, p, extra in fc]); forecast.update(rmse_layers_on=float(np.sqrt((d2 ** 2).mean())), mean_abs_layer=float(np.mean([abs(x) for _, _, x in fc])))
        # running log of the layer measurement: one row per run
        lp = os.path.join(ROOT, "outputs", "calibration", "layers_log.csv")
        os.makedirs(os.path.dirname(lp), exist_ok=True)
        with open(lp if not (a.no_write or a.quick) else os.devnull, "a") as f:   # quick and no-write runs leave the log alone
            if f.name == lp and os.path.getsize(lp) == 0:
                f.write("asof,n_lines,rmse_off,rmse_on,mean_abs_layer,injury_on,callup_on\n")
            f.write(f"{asof},{len(fc)},{forecast['rmse']:.4f},{forecast['rmse_layers_on']:.4f},{forecast['mean_abs_layer']:.4f},{int(kn['injury_layer_enabled'])},{int(kn['callup_layer_enabled'])}\n")
    stamp = now_utc().strftime("%Y%m%dT%H%M%SZ")
    summary = {"asof": asof, "run_utc": utc_iso(now_utc()), "stamp": stamp, "n_seasons": kn["n_seasons"], "seed": kn["seed"],
               "fixtures_remaining": len(fixtures), "results_on_file": int(len(res)), "results_through": str(res_all["date"].max()) if len(res_all) else None,
               "closes_in_fit": rat["market_fit"]["n"], "fit_resid_sd": (None if rat["market_fit"].get("resid_sd") is None or rat["market_fit"]["resid_sd"] != rat["market_fit"]["resid_sd"] else rat["market_fit"]["resid_sd"]), "weights": rat["weights"], "xg_games": rat["xg_n"],
               "forecast_check": forecast, "posted_lines": len(posted), "odds_fetched_at": max((v["fetched_at"] for v in posted.values()), default=None),
               "knobs": kn, "scenarios": scen, "dock": dock_info, "seconds": round(time.time() - t0, 1)}
    if not a.no_write:
        os.makedirs(LATEST, exist_ok=True)
        np.savez_compressed(os.path.join(LATEST, "seasons.npz"), **{k: v for k, v in out.items()})
        with open(os.path.join(LATEST, "markets.json"), "w") as f:
            json.dump(markets, f, indent=1)
        pd.DataFrame(preds).to_csv(os.path.join(LATEST, "predictions.csv"), index=False)
        pd.DataFrame({"team": T, "rating": np.round(R, 4), "exp_points": [markets["points"][t]["mean"] for t in T]}).to_csv(os.path.join(LATEST, "ratings.csv"), index=False)
        with open(os.path.join(LATEST, "run_summary.json"), "w") as f:
            json.dump(summary, f, indent=1, default=str)
        # the ratings exactly as this run used them (2026-11-29, audit item 5): the page is rebuilt between runs (close captures)
        # and must show these, not a refit on lines that arrived after the run
        _mk = rat.get("market_fit") or {}
        state = {"stamp": summary["stamp"], "asof": asof, "teams": T, "ratings": [round(float(x), 6) for x in rat["ratings"]],
                 "ratings_nl": [round(float(x), 6) for x in R_nl], "blend_raw": [round(float(x), 6) for x in rat["blend_raw"]],
                 "hand": {t: float(v) for t, v in (rat.get("hand") or {}).items()}, "hand_week": rat.get("hand_week"), "hand_week_used": rat.get("hand_week_used"),
                 "sources": {k: [round(float(x), 6) for x in v] for k, v in rat["sources"].items()}, "weights": rat["weights"],
                 "n_closes": [int(x) for x in rat["n_closes"]], "kalman_sd": [round(float(x), 6) for x in _mk["kalman_sd"]] if _mk.get("kalman_sd") is not None else None,
                 "club_deltas": {t: float(v) for t, v in (rat.get("club_deltas") or {}).items()}, "home_edge": float(rat.get("home_edge", kn["home_edge_goals"]))}
        # the bracket's own terms as this run used them (audit item 8): next-game absences, undated short outs and their curve,
        # rest before the semis by series length, and each later round's absences; the page engine and the Bracket cards read these
        _l = lambda v: None if v is None else [round(float(x), 5) for x in v]
        _rest = pin.get("playoff_rest")
        state["playoff"] = {"adj": _l(pin.get("playoff_adj")), "short": None if pin.get("playoff_short") is None else [_l(r_) for r_ in np.atleast_2d(pin["playoff_short"])], "curve": _l(pin.get("playoff_curve")),
                            "rounds": None if pin.get("playoff_adj_rounds") is None else [_l(r) for r in pin["playoff_adj_rounds"]],
                            "rest": None if not _rest else {"rest": float(_rest["rest"]), "short": float(_rest["short"]), **{k: _l(_rest[k]) for k in ("d2", "d3", "s2", "s3")}}}
        with open(os.path.join(LATEST, "ratings_state.json"), "w") as f:
            json.dump(state, f, indent=1, ensure_ascii=False)
        try:
            from scripts.clv_log import update_clv
            if not a.quick:   # a quick run is a preview: it must not record the opener view
                update_clv(preds, stamp, asof)
        except Exception as e:
            print(f"run_sim: clv log skipped ({e})", file=sys.stderr)
        if not a.quick:
            dst = os.path.join(RUNS, stamp); os.makedirs(dst, exist_ok=True)
            for f in ("markets.json", "predictions.csv", "ratings.csv", "run_summary.json", "ratings_state.json"):
                shutil.copy(os.path.join(LATEST, f), dst)
    top = sorted(markets["shield"].items(), key=lambda kv: -kv[1]["prob"])[:5]
    cup = sorted(markets["cup"].items(), key=lambda kv: -kv[1]["prob"])[:5]
    rsd = summary["fit_resid_sd"]; rsd_txt = "" if rsd is None else f" (resid sd {rsd:.3f})"
    print(f"run_sim: {kn['n_seasons']} seasons, {len(fixtures)} fixtures left, {summary['closes_in_fit']} closes{rsd_txt}, {summary['seconds']}s")
    print("  Shield: " + ", ".join(f"{t} {v['prob']*100:.1f}%" for t, v in top))
    print("  Cup:    " + ", ".join(f"{t} {v['prob']*100:.1f}%" for t, v in cup))
    if forecast.get("n"):
        print(f"  forecast check (ratings without this round's lines): {forecast['n']} posted lines, rmse {forecast['rmse']:.3f}, bias {forecast['bias']:+.3f} goals; with both layers on rmse {forecast['rmse_layers_on']:.3f} (mean |layer| {forecast['mean_abs_layer']:.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
