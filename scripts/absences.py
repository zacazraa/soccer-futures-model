#!/usr/bin/env python3
"""Historical absences from ASA minutes: for every MLS team-game 2013-2026, which regulars did not
play and what they are worth in goals.

Regular: a player whose share of the club's minutes over the club's trailing 10 league games is at least `share_min` (0.3 since 2026-10-27, the live list's ramp 0.3 -> 0.6; was 0.5).
Roster rule: for the club's first five games of a season a trailing regular counts only once he has appeared for the club that
season within the next five games (an off-season departure is not an absence); later, a departed regular fades out of the
window within five games (accepted, noted).
Absent: did not start, judged pre-match: 0 minutes = fully absent; under 60 minutes = partly (1 - minutes/60, a late sub was
not fit to start); 60 minutes or more = present (a starter subbed off is an in-game event, not a pre-match absence).
Value: goals added (raw) per 96 minutes over the trailing 365 days of league games, shrunk toward the club's minutes-weighted
mean rate with `m0` pseudo-minutes, minus the league replacement rate (minutes-weighted rate of non-regulars over the previous
season). Goalkeepers (their own file; shot-stopping g+ is noisy: regular keepers spread 0.15 goals per 96 within a season) are
shrunk toward the league keeper mean with `m0_gk` pseudo-minutes, and the backup-keeper replacement rate (a few thousand
minutes a season) is itself shrunk toward the league keeper mean with 5000 pseudo-minutes. Walk-forward: every number for a
game uses games strictly before it (replacement and league-keeper rates use the previous season).
Regular weight: a ramp on the trailing-10 share, 0 at 0.3 and 1 at 0.6 (so a star who missed a few of the last ten games still
counts). Basis (BASIS): "aa" = ASA goals added above the position average (position-adjusted, so a centre-back's absence is not
read as a gain), "raw" = goals added raw; the regression (absence_price.py) decides.
Missing value of a team-game = sum over absent regulars of value x absent fraction x regular weight, in goals.

Outputs: data/public/asa_gplus/absences.csv (one row per team-game), absence_players.csv (one row per absent regular).
Usage: python3 scripts/absences.py build [--share-min 0.5] [--m0 900]
       python3 scripts/absences.py report      (distribution, sanity checks -> outputs/calibration/absences.md)"""
from __future__ import annotations
import argparse, json, os, sys, unicodedata
from collections import defaultdict, deque
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from sim.teams import ROOT, canon, UnknownTeam

PUB = os.path.join(ROOT, "data", "public", "asa_gplus")
RAW = os.path.join(PUB, "raw")
OUT_TEAM = os.path.join(PUB, "absences.csv")
OUT_PLAYERS = os.path.join(PUB, "absence_players.csv")
GAME_MIN = 96.0
SEASONS = list(range(2013, 2027))


def _canon(name: str) -> str | None:
    try:
        return canon(name, historical=True)
    except UnknownTeam:
        return None


KNOCKOUTS = True   # knockout (playoff / tournament) games are team-games too, so playoff closes are netted for absences (ON 2026-11-22; --no-knockouts for the league-only set)
BASIS = "aa"   # "aa": ASA goals added above the position average (position-adjusted); "raw": goals added raw


def with_basis(pg: pd.DataFrame, basis: str = None) -> pd.DataFrame:
    """The `gplus` column the valuation uses, from the chosen basis."""
    b = basis or BASIS
    return pg.assign(gplus=pg["gplus_aa"] if b == "aa" else pg["gplus_raw"])


PLAYER_VALUES = os.path.join(ROOT, "data", "ratings", "player_values.csv")


def player_overrides() -> list:
    """Hand-set player values (data/ratings/player_values.csv): team, player (ASA spelling), line_goals = how far
    Pinnacle's line moves when he is fully absent, from / to (dates he is on the club's books; blank = open). A listed player is a
    regular by decree (weight 1 whatever his trailing minutes, so a long absence does not fade into the club's rating) and his value
    replaces the minutes-based one. Returned in the dataset's units: value = line_goals / |factor_abs|, so that value x factor_abs
    is the line effect whatever the coefficient is re-read to."""
    if not os.path.exists(PLAYER_VALUES):
        return []
    from sim.knobs import load_config, knobs
    fa = abs(float(knobs(load_config()).get("factor_abs", -0.4) or -0.4))
    out = []
    for r in pd.read_csv(PLAYER_VALUES, dtype=str, keep_default_na=False).to_dict("records"):
        try:
            lg = float(r["line_goals"])
        except (ValueError, KeyError):
            continue
        t = _canon(r["team"])
        if t is None or not r.get("player"):
            continue
        out.append({"team": t, "player": r["player"].strip(), "value": lg / fa, "line_goals": lg, "from": r.get("from", "") or "0000", "to": r.get("to", "") or "9999"})
    return out


def override_frac(played: float, present_min: float = 60.0) -> float:
    """Absent fraction of a game from the minutes played, the dataset's own rule (0 minutes = 1, present_min or more = 0)."""
    return max(0.0, 1.0 - float(played) / present_min)


def ramp(share: float, lo: float = 0.3, hi: float = 0.6) -> float:
    """Regular weight from the trailing-10 minute share: 0 at `lo` or below, 1 at `hi` or above, linear between."""
    return float(min(1.0, max(0.0, (share - lo) / (hi - lo))))


def load_player_games(seasons=SEASONS) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Every player appearance (season, game_id, date, team, opp, home, player_id, minutes, gplus, gk) for regular-season MLS games,
    plus the games frame (season, game_id, date, home, away, game_minutes) and the player-name directory."""
    teams = {t["team_id"]: t["team_name"] for t in json.load(open(os.path.join(RAW, "teams.json")))}
    names = {p["player_id"]: p.get("player_name", "") for p in json.load(open(os.path.join(RAW, "players.json")))}
    rows = []; games = []
    for y in seasons:
        gp = os.path.join(RAW, f"games_{y}.json"); pp = os.path.join(RAW, f"players_{y}.json"); kp = os.path.join(RAW, f"goalkeepers_{y}.json")
        if not all(os.path.exists(p) and os.path.getsize(p) > 100 for p in (gp, pp, kp)):
            print(f"absences: season {y} raw files missing, skipped", file=sys.stderr); continue
        gl = {}
        for g in json.load(open(gp)):
            if g.get("status") != "FullTime" or (not KNOCKOUTS and (g.get("knockout_game") or int(g.get("matchday") or 0) <= 0)):
                continue   # KNOCKOUTS (--knockouts): playoff / tournament knockout games join the dataset (alignment check 3, 2026-11-22)
            h, a = _canon(teams.get(g["home_team_id"], "")), _canon(teams.get(g["away_team_id"], ""))
            if h is None or a is None:
                continue
            d = str((pd.Timestamp(g["date_time_utc"].replace(" UTC", "")) - pd.Timedelta(hours=4)).date())
            gl[g["game_id"]] = {"season": y, "game_id": g["game_id"], "date": d, "home": h, "away": a, "home_id": g["home_team_id"], "away_id": g["away_team_id"]}
        per = []
        for is_gk, path in ((False, pp), (True, kp)):
            for r in json.load(open(path)):
                g = gl.get(r["game_id"])
                if g is None:
                    continue
                side = "home" if r["team_id"] == g["home_id"] else ("away" if r["team_id"] == g["away_id"] else None)
                if side is None:
                    continue
                v = sum(float(x.get("goals_added_raw") or 0.0) for x in r.get("data", []))
                va = sum(float(x.get("goals_added_above_avg") or 0.0) for x in r.get("data", []))
                per.append((y, r["game_id"], g["date"], g[side], g["away" if side == "home" else "home"], side == "home", r["player_id"], float(r.get("minutes_played") or 0), v, va, is_gk, r.get("general_position", "GK")))
        rows += per
        games += list(gl.values())
    pg = pd.DataFrame(rows, columns=["season", "game_id", "date", "team", "opp", "home", "player_id", "minutes", "gplus_raw", "gplus_aa", "gk", "pos"])
    gm = pd.DataFrame(games)
    if len(pg):
        gmin = pg.groupby(["game_id", "team"])["minutes"].max().rename("game_minutes").reset_index()
        pg = pg.merge(gmin, on=["game_id", "team"], how="left")
        pg["game_minutes"] = pg["game_minutes"].clip(lower=90.0)
    return pg, gm, names


def replacement_rates(pg: pd.DataFrame, share_min: float) -> dict:
    """{(season, gk): league replacement rate (g+ per minute)}: minutes-weighted rate of non-regulars over the PREVIOUS season
    (the first season uses itself). Non-regular here: a player with under `share_min` of his club's minutes over that season."""
    out = {}
    seasons = sorted(pg["season"].unique())
    by = {}
    for (y, gk), g in pg.groupby(["season", "gk"]):
        team_min = g.groupby("team")["game_minutes"].sum() / 1.0  # each row carries the team-game length; summing over players overcounts: use per team-game
        tg = g.drop_duplicates(["game_id", "team"]).groupby("team")["game_minutes"].sum()
        pm = g.groupby(["team", "player_id"]).agg(minutes=("minutes", "sum"), gplus=("gplus", "sum")).reset_index()
        pm["share"] = pm["minutes"] / pm["team"].map(tg)
        bench = pm[pm["share"] < share_min]
        league = float(g["gplus"].sum() / max(1.0, g["minutes"].sum()))
        rate = float((bench["gplus"].sum() + 5000.0 * league) / (bench["minutes"].sum() + 5000.0)) if len(bench) else league
        by[(y, gk)] = (rate, league)
    for y in seasons:
        for gk in (False, True):
            prev = [s for s in seasons if s < y]
            out[(y, gk)] = by.get((prev[-1], gk), by.get((y, gk), (0.0, 0.0))) if prev else by.get((y, gk), (0.0, 0.0))
    return out  # (season, gk) -> (replacement rate, league mean rate), g+ per minute


def build(share_min: float = 0.3, m0: float = 900.0, window: int = 10, value_days: int = 365, roster_look: int = 5, m0_gk: float = 3000.0, present_min: float = 60.0, basis: str = None, share_full: float = 0.6) -> tuple[pd.DataFrame, pd.DataFrame]:
    pg, gm, names = load_player_games(); pg = with_basis(pg, basis)
    repl = replacement_rates(pg, share_full)
    pg = pg.sort_values(["date", "game_id"]).reset_index(drop=True)
    # per-player trailing-365-day sums: cumulative arrays by player (dates sorted); per-club trailing window of the last `window` games
    by_player = {pid: g[["date", "minutes", "gplus"]].to_numpy() for pid, g in pg.groupby("player_id")}
    p_dates = {pid: np.array(v[:, 0], dtype="datetime64[D]") for pid, v in by_player.items()}
    p_cum = {pid: (np.concatenate([[0.0], np.cumsum(v[:, 1].astype(float))]), np.concatenate([[0.0], np.cumsum(v[:, 2].astype(float))])) for pid, v in by_player.items()}
    pname = {pid: names.get(pid, pid) for pid in by_player}
    is_gk = pg.groupby("player_id")["gk"].max().to_dict()
    # first-season appearance index per (team, season, player): games (ordinal within the team's season) in which he appeared
    team_games = {}  # team -> list of (date, game_id, season, opp, home, game_minutes, {player: minutes})
    for (team, gid), g in pg.groupby(["team", "game_id"], sort=False):
        r0 = g.iloc[0]
        team_games.setdefault(team, []).append((r0["date"], gid, int(r0["season"]), r0["opp"], bool(r0["home"]), float(r0["game_minutes"]), dict(zip(g["player_id"], g["minutes"].astype(float)))))
    for t in team_games:
        team_games[t].sort(key=lambda x: (x[0], x[1]))
    name_pid = {}
    for pid, nm in pname.items():
        name_pid.setdefault(nm, []).append(pid)
    ovr = {}   # team -> [(pid, value, from, to)]: hand-set player values (player_overrides)
    for o in player_overrides():
        for pid in name_pid.get(o["player"], []):
            ovr.setdefault(o["team"], []).append((pid, o["value"], o["from"], o["to"]))

    def trailing(pid: str, d: np.datetime64) -> tuple[float, float]:
        """(minutes, g+) of the player over [d - value_days, d), games strictly before d."""
        ds = p_dates[pid]; cm, cg = p_cum[pid]
        hi = int(np.searchsorted(ds, d, side="left")); lo = int(np.searchsorted(ds, d - np.timedelta64(value_days, "D"), side="left"))
        return cm[hi] - cm[lo], cg[hi] - cg[lo]

    team_rows = []; player_rows = []
    for team, gl in team_games.items():
        win = deque()  # the club's last `window` games: (season, game_minutes, {player: minutes})
        season_app = defaultdict(dict)   # season -> player -> ordinal of first appearance for this club
        season_ord = defaultdict(int)
        for k, (date, gid, season, opp, home, gmin, mins) in enumerate(gl):
            season_ord[season] += 1; ordn = season_ord[season]
            for pid in mins:
                if mins[pid] > 0 and pid not in season_app[season]:
                    season_app[season][pid] = ordn
            d = np.datetime64(date)
            n_win = len(win); mv = 0.0; n_reg = 0; n_abs = 0; absent = []
            if n_win >= 3:
                tot_min = sum(w[1] for w in win)
                pmin = defaultdict(float)
                for w in win:
                    for pid, m in w[2].items():
                        pmin[pid] += m
                # club prior: minutes-weighted g+ rate of everyone who played in the window, from their trailing-365 totals
                club_m = club_g = 0.0; rates = {}
                for pid in pmin:
                    m, gv = trailing(pid, d); rates[pid] = (m, gv)
                    if not is_gk.get(pid, False):
                        club_m += m; club_g += gv
                for pid, m_w in pmin.items():
                    share = m_w / tot_min if tot_min > 0 else 0.0
                    if share < share_min:
                        continue
                    gk = bool(is_gk.get(pid, False))
                    # roster rule at the season start: the player must appear for the club in this season by game ordn + roster_look
                    first = season_app[season].get(pid)
                    if first is None or first > ordn + roster_look:
                        # not yet appeared this season: look ahead within the club's next games of this season
                        ahead = [g for g in gl[k + 1:k + 1 + roster_look] if g[2] == season and g[6].get(pid, 0) > 0]
                        if ordn <= roster_look and not ahead and first is None:
                            continue  # off-season departure
                    n_reg += int(ramp(share, share_min, share_full) >= 0.5)
                    played = mins.get(pid, 0.0)
                    frac = max(0.0, 1.0 - played / present_min)
                    if frac < 0.05:
                        continue
                    m, gv = rates[pid]
                    repl_rate, league_rate = repl.get((season, gk), (0.0, 0.0))
                    if gk:
                        rate = (gv + m0_gk * league_rate) / (m + m0_gk)
                    else:
                        prior = club_g / club_m if club_m > 0 else 0.0
                        rate = (gv + m0 * prior) / (m + m0)
                    value = GAME_MIN * (rate - repl_rate)
                    w = ramp(share, share_min, share_full)   # regular weight: 0 at share_min, 1 at share_full
                    mv += value * frac * w; n_abs += int(frac >= 0.5 and w >= 0.5)
                    absent.append((pid, value, frac, played, share, m, w))
            for opid, oval, ofrom, oto in ovr.get(team, []):   # a hand-valued player: regular by decree, his value replaces the minutes-based one
                if not (ofrom <= date <= oto):
                    continue
                for x in [x for x in absent if x[0] == opid]:
                    mv -= x[1] * x[2] * x[6]; n_abs -= int(x[2] >= 0.5 and x[6] >= 0.5); absent.remove(x)
                ofrac = override_frac(mins.get(opid, 0.0), present_min)
                if ofrac >= 0.05:
                    mv += oval * ofrac; n_abs += int(ofrac >= 0.5)
                    absent.append((opid, oval, ofrac, mins.get(opid, 0.0), float("nan"), 0.0, 1.0))
            team_rows.append({"season": season, "date": date, "game_id": gid, "team": team, "opp": opp, "home": int(home), "mv": round(mv, 4), "n_regular": n_reg, "n_absent": n_abs,
                              "early": int(n_win < 3), "game_ordinal": ordn, "absent": "; ".join(f"{pname[p]} {v:+.2f}x{f * w:.2f}" for p, v, f, _, _, _, w in sorted(absent, key=lambda x: -x[1] * x[2] * x[6])[:4])})
            for pid, value, frac, played, share, m, w in absent:
                player_rows.append({"season": season, "date": date, "game_id": gid, "team": team, "opp": opp, "home": int(home), "player_id": pid, "player": pname[pid], "gk": int(bool(is_gk.get(pid, False))),
                                    "value_per96": round(value, 4), "absent_frac": round(frac * w, 3), "minutes": played, "share_trailing10": round(share, 3), "minutes_365": m})
            win.append((season, gmin, mins))
            if len(win) > window:
                win.popleft()
    tm = pd.DataFrame(team_rows).sort_values(["date", "team"]).reset_index(drop=True)
    pl = pd.DataFrame(player_rows).sort_values(["date", "team"]).reset_index(drop=True)
    return tm, pl


def match_frame(tm: pd.DataFrame) -> pd.DataFrame:
    """One row per match: (season, date, home, away, mv_home, mv_away, early) from the team rows."""
    h = tm[tm["home"] == 1][["season", "date", "game_id", "team", "opp", "mv", "early", "n_absent", "absent"]].rename(columns={"team": "home", "opp": "away", "mv": "mv_home", "early": "early_h", "n_absent": "n_abs_h", "absent": "absent_h"})
    a = tm[tm["home"] == 0][["game_id", "mv", "early", "n_absent", "absent"]].rename(columns={"mv": "mv_away", "early": "early_a", "n_absent": "n_abs_a", "absent": "absent_a"})
    m = h.merge(a, on="game_id", how="inner")
    m["early"] = ((m["early_h"] + m["early_a"]) > 0).astype(int)
    return m


def load_matches() -> pd.DataFrame:
    tm = pd.read_csv(OUT_TEAM, dtype={"season": str})
    return match_frame(tm)


def report(tm: pd.DataFrame, pl: pd.DataFrame) -> str:
    L = ["# Absence dataset from ASA minutes (scripts/absences.py)", ""]
    L.append(f"team-games {len(tm)} over seasons {tm['season'].min()}-{tm['season'].max()}; absent-regular rows {len(pl)}; share of team-games with no window yet (early) {tm['early'].mean():.3f}")
    ok = tm[tm["early"] == 0]
    L.append(f"missing value (goals), team-games with a window: mean {ok['mv'].mean():.3f}, sd {ok['mv'].std():.3f}, median {ok['mv'].median():.3f}, p90 {ok['mv'].quantile(0.9):.3f}, p99 {ok['mv'].quantile(0.99):.3f}, max {ok['mv'].max():.3f}; share zero {(ok['mv'].abs() < 1e-9).mean():.3f}; regulars per team-game {ok['n_regular'].mean():.1f}, absent regulars {ok['n_absent'].mean():.2f}")
    L.append(f"match-level difference (home mv - away mv): sd {(match_frame(tm).eval('mv_home - mv_away')).std():.3f}")
    L.append("\nby season (mean mv, p90, regulars, absent):")
    for s, g in ok.groupby("season"):
        L.append(f"  {s}: {g['mv'].mean():.3f}, {g['mv'].quantile(0.9):.3f}, {g['n_regular'].mean():.1f}, {g['n_absent'].mean():.2f} (n {len(g)})")
    L.append("\nlargest single-player absences (value per 96 x absent fraction), top 25:")
    pl = pl.assign(cost=pl["value_per96"] * pl["absent_frac"])
    for r in pl.sort_values("cost", ascending=False).head(25).itertuples(index=False):
        L.append(f"  {r.date} {r.team} v {r.opp}: {r.player} {r.cost:+.3f} (value {r.value_per96:+.2f}/96, absent {r.absent_frac:.2f}, share {r.share_trailing10:.2f}, {int(r.minutes_365)} min in 365d)")
    L.append("\nmost valuable players by season (value per 96 at their last absence of the season), top 3 per season from 2020:")
    for s, g in pl[pl["season"].astype(int) >= 2020].groupby("season"):
        top = g.sort_values("date").groupby("player_id").last().sort_values("value_per96", ascending=False).head(3)
        L.append(f"  {s}: " + ", ".join(f"{r.player} ({r.team}) {r.value_per96:+.2f}" for r in top.itertuples()))
    L.append("\nplayers absent most often (games missed as a regular, fully absent), top 10:")
    for p, g in sorted(pl[pl["absent_frac"] >= 0.5].groupby("player"), key=lambda x: -len(x[1]))[:10]:
        L.append(f"  {p}: {len(g)} games, mean value {g['value_per96'].mean():+.2f}")
    L.append("\nteam-games with the largest missing value, top 15:")
    for r in ok.sort_values("mv", ascending=False).head(15).itertuples(index=False):
        L.append(f"  {r.date} {r.team} v {r.opp}: {r.mv:+.2f} [{r.absent}]")
    return "\n".join(L)


def complete_seasons() -> list:
    """Seasons the raw files can rebuild faithfully: the season's own files and the previous season's (trailing 365-day values and
    the replacement rate reach back a season); the first season stands alone."""
    have = lambda y: all(os.path.exists(p) and os.path.getsize(p) > 100 for p in (os.path.join(RAW, f"{k}_{y}.json") for k in ("games", "players", "goalkeepers")))
    return [y for y in SEASONS if have(y) and (y == SEASONS[0] or have(y - 1))]


def keep_unbuilt(tm: pd.DataFrame, pl: pd.DataFrame, suffix: str = "") -> tuple[pd.DataFrame, pd.DataFrame]:
    """A container holding only this season's raw files (the morning routine's) must not shrink the dataset: seasons that could not
    be rebuilt faithfully keep their rows from the file on disk, and rebuilt seasons replace theirs (found 2026-10-19: the routine
    had cut absences.csv to 2026, so the full-health ratings netted no close before 2026)."""
    ok = {str(y) for y in complete_seasons()}
    tm = tm[tm["season"].astype(str).isin(ok)]; pl = pl[pl["season"].astype(str).isin(ok)]
    keep = []
    for new, path in ((tm, OUT_TEAM), (pl, OUT_PLAYERS)):
        path = path.replace(".csv", suffix + ".csv")
        old = pd.read_csv(path, dtype={"season": str}) if os.path.exists(path) else pd.DataFrame(columns=new.columns)
        old = old[~old["season"].astype(str).isin(ok)]
        keep.append(pd.concat([old, new.astype({"season": str})], ignore_index=True).sort_values(["season", "date"], kind="stable").reset_index(drop=True))
    kept = sorted(set(keep[0]["season"].astype(str)) - ok)
    print(f"absences: rebuilt seasons {sorted(ok)}; kept from the file on disk {kept}", file=sys.stderr)
    return keep[0], keep[1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["build", "report"]); ap.add_argument("--share-min", type=float, default=0.3); ap.add_argument("--m0", type=float, default=900.0); ap.add_argument("--m0-gk", type=float, default=3000.0); ap.add_argument("--basis", default=None, choices=["aa", "raw"]); ap.add_argument("--out-suffix", default=""); ap.add_argument("--knockouts", action="store_true"); ap.add_argument("--no-knockouts", action="store_true")
    a = ap.parse_args()
    global KNOCKOUTS
    if a.no_knockouts:
        KNOCKOUTS = False
    if a.stage == "build":
        tm, pl = build(a.share_min, a.m0, m0_gk=a.m0_gk, basis=a.basis)
        tm, pl = keep_unbuilt(tm, pl, a.out_suffix)
        tm.to_csv(OUT_TEAM.replace(".csv", a.out_suffix + ".csv"), index=False); pl.to_csv(OUT_PLAYERS.replace(".csv", a.out_suffix + ".csv"), index=False)
        print(f"absences: {len(tm)} team-games, {len(pl)} absent-regular rows -> {OUT_TEAM.replace('.csv', a.out_suffix + '.csv')} (basis {a.basis or BASIS})")
    tm = pd.read_csv(OUT_TEAM.replace(".csv", a.out_suffix + ".csv"), dtype={"season": str}); pl = pd.read_csv(OUT_PLAYERS.replace(".csv", a.out_suffix + ".csv"), dtype={"season": str})
    txt = report(tm, pl); print(txt)
    os.makedirs(os.path.join(ROOT, "outputs", "calibration"), exist_ok=True)
    open(os.path.join(ROOT, "outputs", "calibration", "absences" + a.out_suffix + ".md"), "w").write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())


def knockout_last_game(seasons) -> dict:
    """player_id -> last date he appeared in a knockout (playoff / tournament) game, from the raw ASA files (those games carry no
    absence data, but a playoff appearance must clear a live absence row; playoff readiness 2026-11-03, proposal 2)."""
    out = {}
    for y in seasons:
        gp = os.path.join(RAW, f"games_{y}.json"); pp = os.path.join(RAW, f"players_{y}.json"); kp = os.path.join(RAW, f"goalkeepers_{y}.json")
        if not all(os.path.exists(p) and os.path.getsize(p) > 100 for p in (gp, pp, kp)):
            continue
        ko = {}
        for g in json.load(open(gp)):
            if g.get("knockout_game") and g.get("status") == "FullTime":
                ko[g["game_id"]] = str((pd.Timestamp(g["date_time_utc"].replace(" UTC", "")) - pd.Timedelta(hours=4)).date())
        for path in (pp, kp):
            for r in json.load(open(path)):
                dd = ko.get(r["game_id"])
                if dd and float(r.get("minutes_played") or 0) > 0:
                    out[r["player_id"]] = max(out.get(r["player_id"], ""), dd)
    return out


def values_asof(asof: str, seasons=None, share_min: float = 0.3, m0: float = 900.0, m0_gk: float = 3000.0, window: int = 10, value_days: int = 365, basis: str = None, share_full: float = 0.6) -> pd.DataFrame:
    """Every player with league minutes in the trailing 365 days before `asof`: his club (latest game), value per 96 above
    replacement (same shrinkage as `build`), share of the club's minutes over its trailing ten games before asof (regular when
    at least share_min), games in that window, last game date. For the live absence list (scripts/absence_values.py)."""
    y = int(asof[:4])
    pg, gm, names = load_player_games(seasons or [y - 1, y]); pg = with_basis(pg, basis)
    repl = replacement_rates(pg, share_full)
    pg = pg[pg["date"] < asof].sort_values(["date", "game_id"])
    d = np.datetime64(asof)
    lo = str((pd.Timestamp(asof) - pd.Timedelta(days=value_days)).date())
    win = pg[pg["date"] >= lo]
    tot = win.groupby("player_id").agg(minutes=("minutes", "sum"), gplus=("gplus", "sum"), last_game=("date", "max"), gk=("gk", "max"))
    kol = knockout_last_game(seasons or [y - 1, y])   # playoff appearances before asof count as a last game (2026-11-03)
    if kol:
        tot["last_game"] = [max(str(lg), kol.get(pid, "")) if kol.get(pid, "") < asof else str(lg) for pid, lg in zip(tot.index, tot["last_game"])]
    last_team = pg.sort_values("date").groupby("player_id")["team"].last()
    rows = []
    for team, g in pg.groupby("team"):
        games = g.drop_duplicates("game_id").sort_values("date").tail(window)
        if len(games) == 0:
            continue
        gids = set(games["game_id"]); tot_min = float(games["game_minutes"].sum())
        tw = g[g["game_id"].isin(gids)]
        pmin = tw.groupby("player_id")["minutes"].sum(); pgames = tw[tw["minutes"] > 0].groupby("player_id")["game_id"].nunique()
        ids = set(tot.index) & set(last_team[last_team == team].index)
        club = tot.loc[[i for i in ids if not tot.loc[i, "gk"]]]
        club_rate = float(club["gplus"].sum() / club["minutes"].sum()) if len(club) and club["minutes"].sum() > 0 else 0.0
        season = y
        for pid in ids:
            r = tot.loc[pid]; gk = bool(r["gk"])
            repl_rate, league_rate = repl.get((season, gk), repl.get((season - 1, gk), (0.0, 0.0)))
            rate = (r["gplus"] + m0_gk * league_rate) / (r["minutes"] + m0_gk) if gk else (r["gplus"] + m0 * club_rate) / (r["minutes"] + m0)
            share = float(pmin.get(pid, 0.0)) / tot_min if tot_min > 0 else 0.0
            rows.append({"player_id": pid, "player": names.get(pid, pid), "team": team, "gk": int(gk), "value_per96": round(GAME_MIN * (rate - repl_rate), 4), "share_trailing10": round(share, 3),
                         "regular": round(ramp(share, share_min, share_full), 3), "games_trailing10": int(pgames.get(pid, 0)), "minutes_365": float(r["minutes"]), "last_game": r["last_game"], "window_games": len(games)})
    out = pd.DataFrame(rows)
    for o in player_overrides():   # hand-set values: regular by decree at the set value (the live list charges prob_out x value)
        if not (o["from"] <= asof <= o["to"]):
            continue
        m = (out["team"] == o["team"]) & (out["player"] == o["player"]) if len(out) else pd.Series([], dtype=bool)
        if len(out) and m.any():
            out.loc[m, "value_per96"] = round(o["value"], 4); out.loc[m, "regular"] = 1.0; out.loc[m, "hand_set"] = 1
        else:
            out = pd.concat([out, pd.DataFrame([{"player_id": "", "player": o["player"], "team": o["team"], "gk": 0, "value_per96": round(o["value"], 4), "share_trailing10": 0.0, "regular": 1.0,
                                                 "games_trailing10": 0, "minutes_365": 0.0, "last_game": "", "window_games": 0, "hand_set": 1}])], ignore_index=True)
    return out.sort_values(["team", "value_per96"], ascending=[True, False]).reset_index(drop=True)
