"""MLS Cup Playoffs (2026 format, verified Oct 2026): top 9 per conference; 8 v 9 Wild Card single match hosted by 8;
Round One best-of-three (1 v WC, 2 v 7, 3 v 6, 4 v 5; higher seed hosts games 1 and 3; every game has a winner);
conference semis and finals single matches hosted by the higher seed; MLS Cup hosted by the finalist with the better
regular-season record. A level Wild Card or Round One game goes straight to penalties (a coin flip); a level conference semi,
conference final or MLS Cup plays 30 minutes of extra time first (the 2026 guidelines: two 15-minute periods in their entirety,
then penalties), simulated as a mini-match at a third of the goal means (`extra_time`). Each match is played at the two clubs' team total
(the regular season's rule) and a playoff match already played is locked to its real winner (`locked_tables`)."""
from __future__ import annotations
import numpy as np
from .engine import sample_goals

STAGE = {"missed": 0, "wild_card": 1, "round_one": 2, "conf_semi": 3, "conf_final": 4, "cup_final": 5, "cup_winner": 6}
STAGE_NAME = {v: k for k, v in STAGE.items()}


def pair_totals(teams, tt, default, shift: float = 0.0) -> np.ndarray:
    """(n, n) match totals for the knockouts by the regular season's rule (scripts/refresh_ratings.fixture_total): league base
    plus both clubs' offsets, clipped to [2.0, 4.5]; the flat default when team totals are off (tt empty). `shift` (knob
    playoff_total_shift, -0.12 since 2026-11-30, playoff review A1): Pinnacle's playoff totals sit 0.12 below this method."""
    n = len(teams)
    if not tt:
        return np.full((n, n), float(default) + float(shift))
    u = np.array([float(tt["offsets"].get(t, 0.0)) for t in teams])
    return np.clip(float(tt["base"]) + float(shift) + u[:, None] + u[None, :], 2.0, 4.5)


def real_playoff_results(res, teams, season) -> list:
    """The season's played playoff matches (results.csv rows with competition "MLS Cup Playoffs") as [(home, away, winner)]
    team indices in date order. The winner is the feed's (penalties included); a level score without one cannot be locked
    and is skipped with a warning."""
    import sys
    idx = {t: i for i, t in enumerate(teams)}
    out = []
    rows = res[(res["competition"] == "MLS Cup Playoffs") & (res["date"].astype(str).str[:4] == str(season))] if len(res) else res
    for r in sorted(rows.to_dict("records"), key=lambda r: r["date"]):
        h, a = r["home"], r["away"]
        if h not in idx or a not in idx:
            continue
        w = str(r.get("winner") or "")
        if not w:
            try:
                hg, ag = int(r["hg"]), int(r["ag"])
            except (TypeError, ValueError):
                continue
            w = h if hg > ag else (a if ag > hg else "")
        if w not in (h, a):
            print(f"playoffs: {r['date']} {h} v {a} has no winner on file; not locked (its meeting slot is kept)", file=sys.stderr)
            out.append((idx[h], idx[a], -1)); continue
        out.append((idx[h], idx[a], idx[w]))
    return out


def locked_tables(n, results) -> np.ndarray | None:
    """results [(home, away, winner)] in date order -> (3, n, n): L[k, a, b] = the winner of the k-th meeting of a and b in
    either order, -1 when not played. Single-match rounds read k 0; a Round One series reads k 0, 1, 2 for games 1-3."""
    if not results:
        return None
    L = np.full((3, n, n), -1, dtype=np.int16); seen = {}
    for h, a, w in results:
        k = seen.get(frozenset((h, a)), 0); seen[frozenset((h, a))] = k + 1
        if k < 3 and w >= 0:
            L[k, h, a] = L[k, a, h] = w
    return L


def line_tables(n, lines) -> tuple | None:
    """lines [(home, away, k, g, T)] (posted Pinnacle lines of unplayed playoff games: home margin in goals incl. home edge, total,
    k = the meeting index of the pair, as locked_tables counts it) -> (G, TT), each (3, n, n): G[k, h, a] = g for the listed host,
    G[k, a, h] = -g (the mirrored line if the sim hosts the other way round), nan where no line; TT the total. 2026-11-03 (playoff
    readiness proposal 1): a lined playoff game is priced off Pinnacle, as a lined league fixture is (posted_line_shrink 1.0)."""
    if not lines:
        return None
    G = np.full((3, n, n), np.nan); TT = np.full((3, n, n), np.nan)
    for h, a, k, g, t in lines:
        if 0 <= k < 3 and np.isfinite(g):
            G[k, h, a] = g; G[k, a, h] = -g; TT[k, h, a] = TT[k, a, h] = t
    return G, TT


def carry_tables(n, carry):
    """carry [(home, away, k, d)] (series carry, 2026-11-11: the part of an earlier meeting's Pinnacle line that the ratings have not
    absorbed, in goals on the listed host's margin for meeting k of the pair) -> (3, n, n): C[k, h, a] = d, C[k, a, h] = -d, 0 elsewhere.
    Added to the ratings' price of that meeting (the rating draw and drift stay); a posted line for the meeting itself overrides it."""
    if not carry:
        return None
    C = np.zeros((3, n, n))
    for h, a, k, d in carry:
        if 0 <= k < 3 and np.isfinite(d):
            C[k, h, a] = d; C[k, a, h] = -d
    return C


class ShortOuts:
    """Undated short-term outs in the bracket: S (T,) goals each
    club's undated, non-long-term outs take off its rating at full weight (factor_abs x value), charged curve[k-1] in the club's k-th
    unplayed playoff game of the season (the last value for every later game). cnt (N, T) counts each club's simulated (unlocked)
    playoff games so far, so a semi after a Round One sweep is game 2 or 3 for the club, after a game 3 one later."""

    def __init__(self, S, curve, n_seasons: int, n_teams: int):
        self.S = np.atleast_2d(np.asarray(S, float))   # (offsets, T): row o = the rows with o games already played since they were confirmed (2026-11-29); a flat (T,) is offset 0
        self.c = np.asarray([float(x) for x in curve], float)
        self.cnt = np.zeros((n_seasons, n_teams), dtype=np.int16)

    def adj(self, rows, h, v):
        """Goals on the host's margin of the next game between h and v (per season)."""
        out = 0.0
        for o in range(self.S.shape[0]):
            kh = np.minimum(self.cnt[rows, h] + 1 + o, len(self.c)) - 1; kv = np.minimum(self.cnt[rows, v] + 1 + o, len(self.c)) - 1
            out = out + self.S[o][h] * self.c[kh] - self.S[o][v] * self.c[kv]
        return out

    def tick(self, rows, h, v, locked=None, happened=None):
        """Count the game for both clubs where it was simulated (not locked to a real result) and, for a series game 3, played."""
        inc = np.ones(len(rows), dtype=bool)
        if locked is not None:
            inc &= locked[h, v] < 0
        if happened is not None:
            inc &= happened
        self.cnt[rows, h] += inc; self.cnt[rows, v] += inc


def _add(a, b):
    return b if a is None else (a if b is None else a + b)


def round_adj(PA, k, h, v):
    """Goals on the host's margin from the round's own absence values (2026-11-29): PA (3, T) = each club's goals in the conference
    semi (k 0), conference final (1) and Cup (2) on top of the playoff_adj already in the ratings, so a dated absence that ends
    before a later round is not charged in it. None without the table."""
    return None if PA is None else PA[k][h] - PA[k][v]


def knockout(rng, R, home_idx, away_idx, home_edge, T, floor, shared, rho=0.0, locked=None, extra_time=False, club_he=None, rng2=None, line=None, carry=None, adj=None):
    """One match per season; returns bool array home_wins. T is a scalar or the (n, n) pair_totals table; locked is one
    (n, n) slice of locked_tables (or None). With extra_time (semis, finals, the Cup) a level game plays 30 more minutes at a
    third of the goal means (same margin, so the stronger side keeps its edge) before the penalty coin; without it (Wild Card,
    Round One) straight to the coin. The dice are thrown either way, so a locked game leaves the stream unchanged."""
    n = np.arange(R.shape[0])
    g = R[n, home_idx] - R[n, away_idx] + home_edge + (club_he[home_idx] if club_he is not None else 0.0)   # club_he: the host's home delta (review 2026-10-27, proposal 7)
    Tg = T[home_idx, away_idx] if np.ndim(T) == 2 else np.full_like(g, T)
    if carry is not None:   # series carry: an earlier meeting's line, on top of the ratings
        g = g + carry[home_idx, away_idx]
    if adj is not None:     # per-season goals on the host's margin (rest and short week before the conference semis, 2026-11-21)
        g = g + adj
    if line is not None:   # a posted Pinnacle line for this meeting of the pair prices the game outright (no rating draw, no drift), total included
        G, TT = line
        gl = G[home_idx, away_idx]; has = np.isfinite(gl)
        if has.any():
            g = np.where(has, gl, g); Tg = np.where(has, TT[home_idx, away_idx], Tg)
    xh, xa = sample_goals(rng, g, Tg, floor, shared, rho, rng2)
    draw = xh == xa
    coin = rng.random(len(g)) < 0.5
    settled = coin
    if extra_time:
        eh, ea = sample_goals(rng, g / 3.0, Tg / 3.0, floor / 3.0, shared / 3.0, 0.0, rng2)
        settled = np.where(eh > ea, True, np.where(eh < ea, False, coin))
    hw = np.where(draw, settled, xh > xa)
    if locked is not None:
        lw = locked[home_idx, away_idx]
        hw = np.where(lw >= 0, lw == home_idx, hw)
    return hw


def best_of_three(rng, R, hi_idx, lo_idx, home_edge, T, floor, shared, rho=0.0, L=None, club_he=None, rng2=None, PL=None, PC=None, return_games=False, SA=None):
    """Higher seed hosts games 1 and 3, lower seed hosts game 2. No draws, so first-to-two == majority of three. Game 3 is always
    drawn (the stream stays paired); with return_games, also the series length (2 when games 1 and 2 went the same way, else 3)."""
    lk = (lambda k: None) if L is None else (lambda k: L[k])
    pl = (lambda k: None) if PL is None else (lambda k: (PL[0][k], PL[1][k]))
    pc = (lambda k: None) if PC is None else (lambda k: PC[k])
    rows = np.arange(R.shape[0])
    sa = (lambda h, v: None) if SA is None else (lambda h, v: SA.adj(rows, h, v))
    w1 = knockout(rng, R, hi_idx, lo_idx, home_edge, T, floor, shared, rho, lk(0), club_he=club_he, rng2=rng2, line=pl(0), carry=pc(0), adj=sa(hi_idx, lo_idx))
    if SA is not None:
        SA.tick(rows, hi_idx, lo_idx, lk(0))
    w2 = ~knockout(rng, R, lo_idx, hi_idx, home_edge, T, floor, shared, rho, lk(1), club_he=club_he, rng2=rng2, line=pl(1), carry=pc(1), adj=sa(lo_idx, hi_idx))
    if SA is not None:
        SA.tick(rows, hi_idx, lo_idx, lk(1))
    w3 = knockout(rng, R, hi_idx, lo_idx, home_edge, T, floor, shared, rho, lk(2), club_he=club_he, rng2=rng2, line=pl(2), carry=pc(2), adj=sa(hi_idx, lo_idx))
    if SA is not None:
        SA.tick(rows, hi_idx, lo_idx, lk(2), happened=(w1 != w2))
    hw = (w1.astype(int) + w2.astype(int) + w3.astype(int)) >= 2
    if return_games:
        return hw, np.where(w1 == w2, 2, 3)
    return hw


def rest_adj(rest, rows, h, v, games):
    """Goals on the host's margin of a conference semi from each side's rest after Round One (2026-11-21): rest is
    {"rest": goals per day of rest difference (cap 10), "short": goals per short-week flag, "d2"/"d3": (T,) days from the club's
    scheduled game 2 / game 3 to the semis, "s2"/"s3": (T,) short-week flags (both averaged over the two semi dates)}; games is
    (N, T) series length per club. None when the schedule has no series dates."""
    if rest is None:
        return None
    gh, gv = games[rows, h], games[rows, v]
    dh = np.where(gh == 2, rest["d2"][h], rest["d3"][h]); dv = np.where(gv == 2, rest["d2"][v], rest["d3"][v])
    sh = np.where(gh == 2, rest["s2"][h], rest["s3"][h]); sv = np.where(gv == 2, rest["s2"][v], rest["s3"][v])
    return rest["rest"] * (np.minimum(dh, 10.0) - np.minimum(dv, 10.0)) + rest["short"] * (sh - sv)


def conference_bracket(rng, R, seeds, home_edge, T, floor, shared, stage, rho=0.0, L=None, club_he=None, rng2=None, PL=None, PC=None, rest=None, SA=None, PA=None):
    """seeds: (N, 9) team indices by seed 1..9. Fills `stage` (N, T_teams) in place. Returns champion idx (N,). L: locked_tables
    or None. rest: see rest_adj (rest and short week in the conference semis, from each Round One series' length)."""
    N = R.shape[0]
    L0 = None if L is None else L[0]
    PL0 = None if PL is None else (PL[0][0], PL[1][0])
    rows = np.arange(N)
    s = {k: seeds[:, k - 1] for k in range(1, 10)}
    for k in range(1, 10):
        stage[rows, s[k]] = np.maximum(stage[rows, s[k]], STAGE["round_one"] if k <= 7 else STAGE["wild_card"])
    # Wild Card: 8 hosts 9
    w8 = knockout(rng, R, s[8], s[9], home_edge, T, floor, shared, rho, L0, club_he=club_he, rng2=rng2, line=PL0,
                  adj=None if SA is None else SA.adj(rows, s[8], s[9]))
    if SA is not None:
        SA.tick(rows, s[8], s[9], L0)
    wc = np.where(w8, s[8], s[9])
    stage[rows, wc] = STAGE["round_one"]
    # Round One: 1 v WC, 2 v 7, 3 v 6, 4 v 5
    pairs = [(s[1], wc), (s[2], s[7]), (s[3], s[6]), (s[4], s[5])]
    r1 = []
    games = np.full(stage.shape, 2, dtype=np.int8)
    for hi, lo in pairs:
        hw, ng = best_of_three(rng, R, hi, lo, home_edge, T, floor, shared, rho, L, club_he=club_he, rng2=rng2, PL=PL, PC=PC, return_games=True, SA=SA)
        games[rows, hi] = ng; games[rows, lo] = ng
        r1.append(np.where(hw, hi, lo))
    for w in r1:
        stage[rows, w] = STAGE["conf_semi"]
    # Conference semis: (1/WC) v (4/5), (2/7) v (3/6); higher seed hosts
    seed_of = np.empty_like(stage)
    for k in range(1, 10):
        seed_of[rows, s[k]] = k
    def host_order(a, b):
        a_hi = seed_of[rows, a] < seed_of[rows, b]
        return np.where(a_hi, a, b), np.where(a_hi, b, a)
    sf = []
    for a, b in ((r1[0], r1[3]), (r1[1], r1[2])):
        h, v = host_order(a, b)
        hw = knockout(rng, R, h, v, home_edge, T, floor, shared, rho, None if L is None else L[0], extra_time=True, club_he=club_he, rng2=rng2, line=PL0,
                      adj=_add(_add(rest_adj(rest, rows, h, v, games), None if SA is None else SA.adj(rows, h, v)), round_adj(PA, 0, h, v)))
        if SA is not None:
            SA.tick(rows, h, v, None if L is None else L[0])
        sf.append(np.where(hw, h, v))
    for w in sf:
        stage[rows, w] = STAGE["conf_final"]
    h, v = host_order(sf[0], sf[1])
    hw = knockout(rng, R, h, v, home_edge, T, floor, shared, rho, None if L is None else L[0], extra_time=True, club_he=club_he, rng2=rng2, line=PL0,
                  adj=_add(None if SA is None else SA.adj(rows, h, v), round_adj(PA, 1, h, v)))
    if SA is not None:
        SA.tick(rows, h, v, None if L is None else L[0])
    champ = np.where(hw, h, v)
    stage[rows, champ] = STAGE["cup_final"]
    return champ


def mls_cup(rng, R, east_champ, west_champ, league_pos, home_edge, T, floor, shared, stage, rho=0.0, L=None, club_he=None, rng2=None, PL=None, SA=None, PA=None):
    rows = np.arange(R.shape[0])
    PL0 = None if PL is None else (PL[0][0], PL[1][0])
    east_hosts = league_pos[rows, east_champ] < league_pos[rows, west_champ]
    h = np.where(east_hosts, east_champ, west_champ)
    v = np.where(east_hosts, west_champ, east_champ)
    hw = knockout(rng, R, h, v, home_edge, T, floor, shared, rho, None if L is None else L[0], extra_time=True, club_he=club_he, rng2=rng2, line=PL0,
                  adj=_add(None if SA is None else SA.adj(rows, h, v), round_adj(PA, 2, h, v)))
    winner = np.where(hw, h, v)
    stage[rows, winner] = STAGE["cup_winner"]
    return winner
