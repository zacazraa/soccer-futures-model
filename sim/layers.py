"""Layers on top of the ratings: injuries, call-ups, hand adjustments, scenarios. `rating_adjustments` / `hand_week_values`
return rating-level hand goals (weekly hand log); every other layer returns a per-fixture adjustment in goals
(positive favours the home side)."""
from __future__ import annotations
import datetime as dt
import pandas as pd
from .ratings import half_life_weights


def _d(x):
    try:
        return pd.Timestamp(x).date() if str(x) != "" else None
    except Exception:
        return None


def absorption_share(team: str, d0, d1, closes: pd.DataFrame, asof, half_life: float) -> float:
    """Share of the team's half-life weight that comes from closes dated inside [d0, d1)."""
    if closes is None or len(closes) == 0:
        return 0.0
    c = closes[(closes["home"] == team) | (closes["away"] == team)]
    if len(c) == 0:
        return 0.0
    dates = pd.to_datetime(c["date"])
    w = half_life_weights(dates, asof, half_life)
    inside = (dates.dt.date >= d0) & (dates.dt.date < d1) if d1 is not None else (dates.dt.date >= d0)
    tot = w.sum()
    return float(w[inside.to_numpy()].sum() / tot) if tot > 0 else 0.0


def absence_penalty(value: float, prob_out: float, absent: bool, s: float) -> float:
    """penalty = value x ((1 - prob_out if absent else 1) - (1 - prob_out x s)); negative = cost, positive = return bonus."""
    now = (1.0 - prob_out) if absent else 1.0
    absorbed = 1.0 - prob_out * s
    return value * (now - absorbed)


def _rows_penalty(rows: pd.DataFrame, team: str, fixture_date, closes, asof, half_life, tiers: dict, start_col, end_col, default_value=None) -> tuple[float, list]:
    """Sum of penalties for one team on one fixture date. Returns (total, detail rows)."""
    total = 0.0
    details = []
    fd = _d(fixture_date)
    for r in rows.itertuples(index=False):
        d0, d1 = _d(getattr(r, start_col)), _d(getattr(r, end_col))
        if d0 is None:
            continue
        try:
            value = float(r.value_goals) if str(getattr(r, "value_goals", "")) != "" else None
        except (TypeError, ValueError):
            value = None
        if value is None:
            tier = str(getattr(r, "tier", "squad") or "squad").lower()
            value = float(tiers.get(tier.replace("doubt", "").strip() or "squad", tiers["squad"]))
            if "doubt" in tier:
                value *= 0.5
        try:
            p = float(r.prob_out) if str(r.prob_out).strip() != "" else 1.0
        except (TypeError, ValueError):
            p = 1.0
        absent = (fd >= d0) and (d1 is None or fd < d1)
        s = absorption_share(team, d0, min(d1, _d(asof)) if d1 else _d(asof), closes, asof, half_life)
        pen = absence_penalty(value, p, absent, s)
        if abs(pen) > 1e-9:
            total += pen
            details.append({"player": getattr(r, "player", ""), "value": value, "prob_out": p, "absent": absent, "absorbed": round(s, 3), "penalty": round(pen, 4)})
    return total, details


def team_penalty(team: str, fixture_date, injuries: pd.DataFrame, callups: pd.DataFrame, closes, asof, half_life, tiers: dict,
                 injuries_on: bool, callups_on: bool) -> dict:
    """Net penalty for a team on a date, in goals (negative = weaker)."""
    out = {"injury": 0.0, "callup": 0.0, "detail": []}
    if injuries_on and injuries is not None and len(injuries):
        rows = injuries[injuries["team"] == team]
        pen, det = _rows_penalty(rows, team, fixture_date, closes, asof, half_life, tiers, "out_from", "expected_return")
        out["injury"] = pen; out["detail"] += [dict(d, kind="injury") for d in det]
    if callups_on and callups is not None and len(callups):
        rows = callups[callups["team"] == team]
        pen, det = _rows_penalty(rows, team, fixture_date, closes, asof, half_life, tiers, "window_start", "window_end")
        out["callup"] = pen; out["detail"] += [dict(d, kind="callup") for d in det]
    return out


def _adj_dates(r):
    """(from, to) of an adjustments row; `from` is a Python keyword so itertuples renames it, hence positional access (team, goals, from, to, ...)."""
    return _d(r[2]) if len(r) > 2 else None, _d(r[3]) if len(r) > 3 else None


def hand_adjustment(team: str, fixture_date, adjustments: pd.DataFrame) -> float:
    """Dated (from/to) hand adjustments in goals for one fixture, by hand only. Rows with no `to` are rating-level
    (see rating_adjustments) and are not counted here, so nothing is applied twice."""
    if adjustments is None or len(adjustments) == 0:
        return 0.0
    fd = _d(fixture_date)
    tot = 0.0
    for r in adjustments[adjustments["team"] == team].itertuples(index=False):
        d0, d1 = _adj_dates(r)
        if d1 is None:
            continue
        if (d0 is None or fd >= d0) and fd <= d1:
            try:
                tot += float(r.goals)
            except (TypeError, ValueError):
                pass
    return tot


def week_of(d) -> str:
    """The hand-log week a date belongs to: weeks run Tuesday to Monday (ET), the same weeks the Games tab shows; keyed by the Tuesday."""
    dd = _d(d)
    return (dd - dt.timedelta(days=(dd.weekday() - 1) % 7)).isoformat()


def hand_week_values(log: pd.DataFrame, week: str) -> tuple[dict, str | None]:
    """The hand adjustments in force for `week`. Since 2026-11-29 each club's hand stays until it is changed:
    a club's value is its own newest row dated on or before `week` (rows of one week add up; a row of 0 ends the hand). Until then a
    week's rows were the whole set, so one new row for a new week dropped every other club's hand; the log was converted once
    (explicit 0 rows, source "migrated") so every past week reads as it did. A row with no club (the old "no adjustments this week"
    marker) still zeroes every club that has no newer row. Returns ({team: goals}, the newest week on or before `week` with any row)."""
    if log is None or len(log) == 0:
        return {}, None
    lg = log[log["week"].astype(str) <= str(week)]
    if not len(lg):
        return {}, None
    wk = lg["week"].astype(str)
    used = str(wk.max())
    reset = str(wk[lg["team"].astype(str) == ""].max()) if (lg["team"].astype(str) == "").any() else ""
    out = {}
    for team, g in lg[lg["team"].astype(str) != ""].groupby("team"):
        w = str(g["week"].astype(str).max())
        if reset and reset > w:
            continue
        tot = 0.0
        for v in g[g["week"].astype(str) == w]["goals"]:
            try:
                tot += float(v)
            except (TypeError, ValueError):
                pass
        if abs(tot) > 1e-9:
            out[team] = tot
    return out, used


def hand_since(log: pd.DataFrame, week: str) -> dict:
    """team -> the date (YYYY-MM-DD) its hand in force for `week` was first set: the earliest saved_at of the unbroken run of
    weeks (walking back from the week in force) in which the club carried the same value. A carry-over row re-saved later does
    not restart the clock (review 2026-10-27, proposal 2). Only clubs with a non-zero hand in force are returned."""
    cur, w = hand_week_values(log, week)
    if not cur:
        return {}
    weeks = sorted({str(x) for x in log["week"]} , reverse=True)
    weeks = [x for x in weeks if x <= str(w)]
    out = {}
    for team, v in cur.items():
        since = None
        for wk in weeks:   # newest week first; stop at the first week where the club's value differs or is missing
            rows = log[(log["week"].astype(str) == wk) & (log["team"] == team)]
            tot = 0.0
            for r in rows.itertuples(index=False):
                try:
                    tot += float(r.goals)
                except (TypeError, ValueError):
                    pass
            if not len(rows):
                continue   # no row for the club that week: the hand carried (2026-11-29: a hand stays until changed)
            if abs(tot - v) > 0.005:
                break
            saved = min(str(x)[:10] for x in rows["saved_at"])
            since = saved if since is None else min(since, saved)
        out[team] = since
    return out


def rating_adjustments(adjustments: pd.DataFrame, asof, log: pd.DataFrame | None = None) -> dict:
    """team -> goals added to the club's rating itself for a run dated `asof`: the weekly hand log's values for asof's week
    (carried over from the latest earlier week when the week has no rows of its own), plus any open-ended rows (no `to`) left
    in adjustments.csv whose `from` is on or before asof (legacy; the log is the record since 2026-10-16)."""
    out, _ = hand_week_values(log, week_of(asof)) if log is not None else ({}, None)
    if adjustments is None or len(adjustments) == 0:
        return out
    a = _d(asof)
    for r in adjustments.itertuples(index=False):
        d0, d1 = _adj_dates(r)
        if d1 is not None or (d0 is not None and a is not None and a < d0):
            continue
        try:
            out[r.team] = out.get(r.team, 0.0) + float(r.goals)
        except (TypeError, ValueError):
            pass
    return out


def scenarios_for_engine(scen: pd.DataFrame, teams: list) -> list[dict]:
    idx = {t: i for i, t in enumerate(teams)}
    rows = []
    for r in scen.itertuples(index=False):
        if r.team not in idx:
            continue
        rows.append({"team": r.team, "team_idx": idx[r.team], "type": str(r.type).strip().lower(), "prob": float(r.prob or 0),
                     "mean": float(r.mean or 0), "sd": float(r.sd or 0), "min": float(r.min or 0),
                     "from": str(r[6]), "to": str(r[7]), "note": str(r.note)})  # "from" is a keyword, so itertuples renames it: read by position
    return rows
