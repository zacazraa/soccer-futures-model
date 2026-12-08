#!/usr/bin/env python3
"""Price a past season from a checkpoint, then compare with what happened.

Ratings are built only from closing lines dated before the checkpoint. Results before it are locked, the rest of the season
is simulated, and the prices are scored against the final table. Nothing after the checkpoint is used.

Usage: python3 scripts/demo.py [--season 2025] [--matchweek 17] [--n 20000] [--chart]
"""
from __future__ import annotations
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from sim.knobs import load_config, knobs
from sim.markets import Archive
from sim.teams import ROOT
import scripts.backtest_season as bt
from scripts.backtest_season import load_inputs, checkpoints_mw, season_context, ratings_for, _xg_for
from scripts.recipes import live_recipe
from scripts.replay import season_teams, simulate_from, actual_table, score_archive, conf_array, conf_map_for, playoff_spots
from scripts.run_sim import played_stats


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--season", default="2025")
    ap.add_argument("--matchweek", type=int, default=17, help="checkpoint: every club has played about this many games")
    ap.add_argument("--n", type=int, default=20000, help="simulated seasons")
    ap.add_argument("--chart", action="store_true", help="also write a chart (needs matplotlib)")
    a = ap.parse_args()

    inp = load_inputs(); bt._INPUTS = inp   # ratings_for reads the shared inputs from its module
    if a.season not in inp["seasons"]:
        sys.exit(f"no season {a.season}; on file: {', '.join(sorted(inp['seasons']))}")
    df = inp["seasons"][a.season]
    cps = checkpoints_mw(df, mws=[a.matchweek])
    if not cps:
        sys.exit(f"season {a.season} never reaches matchweek {a.matchweek}")
    cp = cps[0][1]

    T = season_teams(df); conf = conf_array(T, a.season); spots = playoff_spots(a.season)
    ctx = season_context(df, cp, inp["closes"], T)
    rec = live_recipe()
    R, _, _ = ratings_for(rec, T, cp, inp["closes"], _xg_for(rec, inp["xg"]), ctx["he"])
    kn = knobs(load_config())
    kn.update(home_edge_goals=ctx["he"], avg_total_goals=ctx["T_avg"], playoff_spots=spots)
    arc = Archive(simulate_from(df, cp, kn, T, conf, n_seasons=a.n, seed=11, ratings=R))

    actual = actual_table(df, T, conf_map_for(a.season))
    now = played_stats(df[df["date"] < cp], T)["points"]
    exp = arc.points.mean(axis=0); po = arc.conf_top(spots); sh = arc.shield()
    table = pd.DataFrame({
        "team": T, "rating": np.round(R, 2), "pts_now": now.astype(int), "pts_expected": np.round(exp, 1),
        "pts_actual": [actual[t]["points"] for t in T],
        "p_playoffs": [round(po[t], 3) for t in T], "made_playoffs": [int(actual[t]["conf_seed"] <= spots) for t in T],
        "p_shield": [round(sh[t], 3) for t in T], "won_shield": [int(actual[t]["league_pos"] == 1) for t in T],
    }).sort_values("pts_expected", ascending=False).reset_index(drop=True)
    sc = score_archive(arc, actual, T, spots)

    left = int((df["date"] >= cp).sum())
    print(f"\nMLS {a.season}, priced on {cp} (about matchweek {a.matchweek}, {left} games left), {a.n:,} simulated seasons\n")
    print(table.to_string(index=False, formatters={"p_playoffs": "{:.0%}".format, "p_shield": "{:.0%}".format}))
    base = float(np.mean(table["made_playoffs"]))
    flat = -(base * np.log(base) + (1 - base) * np.log(1 - base))
    print(f"\nExpected points missed the final table by {sc['points_rmse']:.1f} points per club (rmse).")
    print(f"Playoff log loss {sc['playoffs_ll']:.3f}. Giving every club the same chance scores {flat:.3f}. Lower is better.")

    out = os.path.join(ROOT, "outputs", "demo"); os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"mls_{a.season}_mw{a.matchweek}.csv"); table.to_csv(path, index=False)
    print(f"Table written to {os.path.relpath(path, ROOT)}")

    if a.chart:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 6))
        lo = table[["pts_expected", "pts_actual"]].min().min() - 3; hi = table[["pts_expected", "pts_actual"]].max().max() + 3
        ax.plot([lo, hi], [lo, hi], color="#999", lw=1, ls="--")
        ax.scatter(table["pts_expected"], table["pts_actual"], c=table["made_playoffs"].map({1: "#1f6feb", 0: "#c9510c"}), s=42)
        for r in table.itertuples():
            ax.annotate(r.team, (r.pts_expected, r.pts_actual), fontsize=6.5, xytext=(4, 3), textcoords="offset points")
        ax.set_xlabel(f"Expected final points, priced at matchweek {a.matchweek}"); ax.set_ylabel("Actual final points")
        ax.set_title(f"MLS {a.season}: forecast vs final table (blue made the playoffs)", fontsize=10)
        fig.tight_layout(); png = path.replace(".csv", ".png"); fig.savefig(png, dpi=160)
        print(f"Chart written to {os.path.relpath(png, ROOT)}")


if __name__ == "__main__":
    main()
