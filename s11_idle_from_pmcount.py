"""
S11 - Idle time and unlogged (dummy / seasoning / monitor) runs before each lot (Section V-B, R1.6).

PMCount counts every wafer processed in a chamber since the last preventive maintenance. When it rises by
more than 1 between two consecutive logged product wafers of a chamber, the difference minus one is the
number of runs that are not in the product log. The idle time is the gap to the previous logged wafer of
the same chamber.

Input: the per-wafer table of s8 (lot, slot, chamber, tool, time, pmcount); unmeasured wafers (y empty)
should be included, because every logged wafer counts.
Output (out/fab/):
    wafer_history.csv   per wafer: gap_h, unlogged, first_in_chamber
    lot_state.csv       per lot: state of the chamber that ran slot 1 (gap_h, unlogged, state)
    idle_pmcount.json   summary: PM resets, share of lot starts / within-lot wafers with unlogged runs,
                        share by idle-time bin
State of a lot: back_to_back (gap <= 15 min and no unlogged run), idle_le8h, idle_gt8h.

Usage:  python s11_idle_from_pmcount.py --csv data/my_fab.csv
"""
import argparse, json, os
import numpy as np
import pandas as pd
from common import SCRIPT_DIR


def lot_state(gap_h, unlogged, b2b_h=0.25, long_h=8.0):
    if pd.isna(gap_h):
        return np.nan
    if gap_h <= b2b_h and unlogged == 0:
        return "back_to_back"
    return "idle_le8h" if gap_h <= long_h else "idle_gt8h"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default=os.path.join(SCRIPT_DIR, "out", "fab"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    s = pd.read_csv(a.csv)
    s["lot"] = s.lot.astype(str); s["time"] = pd.to_datetime(s.time)
    s = s.dropna(subset=["pmcount"]).sort_values(["chamber", "time"]).reset_index(drop=True)
    g = s.groupby("chamber")
    s["inc"] = g.pmcount.diff()
    s["gap_h"] = g.time.diff().dt.total_seconds() / 3600
    s["first_in_chamber"] = s.lot != g.lot.shift()
    s["unlogged"] = (s.inc - 1).clip(lower=0)

    res = {"logged_wafers": int(len(s))}
    rs = s[s.inc < 0]                                    # PMCount reset = preventive maintenance
    res["pm_resets"] = int(len(rs))
    if len(rs):
        res["first_logged_pmcount_after_reset"] = rs.pmcount.describe().round(1).to_dict()
        res["share_first_logged_pmcount_ge_25"] = float((rs.pmcount >= 25).mean())
    v = s[s.inc >= 0]
    for t, x in v.groupby("tool"):
        a_, b_ = x[x.first_in_chamber], x[~x.first_in_chamber]
        r = dict(lot_starts=int(len(a_)), share_lot_starts_with_unlogged=float((a_.inc > 1).mean()),
                 within_lot_wafers=int(len(b_)), share_within_lot_with_unlogged=float((b_.inc > 1).mean()))
        bins = pd.cut(a_.gap_h, [0, 0.25, 0.5, 1, 2, 4, 8, 24, 1e5])
        r["by_idle_gap_h"] = {str(k): dict(n=int(len(q)), share_unlogged=float((q.inc > 1).mean()),
                                           median_unlogged=float(q.unlogged.median()))
                              for k, q in a_.groupby(bins, observed=True)}
        res[f"tool_{t}"] = r

    s.loc[s.inc < 0, ["unlogged"]] = np.nan              # undefined across a reset
    s[["lot", "slot", "chamber", "tool", "time", "pmcount", "inc", "unlogged", "gap_h", "first_in_chamber"]].to_csv(
        os.path.join(a.out, "wafer_history.csv"), index=False)
    s1 = s[s.slot == 1].drop_duplicates("lot").set_index("lot")[["chamber", "gap_h", "unlogged"]]
    s1["state"] = [lot_state(gh, u) for gh, u in zip(s1.gap_h, s1.unlogged)]
    s1.to_csv(os.path.join(a.out, "lot_state.csv"))
    res["lot_state_counts"] = s1.state.value_counts().to_dict()
    res["median_idle_h_by_state"] = s1.groupby("state").gap_h.median().round(2).to_dict()
    res["median_unlogged_by_state"] = s1.groupby("state").unlogged.median().to_dict()
    json.dump(res, open(os.path.join(a.out, "idle_pmcount.json"), "w"), indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
