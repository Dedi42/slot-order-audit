"""
S16 - Bad versus Good lots with matched controls (Section V-D, Table VI).

Compares two untrained lot scores, the largest chamber deviation and the share of sensors with a slot pattern, between
Bad and Good lots: all lots, lots of the same tools, Good lots of the same calendar months as dated Bad lots, and both.

Input CSV: one row per lot with columns lot, label (Good/Bad), tool, month (empty = not dated), chamber_score, slot_share.
Usage:  python s16_matched_lot_scores.py --csv data/lots.csv --tools A B
Output: out/lots/matched_scores.json  (AUROC, two-sided Mann-Whitney p, number of Bad and Good lots)
"""
import argparse, json, os
import pandas as pd
from scipy.stats import mannwhitneyu
from common import SCRIPT_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--tools", nargs="+", required=True, help="tools that processed both Bad and Good lots")
ap.add_argument("--out", default=os.path.join(SCRIPT_DIR, "out", "lots"))
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
d = pd.read_csv(a.csv, dtype={"month": str}); d["bad"] = d.label == "Bad"


def compare(s, col):
    s = s.dropna(subset=[col]); b, g = s[s.bad][col], s[~s.bad][col]
    u = mannwhitneyu(b, g)
    return dict(auroc=round(float(u.statistic / (len(b) * len(g))), 3), p=float(u.pvalue), bad=int(len(b)), good=int(len(g)))


def same_months(s):
    return s[s.bad | s.month.isin(set(s[s.bad].month.dropna()))]


t = d[d.tool.isin(a.tools)]
sets = {"all": d, "same_tools": t, "month_matched": same_months(d), "same_tools_month_matched": same_months(t)}
R = {n: {c: compare(s, c) for c in ("chamber_score", "slot_share")} for n, s in sets.items()}
R["bad_lots_per_tool"] = {str(k): int(v) for k, v in d[d.bad].tool.value_counts().items()}
R["dated_lots"] = int(d.month.notna().sum())
json.dump(R, open(os.path.join(a.out, "matched_scores.json"), "w"), indent=2); print(json.dumps(R, indent=2))
