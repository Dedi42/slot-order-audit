"""
S15 - Lot selection and time course of drift (Sections V-B and V-C, Table V row 2, Fig. 5a).

Metrology usually measures a few routine slots; other slots are measured only in selected lots. This script adds a
term for these lots ("lot type") to model (5) of s8 and checks whether the start-of-lot transient depends on them:
  * share of lots soon after maintenance (pmcount <= --pm-window) among both lot types (Fisher test);
  * slot groups 1, 2-6, 7-12, 24 and late relative to slot 14, with and without lot type, in each lot type alone,
    without the lots after maintenance, and with lot fixed effects; slot groups relative to slot 1;
  * per-slot profile with lot type (Fig. 5a);
  * per chamber: Theil-Sen drift over the whole period, before and after --split months, without excluded lots,
    within maintenance cycles, and Spearman correlation with pmcount.

Usage:  python s15_lot_type_drift.py --csv data/my_fab.csv [--exclude-lots lots.txt]
Output: out/fab/lot_type_drift.json
"""
import argparse, json, os, warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import theilslopes, spearmanr, fisher_exact
from common import SCRIPT_DIR

warnings.filterwarnings("ignore")
GROUPS = ["1", "2-6", "7-12", "14", "24", "late"]


def grp(s):
    return "1" if s == 1 else "2-6" if s <= 6 else "7-12" if s <= 12 else "14" if s == 14 else "24" if s == 24 else "late"


def est(r, k):
    ci = r.conf_int().loc[k]
    return dict(est=round(float(r.params[k]), 2), ci=[round(float(ci[0]), 2), round(float(ci[1]), 2)], p=float(r.pvalues[k]))


def groups(d, extra="", ref="14", lot_fe=False):
    f = f"y ~ C(chamber) + C(g, Treatment('{ref}'))"
    r = smf.ols(f + " + C(lot)", d).fit() if lot_fe else \
        smf.mixedlm(f + " + bs(t_month, df=4)" + extra, d, groups=d.lot).fit(reml=True)
    o = {g: dict(**est(r, k), n=int((d.g == g).sum())) for g in GROUPS
         if (k := f"C(g, Treatment('{ref}'))[T.{g}]") in r.params}
    if "lot_type" in r.params: o["lot_type"] = est(r, "lot_type")
    return o


def slope(d):
    if len(d) < 10: return None
    s = theilslopes(d.y, d.t_month); rho, p = spearmanr(d.t_month, d.y)
    return dict(per_month=round(float(s[0]), 1), ci=[round(float(s[2]), 1), round(float(s[3]), 1)], rho=round(float(rho), 2), p=float(p), n=int(len(d)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--exclude-lots", help="text file, one lot id per line (e.g. excursion lots)")
    ap.add_argument("--routine", type=int, nargs="+", default=[1, 14, 24])
    ap.add_argument("--pm-window", type=int, default=200)
    ap.add_argument("--split", type=float, default=6.0, help="months")
    ap.add_argument("--min-wafers", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(SCRIPT_DIR, "out", "fab"))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.csv); df["lot"] = df.lot.astype(str); df["time"] = pd.to_datetime(df.time)
    df["t_month"] = (df.time - df.time.min()).dt.total_seconds() / (86400 * 30.4375)
    m = df.dropna(subset=["y"]).copy(); m["g"] = m.slot.map(grp)
    ex = {l.strip() for l in open(a.exclude_lots) if l.strip()} if a.exclude_lots else set()
    L = m.groupby("lot").agg(pm=("pmcount", "median"), extra=("slot", lambda s: bool(set(s) - set(a.routine))))
    L["post"] = L.pm <= a.pm_window
    m["lot_type"] = m.lot.map(L.extra).astype(int); post = m.lot.map(L.post)
    R = dict(lots=dict(extra=int(L.extra.sum()), routine=int((~L.extra).sum()),
                       extra_after_pm=int((L.extra & L.post).sum()), routine_after_pm=int((~L.extra & L.post).sum()),
                       fisher_p=float(fisher_exact(pd.crosstab(L.post, L.extra))[1]),
                       excluded_extra=int(L.extra[L.index.isin(ex)].sum()), excluded=int(L.index.isin(ex).sum())))
    R["model5"] = groups(m)
    R["model5_lot_type"] = groups(m, " + lot_type")
    R["relative_to_slot1_lot_type"] = groups(m, " + lot_type", ref="1")
    R["routine_lots"] = groups(m[m.lot_type == 0]); R["extra_lots"] = groups(m[m.lot_type == 1])
    R["without_lots_after_pm"] = groups(m[~post], " + lot_type")
    R["lot_fixed_effects"] = groups(m[m.groupby("lot").y.transform("size") >= 2], lot_fe=True)
    m["slotpos"] = m.slot.astype(int).astype(str)
    r = smf.mixedlm("y ~ C(chamber) + bs(t_month, df=4) + C(slotpos, Treatment('14')) + lot_type", m, groups=m.lot).fit(reml=True)
    R["profile_lot_type"] = [dict(slot=14, est=0.0, se=0.0, n=int((m.slot == 14).sum()))] + [
        dict(slot=int(s), est=float(r.params[k]), se=float(r.bse[k]), n=int((m.slot == s).sum()))
        for s in sorted(m.slot.unique()) if (k := f"C(slotpos, Treatment('14'))[T.{s}]") in r.params and (m.slot == s).sum() >= a.min_wafers]
    R["drift"] = {}
    for c, d in df.sort_values("time").groupby("chamber"):
        d = d.copy(); d["cyc"] = (d.pmcount.diff() < 0).cumsum(); d = d.dropna(subset=["y"])
        w = d.assign(y=d.y - d.groupby("cyc").y.transform("median"), t_month=d.t_month - d.groupby("cyc").t_month.transform("median"))
        w = w[w.groupby("cyc").y.transform("size") >= 5]; rho, p = spearmanr(d.pmcount, d.y)
        early, late = d[d.t_month < a.split / 2].y, d[d.t_month >= a.split].y
        R["drift"][c] = dict(all=slope(d), without_excluded=slope(d[~d.lot.isin(ex)]), before_split=slope(d[d.t_month < a.split]),
                             after_split=slope(d[d.t_month >= a.split]), within_pm_cycle=slope(w),
                             level_change=round(float(late.median() - early.median()), 1) if len(early) and len(late) else None,
                             pmcount=dict(rho=round(float(rho), 2), p=float(p)))
    json.dump(R, open(os.path.join(a.out, "lot_type_drift.json"), "w"), indent=2); print(json.dumps(R, indent=2))


if __name__ == "__main__":
    main()
