"""
S10 - Start-of-lot transient and chamber state with model (5) (Section V-B, Table V, Fig. 5).

Uses the specification of s8_fab_slot_chamber.py (REML, chamber + time spline + slot + random lot).
Reports:
  * b_slot1 - b_slot14 refitted on subsets: each tool, first and second half of the period, and
    without the lots listed in --exclude-lots (e.g. lot-wide excursions found by s8);
  * share of lots whose odd slots go to the first chamber of the twin pair;
  * per-slot profile (slot effects relative to slot 14, slots with >= --min-wafers wafers; Fig. 5a);
  * grouped transient: slot 1, slots 2-6, 7-12, 24 and other late slots relative to slot 14;
  * slot-1 effect by chamber state before the lot (back-to-back, idle <= 8 h, idle > 8 h; Fig. 5b),
    the idle-time slope per doubling, and the seasoning window (pmcount <= --pm-window).
The chamber state comes from lot_state.csv of s11_idle_from_pmcount.py.

Usage:  python s10_fab_subsets_state.py --csv data/my_fab.csv --state out/fab/lot_state.csv
Output: out/fab/subsets_state.json
"""
import argparse, json, os, warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from common import SCRIPT_DIR
from s8_fab_slot_chamber import fit, slot_name

warnings.filterwarnings("ignore")
F = "y ~ C(chamber) + bs(t_month, df=4)"
S1 = slot_name(1)


def est_ci(r, k):
    ci = r.conf_int().loc[k]
    return dict(est=round(float(r.params[k]), 2), ci=[round(float(ci[0]), 2), round(float(ci[1]), 2)], p=float(r.pvalues[k]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--state", help="lot_state.csv from s11 (optional)")
    ap.add_argument("--exclude-lots", help="text file, one lot id per line (optional)")
    ap.add_argument("--min-wafers", type=int, default=8)
    ap.add_argument("--pm-window", type=int, default=200)
    ap.add_argument("--out", default=os.path.join(SCRIPT_DIR, "out", "fab"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = pd.read_csv(a.csv)
    df["lot"] = df.lot.astype(str); df["chamber"] = df.chamber.astype(str); df["time"] = pd.to_datetime(df.time)
    df["t_month"] = (df.time - df.time.min()).dt.total_seconds() / (86400 * 30.4375)
    m = df.dropna(subset=["y"]).copy(); m["slotpos"] = m.slot.astype(int).astype(str)
    R = {}

    # 1. subsets
    mid = m.time.min() + (m.time.max() - m.time.min()) / 2
    subs = [("all", m)] + [(f"tool_{t}", g) for t, g in m.groupby("tool")]
    subs += [("first_half", m[m.time < mid]), ("second_half", m[m.time >= mid])]
    if a.exclude_lots:
        ex = {l.strip() for l in open(a.exclude_lots) if l.strip()}
        subs.append(("without_listed_lots", m[~m.lot.isin(ex)])); R["lots_excluded"] = len(ex)
    R["subsets"] = {}
    for name, sub in subs:
        r = fit(sub)
        R["subsets"][name] = dict(**est_ci(r, S1), wafers=int(len(sub)), lots=int(sub.lot.nunique()))

    # 2. odd slots to the first chamber of the pair
    pcol = "pair" if "pair" in df.columns else "tool"
    first = df.groupby(pcol).chamber.min()
    f = []
    for _, d in df.groupby("lot"):
        o = d[d.slot % 2 == 1]
        if len(o):                                        # first chamber of the pair that ran each wafer
            f.append((o.chamber == o[pcol].map(first)).mean() > 0.5)
    R["odd_to_first_chamber"] = dict(share=round(float(np.mean(f)), 3), lots=len(f))

    # 3. per-slot profile (Fig. 5a)
    cnt = m.slot.value_counts(); keep = set(cnt[cnt >= a.min_wafers].index) | {14}
    mp = m.copy(); mp["slotpos"] = np.where(mp.slot.isin(keep), mp.slot.astype(int).astype(str), "other")
    r = fit(mp)
    R["profile"] = [dict(slot=14, est=0.0, se=0.0, n=int((m.slot == 14).sum()))]
    for s in sorted(keep - {14}):
        k = slot_name(int(s))
        if k in r.params:
            R["profile"].append(dict(slot=int(s), est=float(r.params[k]), se=float(r.bse[k]), n=int((m.slot == s).sum())))
    R["profile"].sort(key=lambda x: x["slot"])

    # 4. grouped transient
    grp = lambda s: "1" if s == 1 else ("2-6" if s <= 6 else ("7-12" if s <= 12 else ("14" if s == 14 else ("24" if s == 24 else "late"))))
    m["g"] = m.slot.map(grp)
    rg = smf.mixedlm(F + " + C(g, Treatment(reference='14'))", m, groups=m.lot).fit(reml=True)
    R["grouped"] = {g: dict(**est_ci(rg, f"C(g, Treatment(reference='14'))[T.{g}]"), n=int((m.g == g).sum()))
                    for g in ["1", "2-6", "7-12", "24", "late"] if f"C(g, Treatment(reference='14'))[T.{g}]" in rg.params}
    R["sigma_u_e"] = [round(float(rg.cov_re.iloc[0, 0] ** .5), 2), round(float(rg.scale ** .5), 2)]

    # 5. chamber state before the lot (Fig. 5b)
    if a.state:
        st = pd.read_csv(a.state); st["lot"] = st.lot.astype(str); st = st.set_index("lot")
        m["state"] = m.lot.map(st.state)
        dm = m[m.state.notna()].copy()
        order = [s_ for s_ in ["back_to_back", "idle_le8h", "idle_gt8h"] if ((dm.slot == 1) & (dm.state == s_)).any()]
        ref, others = order[0], order[1:]                   # reference state: back_to_back when present
        for s_ in others:
            dm[f"s1_{s_}"] = ((dm.slot == 1) & (dm.state == s_)).astype(int)
        fs = smf.mixedlm(F + " + C(slotpos, Treatment(reference='14'))" + "".join(f" + s1_{s_}" for s_ in others),
                         dm, groups=dm.lot).fit(reml=True)
        cov = fs.cov_params(); out = {ref: (fs.params[S1], fs.bse[S1])}
        for s_ in others:
            kk = f"s1_{s_}"
            out[s_] = (fs.params[S1] + fs.params[kk], np.sqrt(cov.loc[S1, S1] + cov.loc[kk, kk] + 2 * cov.loc[S1, kk]))
            R[f"diff_{s_}_vs_{ref}"] = dict(est=round(float(fs.params[kk]), 2), p=float(fs.pvalues[kk]))
        R["slot1_by_state"] = {s_: dict(est=round(float(e), 2), ci=[round(float(e - 1.96 * s), 2), round(float(e + 1.96 * s), 2)],
                                        n=int(((dm.slot == 1) & (dm.state == s_)).sum())) for s_, (e, s) in out.items()}
        R["lots_by_state"] = st.state.value_counts().to_dict()
        m["l2"] = np.log2(m.lot.map(st.gap_h).clip(lower=1 / 60) * 60)
        di = m[m.l2.notna()].copy(); di["s1"] = (di.slot == 1).astype(int)
        fi = smf.mixedlm(F + " + C(slotpos, Treatment(reference='14')) + s1:l2", di, groups=di.lot).fit(reml=True)
        R["slot1_per_idle_doubling"] = dict(**est_ci(fi, "s1:l2"), wafers=int(len(di)))
    if "pmcount" in m:
        m["s1w"] = ((m.slot == 1) & (m.pmcount <= a.pm_window)).astype(int)
        if m.s1w.sum():
            fw = smf.mixedlm(F + " + C(slotpos, Treatment(reference='14')) + s1w", m, groups=m.lot).fit(reml=True)
            R["seasoning_window"] = dict(slot1_outside=round(float(fw.params[S1]), 2),
                                         slot1_inside=round(float(fw.params[S1] + fw.params["s1w"]), 2),
                                         p=float(fw.pvalues["s1w"]), slot1_wafers_inside=int(m.s1w.sum()))

    json.dump(R, open(os.path.join(a.out, "subsets_state.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in R.items() if k != "profile"}, indent=1))


if __name__ == "__main__":
    main()
