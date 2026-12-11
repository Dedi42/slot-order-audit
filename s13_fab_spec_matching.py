"""
S13 - Specification, chamber matching and chamber SPC view of the slot effects (Sections V-A, V-C; R1.1, R1.2).

  * Cp / Cpk of all wafers, of slot 1, of slots 14 and 24 and of each chamber; out-of-spec count;
  * Cpk after removing the model-(5) slot-1 effect, and after also removing the twin mismatch
    (counterfactual: what the specification would gain);
  * twin mismatch per pair, raw (difference of chamber means) and adjusted by model (5), both as
    first minus second chamber (chambers sorted by name), with the share of slot-1 wafers per chamber,
    which biases the raw comparison when the slot mix differs (Fig. 4);
  * a per-chamber individuals chart (centre = chamber median, limits = 3 robust sigma): how many
    alarms it raises and the slot-1 shift in units of the within-chamber SD.
Requires the column `pair` (twin-pair id) for the mismatch part.

Usage:  python s13_fab_spec_matching.py --csv data/my_fab.csv --lsl 2900 --usl 3100
Output: out/fab/spec_matching.json
"""
import argparse, json, os, warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from common import SCRIPT_DIR

warnings.filterwarnings("ignore")
F = "y ~ C(chamber) + bs(t_month, df=4) + C(pos, Treatment('s14'))"
B1 = "C(pos, Treatment('s14'))[T.s1]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--lsl", type=float, required=True)
    ap.add_argument("--usl", type=float, required=True)
    ap.add_argument("--out", default=os.path.join(SCRIPT_DIR, "out", "fab"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    LSL, USL = a.lsl, a.usl

    d = pd.read_csv(a.csv).dropna(subset=["y"])
    d["lot"] = d.lot.astype(str); d["chamber"] = d.chamber.astype(str); d["time"] = pd.to_datetime(d.time)
    d["t_month"] = (d.time - d.time.min()).dt.total_seconds() / (86400 * 30.4375)
    d["pos"] = np.select([d.slot == 1, d.slot == 14, d.slot == 24], ["s1", "s14", "s24"], "other")
    R = {}

    def cap(v):
        mu, sd = float(np.mean(v)), float(np.std(v, ddof=1))
        return dict(n=int(len(v)), mean=round(mu, 2), sd=round(sd, 2),
                    Cp=round((USL - LSL) / 6 / sd, 3), Cpk=round(min(USL - mu, mu - LSL) / 3 / sd, 3))

    R["cap_all"] = cap(d.y); R["cap_slot1"] = cap(d[d.slot == 1].y); R["cap_slot14_24"] = cap(d[d.slot.isin([14, 24])].y)
    R["cap_chamber"] = {c: cap(g.y) for c, g in d.groupby("chamber")}
    R["out_of_spec"] = int(((d.y > USL) | (d.y < LSL)).sum())

    fm = smf.mixedlm(F, d, groups=d.lot).fit(reml=True)
    b1 = float(fm.params[B1])
    y1 = d.y - np.where(d.slot == 1, b1, 0)
    R["slot1_effect"] = dict(est=round(b1, 2), share_of_spec_window=round(abs(b1) / (USL - LSL), 4))
    R["cap_without_slot1_effect"] = cap(y1)
    cm = {c: float(fm.params.get(f"C(chamber)[T.{c}]", 0.0)) for c in d.chamber.unique()}

    if "pair" in d:
        shift, mm = {}, {}
        for p, g in d.groupby("pair"):
            cs = sorted(g.chamber.unique())
            mu = np.mean([cm[c] for c in cs])
            for c in cs:
                shift[c] = cm[c] - mu
            if len(cs) == 2:
                c1, c2 = cs
                share = g.groupby("chamber").apply(lambda x: (x.slot == 1).mean(), include_groups=False)
                mm[p] = dict(first=c1, second=c2,
                             raw=round(float(g[g.chamber == c1].y.mean() - g[g.chamber == c2].y.mean()), 2),
                             adjusted=round(cm[c1] - cm[c2], 2),
                             slot1_share_first=round(float(share[c1]), 3), slot1_share_second=round(float(share[c2]), 3))
        R["twin_mismatch_first_minus_second"] = mm
        R["cap_without_slot1_and_twin"] = cap(y1 - d.chamber.map(shift))

    med = d.groupby("chamber").y.transform("median")
    mad = d.groupby("chamber").y.transform(lambda v: (v - v.median()).abs().median())
    rz = (d.y - med) / (1.4826 * mad)
    low = rz < -3
    R["chamber_chart"] = dict(points=int(len(d)), alarms=int((rz.abs() > 3).sum()), low_alarms=int(low.sum()),
                              slot1_share_all=round(float((d.slot == 1).mean()), 3),
                              slot1_share_low_alarms=round(float((d[low].slot == 1).mean()), 3) if low.any() else None,
                              slot1_shift_in_chamber_sd=round(abs(b1) / float(d.groupby("chamber").y.std().median()), 3))

    json.dump(R, open(os.path.join(a.out, "spec_matching.json"), "w"), indent=1)
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
