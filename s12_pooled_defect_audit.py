"""
S12 - Pooled within-lot audit of per-wafer inline (defect) data with shuffled-slot control (Section V-E; R1.7).

T_pool = sum_l T_l / sd_l for start-of-lot and trend (signed, two-sided) and sum_l (T_l / sd_l)^2 for
odd/even (one-sided); every lot is permuted independently in each replicate (Step 3-2). The same test is run
on the real wafer numbers and on randomly shuffled wafer numbers (negative control). Also reports how often
wafer 1 is the worst wafer of its lot (ties share the credit) against the chance rate 1 / n.

Input CSV: one row per wafer with columns lot, slot (wafer number 1-25) and the outcome columns named in --y
(e.g. defect-die fraction). Optional --group column (e.g. inspection step): lots are defined within groups.

Usage:  python s12_pooled_defect_audit.py --csv data/my_defects.csv --y f_def f_particle --group step
Output: out/defect/pooled_defect_audit.json
"""
import argparse, json, os
import numpy as np
import pandas as pd
from scipy.stats import rankdata, binomtest
from common import SCRIPT_DIR


def stats(Y, slots):
    odd = slots % 2 == 1; head = slots <= 3
    rs = rankdata(slots); rs_c = rs - rs.mean()
    dp = Y[..., odd].mean(-1) - Y[..., ~odd].mean(-1)
    dh = Y[..., head].mean(-1) - Y[..., ~head].mean(-1)
    RY = np.apply_along_axis(rankdata, -1, Y)
    ryc = RY - RY.mean(-1, keepdims=True)
    den = np.sqrt((ryc ** 2).sum(-1) * (rs_c ** 2).sum())
    rho = np.where(den > 0, (ryc * rs_c).sum(-1) / np.where(den > 0, den, 1), 0.0)
    return np.stack([dp, dh, rho], -1)


def pooled(groups, col, shuffle, B, seed):
    rng = np.random.default_rng(seed)
    obs_z, perm_z = [], []
    for g in groups:
        v = g[col].to_numpy(float)
        if np.ptp(v) == 0:
            continue
        s = g.slot.to_numpy().astype(int)
        if shuffle:
            s = rng.permutation(s)
        o = stats(v, s)
        P = stats(v[np.argsort(rng.random((B, v.size)), 1)], s)
        sd = P.std(0); sd[sd == 0] = np.inf
        obs_z.append(o / sd); perm_z.append(P / sd)
    oz = np.array(obs_z); pz = np.stack(perm_z, 1)
    out = {"lots": int(len(oz))}
    for j, name in enumerate(["odd_even", "start", "trend"]):
        if name == "odd_even":
            T, Tp = (oz[:, j] ** 2).sum(), (pz[..., j] ** 2).sum(1)
            p = (1 + (Tp >= T).sum()) / (B + 1)
        else:
            T, Tp = oz[:, j].sum(), pz[..., j].sum(1)
            p = (1 + (np.abs(Tp) >= abs(T)).sum()) / (B + 1)
        out[name] = dict(T=float(T), z=float((T - Tp.mean()) / Tp.std()), p=float(p),
                         direction="first/odd/increasing higher" if T > Tp.mean() else "lower")
    return out


def wafer1_worst(groups, col):
    obs = exp = 0.0; n = 0
    for g in groups:
        v = g[col].to_numpy(); s = g.slot.to_numpy()
        if v.max() <= 0 or 1 not in s:
            continue
        top = v == v.max(); n += 1
        obs += top[s == 1].sum() / top.sum()
        exp += 1 / len(v)
    return dict(lots=n, observed=round(obs, 2), expected=round(exp, 2), ratio=round(obs / exp, 3) if exp else None,
                binom_p=float(binomtest(int(round(obs)), n, exp / n, alternative="greater").pvalue) if n else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--y", nargs="+", required=True, help="outcome column(s)")
    ap.add_argument("--group", help="column that splits lots, e.g. inspection step (optional)")
    ap.add_argument("--min-wafers", type=int, default=12)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--out", default=os.path.join(SCRIPT_DIR, "out", "defect"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    d = pd.read_csv(a.csv); d["lot"] = d.lot.astype(str)
    d = d[d.slot.between(1, 25)]
    keys = [a.group, "lot"] if a.group else ["lot"]
    d = d[d.groupby(keys).slot.transform("size") >= a.min_wafers]
    res = {}
    for col in a.y:
        groups = [g for _, g in d.dropna(subset=[col]).groupby(keys)]
        res[col] = dict(real=pooled(groups, col, False, a.B, 1), control=pooled(groups, col, True, a.B, 2),
                        wafer1_worst=wafer1_worst(groups, col))
    json.dump(res, open(os.path.join(a.out, "pooled_defect_audit.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
