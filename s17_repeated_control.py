"""
S17 - Shuffled-slot control repeated many times for the pooled start-of-lot test (Section V-E).

One shuffle gives one control value, which is itself random. This script shuffles every lot --shuffles times and reports
the distribution of the pooled z; a calibrated test has mean 0, SD 1 and about 5% of |z| > 1.96. The permutation mean and
SD of each lot are exact (difference of means under sampling without replacement), so no inner permutations are needed.

Usage:  python s17_repeated_control.py --csv data/my_defects.csv --y f_def f_particle --group step
Output: out/defect/repeated_control.json
"""
import argparse, json, os
import numpy as np
import pandas as pd
from common import SCRIPT_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--y", nargs="+", required=True)
ap.add_argument("--group")
ap.add_argument("--min-wafers", type=int, default=12)
ap.add_argument("--shuffles", type=int, default=1000)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--out", default=os.path.join(SCRIPT_DIR, "out", "defect"))
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
d = pd.read_csv(a.csv); keys = ([a.group] if a.group else []) + ["lot"]; R = {}
for col in a.y:
    rng = np.random.default_rng(a.seed); z = np.zeros(a.shuffles); real = 0.0; m = 0
    for _, g in d.dropna(subset=[col]).groupby(keys):
        v = g[col].to_numpy(float); k = g.slot.to_numpy() <= 3; n, h = len(v), int(k.sum())
        if n < a.min_wafers or np.ptp(v) == 0 or h in (0, n):
            continue
        c = (v - v.mean()) / v.std(ddof=1); f = np.sqrt(n / (h * (n - h)))      # mean difference / its permutation SD
        z += f * c[np.argsort(rng.random((a.shuffles, n)), 1)][:, k].sum(1); real += f * c[k].sum(); m += 1
    z /= np.sqrt(m); lo, hi = np.percentile(z, [2.5, 97.5])
    R[col] = dict(units=m, real_z=round(float(real / np.sqrt(m)), 2), control_mean=round(float(z.mean()), 3), control_sd=round(float(z.std()), 3),
                  control_95=[round(float(lo), 2), round(float(hi), 2)], control_share_p05=round(float((np.abs(z) > 1.96).mean()), 3))
json.dump(R, open(os.path.join(a.out, "repeated_control.json"), "w"), indent=2); print(json.dumps(R, indent=2))
