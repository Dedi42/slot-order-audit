"""Write a SYNTHETIC per-wafer defect table for s12_pooled_defect_audit.py (for testing only).

Defect-die fraction per wafer; wafer 1 gets a small extra defect rate in 30% of the lots.
    python examples/make_synthetic_defects.py --out data/synthetic_defects.csv
"""
import argparse
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/synthetic_defects.csv")
ap.add_argument("--lots", type=int, default=200)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
rows = []
for l in range(a.lots):
    base, hit = rng.uniform(0.001, 0.02), rng.random() < 0.3
    for s in range(1, 26):
        p = base + (0.01 if (hit and s == 1) else 0)
        n = 5000
        rows.append(dict(step="S1" if l % 2 else "S2", lot=f"D{l:04d}", slot=s, f_def=rng.binomial(n, p) / n))
pd.DataFrame(rows).to_csv(a.out, index=False)
print(f"wrote {a.out}")
