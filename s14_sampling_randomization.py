"""
S14 - Sampling-plan power with model (5): MDE table (Table VII, Fig. 7) and randomized-order / wafer-ID
scenarios (Section VI-C).

Model (5) without time terms: y_ls = a_c(l,s) + b_pos(s) + u_l + e_ls, e ~ N(0, sigma_e^2).
Estimation: least squares with lot fixed effects (u_l cancels) and chamber as covariate.
For a design (which slots are measured, which twin gets the odd slots, processing positions), the SE of
the target coefficient is exact: SE = sigma_e * sqrt([(X'MX)^-1]_jj). Power for effect delta averages the
two-sided normal power over 400 simulated designs; the MDE is found by bisection (80% power, alpha 0.05).
Effects: first-wafer shift (processing position 1), twin mismatch (chamber 2 - chamber 1), linear drift over 24 slots
(alone, or estimated jointly with a first-wafer effect).
Usage:  python s14_sampling_randomization.py --sigma 1.0
Output: out/sampling/power_sim_sigma<sigma>.json
"""
import argparse, json, os
import numpy as np
from scipy.stats import norm
from common import SCRIPT_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--sigma", type=float, default=1.0, help="residual SD sigma_e of model (5); with 1.0 the MDEs are in units of sigma_e")
ap.add_argument("--deltas", type=float, nargs="+", default=[0.25, 0.5, 1.0], help="effects for the lots-needed table, same unit as --sigma")
ap.add_argument("--out", default=os.path.join(SCRIPT_DIR, "out", "sampling"))
_a = ap.parse_args()
SIG, OUT = _a.sigma, _a.out
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(0)
REPS, NLOT = 400, 100
PLANS = {3: [1, 14, 24], 6: [1, 10, 14, 15, 19, 24], 13: list(range(1, 26, 2)), 25: list(range(1, 26))}


def design_se(slots, effect, n_lots, p_swap=0.5, randomize=False, record_pos=True, rng=RNG):
    """SE (in units of sigma=1) of the effect coefficient for one simulated design."""
    rows, lot_idx = [], []
    for l in range(n_lots):
        swap = rng.random() < p_swap                      # odd slots to chamber 2 instead of chamber 1
        order = rng.permutation(25) + 1 if randomize else np.arange(1, 26)   # processing position of slot s
        for s in slots:
            pos = order[s - 1]
            ch2 = ((pos % 2 == 1) == swap)                 # parity of the processing position fixes the twin
            first = 1.0 if pos == 1 else 0.0
            if randomize and not record_pos:
                first = 0.0                                # position unknown: the effect cannot be modelled
            drift = (pos - 1) / 24.0
            rows.append([first, float(ch2), drift]); lot_idx.append(l)
    X = np.array(rows); lot_idx = np.array(lot_idx)
    # within-lot demeaning = lot fixed effects
    Xm = X - np.array([X[lot_idx == l].mean(0) for l in range(n_lots)])[lot_idx]
    cols = {'first': [0, 1], 'twin': [1], 'drift': [2, 1], 'drift_joint': [2, 0, 1]}[effect]   # target first, chamber as covariate
    keep = [cols[0]] + [c for c in cols[1:] if np.abs(Xm[:, c]).max() > 1e-12]   # drop covariates constant within lots
    Z = Xm[:, keep]
    if np.abs(Z[:, 0]).max() < 1e-12:
        return np.inf
    cols = keep
    G = Z.T @ Z
    if np.linalg.matrix_rank(G, tol=1e-9) < len(cols):
        return np.inf
    return float(np.sqrt(np.linalg.inv(G)[0, 0]))


def mde(slots, effect, n_lots=NLOT, **kw):
    se = np.array([design_se(slots, effect, n_lots, **kw) for _ in range(REPS)]) * SIG
    if np.isinf(se).mean() > 0.5:
        return None, None
    se = se[np.isfinite(se)]
    pw = lambda d: float(np.mean(norm.cdf(d / se - 1.96) + norm.cdf(-d / se - 1.96)))
    lo, hi = 0.0, 200.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if pw(mid) < 0.8 else (lo, mid)
    return round(hi, 2), float(np.median(se))


def lots_needed(slots, effect, delta, **kw):
    for n in range(10, 401, 5):
        m, _ = mde(slots, effect, n_lots=n, **kw)
        if m is not None and m <= delta:
            return n
    return None


res = {'sigma_e': SIG, 'table': {}}
for name, eff, kw in [('First wafer', 'first', {}), ('Twin mismatch', 'twin', {}), ('Drift (over 24 slots)', 'drift', {}), ('Drift, joint with first wafer', 'drift_joint', {}),
                      ('First wafer, fixed twin assignment', 'first', {'p_swap': 0.0}),
                      ('First wafer, 10% of lots swapped', 'first', {'p_swap': 0.1}),
                      ('First wafer, randomized order, position recorded', 'first', {'randomize': True}),
                      ('First wafer, randomized order, position not recorded', 'first', {'randomize': True, 'record_pos': False}),
                      ('Twin mismatch, randomized order, position recorded', 'twin', {'randomize': True})]:
    res['table'][name] = {m: mde(s, eff, **kw)[0] for m, s in PLANS.items()}
    print(name, res['table'][name], flush=True)
# lots needed for 80% power: N = 100 (MDE / delta)^2, rounded up to multiples of five
res['lots_needed'] = {}
ceil5 = lambda x: int(np.ceil(x / 5) * 5)
for delta in _a.deltas:
    for name in ['First wafer', 'First wafer, fixed twin assignment', 'First wafer, 10% of lots swapped']:
        res['lots_needed'][f'{name} | delta {delta:g}'] = {m: (ceil5(NLOT * (v / delta) ** 2) if v else None)
                                                      for m, v in res['table'][name].items()}
print(json.dumps(res['lots_needed'], indent=1))
json.dump(res, open(f'{OUT}/power_sim_sigma{SIG:g}.json', 'w'), indent=1)
