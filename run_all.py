"""
Run every analysis of the paper in the right order (one click in VS Code: open this file, press Run).

Steps whose data are missing are skipped; steps whose results already exist are
skipped too (delete the folder in out/ to recompute). Set QUICK = True for a
fast test run (500 lots, 500 permutations); set it back to False for the paper.
"""
import os
import subprocess
import sys
import time

QUICK = False            # True = quick test, False = full run for the paper

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
PY = sys.executable
q = ["--max-lots", "500", "--perm", "500"] if QUICK else ["--perm", "2000"]


def have(path):
    return os.path.exists(os.path.join(HERE, path))


STEPS = [
    # (name, command, required data, skip if this result exists)
    ("s1 audit (real lots)", ["s1_wm811k_audit.py", "--out", "out/audit_real"] + q,
     "data/LSWMD.pkl", "out/audit_real/lot_slot_stats.csv"),
    ("s1 audit (shuffled control)", ["s1_wm811k_audit.py", "--out", "out/audit_control", "--shuffle-control"] + q,
     "data/LSWMD.pkl", "out/audit_control/lot_slot_stats.csv"),
    ("s2 dataset tests (Table III, Fig. 3)", ["s2_wm811k_dataset_tests.py", "--perm", "500" if QUICK else "2000"],
     "data/LSWMD.pkl", None),
    ("s3 re-run min-p lots (After BH)", ["s3_wm811k_minp_rerun.py", "--perm-old", "500" if QUICK else "2000",
                                         "--perm", "10000" if QUICK else "100000"],
     "data/LSWMD.pkl", None),
    ("s4 spike-in recall", ["s4_wm811k_spikein.py", "--n-lots", "200" if QUICK else "2000",
                            "--perm", "500" if QUICK else "2000"],
     "data/LSWMD.pkl", None),
    ("s5 KAI null data", ["s5_kai_null.py", "--dir", "data/Wafer", "--max-tests", "4", "--slot-map", "first25"],
     "data/Wafer", None),
    ("s6 PHM 2018 drift", ["s6_phm2018_drift.py", "--dir", "data/phm_data_challenge_2018"],
     "data/phm_data_challenge_2018", None),
    ("s7 sampling plan (Table VII, Fig. 7)", ["s7_sampling_power.py", "--R", "50" if QUICK else "400"],
     None, None),
]

t_all = time.time()
summary = []
for name, cmd, need, done in STEPS:
    print("\n" + "=" * 70 + f"\n{name}\n" + "=" * 70, flush=True)
    if need and not have(need):
        print(f"SKIPPED: {need} not found"); summary.append((name, "skipped (no data)")); continue
    if done and have(done):
        print(f"SKIPPED: {done} already exists (delete it to recompute)"); summary.append((name, "skipped (done)")); continue
    t0 = time.time()
    r = subprocess.run([PY] + cmd)
    status = "OK" if r.returncode == 0 else f"ERROR (code {r.returncode})"
    summary.append((name, f"{status}, {time.time() - t0:.0f} s"))
    if r.returncode != 0 and name.startswith("s1"):
        print("s1 failed; the WM-811K steps that need it are stopped."); break

print("\n" + "=" * 70 + "\nSUMMARY" + (" (QUICK TEST - not for the paper)" if QUICK else "") + "\n" + "=" * 70)
for name, st in summary:
    print(f"  {name:42s} {st}")
print(f"\nTotal {time.time() - t_all:.0f} s. Results are in {os.path.join(HERE, 'out')}")
