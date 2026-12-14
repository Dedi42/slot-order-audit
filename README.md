# Slot-order audit

Code for the paper **"Outcome-Agnostic Slot-Order Auditing of Semiconductor Lots: Chamber, Start-of-Lot, and Drift Signatures in Public Wafer Maps and Three Production Lines"**
by Dedi Surahman and Yu-Ming Hsieh.

The audit tests whether the order in which the wafers of a lot deviate (odd/even, start-of-lot,
trend, period-k) is a genuine signal: within-lot permutation tests, a pooled variant for sparsely
measured lots, a shuffled-slot negative control, dataset-level inference, a mixed-effects model that
separates slot from chamber, and a simulation for metrology sampling plans.

## Installation

```bash
pip install -r requirements.txt
```
Python 3.9 or newer. The public data sets are **not** redistributed; see *Data layout* below.

## Data layout

The public data sets are **not** part of this repository. Download them and place them like this:

```
slot-order-audit/
├── data/
│   ├── LSWMD.pkl                        WM-811K (~2.1 GB)            -> s1, s2, s3, s4
│   ├── Wafer/                           Infineon/KAI simulated lots  -> s5 (optional)
│   │   └── *.csv / *.txt / *.dat        one or more files with lot, wafer, x, y and test columns
│   ├── phm_data_challenge_2018/         PHM 2018 ion mill            -> s6 (optional)
│   │   └── train/
│   │       └── *.csv                    one file per tool (fault / ttf files are skipped)
│   └── my_fab.csv                       your own per-wafer table     -> s8 (optional, never upload)
└── out/                                 created automatically; all results go here
```

Sources: WM-811K from http://mirlab.org/dataSet/public/ or
https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map; Infineon/KAI from
https://doi.org/10.5281/zenodo.2542504; PHM 2018 from the PHM Society Data Challenge 2018.
Only `LSWMD.pkl` is required; s5 and s6 are skipped when their folders are missing, and s7 needs no data.

## Running in VS Code

1. **Open the folder**: *File → Open Folder* → select `slot-order-audit`.
2. **Select the Python interpreter**: `Ctrl+Shift+P` → *Python: Select Interpreter* → choose your
   environment (Python 3.9 or newer; e.g. an Anaconda environment).
3. **Open a terminal**: *Terminal → New Terminal* (`` Ctrl+` ``). It opens in the repository folder and
   uses the selected interpreter.
4. **Install the packages** (once):
   ```
   pip install -r requirements.txt
   ```
5. **Quick test without data** (about 1 min):
   ```
   python s7_sampling_power.py --R 50
   python examples/make_synthetic_fab.py --out data/synthetic_fab.csv
   python s8_fab_slot_chamber.py --csv data/synthetic_fab.csv --boot 0
   python s11_idle_from_pmcount.py --csv data/synthetic_fab.csv
   python s10_fab_subsets_state.py --csv data/synthetic_fab.csv --state out/fab/lot_state.csv
   python s13_fab_spec_matching.py --csv data/synthetic_fab.csv --lsl 2900 --usl 3100
   python examples/make_synthetic_defects.py
   python s12_pooled_defect_audit.py --csv data/synthetic_defects.csv --y f_def --group step
   ```
6. **One click**: open `run_all.py` and press the Run button (▷, top right). Set `QUICK = True` at the
   top of the file for a fast test, `QUICK = False` for the paper. Steps without data are skipped.

7. **Full run from the terminal** (after placing `data/LSWMD.pkl`):
   ```
   powershell -ExecutionPolicy Bypass -File .\run_all.ps1     # Windows
   ./run_all.sh                                               # Linux / macOS
   ```
   or step by step, in this order:
   ```
   python s1_wm811k_audit.py --out out/audit_real
   python s1_wm811k_audit.py --out out/audit_control --shuffle-control
   python s2_wm811k_dataset_tests.py
   python s3_wm811k_minp_rerun.py
   python s4_wm811k_spikein.py
   python s5_kai_null.py --dir data/Wafer
   python s6_phm2018_drift.py --dir data/phm_data_challenge_2018
   python s7_sampling_power.py
   ```
   s2 and s3 need the output of s1, so s1 must run first (both the real audit and the control).
   For a quick check of the WM-811K pipeline, add `--max-lots 500 --perm 500` to both s1 calls.

If PowerShell blocks the script ("running scripts is disabled"), use the
`-ExecutionPolicy Bypass` form shown above or run the scripts one by one.

### Where the results are

| Folder | Content | Paper |
|---|---|---|
| `out/audit_real/`, `out/audit_control/` | `lot_slot_stats.csv`, `summary.json` | Sec. IV-B/C |
| `out/dataset_tests/` | `table3.csv`, `strata.csv`, `dataset_tests.json`, `fig3.png` | Table III, Fig. 3 |
| `out/minp_rerun/` | `minp_rerun.json` | Table III "After BH" |
| `out/spikein/` | `recall_table.csv` | Sec. IV-C |
| `out/kai_null/`, `out/phm2018/` | `kai_summary.json`, `drift_summary.json` | Sec. IV-C |
| `out/sampling/` | `table7.csv`, `lots_for_80pct.csv`, `fig7.png`, `power_sim_sigma1.json` | Sec. VI (design of Table VII) |
| `out/fab/` | `fab_results.json`, `pair_mismatch.csv`, `chamber_drift.csv`, `excursions.csv` | Tables IV-V |

## Reproducing the paper

| Script | Paper | What it produces |
|---|---|---|
| `slot_audit.py` | Sec. III-A, Eqs. (2)-(4) | core functions: slot statistics, permutation test, period-k test, pooled sparse-lot test, BH, Storey |
| `s1_wm811k_audit.py` | Sec. IV-B/C | per-lot statistics and p-values on WM-811K; `--shuffle-control` gives the negative control |
| `s2_wm811k_dataset_tests.py` | Table III, Fig. 3, Sec. IV-C | shares, binomial tests, Storey, BH, strata, analytic and fixed-threshold shares |
| `s3_wm811k_minp_rerun.py` | Sec. IV-B, Table III "After BH" | re-runs lots at p = 1/(B+1) with B = 10^5 |
| `s4_wm811k_spikein.py` | Sec. IV-C | recall under injected effects (0.25 / 0.5 / 1.0 SD) |
| `s5_kai_null.py` | Sec. IV-C | null data set: Infineon/KAI simulated lots |
| `s6_phm2018_drift.py` | Sec. IV-C | null data set: PHM 2018 sensor drift along run order |
| `s7_sampling_power.py` | Sec. VI, Table VII, Fig. 7 | minimum detectable effects and lots for 80 % power |
| `s8_fab_slot_chamber.py` | Sec. V-A to V-C, Tables IV-V | the production analysis, to run on **your own** data |
| `s9_auroc_bootstrap.py` | Sec. V-D, Table VI | AUROC with stratified bootstrap CIs |

All results are written to `out/` and seeds are fixed in every script (see *Running in VS Code*).
The complete WM-811K audit (26,741 lots, B = 2,000) takes about 10 min on a 16-core workstation.

## Using the audit on your own data

`s8_fab_slot_chamber.py` expects one row per wafer with the columns
`lot, slot, chamber, tool, time, y` (optional `pair`, `pmcount`); rows without a measurement keep
`y` empty. A synthetic example:

```bash
python examples/make_synthetic_fab.py --out data/synthetic_fab.csv
python s8_fab_slot_chamber.py --csv data/synthetic_fab.csv --boot 200
```

For any other outcome (wafer-map fail fraction, metrology value, robust z-score of an FDC feature,
0/1 label), call the functions of `slot_audit.py` directly:

```python
import numpy as np
from slot_audit import lot_stats, pooled_test
rng = np.random.default_rng(0)
(d_par, d_head, rho), (p_par, p_head, p_rho) = lot_stats(slots, y, B=2000, rng=rng)  # >= 20 measured slots
pooled = pooled_test([(slots_l, y_l) for ...], "head", B=2000, rng=rng)            # sparse lots
```

## Data availability

The production data of Fab A, Plant B and Plant C cannot be shared under the data agreements with the
industrial partners. All public results can be reproduced with the scripts above.

## Citation

Please cite the paper if you use this code (reference will be added after publication).

## License

MIT, see `LICENSE`.

## Version 1.1 (revision of the paper)

New scripts for the analyses added in the revision. The production data are **not** redistributed; run the
scripts on your own per-wafer table (`examples/build_fab_table.py` builds it from a wafer log and a metrology export).

| Script | Paper | What it does |
|---|---|---|
| `s10_fab_subsets_state.py` | Sec. V-B, Table V, Fig. 5 | slot-1 effect on subsets, slot profile, grouped start-of-lot transient, slot-1 effect by chamber state (idle time), seasoning window |
| `s11_idle_from_pmcount.py` | Sec. V-B | idle time and unlogged (dummy / seasoning) runs before each lot from PMCount jumps |
| `s12_pooled_defect_audit.py` | Sec. V-E | pooled audit of inline defect data with shuffled-slot control; how often wafer 1 is the worst wafer |
| `s13_fab_spec_matching.py` | Sec. V-A, V-C, Fig. 4 | Cp/Cpk against the specification, raw vs. adjusted twin mismatch, chamber individuals chart |
| `s14_sampling_randomization.py` | Table VII, Fig. 7, Sec. VI-C | MDE per sampling plan; randomized slot order and wafer-ID-locked scenarios |
| `examples/build_fab_table.py` | – | builds the input table (lot, slot, chamber, tool, pair, time, y, pmcount) |
| `examples/make_synthetic_defects.py` | – | synthetic defect table for testing s12 |

Correction: the model-(5) estimates and the drift rate reported for Fab A in the first version of the paper could not be
reproduced from the Fab A data. The revised paper replaces them. This repository contains no production data and no
Fab A, Plant B or Plant C results; `examples/` writes synthetic test data. The withdrawn values are
close to the settings of `examples/make_synthetic_fab.py` (slot-1 effect -6, residual SD 15, lot SD 14), so test values
were most likely carried into the first version by mistake. Never report output of `examples/` as a production result.

The excursion rule of `s8` (every measured wafer beyond the threshold) is the stricter of the two rules given in the paper.

## Version 1.1.1

- New `s15_lot_type_drift.py` (Sec. V-B and V-C, Table V row 2, Fig. 5a): start-of-lot transient adjusted for lots in which
  extra slots were measured, with within-lot and subset checks; time course of chamber drift, also against PMCount.
- New `s16_matched_lot_scores.py` (Sec. V-D, Table VI): Bad versus Good lots on the same tools and in the same months.
- New `s17_repeated_control.py` (Sec. V-E): the shuffled control of the pooled test repeated 1,000 times.
- `s7` and `s14`: the six-slot plan is now 1, 10, 14, 15, 19, 24 (was 1, 5, 10, 14, 19, 24); `s14` also gives the drift MDE
  estimated jointly with a first-wafer effect.
- `s10`: the share of lots whose odd slots go to the first chamber is now counted within each twin pair. In v1.1.0 it was
  wrong for lots that visited several pairs.
- `examples/make_synthetic_fab.py`: the odd-first share is back to the 0.62 of v1.0 (v1.1.0 had 0.6).
- `s11` needs every logged wafer of the chamber, not only the wafers of the studied step; otherwise idle times are too long.

Sign convention: `s8` reports every twin mismatch as second minus first chamber of the pair; the paper (Fig. 4, Table V) and `s13` use first minus second, so the sign is opposite and the size is the same.
