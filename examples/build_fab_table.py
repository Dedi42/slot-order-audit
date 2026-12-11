"""Build the per-wafer input table of s8/s10/s11/s13 from two exports: a wafer log and a metrology file.

wafer log  : one row per processed wafer (also unmeasured ones) with a wafer/context id, lot, slot,
             tool, chamber, process time and, if available, the chamber PMCount.
metrology  : one or more rows per wafer id with the measured value.
Column names differ between fabs; map them with the --col-* options. The twin pair is taken as tool +
the first character of the chamber name (e.g. chambers A1/A2 -> pair "<tool>-A"); change --pair-chars if needed.

    python examples/build_fab_table.py --wafers wafer_log.csv --metrology metrology.csv --out data/my_fab.csv
Never upload the resulting file: it contains production data.
"""
import argparse
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--wafers", required=True)
ap.add_argument("--metrology", required=True)
ap.add_argument("--out", default="data/my_fab.csv")
ap.add_argument("--col-id", default="ID"); ap.add_argument("--col-lot", default="LOTID")
ap.add_argument("--col-slot", default="SLOTID"); ap.add_argument("--col-tool", default="EQPID")
ap.add_argument("--col-chamber", default="CHAMBERID"); ap.add_argument("--col-time", default="TIMETAG")
ap.add_argument("--col-pmcount", default="PMCount")
ap.add_argument("--met-id", default="CONTEXTID"); ap.add_argument("--met-value", default="VALUE")
ap.add_argument("--met-time", default="TIMETAG", help="used to order repeated measurements")
ap.add_argument("--pick", choices=["first", "last"], default="last", help="which valid measurement per wafer")
ap.add_argument("--min-valid", type=float, default=None, help="drop measurements below this value (invalid reads)")
ap.add_argument("--lot-chars", type=int, default=None, help="keep only the first n characters of the lot id")
ap.add_argument("--pair-chars", type=int, default=1)
a = ap.parse_args()

w = pd.read_csv(a.wafers).drop_duplicates(a.col_id)
m = pd.read_csv(a.metrology)
if a.min_valid is not None:
    m = m[m[a.met_value] >= a.min_valid]
if a.met_time in m:
    m = m.sort_values(a.met_time)
y = m.groupby(a.met_id)[a.met_value].agg(a.pick)

t = pd.DataFrame({"lot": w[a.col_lot].astype(str), "slot": pd.to_numeric(w[a.col_slot], errors="coerce"),
                  "tool": w[a.col_tool].astype(str)})
if a.lot_chars:
    t["lot"] = t.lot.str[:a.lot_chars]
ch = w[a.col_chamber].astype(str)
t["chamber"] = t.tool + "-" + ch
t["pair"] = t.tool + "-" + ch.str[:a.pair_chars]
t["time"] = pd.to_datetime(w[a.col_time], format="mixed")
t["y"] = w[a.col_id].map(y).values
if a.col_pmcount in w:
    t["pmcount"] = pd.to_numeric(w[a.col_pmcount], errors="coerce")
t = t.dropna(subset=["slot"]); t["slot"] = t.slot.astype(int)
t.to_csv(a.out, index=False)
print(f"wrote {a.out}: {len(t)} wafers, {int(t.y.notna().sum())} measured, {t.lot.nunique()} lots")
