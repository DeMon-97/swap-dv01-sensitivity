"""
run_original.py - STEP 0 harness: run the ORIGINAL ValuationModel-SEP-01.py unchanged,
and capture curve outputs + trade NPVs as the reference for the sensitivity work.

Why a harness?  demo_config.py hard-codes Windows paths (D:\\Backup\\...) and creates two
pd.ExcelWriter objects at import time. On macOS those paths are invalid, so we:
  1. import demo_config with pd.ExcelWriter temporarily stubbed (avoids writing junk files),
  2. re-point only the I/O paths (input workbook, output workbook) to local files,
  3. execute the original script verbatim via runpy.
Nothing in the original .py files is modified.  [ASSUMPTION: only paths differ from the
author's environment; all model constants (ibor2dfix, on0dfix, sheet names) are kept.]
"""
import os, sys, json, runpy, time, contextlib, io
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
sys.path.insert(0, PROJ)

# --- 1. import demo_config without its import-time ExcelWriter side effects -------------
_real_writer = pd.ExcelWriter
pd.ExcelWriter = lambda *a, **k: None          # stub only during import
import demo_config as cfg
pd.ExcelWriter = _real_writer

# --- 2. re-point I/O paths --------------------------------------------------------------
cfg.valuation_excel11 = os.environ.get("DV01_WORKBOOK", os.path.join(PROJ, "valuation_workbook.xlsx"))   # same as inputs.WORKBOOK
cfg.val_wexcel_file   = os.path.join(HERE, "reference", "ValuationOP_ref.xlsx")  # copy of ValuationOP.xlsx

if __name__ == "__main__":
    os.chdir(PROJ)
    t0 = time.time()
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        g = runpy.run_path(os.path.join(PROJ, "ValuationModel-SEP-01.py"), run_name="__main__")
    elapsed = time.time() - t0
    with open(os.path.join(HERE, "reference", "original_stdout.log"), "w") as fh:
        fh.write(log.getvalue())

    import QuantLib as ql
    # --- 3. capture reference outputs ---------------------------------------------------
    curves = {}
    for name, crv in g["mc_dict"].items():
        curves[name] = [{"date": d.ISO(), "df": crv.discount(d),
                         "zero_cc": crv.zeroRate(d, crv.dayCounter(), ql.Continuous).rate() if d > crv.referenceDate() else None}
                        for d in crv.dates()]
    mr, mr2 = g["master_report"], g["master_report2"]
    leg_npv = mr.groupby("Swap ID")[["SRNPV", "SPNPV"]].first()
    leg_npv["HandSummedNPV"] = leg_npv["SRNPV"] - leg_npv["SPNPV"] * 0 + 0  # placeholder replaced below
    # NB: in the original, legs carry their own signs (notional exchanges are +/-), and
    # SRNPV/SPNPV are both "sum of cf*DF" of the leg *as built*; there is no netting step
    # for the CCS. We record both legs; the trade NPV convention is analysed in Step 1.
    leg_npv = leg_npv.drop(columns="HandSummedNPV")
    ref = {
        "eval_date": str(g["yc_eval_date"].ISO()),
        "runtime_sec": elapsed,
        "curves": curves,
        "ql_swap_npv": mr2.set_index("Swap ID")[["SNPV", "SRNPV", "SPNPV"]].to_dict(orient="index"),
        "hand_summed_leg_npv": leg_npv.to_dict(orient="index"),
    }
    with open(os.path.join(HERE, "reference", "reference_outputs.json"), "w") as fh:
        json.dump(ref, fh, indent=1, default=float)
    mr.to_csv(os.path.join(HERE, "reference", "cashflows_master_report.csv"), index=False)
    mr2.to_csv(os.path.join(HERE, "reference", "npv_master_report2.csv"), index=False)
    print(f"Original script ran in {elapsed:.1f}s")
    print(mr2.to_string())
    print(leg_npv.to_string())
