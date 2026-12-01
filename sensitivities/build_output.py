"""
build_output.py - STEP 6: write sensitivities_output.xlsx (bump vs AAD bucketed DV01).

Sheets (rows = trades, columns = "curve|pillar", values = DV01 per +1bp, holder view,
in the receive-leg currency; OFS8 = USD, using the workbook's USD/INR spot of 1 - see Notes):
  Summary            DV01 summed by curve, both methods, + validation gate per trade
  Bump               bucketed DV01, central difference +/-1bp
  AAD                bucketed DV01, QuantLibAAD/XAD adjoint
  Comparison         AAD - Bump (absolute), same layout
  Comparison_Rel     |AAD - Bump| / |Bump| where |Bump| > 1, else blank
  Comparison_Detail  long table: every (trade, curve, pillar) with bump 1bp, bump 10bp,
                     Richardson (converged) bump, AAD, differences
  XCCY_Legs          per-leg DV01 in each leg's own ccy for cross-currency trades (both methods)
  Timing             wall-clock of both methods
  Probe_*            the same for the validation-only probe trades (kept separate)
  Notes              conventions, assumptions, validation gate

[ASSUMPTION] Both methods use bootstrap solver tolerance RISK_ACC = 1e-15 (see STEP4/5 notes).
Set RISK_ACC = None to reproduce QuantLib's default (= the original model's curves exactly).
"""
import os
import time
import warnings

import pandas as pd

warnings.filterwarnings("ignore", category=DeprecationWarning)
import QuantLib as ql                           # noqa: E402

import curve_builder as cb                      # noqa: E402
from aad_dv01 import aad_dv01                   # noqa: E402
from bump_dv01 import bump_dv01                 # noqa: E402
from inputs import load_inputs                  # noqa: E402
from probes import describe, with_probes_only   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
XLSX = os.path.join(HERE, "sensitivities_output.xlsx")
# The workbook is written to a local temp file first and then copied into place: writing the
# zip directly into this (Desktop / iCloud-synced) folder hit "Operation timed out" on seek.
import tempfile                                  # noqa: E402
XLSX_TMP = os.path.join(tempfile.gettempdir(), "sensitivities_output_tmp.xlsx")
BP = 1e-4
RISK_ACC = 1e-15
NOISE = 1.0
REL_GATE, ABS_GATE = 1e-6, 1e-4


def flat(df):
    out = df.copy()
    out.columns = [f"{c}|{p}" for c, p in df.columns]
    out.index.name = "trade"
    return out


# ---------------------------------------------------------------------------------------
# [ISSUE FOUND IN STEP 6] Plain QuantLib and QuantLibAAD in ONE process: if plain QuantLib
# builds/prices first, a later AAD adjoint pass crashes (bus error in computeAdjoints), even
# after the plain objects are freed. AAD-first then bump works (that is the order used in
# Steps 3-5, whose results match a pure bump run). Likely a shared native global between the
# two extension modules. Robust fix: each method runs in its OWN fresh process (spawn).
# ---------------------------------------------------------------------------------------
def _bump_job(probes, acc, h):
    import QuantLib as qlb
    import curve_builder as cbb
    cbb.BOOTSTRAP_ACCURACY = acc
    inp = load_inputs(); inp = with_probes_only(inp) if probes else inp
    t0 = time.perf_counter(); r = bump_dv01(inp, qlb, h=h); total = time.perf_counter() - t0
    ccy = {t: (tr.r_ccy, tr.p_ccy) for t, tr in r["trades"].items()}
    r = {k: v for k, v in r.items() if k not in ("mkt", "trades")}
    return dict(r, total=total, ccy=ccy)


def _aad_job(probes, acc):
    import curve_builder as cba
    cba.BOOTSTRAP_ACCURACY = acc
    inp = load_inputs(); inp = with_probes_only(inp) if probes else inp
    t0 = time.perf_counter(); r = aad_dv01(inp); r["total"] = time.perf_counter() - t0
    return r


def _isolated(fn, *args):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
        return ex.submit(fn, *args).result()


def compute(probes):
    """Run bump (1bp and 10bp) and AAD on all curves/trades, each in a fresh process."""
    b = _isolated(_bump_job, probes, RISK_ACC, BP)
    b10 = _isolated(_bump_job, probes, RISK_ACC, 10 * BP)
    a = _isolated(_aad_job, probes, RISK_ACC)
    t_b, t_a = b["total"], a["total"]
    ccy = b["ccy"]
    keys = list(b["dv01"].columns)
    a_dv = a["dv01"][keys]
    rich = (100 * b["dv01"] - b10["dv01"] / 10) / 99          # Richardson (h^2 term removed)
    diff = a_dv - b["dv01"]
    rel = (diff.abs() / b["dv01"].abs()).where(b["dv01"].abs() > NOISE)

    # long detail table
    st = lambda d: d.stack(["curve", "pillar"], future_stack=True)
    det = pd.DataFrame({"bump_1bp": st(b["dv01"]), "bump_10bp_per_bp": st(b10["dv01"] / 10),
                        "bump_converged": st(rich), "aad": st(a_dv)})
    det["aad_minus_bump"] = det.aad - det.bump_1bp
    det["rel_diff"] = (det.aad_minus_bump.abs() / det.bump_1bp.abs()).where(det.bump_1bp.abs() > NOISE)
    det["aad_minus_converged"] = det.aad - det.bump_converged
    det["rel_diff_converged"] = (det.aad_minus_converged.abs() / det.bump_1bp.abs()).where(det.bump_1bp.abs() > NOISE)
    det.index.names = ["trade", "curve", "pillar"]
    det = det.reset_index()

    # summary by curve + gate per trade
    by_b = b["dv01"].T.groupby(level="curve", sort=False).sum().T
    by_a = a_dv.T.groupby(level="curve", sort=False).sum().T
    summ = pd.concat({"Bump": by_b, "AAD": by_a}, axis=1).swaplevel(axis=1).sort_index(axis=1, level=0, sort_remaining=False)
    curves = list(by_b.columns)
    summ = summ[[(c, m) for c in curves for m in ("Bump", "AAD")]]
    summ.columns = [f"{c} | {m}" for c, m in summ.columns]
    for t in summ.index:
        d = det[det.trade == t]
        big = d.bump_1bp.abs() > NOISE
        summ.loc[t, "Total DV01 | Bump"] = d.bump_1bp.sum()
        summ.loc[t, "Total DV01 | AAD"] = d.aad.sum()
        summ.loc[t, "max rel diff vs bump 1bp"] = d.rel_diff.max()
        summ.loc[t, "max rel diff vs converged bump"] = d.rel_diff_converged.max()
        summ.loc[t, "max abs diff small buckets"] = d.loc[~big, "aad_minus_bump"].abs().max()
        ok = (d.rel_diff_converged.max() <= REL_GATE) and (d.loc[~big, "aad_minus_bump"].abs().max() <= ABS_GATE)
        summ.loc[t, "Gate"] = "PASS" if ok else "FAIL"
    summ.insert(0, "Base NPV | AAD", a["base"])
    summ.insert(0, "Base NPV | Bump model", b["base"])
    summ.insert(0, "NPV ccy", [ccy[t][0] for t in summ.index])
    summ.index.name = "trade"

    # cross-currency legs
    legs = []
    if a["leg_r"] is not None:
        for t in a["leg_r"].index:
            for leg, lccy, bd, ad in [("receive", ccy[t][0], b["leg_r"], a["leg_r"]),
                                      ("pay", ccy[t][1], b["leg_p"], a["leg_p"])]:
                for m, d in [("Bump", bd.loc[t, keys]), ("AAD", ad.loc[t, keys])]:
                    legs.append(pd.Series(d.values, index=[f"{c}|{p}" for c, p in keys],
                                          name=(t, leg, lccy, m)))
    legs = pd.DataFrame(legs)
    if len(legs):
        legs.index = pd.MultiIndex.from_tuples(legs.index, names=["trade", "leg", "leg_ccy", "method"])
        legs.insert(0, "Total", legs.sum(axis=1))

    timing = dict(n_quotes=len(keys), n_trades=len(ccy),
                  bump_reprices=b["n_reprices"], bump_reprice_s=b["timing"], bump_total_s=t_b,
                  aad_record_s=a["t_record"], aad_adjoint_s=a["t_adjoint"], aad_passes=a["n_passes"],
                  aad_total_s=t_a, aad_tape_MB=a["tape_memory_bytes"] / 1e6)
    return dict(bump=flat(b["dv01"]), aad=flat(a_dv), diff=flat(diff), rel=flat(rel), detail=det,
                summary=summ, legs=legs, timing=timing, gamma=flat(b["gamma"]))


def timing_sheet(tr, tp):
    rows = [("Quotes (risk factors)", tr["n_quotes"], tp["n_quotes"]),
            ("Trades", tr["n_trades"], tp["n_trades"]),
            ("Bump: curve-shift reprices (2 per quote)", tr["bump_reprices"], tp["bump_reprices"]),
            ("Bump: reprice loop (s)", tr["bump_reprice_s"], tp["bump_reprice_s"]),
            ("Bump: total incl. build (s)", tr["bump_total_s"], tp["bump_total_s"]),
            ("AAD: recorded build+bootstrap+price (s)", tr["aad_record_s"], tp["aad_record_s"]),
            ("AAD: adjoint passes", tr["aad_passes"], tp["aad_passes"]),
            ("AAD: all adjoint passes (s)", tr["aad_adjoint_s"], tp["aad_adjoint_s"]),
            ("AAD: total (s)", tr["aad_total_s"], tp["aad_total_s"]),
            ("AAD: tape memory (MB)", tr["aad_tape_MB"], tp["aad_tape_MB"]),
            ("Speed-up, bump total / AAD total (x)", tr["bump_total_s"] / tr["aad_total_s"],
             tp["bump_total_s"] / tp["aad_total_s"])]
    return pd.DataFrame(rows, columns=["metric", "real trades", "probe trades"])


NOTES = [
    ("Purpose", "Bucketed DV01 for the QuantLib curve/swap valuation model: bump-and-reprice vs AAD (QuantLibAAD 1.44 / XAD 2.2)."),
    ("Source data", "The valuation workbook only (Control, MKTC..MKTC6, Swaps, holcals, histrates). No other market data."),
    ("DV01 definition", "Change in trade NPV for a +1bp move in ONE market quote (curve, pillar); all other quotes fixed; dependent curves re-bootstrapped."),
    ("NPV convention", "Holder view: PV(receive leg) - PV(pay leg)/spot, in the receive-leg currency. Notional exchanges included (as original model)."),
    ("OFS8 (USD/INR CCS)", "NPV in USD using the workbook spot of 1 (as original). Per-leg DV01 in each leg's own currency on sheet XCCY_Legs (no FX assumption needed)."),
    ("Bump method", "Central difference: (NPV(q+1bp) - NPV(q-1bp)) / 2. Converged bump = Richardson of 10bp and 1bp results (removes h^2 truncation)."),
    ("AAD method", "One recorded forward run (all bootstraps + pricing) on an XAD tape; one reverse pass per trade gives dNPV/dq for all quotes."),
    ("[ASSUMPTION] Solver tolerance", f"Both methods use bootstrap tolerance {RISK_ACC}. QuantLib default (1e-12) leaves ~1e-4 solver noise in both methods (see STEP4/STEP5 notes)."),
    ("Validation gate", f"Per trade: max |AAD - converged bump| / |bump| <= {REL_GATE} where |bump| > {NOISE}; max |AAD - bump 1bp| <= {ABS_GATE} on smaller buckets."),
    ("Structural zeros", "Par trades replicate a bootstrap helper -> single-pillar risk, zero discount-curve risk. OFS8: zero SOFR and MIBOR-ON-MKT risk (CSA curve is exactly independent of SOFR for the 'Fixed'-quoted CCS)."),
    ("ESTR-ON-USDCSA", "Built and included as risk factors but no trade uses it -> zero columns."),
    ("Probe trades", "PRB1-5 are synthetic validation-only trades (sheets Probe_*), built from real trades' conventions to exercise cross-curve risk. NOT part of the portfolio."),
]


def write(real, probe):
    with pd.ExcelWriter(XLSX_TMP, engine="openpyxl") as xw:
        real["summary"].to_excel(xw, sheet_name="Summary")
        real["bump"].to_excel(xw, sheet_name="Bump")
        real["aad"].to_excel(xw, sheet_name="AAD")
        real["diff"].to_excel(xw, sheet_name="Comparison")
        real["rel"].to_excel(xw, sheet_name="Comparison_Rel")
        real["detail"].to_excel(xw, sheet_name="Comparison_Detail", index=False)
        real["legs"].reset_index().to_excel(xw, sheet_name="XCCY_Legs", index=False)
        timing_sheet(real["timing"], probe["timing"]).to_excel(xw, sheet_name="Timing", index=False)
        probe["summary"].to_excel(xw, sheet_name="Probe_Summary")
        probe["bump"].to_excel(xw, sheet_name="Probe_Bump")
        probe["aad"].to_excel(xw, sheet_name="Probe_AAD")
        probe["diff"].to_excel(xw, sheet_name="Probe_Comparison")
        probe["detail"].to_excel(xw, sheet_name="Probe_Comparison_Detail", index=False)
        probe["legs"].reset_index().to_excel(xw, sheet_name="Probe_XCCY_Legs", index=False)
        describe().to_excel(xw, sheet_name="Probe_Definitions", index=False)
        pd.DataFrame(NOTES, columns=["item", "note"]).to_excel(xw, sheet_name="Notes", index=False)
    format_workbook()
    import shutil
    shutil.copyfile(XLSX_TMP, XLSX)
    os.remove(XLSX_TMP)


def format_workbook():
    """Cosmetics: bold wrapped headers, frozen panes, number formats, column widths."""
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    wb = load_workbook(XLSX_TMP)
    head_fill = PatternFill("solid", fgColor="DDE5F0")
    for ws in wb.worksheets:
        idx_cols = {"XCCY_Legs": 5, "Probe_XCCY_Legs": 5}.get(ws.title, 1)   # trade, leg, ccy, method, Total
        if ws.title in ("Notes", "Probe_Definitions", "Timing") or ws.title.endswith("Detail"):
            idx_cols = 0
        for c in ws[1]:
            c.font = Font(bold=True); c.fill = head_fill
            c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[1].height = 45
        ws.freeze_panes = ws.cell(row=2, column=idx_cols + 1)
        rel_sheet = ws.title in ("Comparison_Rel",)
        for row in ws.iter_rows(min_row=2):
            for c in row:
                if isinstance(c.value, float):
                    h = str(ws.cell(row=1, column=c.column).value or "")
                    if rel_sheet or "rel" in h or ws.title.endswith("Comparison") or "minus" in h or "max " in h:
                        c.number_format = "0.00E+00"
                    elif ws.title == "Timing":
                        c.number_format = "0.0000"
                    else:
                        c.number_format = "#,##0.00;[Red]-#,##0.00"
        for col in ws.columns:
            letter = col[0].column_letter
            ws.column_dimensions[letter].width = 14
        if ws.title == "Notes":
            ws.column_dimensions["A"].width = 30; ws.column_dimensions["B"].width = 140
            for row in ws.iter_rows(min_row=2):
                row[1].alignment = Alignment(wrap_text=True, vertical="top")
        if ws.title == "Probe_Definitions":
            ws.column_dimensions["C"].width = 110
        if ws.title == "Timing":
            ws.column_dimensions["A"].width = 45
    wb.save(XLSX_TMP)


def main():
    real = compute(probes=False)
    probe = compute(probes=True)
    write(real, probe)
    pd.set_option("display.width", 220)
    cols = ["Total DV01 | Bump", "Total DV01 | AAD", "max rel diff vs converged bump", "max abs diff small buckets", "Gate"]
    print(real["summary"][cols].to_string()); print(probe["summary"][cols].to_string())
    print(timing_sheet(real["timing"], probe["timing"]).to_string(index=False))
    print(f"\nWritten {XLSX}")


if __name__ == "__main__":
    main()
