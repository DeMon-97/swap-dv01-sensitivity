"""
validate_step1.py - GATE for Step 1: refactored curve_builder + pricer must reproduce the
original script (reference captured by run_original.py in sensitivities/reference/).

Because 7 of 8 trades are struck at par (NPV ~ 0), matching NPVs alone proves little.
So we check, in increasing strength:
  A. curve node dates + discount factors (all 6 curves)
  B. trade NPV vs original ql.Swap SNPV (sign flipped: original pays its first leg)
  C. leg PVs incl. notional exchange vs original hand-sum SRNPV / SPNPV
  D. every cashflow: date, amount, discount factor vs original cashflow report
  E. coupon-only leg PVs (excluding notionals; large numbers, so a real test)
  F. side test: OIS trades re-priced with ql.OvernightIndexedSwap (independent engine path)
"""
import json
import os
import time

import pandas as pd
import QuantLib as ql

from curve_builder import build_market
from inputs import load_inputs
from pricer import build_trades, principal_pv, to_qldate

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "reference")
TOL = 1e-6    # currency units for PVs / cashflows (notionals are 1e7-4e7)
DF_TOL = 1e-12


def main():
    ref = json.load(open(os.path.join(REF, "reference_outputs.json")))
    cf_ref = pd.read_csv(os.path.join(REF, "cashflows_master_report.csv"), parse_dates=["CFDATE"])

    t0 = time.perf_counter(); inputs = load_inputs(); t_load = time.perf_counter() - t0
    t0 = time.perf_counter(); mkt = build_market(inputs, ql); trades = build_trades(inputs, mkt)
    npvs = {k: t.npv() for k, t in trades.items()}; t_build = time.perf_counter() - t0
    t0 = time.perf_counter()
    for t in trades.values():
        t.r_inst.recalculate(); t.p_inst.recalculate(); t.npv()
    t_reprice = time.perf_counter() - t0
    results, ok = [], True

    def check(name, diff, tol):
        nonlocal ok
        passed = diff <= tol
        ok &= passed
        results.append((name, diff, tol, "PASS" if passed else "FAIL"))

    # A. curves --------------------------------------------------------------------------
    for name, nodes in ref["curves"].items():
        crv = mkt.curves[name]
        dates = [d.ISO() for d in crv.dates()]
        if dates != [n["date"] for n in nodes]:
            check(f"A curve {name} node dates", float("inf"), 0); continue
        check(f"A curve {name} DF ({len(nodes)} nodes)",
              max(abs(crv.discount(ql.DateParser.parseISO(n["date"])) - n["df"]) for n in nodes), DF_TOL)

    # B. ql.Swap NPV (OFS1-7) ----------------------------------------------------------------
    for tid, r in ref["ql_swap_npv"].items():
        check(f"B {tid} NPV vs -SNPV", abs(npvs[tid] - (-r["SNPV"])), TOL)

    # C. hand-summed leg PVs ---------------------------------------------------------------
    for tid, r in ref["hand_summed_leg_npv"].items():
        t = trades[tid]
        check(f"C {tid} PV_R vs SRNPV", abs(t.pv_r() - r["SRNPV"]), TOL)
        check(f"C {tid} PV_P vs SPNPV", abs(t.pv_p() - r["SPNPV"]), TOL)

    # D + E. cashflows and coupon-only PVs -------------------------------------------------
    coupon_rows = []
    for tid, t in trades.items():
        g = cf_ref[cf_ref["Swap ID"] == tid]
        for side, leg, val in (("R", t.r_leg, t.r_curves[0]), ("P", t.p_leg, t.p_curves[0])):
            rows = g[g["SLEG"] == side].reset_index(drop=True)
            if len(rows) != len(leg):
                check(f"D {tid} {side} cashflow count", float("inf"), 0); continue
            h = mkt.handles[val]
            d_amt = max(abs(cf.amount() - a) for cf, a in zip(leg, rows["CFAMT"]))
            d_dt = sum(to_qldate(ql, d) != cf.date() for cf, d in zip(leg, rows["CFDATE"]))
            d_df = max(abs((h.discount(cf.date()) if cf.date() > mkt.eval_date else 0) - x)
                       for cf, x in zip(leg, rows["CFDF"]))
            check(f"D {tid} {side} cf amounts ({len(leg)})", d_amt, TOL)
            check(f"D {tid} {side} cf dates", d_dt, 0)
            check(f"D {tid} {side} cf DFs", d_df, DF_TOL)
            ours = (t.pv_r() if side == "R" else t.pv_p()) - principal_pv(mkt, t, "RL" if side == "R" else "PL")
            theirs = (rows["CFAMT"] * rows["CFDF"]).iloc[1:-1].sum()
            check(f"E {tid} {side} coupon-only PV", abs(ours - theirs), TOL)
            coupon_rows.append((tid, side, ours, theirs))

    # F. side test: OvernightIndexedSwap ---------------------------------------------------
    side_rows = []
    sw = inputs["swaps"].set_index("ID")
    for tid, t in trades.items():
        if t.type != "OIS":
            continue
        r = sw.loc[tid]
        fixed_side, float_side = ("RL", "PL") if r["RLRateType"] == "Fixed" else ("PL", "RL")
        ccy = r[float_side + "Curr"]
        cal = mkt.calendars[ccy]
        dc_f = ql.Actual365Fixed() if r[fixed_side + "RateDC"] == "Act/365" else ql.Actual360()
        dc_o = ql.Actual365Fixed() if r[float_side + "RateDC"] == "Act/365" else ql.Actual360()
        from curve_builder import map_curr, map_freq
        idx = ql.OvernightIndex(r[float_side + "Benchmark"], 0, map_curr(ql, ccy), cal, dc_o,
                                mkt.handles[r[float_side + "ProjCurve"]])
        sched = ql.Schedule(to_qldate(ql, r["ValueDate"]), to_qldate(ql, r["MaturityDate"]),
                            ql.Period(map_freq(ql, r[fixed_side + "IntFreq"])), cal,
                            ql.ModifiedFollowing, ql.ModifiedFollowing, ql.DateGeneration.Forward, False)
        typ = ql.OvernightIndexedSwap.Receiver if fixed_side == "RL" else ql.OvernightIndexedSwap.Payer
        ois = ql.OvernightIndexedSwap(typ, float(r["RLNotional"]), sched, float(r[fixed_side + "RateValue"]),
                                      dc_f, idx, 0.0, 0, ql.ModifiedFollowing)
        ois.setPricingEngine(ql.DiscountingSwapEngine(mkt.handles[r[float_side + "ValCurve"]]))
        side_rows.append((tid, ois.NPV(), npvs[tid], ois.legNPV(0), ois.legNPV(1)))
        check(f"F {tid} OvernightIndexedSwap NPV", abs(ois.NPV() - npvs[tid]), 1e-2)

    # report -------------------------------------------------------------------------------
    pd.set_option("display.width", 200)
    res = pd.DataFrame(results, columns=["check", "max_abs_diff", "tol", "status"])
    print(res.to_string(index=False))
    print("\nTrade NPVs (holder view, NPV = PV_R - PV_P/spot, receive-leg ccy):")
    for tid, t in trades.items():
        print(f"  {tid} {t.type:4s} {t.r_ccy}/{t.p_ccy}  NPV={npvs[tid]: .6f}  PV_R={t.pv_r(): .6f} "
              f"PV_P={t.pv_p(): .6f}  skipped_fixings={t.skipped_fixings}")
    print("\nCoupon-only leg PVs (ours vs original cashflow report):")
    for tid, side, a, b in coupon_rows:
        print(f"  {tid} {side}: {a: ,.4f}  vs {b: ,.4f}   diff={a-b: .2e}")
    print("\nOvernightIndexedSwap side test (NPV_OIS, NPV_ours, legs):")
    for row in side_rows:
        print("  %s  %.6e  %.6e  %.4f  %.4f" % row)
    print(f"\nTiming: load inputs {t_load:.2f}s | build 6 curves + 8 trades + price {t_build:.3f}s | "
          f"reprice all (cached) {t_reprice*1e3:.2f}ms")
    print(f"Registry: {len(mkt.quotes)} quotes  " +
          ", ".join(f"{n}={len(s.pillars)}" for n, s in mkt.specs.items()))
    print("\nGATE:", "PASS" if ok else "FAIL")
    res.to_csv(os.path.join(REF, "step1_validation.csv"), index=False)
    return ok


if __name__ == "__main__":
    main()
