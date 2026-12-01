"""
test_running_trades.py - running (seasoned) trades priced with past fixings, checked against
v1 = QuantLib 1.44 as an independent oracle.

Method: take the workbook's 8 trades, move each start date back by SHIFT months (maturity
unchanged), so coupons are part-way through their period or already fixed. Then price:
  v1   curve_builder + pricer (QuantLib OvernightIndexedCoupon / IborCoupon with addFixing
       from the workbook's histrates sheet)
  MVP  workbook_to_csv -> fixings.csv (same histrates, % -> decimal) -> riskengine
and compare NPVs. Also checks MVP AAD DV01 against MVP bump-and-reprice on the running book,
and that a missing fixing gives a clear error.

Needs the workbook locally (local test only; nothing here is committed data).
Run from sensitivities/:  .venv/bin/python mvp/tests/test_running_trades.py
"""
import copy
import os
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MVP = os.path.dirname(HERE)
SENS = os.path.dirname(MVP)
sys.path[:0] = [SENS, MVP, os.path.join(MVP, "tools"), os.path.join(SENS, "v2_jax")]

import QuantLib as ql                                     # noqa: E402  oracle only
import curve_builder as CB                                # noqa: E402
import inputs as I                                        # noqa: E402
import pricer as P                                        # noqa: E402
import workbook_to_csv as W                               # noqa: E402
from riskengine import csv_io                             # noqa: E402
from riskengine import engine as EN                       # noqa: E402
from riskengine import market as M                        # noqa: E402
from riskengine.dates import add_months                   # noqa: E402

SHIFTS = (5, 17)          # months back; 17 puts some coupons fully in the past (already paid)
NPV_TOL = 1e-9            # |NPV diff| / notional  (v2 matched v1 to ~1e-9 on new trades)
DV01_TOL = 1e-5           # AAD vs central 1bp bump, relative to the largest DV01 (bump truncation)


def seasoned_inputs(inp, months):
    out = copy.copy(inp)
    sw = inp["swaps"].copy()
    sw["ValueDate"] = [pd.Timestamp(add_months(pd.Timestamp(d).date(), -months)) for d in sw["ValueDate"]]
    out["swaps"] = sw
    return out


def write_fixings(inp, folder):
    E = pd.Timestamp(inp["control"]["Values"].iloc[0])
    h, rows = inp["histrates"], []
    for c in h.columns:
        if c.startswith("Date"):
            continue
        s = h[["Date" + c, c]].dropna()
        s = s[s["Date" + c] < E]
        rows += [dict(index=c, date=pd.Timestamp(d).date().isoformat(), rate=repr(float(v) / 100.0))
                 for d, v in zip(s["Date" + c], s[c])]
    pd.DataFrame(rows).to_csv(os.path.join(folder, "fixings.csv"), index=False)


def mvp_book(inp, folder, write=True):
    if write:                       # write=False: price the CSVs already in `folder`
        W.export(inp, folder)
        write_fixings(inp, folder)
    md = csv_io.load_market(folder)
    tdf = csv_io.load_trades(os.path.join(folder, "trades.csv"))
    mkt = M.build_market(md, set(tdf["rec_currency"]) | set(tdf["pay_currency"]))
    trades, terms = M.build_trades(mkt, tdf)
    return EN.Engine(mkt, trades, terms), tdf


def test_running_trades():
    base = I.load_inputs()
    ok = True
    for months in SHIFTS:
        inp = seasoned_inputs(base, months)
        # v1 oracle
        mkt1 = CB.build_market(inp, ql)
        npv1 = P.price_all(P.build_trades(inp, mkt1))
        # MVP
        with tempfile.TemporaryDirectory() as d:
            eng, tdf = mvp_book(inp, d)
        npv3 = dict(zip([t.id for t in eng.trades], np.asarray(eng.npv(eng.q0))))
        kinds = {}
        for t in eng.trades:
            for side, kind, *_ in t.cashflows:
                kinds[kind] = kinds.get(kind, 0) + 1
        print(f"\nstart dates moved back {months} months   (coupon kinds: {kinds})")
        print(f"  {'trade':<6}{'start':>12}{'v1 QuantLib NPV':>20}{'MVP NPV':>20}{'diff/notional':>16}")
        for _, r in tdf.iterrows():
            tid, N = r["trade_id"], float(r["rec_notional"])
            rel = abs(npv3[tid] - npv1[tid]) / N
            ok &= rel <= NPV_TOL
            print(f"  {tid:<6}{str(r['start_date']):>12}{npv1[tid]:>20,.2f}{npv3[tid]:>20,.2f}{rel:>16.1e}"
                  f"{'' if rel <= NPV_TOL else '  FAIL'}")
        # AAD vs bump on the running book
        aad = EN.aad_dv01_curve_jacobian(eng)["dv01"]
        bump = EN.bump_dv01(eng)["dv01"]
        drel = float(np.max(np.abs(aad - bump)) / np.max(np.abs(aad)))
        ok &= drel <= DV01_TOL
        print(f"  DV01 AAD vs bump (running book): max diff {drel:.1e} of largest DV01"
              f"{'' if drel <= DV01_TOL else '  FAIL'}")

    # a missing fixing must name the index and date
    inp = seasoned_inputs(base, 5)
    with tempfile.TemporaryDirectory() as d:
        W.export(inp, d)
        write_fixings(inp, d)
        fx = pd.read_csv(os.path.join(d, "fixings.csv"))
        fx = fx[~((fx["index"] == "SOFR") & (fx["date"] == "2026-04-15"))]
        fx.to_csv(os.path.join(d, "fixings.csv"), index=False)
        try:
            mvp_book(inp, d, write=False)
            print("\n  missing-fixing check: no error raised  FAIL"); ok = False
        except M.MissingFixings as e:
            msg = str(e)
            good = "SOFR" in msg and "2026-04-15" in msg
            ok &= good
            print(f"\n  missing-fixing message: {msg}{'' if good else '  FAIL'}")

    assert ok, "running-trade checks FAILED"
    print("\nRUNNING TRADES PASS")


if __name__ == "__main__":
    test_running_trades()
