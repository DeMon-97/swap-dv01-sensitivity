"""
check_demos.py - price every demo book through the riskengine CSV route and sanity-check it.

    csv_io.load_market / load_trades -> market.build_market / build_trades -> engine.Engine

Run from sensitivities/ (after make_demos.py):
    .venv/bin/python mvp/tools/check_demos.py            # books 01-05 (new trades only)
    .venv/bin/python mvp/tools/check_demos.py --all      # also book 06 (running trades + fixings.csv)

Checks per book: bootstrap max residual < 1e-10 on every curve, no NaN NPVs, and for the
at-par books (01-04) |NPV| / notional below 0.1bp (fixed rates are rounded to 0.01bp, x annuity up to ~15).
Exit code 1 if any check fails.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MVP = os.path.dirname(HERE)
sys.path.insert(0, MVP)

from riskengine import csv_io, market               # noqa: E402
from riskengine.engine import Engine                # noqa: E402

DEMO = os.path.join(MVP, "demo_data")
AT_PAR = {"01_single_sofr_ois", "02_eur_6m_irs_book", "03_inr_mibor_ois_book", "04_usd_inr_ccs"}
RES_TOL = 1e-10
PAR_TOL_BP = 0.1


def price_book(folder):
    md = csv_io.load_market(folder)
    tdf = csv_io.load_trades(os.path.join(folder, "trades.csv"))
    ccys = set(tdf["rec_currency"]) | set(tdf["pay_currency"])
    mkt = market.build_market(md, ccys)
    tr, terms = market.build_trades(mkt, tdf)
    eng = Engine(mkt, tr, terms)
    return tdf, eng, np.asarray(eng.npv(eng.q0)), eng.max_residual()


def main():
    books = sorted(d for d in os.listdir(DEMO) if os.path.isdir(os.path.join(DEMO, d)))
    if "--all" not in sys.argv:
        books = [b for b in books if b[:2] in ("01", "02", "03", "04", "05")]
    ok = True
    for b in books:
        print(f"\n=== {b}")
        try:
            tdf, eng, npv, res = price_book(os.path.join(DEMO, b))
        except Exception as e:                         # e.g. missing fixings for a running trade
            print(f"  FAILED to price: {type(e).__name__}: {e}")
            ok = False
            continue
        worst = max(res.values())
        print(f"  quotes {len(eng.q0)}, trades {len(npv)}, max bootstrap residual {worst:.2e} "
              f"{'OK' if worst < RES_TOL else 'FAIL'}")
        for c, r in res.items():
            print(f"    {c:14s} {r:.2e}")
        nan = int(np.isnan(npv).sum())
        ok &= worst < RES_TOL and nan == 0
        # NPV in receive ccy; express against receive notional in bp
        bp = npv / tdf["rec_notional"].to_numpy() * 1e4
        show = range(len(npv)) if len(npv) <= 10 else list(range(5)) + [None] + list(range(len(npv) - 3, len(npv)))
        for i in show:
            if i is None:
                print("    ...")
                continue
            print(f"    {tdf['trade_id'].iat[i]:28s} {tdf['rec_currency'].iat[i]} "
                  f"NPV {npv[i]:>16,.2f}  ({bp[i]:+8.3f} bp of notional)")
        print(f"  NaNs: {nan}; total NPV (mixed ccys, rec ccy units) {np.nansum(npv):,.0f}; "
              f"max |NPV|/notional {np.nanmax(np.abs(bp)):.3f} bp")
        if b in AT_PAR:
            par_ok = np.nanmax(np.abs(bp)) < PAR_TOL_BP
            print(f"  at-par check (< {PAR_TOL_BP} bp): {'OK' if par_ok else 'FAIL'}")
            ok &= par_ok
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
