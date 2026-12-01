"""
reconcile_v2.py - check the QuantLib-free v2 model against v1 (QuantLib), item by item.

This is the ONLY v2 file that imports QuantLib, and it uses it purely as a test oracle
(v1's curve_builder / pricer). The v2 model modules (dates, market_v2, engine_v2) never
import it - asserted below.

Checks (real trades and validation probes):
  A. Calendars: business-day flag for every date 2019-2080, EUR / USD / INR.
  B. Curves: pillar (node) dates identical; discount factors at every pillar and on a dense
     grid (every 5 calendar days out to 35 years) for all 6 curves.
  C. Cashflows: every coupon and notional flow - payment date, accrual start/end, amount
     (fixed amounts directly; floating amounts forecast on each model's own curves).
  D. Leg PVs (receive and pay leg separately, own currency) and trade NPVs.

v1 is run with bootstrap tolerance 1e-15 (the Steps 4-6 risk setting).
Usage (from sensitivities/):  .venv/bin/python v2_jax/reconcile_v2.py
Outputs: output_v2/reconcile_*.csv
"""
import os
import sys
import warnings
from datetime import date, timedelta

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT]

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402

import dates as D                       # noqa: E402
import engine_v2 as E                   # noqa: E402
import market_v2 as M                   # noqa: E402
from inputs import load_inputs          # noqa: E402
from probes import with_probes_only     # noqa: E402

assert "QuantLib" not in sys.modules, "v2 modules must not import QuantLib"

import QuantLib as ql                   # noqa: E402  (oracle only, from here on)
import curve_builder as cb              # noqa: E402
import pricer as p1                     # noqa: E402

OUT = os.path.join(ROOT, "output_v2")
qd = lambda d: ql.Date(d.day, d.month, d.year)
pyd = lambda d: date(d.year(), d.month(), d.dayOfMonth())


def check_calendars(inputs, mkt1, mkt2):
    rows = []
    for ccy in ("EUR", "USD", "INR"):
        c1, c2 = mkt1.calendars[ccy], mkt2.calendars[ccy]
        d, n, bad = date(2019, 1, 1), 0, 0
        while d < date(2081, 1, 1):
            bad += c2.is_business_day(d) != c1.isBusinessDay(qd(d)); n += 1; d += timedelta(days=1)
        rows.append(dict(check="A calendar", item=ccy, n=n, mismatches=bad, max_abs_diff=float(bad)))
    return rows


def check_curves(mkt1, mkt2, eng):
    rows = []
    for name, c2 in mkt2.curves.items():
        c1 = mkt1.curves[name]
        d1 = [pyd(d) for d in list(c1.dates())[1:]]
        same = d1 == c2.pillar_dates
        rows.append(dict(check="B pillar dates", item=name, n=len(d1), mismatches=int(not same) * len(d1),
                         max_abs_diff=0.0 if same else np.nan))
        grid = [c2.ref + timedelta(days=5 * k) for k in range(1, int(35 * 365 / 5))]
        for label, ds in (("B DF at pillars", c2.pillar_dates), ("B DF dense grid", grid)):
            v2 = eng.discount(name, ds)
            v1 = np.array([c1.discount(qd(d)) for d in ds])
            diff = np.abs(v2 - v1).max()
            rows.append(dict(check=label, item=name, n=len(ds), mismatches=int((np.abs(v2 - v1) > 1e-12).sum()),
                             max_abs_diff=diff))
    return rows


def v2_amount(cf, eng):
    side, kind, pay, amt, det = cf
    if amt is not None:
        return amt
    if kind == "overnight":
        df = eng.discount(det["proj"], [det["s"], det["e"]])
        return det["N"] * (df[0] / df[1] - 1) + det["spread_amt"]
    df = eng.discount(det["proj"], [det["fv"], det["fe"]])
    return det["a"] * (df[0] / df[1] - 1) + det["spread_amt"]


def check_trades(inputs, mkt1, trades1, trades2, eng, tag):
    cf_rows, pv_rows = [], []
    pv2 = np.asarray(eng.pv_legs(eng.q0))
    npv2 = np.asarray(eng.npv(eng.q0))
    for i, t2 in enumerate(trades2):
        t1 = trades1[t2.id]
        for side, leg1 in (("RL", t1.r_leg), ("PL", t1.p_leg)):
            v1 = []
            for cf in leg1:
                c = ql.as_coupon(cf)
                if c is None:
                    v1.append(("principal", pyd(cf.date()), None, None, cf.amount()))
                else:
                    v1.append(("coupon", pyd(cf.date()), pyd(c.accrualStartDate()), pyd(c.accrualEndDate()), cf.amount()))
            v2 = []
            for cf in (x for x in t2.cashflows if x[0] == side):
                kind, pay, det = cf[1], cf[2], cf[4]
                v2.append(("principal" if kind == "principal" else "coupon", pay, det.get("s"), det.get("e"),
                           v2_amount(cf, eng)))
            key = lambda r: (r[0], r[1])
            v1.sort(key=key); v2.sort(key=key)
            assert len(v1) == len(v2), (t2.id, side, len(v1), len(v2))
            for a, b in zip(v1, v2):
                cf_rows.append(dict(set=tag, trade=t2.id, leg=side, kind=a[0], pay_v1=a[1], pay_v2=b[1],
                                    acc_start_ok=a[2] == b[2], acc_end_ok=a[3] == b[3], date_ok=a[1] == b[1],
                                    amount_v1=a[4], amount_v2=b[4], amount_diff=b[4] - a[4]))
        pv_rows.append(dict(set=tag, trade=t2.id, pv_r_v1=t1.pv_r(), pv_r_v2=pv2[2 * i], pv_p_v1=t1.pv_p(),
                            pv_p_v2=pv2[2 * i + 1], npv_v1=t1.npv(), npv_v2=npv2[i]))
    cf = pd.DataFrame(cf_rows)
    pv = pd.DataFrame(pv_rows)
    for c in ("pv_r", "pv_p", "npv"):
        pv[c + "_diff"] = pv[c + "_v2"] - pv[c + "_v1"]
    return cf, pv


def main():
    cb.BOOTSTRAP_ACCURACY = 1e-15
    base = load_inputs()
    os.makedirs(OUT, exist_ok=True)
    summary, cfs, pvs = [], [], []
    for tag, inputs in (("real", base), ("probe", with_probes_only(base))):
        mkt1 = cb.build_market(inputs, ql)
        trades1 = p1.build_trades(inputs, mkt1)
        mkt2 = M.build_market(inputs)
        trades2, terms = M.build_trades(inputs, mkt2)
        eng = E.Engine(mkt2, trades2, terms)
        if tag == "real":
            summary += check_calendars(inputs, mkt1, mkt2)
            summary += check_curves(mkt1, mkt2, eng)
            res = eng.max_residual()
            summary += [dict(check="B v2 bootstrap residual", item=n, n=1, mismatches=0, max_abs_diff=v)
                        for n, v in res.items()]
        cf, pv = check_trades(inputs, mkt1, trades1, trades2, eng, tag)
        cfs.append(cf); pvs.append(pv)
        summary.append(dict(check="C cashflow dates", item=tag, n=len(cf),
                            mismatches=int((~(cf.date_ok & cf.acc_start_ok.fillna(True) & cf.acc_end_ok.fillna(True))).sum()),
                            max_abs_diff=0.0))
        summary.append(dict(check="C cashflow amounts", item=tag, n=len(cf),
                            mismatches=int((cf.amount_diff.abs() > 1e-6).sum()), max_abs_diff=cf.amount_diff.abs().max()))
        for c in ("pv_r", "pv_p", "npv"):
            summary.append(dict(check=f"D {c}", item=tag, n=len(pv), mismatches=int((pv[c + "_diff"].abs() > 1e-6).sum()),
                                max_abs_diff=pv[c + "_diff"].abs().max()))
    s = pd.DataFrame(summary)
    s.to_csv(os.path.join(OUT, "reconcile_summary.csv"), index=False)
    pd.concat(cfs).to_csv(os.path.join(OUT, "reconcile_cashflows.csv"), index=False)
    pd.concat(pvs).to_csv(os.path.join(OUT, "reconcile_pvs.csv"), index=False)
    pd.set_option("display.width", 200)
    print(s.to_string(index=False, float_format=lambda v: f"{v:.2e}"))
    print("\nOVERALL:", "PASS" if (s.mismatches == 0).all() else "FAIL")


if __name__ == "__main__":
    main()
