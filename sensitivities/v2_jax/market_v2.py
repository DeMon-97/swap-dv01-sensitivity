"""
market_v2.py - v2 static layer (NO QuantLib): turn the workbook into dated "terms".

Everything the maths needs is reduced to TERMS of the form

        coeff * DF_c1(t1)^e1 * DF_c2(t2)^e2 * DF_c3(t3)^e3        (DF_c(t) = exp(-z_c(t) * t))

grouped into numerators / denominators of each curve instrument's implied quote, and into
the PV of each trade leg. Dates, schedules, accrual fractions and the curve each discount
factor is read from are fixed here (non-differentiable); JAX only sees the arrays.

Conventions reproduced from v1 (QuantLib 1.44), instrument by instrument:
  Deposit  q = (DF(vd)/DF(md) - 1) / tau(vd, md)                       (own curve)
  OIS      q = sum[(DF(s)/DF(e) - 1) DF(p)] / sum[tau DF(p)]           (own curve)
  IRS      q = sum[tau_acc/tau_idx (DF_own(fv)/DF_own(fe) - 1) DF_d(p)] / sum[tau DF_d(p)]
           (MultiCurve: projection = curve being built, discount = parent curve)
  CCS      q = -(npv_quote - npv_base) / bps_quote   (QuantLib ConstNotional helper, quote
           type "Fixed": quote leg floats on a zero curve, i.e. a fixed leg; base leg =
           SOFR overnight leg with notional exchange, projected and discounted on SOFR)
Trades: fixed / overnight / Ibor (par-coupon) legs + notional exchanges, discounted on the
leg's ValCurve; NPV = PV_R - PV_P / spot, as v1.

[ASSUMPTION] Overnight coupons are valued with first/last value date = accrual start/end
(true whenever those are business days of the index calendar - checked in reconcile_v2).
[ASSUMPTION] No seasoned trades: every floating coupon must fix on/after the valuation date
(v1 forecasts a fixing dated today because its fixings history stops the day before).
"""
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import pandas as pd

from dates import (BASE_FOR_CCY, FREQ_PERIOD, Calendar, add_period, period_months,
                   schedule, to_date, year_fraction)


# --------------------------------------------------------------------------------------
# Term container
# --------------------------------------------------------------------------------------
class Terms:
    """Accumulates coeff * prod_j DF(curve_j, date_j)^e_j, tagged with a group and part."""

    def __init__(self):
        self.rows = []          # (group, part, coeff, [(curve, date, e), ...])

    def add(self, group, coeff, facs=(), part=0):
        self.rows.append((group, part, float(coeff), list(facs)))

    def arrays(self, curve_ids, curve_time, max_f=3):
        """Padded numpy arrays: coeff (K,), cid/t/e (K,max_f), group (K,), part (K,)."""
        K = len(self.rows)
        coeff = np.zeros(K); group = np.zeros(K, int); part = np.zeros(K, int)
        cid = np.zeros((K, max_f), int); t = np.zeros((K, max_f)); e = np.zeros((K, max_f))
        for k, (g, p, c, facs) in enumerate(self.rows):
            assert len(facs) <= max_f
            coeff[k], group[k], part[k] = c, g, p
            for j, (cn, d, ex) in enumerate(facs):
                cid[k, j] = curve_ids[cn]
                t[k, j] = curve_time[cn](d)
                e[k, j] = ex
        return dict(coeff=coeff, cid=cid, t=t, e=e, group=group, part=part)


NUM, DEN = 0, 1


# --------------------------------------------------------------------------------------
# Curves
# --------------------------------------------------------------------------------------
@dataclass
class CurveDef:
    name: str
    sheet: str
    curr: str
    dc: str
    curve_type: str
    parents: list
    cal: Calendar
    ref: object                      # reference date
    keys: list = field(default_factory=list)       # (curve, pillar) in sheet order
    quotes: list = field(default_factory=list)     # quote values in sheet order
    pillar_dates: list = field(default_factory=list)   # sorted node dates
    order: list = field(default_factory=list)      # helper index (sheet order) per node
    terms: Terms = field(default_factory=Terms)    # group = node index

    def time(self, d):
        return year_fraction(self.dc, self.ref, d)


def curve_header(df):
    v, v2 = df["Values"], df["Values2"]
    return dict(curr=v.iloc[1], name=v.iloc[2], interp=v.iloc[3], dc=v.iloc[4], tenor=v.iloc[6],
                disc=v.iloc[7], curve_type=v2.iloc[0], basecurr=v2.iloc[1], base=v2.iloc[2],
                quote_type=v2.iloc[3], quote_curve=v2.iloc[4])


def curve_parents(h):
    if h["curve_type"] == "MultiCurve":
        return [h["disc"]]
    if h["curve_type"] == "CrossCurrency":
        return [h["base"]] if h["quote_type"] == "Fixed" else [h["base"], h["quote_curve"]]
    return []


def pillar_label(amt, unit, sett):
    if int(amt) == 1 and unit == "D":
        return {0: "ON", 1: "TN", 2: "SN"}.get(int(sett), f"1D+{int(sett)}")
    return f"{int(amt)}{unit}"


@dataclass
class Market:
    eval_date: object
    calendars: dict
    curves: dict                     # name -> CurveDef (build order)

    def quote_keys(self, curves=None):
        return [k for c in self.curves.values() for k in c.keys if curves is None or k[0] in curves]

    def quote_values(self):
        return np.array([v for c in self.curves.values() for v in c.quotes])


def make_calendars(inputs):
    ctl, hc = inputs["control"], inputs["holcals"]
    return {ccy: Calendar(ccy, BASE_FOR_CCY.get(ccy, "USGovBond"), hc[ctl[ccy].iloc[3]])
            for ccy in ("EUR", "USD", "INR")}


def required_sheets(inputs, wanted):
    hdr = {s: curve_header(df) for s, df in inputs["curves"].items()}
    by_name = {h["name"]: s for s, h in hdr.items()}
    need, stack = set(), list(wanted)
    while stack:
        n = stack.pop()
        if n not in need:
            need.add(n); stack.extend(curve_parents(hdr[by_name[n]]))
    return [s for s in inputs["curves"] if hdr[s]["name"] in need]


def build_market(inputs, curves=None):
    eval_date = to_date(inputs["control"]["Values"].iloc[0])
    cals = make_calendars(inputs)
    mkt = Market(eval_date, cals, {})
    sheets = list(inputs["curves"]) if curves is None else required_sheets(inputs, curves)
    for s in sheets:
        _build_curve(mkt, inputs, s)
    return mkt


def _build_curve(mkt, inputs, sheet):
    df = inputs["curves"][sheet]
    h = curve_header(df)
    name, curr, dc = h["name"], h["curr"], h["dc"]
    cal = mkt.calendars[curr]
    ref = cal.adjust(mkt.eval_date, "F")         # settlementDays = 0
    cd = CurveDef(name, sheet, curr, dc, h["curve_type"], curve_parents(h), cal, ref)
    E = mkt.eval_date
    helpers = []                                  # (pillar date, builder fn(group))
    for _, r in df.iterrows():
        if pd.isna(r["AssetClass"]):
            continue
        n, unit, sd = int(r["Amt"]), str(r["Tenor"]), int(r["SettDays"])
        y = float(r["MktYield"])
        if r["YieldForm"] == "S/A":
            y = (1 + y / 2) ** 2 - 1
        ac, freq = r["AssetClass"], r["CouponFreq"]
        key = (name, pillar_label(n, unit, sd))
        if ac == "IRS" and freq not in ("Annual", "Semiannual", "Quarterly", "Monthly"):
            continue                              # as v1 / original
        refd = cal.adjust(E, "F")

        if ac in ("Deposit", "Tbill"):
            rdc = r["DayCount"]
            earliest = cal.advance(refd, sd, "D")
            fixing = cal.advance(earliest, -sd, "D")
            vd = cal.advance(fixing, sd, "D")
            md = cal.advance(vd, n, unit, "MF", False)
            tau = year_fraction(rdc, vd, md)
            pillar = cal.advance(earliest, n, unit, "MF", False)

            def build(g, vd=vd, md=md, tau=tau):
                cd.terms.add(g, 1 / tau, [(name, vd, 1), (name, md, -1)], NUM)
                cd.terms.add(g, -1 / tau, [], NUM)
                cd.terms.add(g, 1.0, [], DEN)

        elif ac == "OIS":
            pm = period_months(n, unit)
            tenor_gt_1y = pm is not None and pm > 12
            pf = FREQ_PERIOD[freq] if tenor_gt_1y else None
            start = cal.adjust(cal.advance(refd, sd, "D"), "F")
            assert not cal.is_end_of_month(start), "EOM OIS start not supported"
            end = add_period(start, n, unit)
            sch = schedule(start, end, pf, cal, "MF", "MF", "B")
            per = list(zip(sch[:-1], sch[1:]))
            pays = [cal.adjust(e, "F") for _, e in per]
            pillar = max(sch[-1], pays[-1])

            def build(g, per=per, pays=pays):
                for (s, e), p in zip(per, pays):
                    cd.terms.add(g, 1.0, [(name, s, 1), (name, e, -1), (name, p, 1)], NUM)
                    cd.terms.add(g, -1.0, [(name, p, 1)], NUM)
                    cd.terms.add(g, year_fraction(dc, s, e), [(name, p, 1)], DEN)

        elif ac == "IRS":
            assert h["curve_type"] == "MultiCurve", "single-curve IRS not used by this workbook"
            disc = h["disc"]
            fix_days = 2                          # IBOR2DFIX; SwapRateHelper uses index fixing days
            start = cal.adjust(cal.advance(refd, fix_days, "D"), "F")
            end = add_period(start, n, unit)
            fx = schedule(start, end, FREQ_PERIOD[freq], cal, "MF", "MF", "B")
            fl = schedule(start, end, FREQ_PERIOD[freq], cal, "MF", "MF", "B")   # index tenor = freq
            fl_rows = []
            for s, e in zip(fl[:-1], fl[1:]):
                fd = cal.advance(s, -fix_days, "D")
                assert fd >= E, "seasoned IRS helper coupon"
                fv = cal.advance(fd, fix_days, "D")
                fe = cal.advance(cal.advance(e, -fix_days, "D"), fix_days, "D")
                fe = max(fe, fv + timedelta(days=1))
                fl_rows.append((s, e, fv, fe, cal.adjust(e, "MF")))
            fx_rows = [(s, e, cal.adjust(e, "MF")) for s, e in zip(fx[:-1], fx[1:])]
            pillar = max(fx[-1], fl[-1], fl_rows[-1][3])

            def build(g, fl_rows=fl_rows, fx_rows=fx_rows, disc=disc):
                for s, e, fv, fe, p in fl_rows:
                    a = year_fraction(dc, s, e) / year_fraction(dc, fv, fe)
                    cd.terms.add(g, a, [(name, fv, 1), (name, fe, -1), (disc, p, 1)], NUM)
                    cd.terms.add(g, -a, [(disc, p, 1)], NUM)
                for s, e, p in fx_rows:
                    cd.terms.add(g, year_fraction(dc, s, e), [(disc, p, 1)], DEN)

        elif ac == "CCS":
            assert h["quote_type"] == "Fixed", "only 'Fixed'-quoted CCS curves are ported"
            base = h["base"]
            earliest = cal.advance(refd, sd, "D", "MF")
            maturity = add_period(earliest, n, unit)
            sch = schedule(earliest, maturity, FREQ_PERIOD[freq], cal, "MF", "MF", "B")
            per = list(zip(sch[:-1], sch[1:]))
            pays = [cal.adjust(e, "F") for _, e in per]
            init, final = sch[0], sch[-1]
            pillar = final

            def build(g, per=per, pays=pays, init=init, final=final, base=base):
                # numerator = -npv_quote + npv_base ; denominator = bps_quote (per unit rate)
                cd.terms.add(g, 1.0, [(name, init, 1)], NUM)       # -(-DF_q(init))
                cd.terms.add(g, -1.0, [(name, final, 1)], NUM)     # -(+DF_q(final))
                for (s, e), p in zip(per, pays):                   # base leg coupons (SOFR)
                    cd.terms.add(g, 1.0, [(base, s, 1), (base, e, -1), (base, p, 1)], NUM)
                    cd.terms.add(g, -1.0, [(base, p, 1)], NUM)
                    cd.terms.add(g, year_fraction(dc, s, e), [(name, p, 1)], DEN)
                cd.terms.add(g, -1.0, [(base, init, 1)], NUM)
                cd.terms.add(g, 1.0, [(base, final, 1)], NUM)
        else:
            raise NotImplementedError(f"{name}: asset class {ac}")

        cd.keys.append(key); cd.quotes.append(y)
        helpers.append((pillar, len(cd.keys) - 1, build))

    helpers.sort(key=lambda x: x[0])
    dates = [p for p, _, _ in helpers]
    assert len(set(dates)) == len(dates), f"{name}: duplicate pillar dates"
    for g, (p, idx, build) in enumerate(helpers):
        build(g)
        cd.pillar_dates.append(p); cd.order.append(idx)
    mkt.curves[name] = cd


# --------------------------------------------------------------------------------------
# Trades
# --------------------------------------------------------------------------------------
@dataclass
class TradeDef:
    id: str
    r_ccy: str
    p_ccy: str
    spot: float
    r_curves: tuple
    p_curves: tuple
    cashflows: list                  # (leg 'RL'/'PL', kind, pay date, fixed amount or None, detail dict)


def _leg_terms(mkt, row, side, swap_type, terms, group, include_principal, cfs):
    g = lambda c: row[side + c]
    ccy = g("Curr"); cal = mkt.calendars[ccy]
    N = float(g("Notional")); dc = g("RateDC")
    sch = schedule(to_date(row["ValueDate"]), to_date(row["MaturityDate"]), FREQ_PERIOD[g("IntFreq")],
                   cal, "MF", "MF", "F")
    val = g("ValCurve"); E = mkt.eval_date
    proj = None
    live = lambda p: p > E                        # QuantLib: flows on/before the ref date excluded
    if g("RateType") == "Fixed":
        k = float(g("RateValue"))
        for s, e in zip(sch[:-1], sch[1:]):
            p = cal.adjust(e, "F")
            amt = N * k * year_fraction(dc, s, e)
            cfs.append((side, "fixed", p, amt, dict(s=s, e=e)))
            if live(p):
                terms.add(group, amt, [(val, p, 1)])
    else:
        proj = g("ProjCurve"); spread = float(g("BenSpread"))
        if swap_type == "OIS":
            for s, e in zip(sch[:-1], sch[1:]):
                assert s >= E, f"{row['ID']}: seasoned overnight coupon not supported"
                p = cal.adjust(e, "MF")
                cfs.append((side, "overnight", p, None, dict(s=s, e=e, N=N, proj=proj, spread_amt=N * spread * year_fraction(dc, s, e))))
                if live(p):
                    terms.add(group, N, [(proj, s, 1), (proj, e, -1), (val, p, 1)])
                    terms.add(group, -N + N * spread * year_fraction(dc, s, e), [(val, p, 1)])
        else:
            fix_days = 2
            for s, e in zip(sch[:-1], sch[1:]):
                fd = cal.advance(s, -fix_days, "D")
                assert fd >= E, f"{row['ID']}: seasoned Ibor coupon not supported"
                fv = cal.advance(fd, fix_days, "D")
                fe = cal.advance(cal.advance(e, -fix_days, "D"), fix_days, "D")
                fe = max(fe, fv + timedelta(days=1))
                p = cal.adjust(e, "F")
                tau = year_fraction(dc, s, e)
                a = N * tau / year_fraction(dc, fv, fe)
                cfs.append((side, "ibor", p, None, dict(s=s, e=e, fd=fd, fv=fv, fe=fe, a=a, proj=proj, spread_amt=N * spread * tau)))
                if live(p):
                    terms.add(group, a, [(proj, fv, 1), (proj, fe, -1), (val, p, 1)])
                    terms.add(group, -a + N * spread * tau, [(val, p, 1)])
    if include_principal:
        for d, amt in ((sch[0], -N), (sch[-1], N)):
            cfs.append((side, "principal", d, amt, dict()))
            if live(d):
                terms.add(group, amt, [(val, d, 1)])
    return val, proj


def build_trades(inputs, mkt, ids=None, include_principal=True):
    """Returns (list of TradeDef, Terms) ; Terms group 2i = receive leg, 2i+1 = pay leg."""
    terms, out = Terms(), []
    for _, row in inputs["swaps"].iterrows():
        tid = row["ID"]
        if ids is not None and tid not in ids:
            continue
        i = len(out); cfs = []
        rv, rp = _leg_terms(mkt, row, "RL", row["Type"], terms, 2 * i, include_principal, cfs)
        pv, pp = _leg_terms(mkt, row, "PL", row["Type"], terms, 2 * i + 1, include_principal, cfs)
        out.append(TradeDef(tid, row["RLCurr"], row["PLCurr"], float(row["SpotRate"]), (rv, rp), (pv, pp), cfs))
    return out, terms
