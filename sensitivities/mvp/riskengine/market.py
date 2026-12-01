"""
market.py - build the engine's static inputs (curve helpers + trade cashflow terms) from the
MVP CSV tables instead of the workbook.

The maths is a line-by-line port of v2_jax/market_v2.py: same schedules, same accrual
fractions, same "terms" (coeff * product of discount factors). Only the INPUT side changed:
column names come from schema.py and calendars are built for every currency in use.
tests/test_parity.py proves the CSV route reproduces the workbook route exactly.

[ASSUMPTION] Overnight coupons use accrual start/end as first/last value date (as v2).
Running trades (start before the valuation date) use past fixings from fixings.csv:
  * overnight (OIS) coupon in progress: compound the published fixings from accrual start to
    the valuation date, then forecast the rest from the curve:
        amount = N * (A_past * DF_proj(E) / DF_proj(e) - 1) + N * spread * tau
    with A_past = prod(1 + r_d * yf(d, next business day)) over index business days d in [s, E)
    (QuantLib OvernightIndexedCoupon, zero fixing days, no lookback);
  * term-rate (IRS / CCS) coupon whose fixing date is before the valuation date: known amount
    N * (fixing + spread) * tau;
  * coupons already paid (pay date <= valuation date) are dropped and need no fixings.
[ASSUMPTION] A fixing dated ON the valuation date is forecast from the curve, not read from
             fixings.csv (as v1/QuantLib when today's fixing is not yet published).
[ASSUMPTION] The valuation date is a business day of every index calendar used.
"""
import re
from datetime import timedelta

from .dates import (BASE_FOR_CCY, FREQ_PERIOD, Calendar, add_period, period_months,
                    schedule, year_fraction)
from .schema import SPECIAL_TENORS

# The containers are identical to v2's; re-use them so Engine sees the same types.
from .terms import DEN, NUM, CurveDef, Market, TradeDef, Terms   # noqa: F401


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def parse_tenor(tenor, settle_days):
    """'ON' -> (1,'D'), '6M' -> (6,'M'). settle_days comes from its own column."""
    t = tenor.upper()
    if t in SPECIAL_TENORS:
        n, unit, _ = SPECIAL_TENORS[t]
        return n, unit
    m = re.fullmatch(r"(\d+)([DWMY])", t)
    if not m:
        raise ValueError(f"bad tenor {tenor!r}")
    return int(m.group(1)), m.group(2)


def pillar_label(n, unit, sd):
    """Same labels as v2 (ON/TN/SN for 1-day deposits), so DV01 keys match."""
    if n == 1 and unit == "D":
        return {0: "ON", 1: "TN", 2: "SN"}.get(sd, f"1D+{sd}")
    return f"{n}{unit}"


def curve_parents(c):
    if c["curve_type"] == "MultiCurve":
        return [c["discount_curve"]]
    if c["curve_type"] == "CrossCurrency":
        return [c["base_curve"]]          # quote_type Fixed only (as v2)
    return []


def build_order(curves_df):
    """Curves in file order, but every parent before its children (stable topological sort)."""
    rows = {r["curve"]: r for _, r in curves_df.iterrows()}
    out, seen = [], set()

    def visit(name, path=()):
        if name in seen:
            return
        if name in path:
            raise ValueError(f"curve dependency cycle: {' -> '.join(path + (name,))}")
        if name not in rows:
            raise ValueError(f"unknown curve {name!r} referenced by {path[-1] if path else '?'}")
        for p in curve_parents(rows[name]):
            visit(p, path + (name,))
        seen.add(name); out.append(name)

    for n in rows:
        visit(n)
    return out


def make_calendars(md, extra_ccys=()):
    ccys = set(md.curves["currency"]) | set(extra_ccys)
    out = {}
    for ccy in sorted(ccys):
        hol = md.holidays.loc[md.holidays["currency"] == ccy, "date"]
        out[ccy] = Calendar(ccy, BASE_FOR_CCY.get(ccy, "USGovBond"), list(hol))
    return out


# --------------------------------------------------------------------------------------
# Curves
# --------------------------------------------------------------------------------------
def build_market(md, trade_ccys=()):
    E = md.valuation_date
    mkt = Market(E, make_calendars(md, trade_ccys), {})
    mkt.fixings = getattr(md, "fixings", {}) or {}        # used by build_trades for running trades
    cdefs = {r["curve"]: r for _, r in md.curves.iterrows()}
    for name in build_order(md.curves):
        _build_curve(mkt, cdefs[name], md.quotes[md.quotes["curve"] == name])
    return mkt


def _build_curve(mkt, c, quotes):
    name, curr, dc = c["curve"], c["currency"], c["day_count"]
    cal = mkt.calendars[curr]
    ref = cal.adjust(mkt.eval_date, "F")          # settlementDays = 0
    cd = CurveDef(name, name, curr, dc, c["curve_type"], curve_parents(c), cal, ref)
    E = mkt.eval_date
    helpers = []
    if quotes.empty:
        raise ValueError(f"{name}: no quotes")
    for _, r in quotes.iterrows():
        sd = int(r["settle_days"])
        n, unit = parse_tenor(r["tenor"], sd)
        y = float(r["rate"])
        if (r["rate_form"] or "Annual") == "SemiAnnual":
            y = (1 + y / 2) ** 2 - 1
        ac, freq = r["instrument"], r["coupon_frequency"]
        key = (name, pillar_label(n, unit, sd))
        refd = cal.adjust(E, "F")

        if ac == "Deposit":
            rdc = r["day_count"] or dc
            earliest = cal.advance(refd, sd, "D")
            fixing = cal.advance(earliest, -sd, "D")
            vd = cal.advance(fixing, sd, "D")
            md_ = cal.advance(vd, n, unit, "MF", False)
            tau = year_fraction(rdc, vd, md_)
            pillar = cal.advance(earliest, n, unit, "MF", False)

            def build(g, vd=vd, md_=md_, tau=tau):
                cd.terms.add(g, 1 / tau, [(name, vd, 1), (name, md_, -1)], NUM)
                cd.terms.add(g, -1 / tau, [], NUM)
                cd.terms.add(g, 1.0, [], DEN)

        elif ac == "OIS":
            pm = period_months(n, unit)
            tenor_gt_1y = pm is not None and pm > 12
            pf = FREQ_PERIOD[freq] if tenor_gt_1y else None
            start = cal.adjust(cal.advance(refd, sd, "D"), "F")
            if cal.is_end_of_month(start):
                raise ValueError(f"{key}: end-of-month OIS start not supported")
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
            if c["curve_type"] != "MultiCurve":
                raise ValueError(f"{key}: IRS quotes need a MultiCurve curve")
            disc = c["discount_curve"]
            fix_days = 2
            start = cal.adjust(cal.advance(refd, fix_days, "D"), "F")
            end = add_period(start, n, unit)
            fx = schedule(start, end, FREQ_PERIOD[freq], cal, "MF", "MF", "B")
            fl = schedule(start, end, FREQ_PERIOD[freq], cal, "MF", "MF", "B")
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
            if c["curve_type"] != "CrossCurrency" or (c["quote_type"] or "Fixed") != "Fixed":
                raise ValueError(f"{key}: CCS quotes need a CrossCurrency curve with quote_type Fixed")
            base = c["base_curve"]
            earliest = cal.advance(refd, sd, "D", "MF")
            maturity = add_period(earliest, n, unit)
            sch = schedule(earliest, maturity, FREQ_PERIOD[freq], cal, "MF", "MF", "B")
            per = list(zip(sch[:-1], sch[1:]))
            pays = [cal.adjust(e, "F") for _, e in per]
            init, final = sch[0], sch[-1]
            pillar = final

            def build(g, per=per, pays=pays, init=init, final=final, base=base):
                cd.terms.add(g, 1.0, [(name, init, 1)], NUM)
                cd.terms.add(g, -1.0, [(name, final, 1)], NUM)
                for (s, e), p in zip(per, pays):
                    cd.terms.add(g, 1.0, [(base, s, 1), (base, e, -1), (base, p, 1)], NUM)
                    cd.terms.add(g, -1.0, [(base, p, 1)], NUM)
                    cd.terms.add(g, year_fraction(dc, s, e), [(name, p, 1)], DEN)
                cd.terms.add(g, -1.0, [(base, init, 1)], NUM)
                cd.terms.add(g, 1.0, [(base, final, 1)], NUM)
        else:
            raise ValueError(f"{name}: unknown instrument {ac!r}")

        cd.keys.append(key); cd.quotes.append(y)
        helpers.append((pillar, len(cd.keys) - 1, build))

    helpers.sort(key=lambda x: x[0])
    dates = [p for p, _, _ in helpers]
    if len(set(dates)) != len(dates):
        raise ValueError(f"{name}: two quotes end on the same date")
    for g, (p, idx, build) in enumerate(helpers):
        build(g)
        cd.pillar_dates.append(p); cd.order.append(idx)
    mkt.curves[name] = cd


# --------------------------------------------------------------------------------------
# Trades
# --------------------------------------------------------------------------------------
class MissingFixings(ValueError):
    """Raised with every missing (index, date) for one leg, so the user can fix them at once."""


class _Fixer:
    """Past fixings for one float leg. Collects ALL missing dates before raising."""

    def __init__(self, fixings, index, cal, dc, trade_id, side):
        self.series = fixings.get(index) if index else None
        self.index, self.cal, self.dc, self.where = index, cal, dc, f"{trade_id} {side} leg"

    def _need(self, dates):
        if self.series is None:
            raise MissingFixings(f"{self.where}: the trade is running, so fixings.csv needs "
                                 f"index '{self.index}' (none found)")
        miss = [d for d in dates if d not in self.series]
        if miss:
            shown = ", ".join(d.isoformat() for d in miss[:5]) + (" ..." if len(miss) > 5 else "")
            raise MissingFixings(f"{self.where}: fixings.csv is missing {len(miss)} '{self.index}' "
                                 f"fixing(s): {shown}")

    def rate(self, d):
        self._need([d])
        return self.series[d]

    def compound(self, s, upto):
        """prod(1 + r_d * yf(d, next)) over business days d in [s, upto)."""
        days, d = [], s
        while d < upto:
            days.append(d)
            d = self.cal.advance(d, 1, "D")
        self._need(days)
        A = 1.0
        for i, d in enumerate(days):
            nxt = days[i + 1] if i + 1 < len(days) else upto
            A *= 1 + self.series[d] * year_fraction(self.dc, d, nxt)
        return A


def _leg_terms(mkt, row, side, product, terms, group, cfs):
    g = lambda f: row[f"{side}_{f}"]
    ccy = g("currency"); cal = mkt.calendars[ccy]
    N = float(g("notional")); dc = g("day_count")
    sch = schedule(row["start_date"], row["maturity_date"], FREQ_PERIOD[g("frequency")],
                   cal, "MF", "MF", "F")
    val = g("discount_curve"); E = mkt.eval_date
    proj = None
    live = lambda p: p > E                        # flows on/before the valuation date excluded
    if g("rate_type") == "Fixed":
        k = float(g("fixed_rate"))
        for s, e in zip(sch[:-1], sch[1:]):
            p = cal.adjust(e, "F")
            amt = N * k * year_fraction(dc, s, e)
            cfs.append((side, "fixed", p, amt, dict(s=s, e=e)))
            if live(p):
                terms.add(group, amt, [(val, p, 1)])
    else:
        proj = g("forecast_curve"); spread = float(g("spread"))
        fixer = _Fixer(getattr(mkt, "fixings", {}), g("index"), cal, dc, row["trade_id"], side)
        if product == "OIS":
            for s, e in zip(sch[:-1], sch[1:]):
                p = cal.adjust(e, "MF")
                if s < E:                                  # running coupon (or already paid)
                    if not live(p):
                        continue                           # paid: no fixings needed
                    tau = year_fraction(dc, s, e)
                    sp = N * spread * tau
                    if e <= E:                             # fully fixed, paid after E
                        A = fixer.compound(s, e)
                        amt = N * (A - 1) + sp
                        cfs.append((side, "overnight-fixed", p, amt, dict(s=s, e=e)))
                        terms.add(group, amt, [(val, p, 1)])
                    else:                                  # in progress: past part known
                        A = fixer.compound(s, E)
                        cfs.append((side, "overnight-running", p, None, dict(s=s, e=e, N=N, proj=proj,
                                                                            past_factor=A, spread_amt=sp)))
                        terms.add(group, N * A, [(proj, E, 1), (proj, e, -1), (val, p, 1)])
                        terms.add(group, -N + sp, [(val, p, 1)])
                    continue
                cfs.append((side, "overnight", p, None, dict(s=s, e=e, N=N, proj=proj,
                                                            spread_amt=N * spread * year_fraction(dc, s, e))))
                if live(p):
                    terms.add(group, N, [(proj, s, 1), (proj, e, -1), (val, p, 1)])
                    terms.add(group, -N + N * spread * year_fraction(dc, s, e), [(val, p, 1)])
        else:
            fix_days = 2
            for s, e in zip(sch[:-1], sch[1:]):
                fd = cal.advance(s, -fix_days, "D")
                if fd < E:                                 # rate already fixed
                    p = cal.adjust(e, "F")
                    if not live(p):
                        continue                           # paid: no fixing needed
                    tau = year_fraction(dc, s, e)
                    amt = N * (fixer.rate(fd) + spread) * tau
                    cfs.append((side, "ibor-fixed", p, amt, dict(s=s, e=e, fd=fd)))
                    terms.add(group, amt, [(val, p, 1)])
                    continue
                fv = cal.advance(fd, fix_days, "D")
                fe = cal.advance(cal.advance(e, -fix_days, "D"), fix_days, "D")
                fe = max(fe, fv + timedelta(days=1))
                p = cal.adjust(e, "F")
                tau = year_fraction(dc, s, e)
                a = N * tau / year_fraction(dc, fv, fe)
                cfs.append((side, "ibor", p, None, dict(s=s, e=e, fd=fd, fv=fv, fe=fe, a=a, proj=proj,
                                                       spread_amt=N * spread * tau)))
                if live(p):
                    terms.add(group, a, [(proj, fv, 1), (proj, fe, -1), (val, p, 1)])
                    terms.add(group, -a + N * spread * tau, [(val, p, 1)])
    if (g("principal_exchange") or "No") == "Yes":
        for d, amt in ((sch[0], -N), (sch[-1], N)):
            cfs.append((side, "principal", d, amt, dict()))
            if live(d):
                terms.add(group, amt, [(val, d, 1)])
    return val, proj


def build_trades(mkt, trades_df, ids=None):
    """Returns (list of TradeDef, Terms); Terms group 2i = receive leg, 2i+1 = pay leg."""
    terms, out = Terms(), []
    for _, row in trades_df.iterrows():
        tid = row["trade_id"]
        if ids is not None and tid not in ids:
            continue
        i = len(out); cfs = []
        rv, rp = _leg_terms(mkt, row, "rec", row["product"], terms, 2 * i, cfs)
        pv, pp = _leg_terms(mkt, row, "pay", row["product"], terms, 2 * i + 1, cfs)
        out.append(TradeDef(tid, row["rec_currency"], row["pay_currency"], float(row["fx_spot"]),
                            (rv, rp), (pv, pp), cfs))
    return out, terms
