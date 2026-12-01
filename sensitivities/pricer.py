"""
pricer.py - one consistent QuantLib pricing path for every trade in the Swaps sheet.

Leg construction is copied from the `enable_swap_val` block of ValuationModel-SEP-01.py
(same schedules, indices, fixings, leg types, notional exchanges). Valuation is unified:

  * each leg is wrapped in a single-leg ql.Swap and valued by a DiscountingSwapEngine on
    that leg's own ValCurve (RLValCurve / PLValCurve). This is the QuantLib-engine
    equivalent of the original hand-sum  sum(cf.amount * DF(cf.date)) for cf.date > eval,
    and it works unchanged for the cross-currency trade (OFS8), where a two-leg ql.Swap
    can't be used because the legs are discounted on different curves / in different ccys.
  * Sign convention: NPV = PV(receive leg) - PV(pay leg), from the holder's point of view.
    (The original ql.Swap(r_leg, p_leg) *pays* its first leg, so its SNPV = -this NPV.)
  * Cross-currency: NPV is expressed in the receive-leg currency:
        NPV = PV_R - PV_P / SpotRate
    [ASSUMPTION] SpotRate = units of PL ccy per 1 unit of RL ccy. Every trade in the
    workbook has SpotRate = 1, so this choice has no numerical effect today.
    Leg PVs in their own currencies are also returned so per-currency risk can be reported.

Behaviours of the original that are reproduced on purpose (flagged in STEP0/STEP1 notes):
  * notional exchanges are always added, even when PrincExch = "No"
    (switch: include_principal=False);
  * a floating leg on a non-OIS trade uses an IborIndex with tenor = leg frequency, even
    for SOFR on the CCS (OFS8 receives "SOFR 6M" projected off SOFR-ON-MKT, not a
    compounded overnight leg);
  * OIS receive float legs use telescopicValueDates=True, pay float legs False.
"""
from dataclasses import dataclass

from curve_builder import (IBOR2DFIX, ON0DFIX, add_fixings, map_curr, map_dc, map_freq,
                           to_qldate)


@dataclass
class Trade:
    id: str
    type: str
    r_ccy: str
    p_ccy: str
    spot: float
    r_leg: tuple
    p_leg: tuple
    r_inst: object      # single-leg ql.Swap, engine on RLValCurve
    p_inst: object      # single-leg ql.Swap, engine on PLValCurve
    r_curves: tuple     # (val curve, proj curve or None)
    p_curves: tuple
    skipped_fixings: int = 0

    def pv_r(self):
        return self.r_inst.NPV()

    def pv_p(self):
        return self.p_inst.NPV()

    def npv(self):
        """NPV in receive-leg currency = PV_R - PV_P / spot."""
        return self.r_inst.NPV() - self.p_inst.NPV() / self.spot


def _schedule(ql, start, end, freq, cal):
    return ql.Schedule(start, end, ql.Period(freq), cal, ql.ModifiedFollowing,
                       ql.ModifiedFollowing, ql.DateGeneration.Forward, False)


def _build_leg(ql, mkt, row, side, swap_type, include_principal):
    """side = 'RL' or 'PL'. Returns (leg, val_curve, proj_curve or None, skipped_fixings)."""
    g = lambda c: row[side + c]
    ccy = g("Curr")
    cal = mkt.calendars[ccy]
    notional = float(g("Notional"))
    freq = map_freq(ql, g("IntFreq"))
    dc = map_dc(ql, g("RateDC"))
    sched = _schedule(ql, to_qldate(ql, row["ValueDate"]), to_qldate(ql, row["MaturityDate"]), freq, cal)
    proj, skipped = None, 0

    if g("RateType") == "Fixed":
        body = ql.FixedRateLeg(sched, dc, [notional], [float(g("RateValue"))])
    else:
        proj = g("ProjCurve")
        bench = g("Benchmark")
        if swap_type == "OIS":
            idx = ql.OvernightIndex(bench, ON0DFIX, map_curr(ql, ccy), cal, dc, mkt.handles[proj])
            skipped = add_fixings(ql, bench, mkt.histrates, idx, mkt.eval_date)
            telescopic = (side == "RL")  # original: True on receive leg, False on pay leg
            body = ql.OvernightLeg([notional], sched, idx, dc, ql.ModifiedFollowing, [1],
                                   [float(g("BenSpread"))], telescopic)
        else:
            idx = ql.IborIndex(bench, ql.Period(freq), IBOR2DFIX, map_curr(ql, ccy), cal,
                               ql.ModifiedFollowing, False, dc, mkt.handles[proj])
            skipped = add_fixings(ql, bench, mkt.histrates, idx, mkt.eval_date)
            body = ql.IborLeg([notional], sched, idx, dc, ql.ModifiedFollowing, gearings=[1],
                              spreads=[float(g("BenSpread"))], caps=[], floors=[])

    if include_principal:
        leg = ((ql.SimpleCashFlow(-notional, sched[0]),) + tuple(body)
               + (ql.SimpleCashFlow(notional, sched[-1]),))
    else:
        leg = tuple(body)
    return leg, g("ValCurve"), proj, skipped


def build_trades(inputs, mkt, ids=None, include_principal=True):
    """Build Trade objects for all swaps (or the given IDs) on the curves in `mkt`."""
    ql = mkt.ql
    trades = {}
    for _, row in inputs["swaps"].iterrows():
        tid = row["ID"]
        if ids is not None and tid not in ids:
            continue
        r_leg, r_val, r_proj, s1 = _build_leg(ql, mkt, row, "RL", row["Type"], include_principal)
        p_leg, p_val, p_proj, s2 = _build_leg(ql, mkt, row, "PL", row["Type"], include_principal)
        insts = []
        for leg, val in ((r_leg, r_val), (p_leg, p_val)):
            inst = ql.Swap([leg], [False])          # single leg, received (+PV)
            inst.setPricingEngine(ql.DiscountingSwapEngine(mkt.handles[val]))
            insts.append(inst)
        trades[tid] = Trade(tid, row["Type"], row["RLCurr"], row["PLCurr"], float(row["SpotRate"]),
                            r_leg, p_leg, insts[0], insts[1], (r_val, r_proj), (p_val, p_proj), s1 + s2)
    return trades


def principal_pv(mkt, trade, side):
    """PV of the notional-exchange flows of one leg (first and last flows) on its val curve."""
    leg = trade.r_leg if side == "RL" else trade.p_leg
    h = mkt.handles[(trade.r_curves if side == "RL" else trade.p_curves)[0]]
    return sum(cf.amount() * h.discount(cf.date()) for cf in (leg[0], leg[-1]) if cf.date() > mkt.eval_date)


def price_all(trades):
    """{trade_id: NPV in receive-leg ccy}."""
    return {tid: t.npv() for tid, t in trades.items()}
