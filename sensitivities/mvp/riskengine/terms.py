"""
terms.py - data containers shared by the market builder and the engine.
Copied unchanged from v2_jax/market_v2.py (Terms, CurveDef, Market, TradeDef).
"""
from dataclasses import dataclass, field

import numpy as np

from .dates import Calendar, year_fraction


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



@dataclass
class Market:
    eval_date: object
    calendars: dict
    curves: dict                     # name -> CurveDef (build order)

    def quote_keys(self, curves=None):
        return [k for c in self.curves.values() for k in c.keys if curves is None or k[0] in curves]

    def quote_values(self):
        return np.array([v for c in self.curves.values() for v in c.quotes])


@dataclass
class TradeDef:
    id: str
    r_ccy: str
    p_ccy: str
    spot: float
    r_curves: tuple
    p_curves: tuple
    cashflows: list                  # (leg 'RL'/'PL', kind, pay date, fixed amount or None, detail dict)

