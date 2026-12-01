"""
curve_builder.py - rebuild the 6 bootstrapped curves of ValuationModel-SEP-01.py, keeping
every market quote alive in a registry so it can be bumped (Step 2) or made an AAD input
(Step 3).

Faithful to the original `enable_mktc_gen` block: same helpers, same conventions, same
calendars, same curve dependencies (terms_dict). Differences are deliberate and marked:
  * every SimpleQuote is stored in Market.quotes[(curve_name, pillar_label)]
    (the original created them inline and discarded them);
  * the QuantLib module is a parameter (`ql`), so the same code can run on plain
    QuantLib or on QuantLib-Risks (XAD-enabled, imported as QuantLib_Risks);
  * the demo_support mapping helpers are re-implemented here against that `ql` module
    (demo_support imports plain QuantLib, whose objects can't be mixed with QuantLib-Risks);
  * curve export to Excel (extract_yield_curves_to_xls) is skipped - not needed for risk.

Quote semantics: the registry holds the value actually fed to the helper. All quotes in
the workbook have YieldForm "Ann", so this equals the MktYield column. [ASSUMPTION] If a
row were "S/A", the registry would hold the converted annual rate and DV01 would be per
1bp of that converted rate (same as the original's conversion).
"""
from dataclasses import dataclass, field

import pandas as pd

ON0DFIX = 0    # demo_config.on0dfix
IBOR2DFIX = 2  # demo_config.ibor2dfix


# --------------------------------------------------------------------------------------
# Mapping helpers (same logic as demo_support, parameterised on the ql module)
# --------------------------------------------------------------------------------------
def map_curr(ql, curr):
    return {"USD": ql.USDCurrency, "GBP": ql.GBPCurrency, "EUR": ql.EURCurrency,
            "JPY": ql.JPYCurrency, "CHF": ql.CHFCurrency, "INR": ql.INRCurrency,
            "IDR": ql.IDRCurrency}.get(curr, ql.USDCurrency)()


def map_hols(ql, curr):
    if curr == "GBP":
        return ql.UnitedKingdom()
    if curr == "EUR":
        return ql.TARGET()
    if curr == "JPY":
        return ql.Japan()
    if curr == "CHF":
        return ql.Switzerland()
    if curr == "INR":
        return ql.WeekendsOnly()          # as in demo_support: India() commented out
    return ql.UnitedStates(ql.UnitedStates.GovernmentBond)


def map_dc(ql, dc):
    if dc == "Act/365":
        return ql.Actual365Fixed()
    if dc == "Act/Act":
        return ql.ActualActual(ql.ActualActual.ISDA)  # demo_support: ql.ActualActual() (old default = ISDA)
    if dc == "30/360":
        return ql.Thirty360(ql.Thirty360.BondBasis)
    return ql.Actual360()


def map_freq(ql, f):
    return {"Annual": ql.Annual, "SemiAnnual": ql.Semiannual, "Semiannual": ql.Semiannual,
            "Quarterly": ql.Quarterly, "Monthly": ql.Monthly, "Weekly": ql.Weekly}.get(f, ql.Once)


def map_tenor_unit(ql, t):
    return {"D": ql.Days, "M": ql.Months, "W": ql.Weeks, "Y": ql.Years}.get(t, ql.Years)


def to_qldate(ql, x):
    return ql.Date(x.day, x.month, x.year)


def add_holidays(ql, cal, series):
    for x in series:
        if not pd.isna(x):
            cal.addHoliday(to_qldate(ql, x))
    return cal


def add_fixings(ql, benchmark, histrates, index, eval_date):
    """Same as demo_support.fix_histrates_to_benchmark, minus the prints. Returns #skipped."""
    cal = index.fixingCalendar()
    df = histrates[["Date" + benchmark, benchmark]].dropna()
    skipped = 0
    for d, v in zip(df["Date" + benchmark], df[benchmark]):
        qd = to_qldate(ql, d)
        if qd < eval_date:
            if cal.isBusinessDay(qd):
                index.addFixing(qd, float(v) / 100.0, True)
            else:
                skipped += 1
    return skipped


# --------------------------------------------------------------------------------------
# Market container
# --------------------------------------------------------------------------------------
@dataclass
class CurveSpec:
    name: str
    sheet: str
    curr: str
    curve_type: str              # SingleCurve | MultiCurve | CrossCurrency
    depends_on: list             # parent curve names (discount / base / quote curve)
    pillars: list                # pillar labels in sheet order


@dataclass
class Market:
    ql: object
    eval_date: object
    calendars: dict = field(default_factory=dict)   # holcal_dict  (by currency)
    curves: dict = field(default_factory=dict)      # mc_dict      (by curve name)
    handles: dict = field(default_factory=dict)     # terms_dict   (by curve name)
    quotes: dict = field(default_factory=dict)      # (curve, pillar) -> SimpleQuote
    specs: dict = field(default_factory=dict)       # curve name -> CurveSpec
    histrates: object = None
    control: object = None

    def quote_keys(self, curves=None):
        """Registry keys in build order, optionally restricted to some curves."""
        return [k for k in self.quotes if curves is None or k[0] in curves]

    def get_value(self, key):
        return self.quotes[key].value()

    def set_value(self, key, v):
        self.quotes[key].setValue(v)


def pillar_label(amt, unit, sett_days):
    """'3M', '2Y', ... ; 1-day deposits are labelled by spot lag (ON/TN/SN) because
    MKTC5 has both an O/N (sett 0) and a T/N (sett 1) 1D deposit."""
    if int(amt) == 1 and unit == "D":
        return {0: "ON", 1: "TN", 2: "SN"}.get(int(sett_days), f"1D+{int(sett_days)}")
    return f"{int(amt)}{unit}"


def curve_header(df):
    """Header block (Values / Values2 columns) of a curve sheet."""
    v, v2 = df["Values"], df["Values2"]
    return dict(curr=v.iloc[1], name=v.iloc[2], interp=v.iloc[3], dc=v.iloc[4],
                tenor=v.iloc[6], disc=v.iloc[7], curve_type=v2.iloc[0], basecurr=v2.iloc[1],
                base=v2.iloc[2], quote_type=v2.iloc[3], quote_curve=v2.iloc[4])


def curve_parents(h):
    """Curve-name dependencies actually used by the helpers (mirrors terms_dict usage)."""
    if h["curve_type"] == "MultiCurve":
        return [h["disc"]]
    if h["curve_type"] == "CrossCurrency":
        # QuoteType "Fixed" -> quote leg uses FIXZ_BMARK (zero curve), so QuoteCurve is NOT used.
        return [h["base"]] if h["quote_type"] == "Fixed" else [h["base"], h["quote_curve"]]
    return []


def required_sheets(inputs, wanted):
    """Sheets needed to build curve names `wanted`, incl. parents, in original order."""
    headers = {s: curve_header(df) for s, df in inputs["curves"].items()}
    by_name = {h["name"]: s for s, h in headers.items()}
    need, stack = set(), list(wanted)
    while stack:
        n = stack.pop()
        if n not in need:
            need.add(n)
            stack.extend(curve_parents(headers[by_name[n]]))
    return [s for s in inputs["curves"] if headers[s]["name"] in need]


# --------------------------------------------------------------------------------------
# Curve build
# --------------------------------------------------------------------------------------
BOOTSTRAP_ACCURACY = None   # module-level switch; None = QuantLib default (as original)


def build_market(inputs, ql, curves=None, make_quote=None):
    """
    Build curves (all, or `curves` + their parents) exactly as the original script does.

    make_quote(key, value) -> SimpleQuote lets the AAD step create quotes holding XAD
    Reals registered as tape inputs (key = (curve, pillar)); default ql.SimpleQuote(float).
    """
    make_quote = make_quote or (lambda key, v: ql.SimpleQuote(v))
    control = inputs["control"]
    eval_date = to_qldate(ql, control["Values"].iloc[0])
    ql.Settings.instance().evaluationDate = eval_date
    mkt = Market(ql=ql, eval_date=eval_date, histrates=inputs["histrates"], control=control)

    sheets = list(inputs["curves"]) if curves is None else required_sheets(inputs, curves)
    for sheet in sheets:
        _build_one(mkt, inputs, sheet, make_quote)
    return mkt


def _build_one(mkt, inputs, sheet, make_quote):
    ql = mkt.ql
    df = inputs["curves"][sheet]
    h = curve_header(df)
    curr, name = h["curr"], h["name"]

    ccy = map_curr(ql, curr)
    cal = add_holidays(ql, map_hols(ql, curr), inputs["holcals"][control_hols(mkt.control, curr)])
    mkt.calendars[curr] = cal
    dc = map_dc(ql, h["dc"])

    # Indices used by the helpers - identical to the original (no forecasting handle on
    # BMARK/TBMARK*: the bootstrap links helpers to the curve being built).
    BMARK = ql.OvernightIndex(name, ON0DFIX, ccy, cal, dc)
    TB = {f: ql.IborIndex(name, ql.Period(p), IBOR2DFIX, ccy, cal, ql.ModifiedFollowing, False, dc)
          for f, p in [("Annual", "12M"), ("Semiannual", "6M"), ("Quarterly", "3M"), ("Monthly", "1M")]}
    sett = cal.advance(mkt.eval_date, ql.Period(0, ql.Days), ql.Following)
    zero_h = ql.YieldTermStructureHandle(ql.FlatForward(sett, 0.0, dc))
    FIXZ_BMARK = ql.OvernightIndex("FIXZ_BMARK", ON0DFIX, ccy, cal, dc, zero_h)

    base_index = quote_index = None
    if h["curve_type"] == "CrossCurrency":
        bh = mkt.handles[h["base"]]
        base_index = ql.OvernightIndex(h["base"], ON0DFIX, map_curr(ql, h["basecurr"]),
                                       mkt.calendars[h["basecurr"]], bh.dayCounter(), bh)
        if h["quote_type"] != "Fixed":
            qh = mkt.handles[h["quote_curve"]]
            quote_index = ql.OvernightIndex(h["quote_curve"], ON0DFIX, ccy, cal, qh.dayCounter(), qh)
    is_base_coll = True                       # original: isBaseLegInCollCurr
    is_basis_on_base = h["basecurr"] != "USD"  # original: isBasisOnBaseLeg

    helpers, pillars = [], []
    for _, r in df.iterrows():
        if pd.isna(r["AssetClass"]):
            continue
        tenor = ql.Period(int(r["Amt"]), map_tenor_unit(ql, str(r["Tenor"])))
        sdays = int(r["SettDays"])
        y = float(r["MktYield"])
        if r["YieldForm"] == "S/A":
            y = (1 + y / 2) ** 2 - 1
        ac, freq = r["AssetClass"], r["CouponFreq"]
        label = pillar_label(r["Amt"], r["Tenor"], sdays)
        key = (name, label)
        assert key not in mkt.quotes, f"duplicate pillar {key}"
        if ac == "IRS" and freq not in TB:
            print(f"[{name}] {label}: IRS freq {freq} not supported - skipped (as original)")
            continue
        q = make_quote(key, y)
        qh = ql.QuoteHandle(q)
        row_dc = map_dc(ql, r["DayCount"])

        if ac in ("Deposit", "Tbill"):
            hlp = ql.DepositRateHelper(qh, tenor, sdays, cal, ql.ModifiedFollowing, False, row_dc)
        elif ac == "OIS":
            pf = map_freq(ql, freq) if tenor > ql.Period("1Y") else ql.Once
            hlp = ql.OISRateHelper(sdays, tenor, qh, BMARK, paymentFrequency=pf)
        elif ac == "IRS":
            if h["curve_type"] == "MultiCurve":
                hlp = ql.SwapRateHelper(qh, tenor, cal, map_freq(ql, freq), ql.ModifiedFollowing, dc,
                                        TB[freq], ql.QuoteHandle(), ql.Period(0, ql.Days),
                                        mkt.handles[h["disc"]])
            else:
                hlp = ql.SwapRateHelper(qh, tenor, cal, map_freq(ql, freq), ql.ModifiedFollowing, dc, TB[freq])
        elif ac == "CCS":
            other = FIXZ_BMARK if h["quote_type"] == "Fixed" else quote_index
            hlp = ql.ConstNotionalCrossCurrencyBasisSwapRateHelper(
                qh, tenor, sdays, cal, ql.ModifiedFollowing, False, base_index, other,
                mkt.handles[h["base"]], is_base_coll, is_basis_on_base,
                paymentFrequency=map_freq(ql, freq))
        else:
            # Bond helper exists in the original but no curve sheet uses it. [ASSUMPTION] not ported.
            raise NotImplementedError(f"{name}: asset class {ac} not ported")
        helpers.append(hlp)
        mkt.quotes[key] = q
        pillars.append(label)

    ctor = {"Linear": ql.PiecewiseLinearZero, "LogLinearDiscount": ql.PiecewiseLogLinearDiscount,
            "LogCubicDiscount": ql.PiecewiseLogCubicDiscount, "LogCubicZero": ql.PiecewiseCubicZero,
            "LinearForward": ql.PiecewiseLinearForward,
            "SplineCubicDiscount": ql.PiecewiseSplineCubicDiscount}.get(h["interp"], ql.PiecewiseLinearZero)
    # BOOTSTRAP_ACCURACY = None keeps QuantLib's default solver tolerance (1e-12), i.e. the
    # original script's behaviour. Step 4 sets it tighter to study the AAD residual.
    if BOOTSTRAP_ACCURACY is None:
        crv = ctor(0, cal, helpers, dc)
    else:
        crv = ctor(0, cal, helpers, dc, ql.IterativeBootstrap(BOOTSTRAP_ACCURACY))
    crv.enableExtrapolation()
    mkt.curves[name] = crv
    mkt.handles[name] = ql.YieldTermStructureHandle(crv)
    mkt.specs[name] = CurveSpec(name, sheet, curr, h["curve_type"], curve_parents(h), pillars)


def control_hols(control, curr):
    """Holiday column for a currency: Control sheet, currency column, row 3 (as original)."""
    return control[curr].iloc[3]
