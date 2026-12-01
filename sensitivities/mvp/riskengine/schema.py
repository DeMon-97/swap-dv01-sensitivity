"""
schema.py - the CSV formats the MVP accepts, in one place.

Four user-facing files (plus fixings.csv for running trades, added in step 2):

  curves.csv    one row per curve: how it is built (conventions, parent curves)
  quotes.csv    one row per market quote: the inputs DV01 is reported against
  holidays.csv  optional extra holidays per currency, on top of the built-in rules
  trades.csv    one row per swap, receive-leg and pay-leg columns side by side

Rates are decimals (3.5% = 0.035). Dates are ISO (YYYY-MM-DD).
Allowed values below mirror exactly what the engine implements; anything else is
rejected by validation (step 3) rather than silently mis-priced.
"""

# --------------------------------------------------------------------------------------
# curves.csv
# --------------------------------------------------------------------------------------
CURVE_COLUMNS = [
    "curve",            # unique curve name, e.g. SOFR-ON
    "currency",         # ISO code; also selects the holiday calendar
    "curve_type",       # SingleCurve | MultiCurve | CrossCurrency
    "day_count",        # Act/360 | Act/365 | Act/Act | 30/360  (curve time + OIS/CCS accruals)
    "discount_curve",   # MultiCurve only: curve used to discount the IRS quotes
    "base_curve",       # CrossCurrency only: the USD (or other) curve the basis is quoted against
    "quote_type",       # CrossCurrency only: Fixed (the only style implemented)
    "interpolation",    # Linear (linear zero rates; the only one implemented)
]
CURVE_TYPES = ("SingleCurve", "MultiCurve", "CrossCurrency")

# --------------------------------------------------------------------------------------
# quotes.csv
# --------------------------------------------------------------------------------------
QUOTE_COLUMNS = [
    "valuation_date",   # same date on every row
    "curve",            # must exist in curves.csv
    "instrument",       # Deposit | OIS | IRS | CCS
    "tenor",            # ON | TN | SN | <n>D | <n>W | <n>M | <n>Y
    "settle_days",      # business days from valuation date to start (ON=0, TN=1, spot=2)
    "rate",             # decimal
    "rate_form",        # Annual | SemiAnnual  (SemiAnnual quotes are converted to annual)
    "coupon_frequency", # OIS/IRS/CCS: Annual | SemiAnnual | Quarterly | Monthly; blank for Deposit
    "day_count",        # Deposit accrual basis; ignored for swaps (curve day_count used)
]
INSTRUMENTS = ("Deposit", "OIS", "IRS", "CCS")
SPECIAL_TENORS = {"ON": (1, "D", 0), "TN": (1, "D", 1), "SN": (1, "D", 2)}

# --------------------------------------------------------------------------------------
# holidays.csv (optional)
# --------------------------------------------------------------------------------------
HOLIDAY_COLUMNS = ["currency", "date"]
# Built-in weekend/holiday rule per currency; any other currency -> USGovBond (as v1).
# [ASSUMPTION] Users add local holidays (e.g. INR) through holidays.csv.

# --------------------------------------------------------------------------------------
# fixings.csv (needed only for running trades: float coupons that fixed before the
# valuation date). One row per published index value.
# --------------------------------------------------------------------------------------
FIXING_COLUMNS = [
    "index",            # matches rec_index / pay_index in trades.csv, e.g. SOFR, ESTR, MIBOR
    "date",             # fixing date
    "rate",             # decimal (5.31% = 0.0531)
]

# --------------------------------------------------------------------------------------
# trades.csv
# --------------------------------------------------------------------------------------
LEG_FIELDS = [
    "currency",
    "notional",
    "rate_type",            # Fixed | Float
    "fixed_rate",           # Fixed legs (decimal)
    "index",                # Float legs: fixing index name, e.g. SOFR, ESTR, MIBOR (used by fixings.csv)
    "spread",               # Float legs: decimal spread over the index
    "frequency",            # Annual | SemiAnnual | Quarterly | Monthly
    "day_count",
    "discount_curve",
    "forecast_curve",       # Float legs
    "principal_exchange",   # Yes | No
]
TRADE_COLUMNS = (["trade_id", "product", "start_date", "maturity_date", "fx_spot"]
                 + [f"rec_{f}" for f in LEG_FIELDS] + [f"pay_{f}" for f in LEG_FIELDS])
PRODUCTS = ("OIS", "IRS", "CCS")
# product decides how the Float leg is projected:
#   OIS        compounded overnight rate over each period (forecast curve forwards)
#   IRS, CCS   term-rate (par) coupon fixed 2 business days before each period start
# fx_spot: units of pay currency per 1 unit of receive currency; NPV is reported in the
#   receive currency as PV(receive) - PV(pay) / fx_spot. 1 for single-currency trades.

FREQUENCIES = ("Annual", "SemiAnnual", "Quarterly", "Monthly")
DAY_COUNTS = ("Act/360", "Act/365", "Act/Act", "30/360")
