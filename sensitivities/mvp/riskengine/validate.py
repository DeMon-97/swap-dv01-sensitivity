"""
validate.py - check uploaded CSV files before they reach the engine.

The parsers in csv_io.py fail loudly on the first thing they cannot read, and market.py raises
on the first business-rule problem. Neither tells an analyst everything that is wrong at once,
in words they can act on. This module does: it reads the raw (all-string) tables and returns a
list of Issue objects, each saying which file, row and column is wrong and how to fix it.

Public API
    validate_book(files)        -> list[Issue]      files: {"curves": df, "quotes": df, ...}
    validate_folder(folder)     -> list[Issue]      convenience: reads the CSVs from disk
    issues_to_frame(issues)     -> pandas.DataFrame for display (errors first)
    has_errors(issues)          -> bool             True if any issue has severity "error"

Severity
    error    the engine would reject the book or price it wrongly - must be fixed
    warning  probably a mistake, or something we cannot fully check - worth a look

Row numbers are 1-based DATA rows (row 1 = the first line after the header), which is what
an analyst sees in Excel minus the header line. [ASSUMPTION] The app labels them that way.

Rules come from schema.py (columns, allowed values) and from what market.py actually accepts.
Where the two differ (e.g. blank quote_type is accepted by market.py), we follow market.py.
"""
from __future__ import annotations

import difflib
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import date, timedelta

import pandas as pd

from .dates import BASE_FOR_CCY, Calendar
from .schema import (CURVE_COLUMNS, CURVE_TYPES, DAY_COUNTS, FIXING_COLUMNS, FREQUENCIES,
                     HOLIDAY_COLUMNS, INSTRUMENTS, LEG_FIELDS, PRODUCTS, QUOTE_COLUMNS,
                     SPECIAL_TENORS, TRADE_COLUMNS)

ERROR, WARNING = "error", "warning"

# File key -> (file name, expected columns, required?)
# [ASSUMPTION] curves, quotes and trades are required; holidays and fixings are optional
#              (fixings become required only when a running float leg needs them).
FILES = {
    "curves":   ("curves.csv",   CURVE_COLUMNS,   True),
    "quotes":   ("quotes.csv",   QUOTE_COLUMNS,   True),
    "holidays": ("holidays.csv", HOLIDAY_COLUMNS, False),
    "fixings":  ("fixings.csv",  FIXING_COLUMNS,  False),
    "trades":   ("trades.csv",   TRADE_COLUMNS,   True),
}

# Allowed values that schema.py documents only in comments (not as tuples).
RATE_FORMS = ("Annual", "SemiAnnual")
RATE_TYPES = ("Fixed", "Float")
YES_NO = ("Yes", "No")
QUOTE_TYPES = ("Fixed",)            # CrossCurrency only; blank = Fixed (market.py default)
INTERPOLATIONS = ("Linear",)        # blank = Linear (market.py never reads the column)
SWAP_INSTRUMENTS = ("OIS", "IRS", "CCS")   # need coupon_frequency

# A rate whose absolute value is above this is probably a percentage (3.5 instead of 0.035).
PERCENT_THRESHOLD = 0.5

TENOR_RE = re.compile(r"(\d+)([DWMY])")
ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
CCY_RE = re.compile(r"[A-Z]{3}")
FREQ_MONTHS = {"Annual": 12, "SemiAnnual": 6, "Quarterly": 3, "Monthly": 1}

TENOR_HELP = "use ON, TN, SN or a number followed by D, W, M or Y (e.g. 6M)"
DATE_HELP = "use the ISO format YYYY-MM-DD (e.g. 2026-11-30)"


# --------------------------------------------------------------------------------------
# Issue and the collector that builds them
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Issue:
    file: str               # e.g. "quotes.csv"
    row: int | None         # 1-based data row, or None for a file-level issue
    column: str | None      # column name, or None
    severity: str           # "error" | "warning"
    message: str            # full sentence, starting with "<file> row <n>:" or "<file>:"


class _Collector:
    """Accumulates issues; prefixes every message with the file (and row) it refers to."""

    def __init__(self):
        self.issues: list[Issue] = []

    def add(self, severity, file, row, column, text):
        where = f"{file} row {row}" if row is not None else file
        self.issues.append(Issue(file, row, column, severity, f"{where}: {text}"))

    def error(self, file, row, column, text):
        self.add(ERROR, file, row, column, text)

    def warn(self, file, row, column, text):
        self.add(WARNING, file, row, column, text)


def _choices(allowed):
    """('A','B','C') -> "A, B or C"."""
    allowed = list(allowed)
    return allowed[0] if len(allowed) == 1 else ", ".join(allowed[:-1]) + " or " + allowed[-1]


# --------------------------------------------------------------------------------------
# Cell parsers: return the parsed value, or None after recording an issue.
# --------------------------------------------------------------------------------------
def _parse_date(c, f, r, col, raw, required=True):
    if raw == "":
        if required:
            c.error(f, r, col, f"{col} is blank - {DATE_HELP}.")
        return None
    if ISO_DATE_RE.fullmatch(raw):
        try:
            return date.fromisoformat(raw)
        except ValueError:
            c.error(f, r, col, f"{col} '{raw}' is not a real calendar date - check the day and month.")
            return None
    c.error(f, r, col, f"{col} '{raw}' is not an ISO date - {DATE_HELP}.")
    return None


def _parse_num(c, f, r, col, raw, required=True, what="a number"):
    if raw == "":
        if required:
            c.error(f, r, col, f"{col} is blank - enter {what}.")
        return None
    try:
        x = float(raw)
    except ValueError:
        hint = ""
        if "%" in raw:
            hint = " Remove the % sign and enter a decimal (3.5% = 0.035)."
        elif "," in raw:
            hint = " Remove the thousands separators (e.g. 1000000, not 1,000,000)."
        c.error(f, r, col, f"{col} '{raw}' is not a number - enter {what}.{hint}")
        return None
    if math.isnan(x) or math.isinf(x):
        c.error(f, r, col, f"{col} '{raw}' is not a finite number - enter {what}.")
        return None
    return x


def _parse_rate(c, f, r, col, raw, required=True):
    """A decimal rate; warns when it looks like a percentage."""
    x = _parse_num(c, f, r, col, raw, required, what="a decimal rate (3.5% = 0.035)")
    if x is not None and abs(x) > PERCENT_THRESHOLD:
        c.warn(f, r, col, f"{col} {raw} looks like a percentage - rates must be decimals "
                          f"(3.5% = 0.035). Check this value.")
    return x


def _parse_enum(c, f, r, col, raw, allowed, required=True, blank_means=None):
    """Exact match against an allowed list (the engine compares strings exactly)."""
    if raw == "":
        if required:
            c.error(f, r, col, f"{col} is blank - use {_choices(allowed)}.")
            return None
        return blank_means
    if raw in allowed:
        return raw
    near = [a for a in allowed if a.lower() == raw.lower().replace(" ", "")]
    if near:
        c.error(f, r, col, f"{col} '{raw}' must be written exactly as '{near[0]}' "
                           f"(spelling and capitals matter).")
    else:
        c.error(f, r, col, f"{col} '{raw}' is not recognised - use {_choices(allowed)}.")
    return None


def _parse_ccy(c, f, r, col, raw):
    """[ASSUMPTION] currencies are 3 upper-case letters (ISO 4217 style), e.g. USD."""
    if raw == "":
        c.error(f, r, col, f"{col} is blank - enter a 3-letter currency code such as USD.")
        return None
    if not CCY_RE.fullmatch(raw):
        c.error(f, r, col, f"{col} '{raw}' is not a 3-letter upper-case currency code "
                           f"(e.g. USD, EUR, INR).")
        return None
    return raw


def parse_tenor(raw):
    """'ON' -> (1,'D',0); '6M' -> (6,'M',None); invalid -> None. Mirrors market.parse_tenor."""
    t = raw.upper()
    if t in SPECIAL_TENORS:
        return SPECIAL_TENORS[t]
    m = TENOR_RE.fullmatch(t)
    if not m or int(m.group(1)) == 0:
        return None
    return int(m.group(1)), m.group(2), None


def _pillar_label(n, unit, sd):
    """Same label market.py uses as the DV01 key (ON/TN/SN for 1-day deposits)."""
    if n == 1 and unit == "D":
        return {0: "ON", 1: "TN", 2: "SN"}.get(sd, f"1D+{sd}")
    return f"{n}{unit}"


def _tenor_length(n, unit):
    """Comparable length, to spot 12M vs 1Y (months) or 7D vs 1W (days)."""
    return {"Y": ("M", 12 * n), "M": ("M", n), "W": ("D", 7 * n), "D": ("D", n)}[unit]


# --------------------------------------------------------------------------------------
# Structure: present, non-empty, the right columns. Returns rows ready for checking.
# --------------------------------------------------------------------------------------
def _structure(c, key, df):
    """Returns a list of (row_number, {column: stripped string}) or None if unusable."""
    fname, expected, required = FILES[key]
    if df is None:
        if required:
            c.error(fname, None, None, f"{fname} is missing - upload it (or pick a demo book).")
        return None
    if len(df.columns) == 0:
        c.error(fname, None, None, "the file is empty - it needs a header line with the columns "
                                   f"{', '.join(expected)}.")
        return None

    cols = [str(x).strip() for x in df.columns]
    missing = [x for x in expected if x not in cols]
    unknown = [x for x in cols if x not in expected]
    for m in missing:
        close = difflib.get_close_matches(m, unknown, n=1, cutoff=0.6)
        hint = f" (found '{close[0]}' - rename it to '{m}')" if close else ""
        c.error(fname, None, m, f"column '{m}' is missing{hint}. Column names must match the "
                                f"template exactly.")
    for u in unknown:
        if not difflib.get_close_matches(u, missing, n=1, cutoff=0.6):
            c.warn(fname, None, u, f"column '{u}' is not part of the format and will be ignored.")
    if missing:
        return None                                   # row checks would only cascade

    df = df.copy()
    df.columns = cols
    df = df.loc[:, ~df.columns.duplicated()]
    if len(df) == 0:
        if required:
            c.error(fname, None, None, "the file has a header but no data rows - add at least one row.")
        return []

    rows = []
    for i, (_, rec) in enumerate(df[expected].iterrows(), start=1):
        vals = {k: ("" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v).strip())
                for k, v in rec.items()}
        if all(v == "" for v in vals.values()):
            c.error(fname, i, None, "the row is blank - delete it.")
            continue
        rows.append((i, vals))
    return rows


# --------------------------------------------------------------------------------------
# curves.csv
# --------------------------------------------------------------------------------------
def _check_curves(c, rows):
    """Row checks + parent references + cycles. Returns {curve name: info dict}."""
    F = "curves.csv"
    curves = {}
    for r, v in rows:
        name = v["curve"]
        if name == "":
            c.error(F, r, "curve", "curve name is blank - give every curve a unique name (e.g. SOFR-ON).")
        elif name in curves:
            c.error(F, r, "curve", f"curve '{name}' is defined twice (first on row "
                                   f"{curves[name]['row']}) - curve names must be unique.")
            name = ""
        ccy = _parse_ccy(c, F, r, "currency", v["currency"])
        ctype = _parse_enum(c, F, r, "curve_type", v["curve_type"], CURVE_TYPES)
        _parse_enum(c, F, r, "day_count", v["day_count"], DAY_COUNTS)
        _parse_enum(c, F, r, "interpolation", v["interpolation"], INTERPOLATIONS,
                    required=False, blank_means="Linear")

        # Which parent column each curve type needs; the others should be blank.
        parent_col = {"MultiCurve": "discount_curve", "CrossCurrency": "base_curve"}.get(ctype)
        for col, needed_by in (("discount_curve", "MultiCurve"), ("base_curve", "CrossCurrency")):
            if ctype == needed_by and v[col] == "":
                c.error(F, r, col, f"{col} is blank - a {needed_by} curve needs the name of its "
                                   f"{'discounting' if col == 'discount_curve' else 'base (e.g. USD)'} "
                                   f"curve here.")
            elif ctype is not None and ctype != needed_by and v[col] != "":
                c.warn(F, r, col, f"{col} '{v[col]}' is ignored for a {ctype} curve - "
                                  f"leave it blank (only {needed_by} curves use it).")
        if ctype == "CrossCurrency":
            _parse_enum(c, F, r, "quote_type", v["quote_type"], QUOTE_TYPES,
                        required=False, blank_means="Fixed")
        elif ctype is not None and v["quote_type"] != "":
            c.warn(F, r, "quote_type", f"quote_type '{v['quote_type']}' is ignored for a {ctype} "
                                       f"curve - leave it blank.")

        if name:
            curves[name] = dict(row=r, currency=ccy, curve_type=ctype,
                                quote_type=v["quote_type"] or "Fixed",
                                parent_col=parent_col,
                                parent=v[parent_col] if parent_col else "")

    # Parent references must exist.
    for name, info in curves.items():
        p, col = info["parent"], info["parent_col"]
        if p and p not in curves:
            c.error(F, info["row"], col, f"{col} '{p}' of curve '{name}' is not defined in "
                                         f"curves.csv - add that curve or correct the name.")
        elif p and p == name:
            c.error(F, info["row"], col, f"curve '{name}' names itself as its {col} - "
                                         f"it must refer to a different curve.")
        elif p and info["curve_type"] == "MultiCurve" and curves[p]["currency"] \
                and info["currency"] and curves[p]["currency"] != info["currency"]:
            c.warn(F, info["row"], col, f"discount_curve '{p}' is in {curves[p]['currency']} but "
                                        f"curve '{name}' is in {info['currency']} - IRS quotes "
                                        f"are normally discounted on a same-currency curve.")

    # Cycles: follow each curve's parent chain (every curve has at most one parent).
    reported = set()
    for start in curves:
        path, cur = [], start
        while cur in curves and cur not in path:
            path.append(cur)
            cur = curves[cur]["parent"]
        if cur in path:                               # walked back onto the path: a loop
            cycle = path[path.index(cur):]
            key = frozenset(cycle)
            if key not in reported and len(cycle) > 1:   # self-reference reported above
                reported.add(key)
                chain = " -> ".join(cycle + [cur])
                first = min(cycle, key=lambda n: curves[n]["row"])
                c.error(F, curves[first]["row"], curves[first]["parent_col"],
                        f"curves depend on each other in a loop ({chain}) - each curve's parent "
                        f"must be built first, so break the loop.")
    return curves


# --------------------------------------------------------------------------------------
# quotes.csv
# --------------------------------------------------------------------------------------
def _check_quotes(c, rows, curves):
    """Row checks, single valuation date, curve references, duplicate tenors.
    Returns the valuation date if it is unambiguous, else None."""
    F = "quotes.csv"
    vdates = defaultdict(list)                      # date -> rows
    seen_label = {}                                 # (curve, label) -> row
    seen_length = {}                                # (curve, length) -> (row, tenor)
    quoted = set()
    for r, v in rows:
        vd = _parse_date(c, F, r, "valuation_date", v["valuation_date"])
        if vd:
            vdates[vd].append(r)

        name = v["curve"]
        cinfo = None
        if name == "":
            c.error(F, r, "curve", "curve is blank - enter the curve this quote builds "
                                   "(a name from curves.csv).")
        elif curves is not None:
            cinfo = curves.get(name)
            if cinfo is None:
                c.error(F, r, "curve", f"curve '{name}' is not defined in curves.csv - add it "
                                       f"there or correct the name.")
            else:
                quoted.add(name)

        inst = _parse_enum(c, F, r, "instrument", v["instrument"], INSTRUMENTS)
        tenor = None
        if v["tenor"] == "":
            c.error(F, r, "tenor", f"tenor is blank - {TENOR_HELP}.")
        else:
            tenor = parse_tenor(v["tenor"])
            if tenor is None:
                c.error(F, r, "tenor", f"tenor '{v['tenor']}' is not recognised - {TENOR_HELP}.")

        sd = None
        x = _parse_num(c, F, r, "settle_days", v["settle_days"],
                       what="a whole number of business days (ON=0, TN=1, spot=2)")
        if x is not None:
            if x != int(x) or x < 0:
                c.error(F, r, "settle_days", f"settle_days '{v['settle_days']}' must be a whole "
                                             f"number of business days, 0 or more (ON=0, TN=1, spot=2).")
            else:
                sd = int(x)

        _parse_rate(c, F, r, "rate", v["rate"])
        _parse_enum(c, F, r, "rate_form", v["rate_form"], RATE_FORMS,
                    required=False, blank_means="Annual")
        if inst in SWAP_INSTRUMENTS:
            _parse_enum(c, F, r, "coupon_frequency", v["coupon_frequency"], FREQUENCIES)
        elif inst == "Deposit" and v["coupon_frequency"] != "":
            c.warn(F, r, "coupon_frequency", "coupon_frequency is ignored for a Deposit - leave it blank.")
        _parse_enum(c, F, r, "day_count", v["day_count"], DAY_COUNTS, required=False)

        # ON/TN/SN imply a settle_days value; a mismatch changes the DV01 bucket label.
        if tenor is not None and tenor[2] is not None and sd is not None and sd != tenor[2]:
            c.warn(F, r, "settle_days", f"tenor {v['tenor'].upper()} normally has settle_days "
                                        f"{tenor[2]}, not {sd} - the quote will be reported as "
                                        f"'{_pillar_label(1, 'D', sd)}'.")

        # Instrument vs curve type (market.py rules).
        if cinfo is not None and inst is not None and cinfo["curve_type"] is not None:
            if inst == "IRS" and cinfo["curve_type"] != "MultiCurve":
                c.error(F, r, "instrument", f"IRS quotes need a MultiCurve curve, but '{name}' is "
                                            f"{cinfo['curve_type']} - change the curve_type in "
                                            f"curves.csv or move the quote to a MultiCurve curve.")
            if inst == "CCS" and (cinfo["curve_type"] != "CrossCurrency"
                                  or cinfo["quote_type"] != "Fixed"):
                c.error(F, r, "instrument", f"CCS quotes need a CrossCurrency curve with quote_type "
                                            f"Fixed, but '{name}' is {cinfo['curve_type']} - change "
                                            f"curves.csv or move the quote.")

        # Duplicate tenors on the same curve (same DV01 bucket label).
        if name and tenor is not None:
            n, unit, special_sd = tenor
            label = _pillar_label(n, unit, sd if sd is not None else (special_sd or 0))
            if (name, label) in seen_label:
                c.error(F, r, "tenor", f"curve '{name}' already has a {label} quote on row "
                                       f"{seen_label[(name, label)]} - keep one quote per tenor.")
            else:
                seen_label[(name, label)] = r
                length = _tenor_length(n, unit)
                if (name, length) in seen_length:
                    r0, t0 = seen_length[(name, length)]
                    c.warn(F, r, "tenor", f"tenor {v['tenor']} on curve '{name}' is the same length "
                                          f"as {t0} on row {r0} - the two quotes will probably end "
                                          f"on the same date and the curve cannot be built. Keep one.")
                else:
                    seen_length[(name, length)] = (r, v["tenor"])

    # Exactly one valuation date.
    valuation_date = None
    if len(vdates) == 1:
        valuation_date = next(iter(vdates))
    elif len(vdates) > 1:
        main = max(vdates, key=lambda d: len(vdates[d]))
        others = [(d, rs) for d, rs in vdates.items() if d != main]
        detail = "; ".join(f"{d} on row{'s' if len(rs) > 1 else ''} "
                           f"{', '.join(map(str, rs[:5]))}{' ...' if len(rs) > 5 else ''}"
                           for d, rs in others)
        c.error(F, None, "valuation_date", f"every row must carry the same valuation_date. Most rows "
                                           f"use {main}, but found {detail}. Use one date for the "
                                           f"whole file.")

    # Every curve needs at least one quote.
    if curves is not None:
        for name, info in curves.items():
            if name not in quoted:
                c.error("curves.csv", info["row"], "curve", f"curve '{name}' has no quotes in "
                                                            f"quotes.csv - add its market quotes "
                                                            f"or remove the curve.")
    return valuation_date


# --------------------------------------------------------------------------------------
# holidays.csv
# --------------------------------------------------------------------------------------
def _check_holidays(c, rows, curves):
    """Returns {currency: set of extra holiday dates} (valid rows only)."""
    F = "holidays.csv"
    seen = {}
    used_ccys = {i["currency"] for i in (curves or {}).values() if i["currency"]}
    unused_reported = set()
    for r, v in rows:
        ccy = _parse_ccy(c, F, r, "currency", v["currency"])
        d = _parse_date(c, F, r, "date", v["date"])
        if ccy and d:
            if (ccy, d) in seen:
                c.warn(F, r, None, f"{ccy} holiday {d} is listed twice (also row {seen[(ccy, d)]}) "
                                   f"- the duplicate is harmless but can be deleted.")
            else:
                seen[(ccy, d)] = r
            if d.weekday() >= 5:
                c.warn(F, r, "date", f"{d} is a {d.strftime('%A')} - weekends are already "
                                     f"non-business days, so this row has no effect.")
        if ccy and curves is not None and ccy not in used_ccys and ccy not in unused_reported:
            unused_reported.add(ccy)
            c.warn(F, r, "currency", f"no curve in curves.csv uses currency {ccy}, so its holidays "
                                     f"only matter if a trade leg is in {ccy}.")
    out = defaultdict(set)
    for ccy, d in seen:
        out[ccy].add(d)
    _check_holiday_runs(c, F, out, seen)
    return out


# [ASSUMPTION] Real market holidays rarely close more than ~4 weekdays in a row. A longer run
# usually means a data gap (e.g. missing fixings patched by declaring holidays), which makes
# overnight coupons accrue a single rate over the whole run. Found in real data, so warn.
HOLIDAY_RUN_WARN = 6        # consecutive weekdays


def _check_holiday_runs(c, F, by_ccy, rows_of):
    for ccy, dates in by_ccy.items():
        wd = sorted(d for d in dates if d.weekday() < 5)
        run = [wd[0]] if wd else []
        for d in wd[1:] + [None]:
            nxt = None
            if run:
                nxt = run[-1] + timedelta(days=3 if run[-1].weekday() == 4 else 1)
            if d is not None and d == nxt:
                run.append(d)
                continue
            if len(run) >= HOLIDAY_RUN_WARN:
                c.warn(F, rows_of[(ccy, run[0])], "date",
                       f"{ccy} has {len(run)} weekday holidays in a row ({run[0]} to {run[-1]}). "
                       f"That is unusual for a real calendar - if these days were added because "
                       f"fixings are missing, add the fixings instead; otherwise overnight coupons "
                       f"accrue one rate across the whole period.")
            run = [d] if d is not None else []


# --------------------------------------------------------------------------------------
# fixings.csv
# --------------------------------------------------------------------------------------
def _check_fixings(c, rows, valuation_date):
    """Returns {index: set of dates} for the running-trade check."""
    F = "fixings.csv"
    out = defaultdict(set)
    seen = {}
    for r, v in rows:
        idx = v["index"]
        if idx == "":
            c.error(F, r, "index", "index is blank - enter the index name used in trades.csv "
                                   "(rec_index / pay_index), e.g. SOFR.")
        d = _parse_date(c, F, r, "date", v["date"])
        _parse_rate(c, F, r, "rate", v["rate"])
        if idx and d:
            if (idx, d) in seen:
                c.error(F, r, None, f"{idx} has two fixings for {d} (rows {seen[(idx, d)]} and {r}) "
                                    f"- keep one.")
            else:
                seen[(idx, d)] = r
                out[idx].add(d)
            if valuation_date and d > valuation_date:
                c.warn(F, r, "date", f"{idx} fixing on {d} is after the valuation date "
                                     f"{valuation_date} and will not be used.")
    return out


# --------------------------------------------------------------------------------------
# trades.csv
# --------------------------------------------------------------------------------------
def _add_months(d, n):
    """Calendar month arithmetic with day clipped to month end (no business-day rolling)."""
    y, m = divmod(d.month - 1 + n, 12)
    y, m = d.year + y, m + 1
    last = (date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)).day
    return date(y, m, min(d.day, last))


def _current_period_start(start, valuation_date, freq):
    """Unadjusted start of the coupon period containing the valuation date.
    [ASSUMPTION] Schedules roll forward from start_date by whole months (market.py uses rule 'F');
                 business-day adjustment is ignored, so this is only approximate."""
    months = FREQ_MONTHS.get(freq)
    if months is None:
        return start
    k, cur = 0, start
    while True:
        nxt = _add_months(start, (k + 1) * months)
        if nxt > valuation_date:
            return cur
        k, cur = k + 1, nxt


def _check_running_leg(c, r, tid, side, product, start, freq, index, valuation_date, fixings,
                       is_business_day):
    """A float leg that started before the valuation date needs past index fixings.

    Without the holiday calendar we cannot list the exact fixing dates, so:
      * no fixings.csv / no rows for the index at all -> error (the engine cannot price it)
      * some dates look missing                       -> warning
    Window checked [ASSUMPTION]: the current coupon period only (earlier coupons are paid
    and no longer need fixings), widened by a week to absorb business-day shifts.
      * OIS product: one fixing per business day of the leg currency's calendar (built-in
        rules + holidays.csv) from the period start to the day before the valuation date.
        [ASSUMPTION] the index publishes on the leg currency's business days.
      * IRS/CCS product: one term fixing around 2 business days before the period start.
    """
    F = "trades.csv"
    col = f"{side}_index"
    leg = "receive" if side == "rec" else "pay"
    if fixings is None:
        c.error(F, r, col, f"trade {tid}: the {leg} leg is a float leg that started on {start}, "
                           f"before the valuation date {valuation_date}, so past fixings of "
                           f"'{index}' are needed - upload fixings.csv with that index.")
        return
    have = fixings.get(index, set())
    if not have:
        c.error(F, r, col, f"trade {tid}: the {leg} leg started on {start}, before the valuation "
                           f"date {valuation_date}, but fixings.csv has no rows for index "
                           f"'{index}' - add its past fixings (or check the index name matches).")
        return

    p0 = _current_period_start(start, valuation_date, freq)
    if product == "OIS":
        lo = max(start, p0 - timedelta(days=7))
        missing, d = [], lo
        while d < valuation_date:
            if is_business_day(d) and d not in have:
                missing.append(d)
            d += timedelta(days=1)
        if missing:
            shown = ", ".join(str(x) for x in missing[:5]) + (" ..." if len(missing) > 5 else "")
            c.warn(F, r, col, f"trade {tid}: the {leg} leg compounds '{index}' from about {lo}, but "
                              f"fixings.csv has no fixing on {len(missing)} business day(s) before the "
                              f"valuation date ({shown}). Add them, or add the dates to "
                              f"holidays.csv if they were holidays.")
    else:
        lo, hi = p0 - timedelta(days=7), p0
        if not any(lo <= d <= hi for d in have):
            c.warn(F, r, col, f"trade {tid}: the current {leg}-leg coupon starts around {p0} and "
                              f"fixes about 2 business days earlier, but fixings.csv has no "
                              f"'{index}' fixing between {lo} and {hi}. Add the fixing for that date.")


def _check_trades(c, rows, curves, valuation_date, fixings, holidays=None):
    F = "trades.csv"
    ids = {}
    calendars = {}

    def is_bd(ccy):
        # Same calendar choice as market.make_calendars (built-in rule + holidays.csv).
        if ccy not in calendars:
            calendars[ccy] = Calendar(ccy, BASE_FOR_CCY.get(ccy, "USGovBond"),
                                      sorted((holidays or {}).get(ccy, ())))
        return calendars[ccy].is_business_day

    for r, v in rows:
        tid = v["trade_id"]
        label = f"trade {tid}" if tid else "this trade"
        if tid == "":
            c.error(F, r, "trade_id", "trade_id is blank - give every trade a unique id.")
        elif tid in ids:
            c.error(F, r, "trade_id", f"trade_id '{tid}' is used twice (first on row {ids[tid]}) - "
                                      f"trade ids must be unique.")
        else:
            ids[tid] = r

        product = _parse_enum(c, F, r, "product", v["product"], PRODUCTS)
        start = _parse_date(c, F, r, "start_date", v["start_date"])
        mat = _parse_date(c, F, r, "maturity_date", v["maturity_date"])
        if start and mat and mat <= start:
            c.error(F, r, "maturity_date", f"maturity_date {mat} is not after start_date {start} - "
                                           f"check the two dates.")
        if mat and valuation_date and mat <= valuation_date:
            c.warn(F, r, "maturity_date", f"{label} matured on {mat}, on or before the valuation "
                                          f"date {valuation_date} - it has no remaining cashflows.")

        spot = _parse_num(c, F, r, "fx_spot", v["fx_spot"], required=False,
                          what="a positive FX rate (pay currency per 1 receive currency)")
        if spot is not None and spot <= 0:
            c.error(F, r, "fx_spot", f"fx_spot {v['fx_spot']} must be positive - enter units of pay "
                                     f"currency per 1 unit of receive currency (1 if same currency).")
            spot = None
        if spot is None and v["fx_spot"] == "":
            spot = 1.0                                 # csv_io default

        ccys = {}
        for side in ("rec", "pay"):
            g = lambda fld: v[f"{side}_{fld}"]
            col = lambda fld: f"{side}_{fld}"
            leg = "receive" if side == "rec" else "pay"
            ccy = _parse_ccy(c, F, r, col("currency"), g("currency"))
            ccys[side] = ccy
            n = _parse_num(c, F, r, col("notional"), g("notional"), what="a positive notional")
            if n is not None and n <= 0:
                c.error(F, r, col("notional"), f"{col('notional')} {g('notional')} must be positive "
                                               f"- the receive/pay direction is set by the rec_/pay_ "
                                               f"columns, not by the sign.")
            rtype = _parse_enum(c, F, r, col("rate_type"), g("rate_type"), RATE_TYPES)
            if rtype == "Fixed":
                if g("fixed_rate") == "":
                    c.error(F, r, col("fixed_rate"), f"{col('fixed_rate')} is blank - a Fixed {leg} "
                                                     f"leg needs its fixed rate as a decimal "
                                                     f"(3.5% = 0.035).")
                else:
                    _parse_rate(c, F, r, col("fixed_rate"), g("fixed_rate"))
            elif rtype == "Float":
                for fld, what in (("forecast_curve", "the curve that projects the index (from "
                                                     "curves.csv)"),
                                  ("index", "the index name, e.g. SOFR (it links to fixings.csv)")):
                    if g(fld) == "":
                        c.error(F, r, col(fld), f"{col(fld)} is blank - a Float {leg} leg needs {what}.")
                _parse_rate(c, F, r, col("spread"), g("spread"), required=False)
            freq = _parse_enum(c, F, r, col("frequency"), g("frequency"), FREQUENCIES)
            _parse_enum(c, F, r, col("day_count"), g("day_count"), DAY_COUNTS)
            _parse_enum(c, F, r, col("principal_exchange"), g("principal_exchange"), YES_NO,
                        required=False, blank_means="No")

            # Curve references and currency consistency.
            curve_fields = [("discount_curve", True)]
            if rtype == "Float":
                curve_fields.append(("forecast_curve", False))
            for fld, required in curve_fields:
                name = g(fld)
                if name == "":
                    if required:
                        c.error(F, r, col(fld), f"{col(fld)} is blank - enter the curve that "
                                                f"discounts the {leg} leg (a name from curves.csv).")
                    continue
                if curves is None:
                    continue
                info = curves.get(name)
                if info is None:
                    c.error(F, r, col(fld), f"{col(fld)} '{name}' is not defined in curves.csv - "
                                            f"add the curve or correct the name.")
                elif ccy and info["currency"] and info["currency"] != ccy:
                    c.error(F, r, col(fld), f"{col(fld)} '{name}' is a {info['currency']} curve but "
                                            f"the {leg} leg is in {ccy} - use a {ccy} curve or "
                                            f"fix {col('currency')}.")

            # Running trades: float legs that started before the valuation date.
            if (rtype == "Float" and start and valuation_date and start < valuation_date
                    and g("index") != "" and product is not None):
                _check_running_leg(c, r, tid or f"on row {r}", side, product, start, freq,
                                   g("index"), valuation_date, fixings,
                                   is_bd(ccy) if ccy else (lambda d: d.weekday() < 5))

        # Currencies vs product and fx_spot.
        rc, pc = ccys["rec"], ccys["pay"]
        if rc and pc:
            if product in ("OIS", "IRS") and rc != pc:
                c.warn(F, r, "pay_currency", f"{label} is an {product} but its legs are in {rc} and "
                                             f"{pc} - single-currency swaps should have both legs in "
                                             f"the same currency (use product CCS otherwise).")
            if product == "CCS" and rc == pc:
                c.warn(F, r, "pay_currency", f"{label} is a CCS but both legs are in {rc} - check the "
                                             f"currencies (or use product IRS/OIS).")
            if spot is not None:
                if rc == pc and spot != 1.0:
                    c.warn(F, r, "fx_spot", f"fx_spot is {v['fx_spot']} but both legs are in {rc} - "
                                            f"use 1 for single-currency trades.")
                if rc != pc and spot == 1.0:
                    c.warn(F, r, "fx_spot", f"fx_spot is {v['fx_spot'] or 'blank (1)'} but the legs "
                                            f"are in {rc} and {pc} - enter units of {pc} per 1 {rc}.")


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------
def validate_book(files: dict) -> list[Issue]:
    """Validate a book of raw CSV tables.

    files: {"curves", "quotes", "holidays", "fixings", "trades"} -> DataFrame read with
           pd.read_csv(dtype=str, keep_default_na=False), or None when not uploaded.
    Returns every issue found (empty list = clean). Checks that depend on another file are
    skipped when that file is missing or structurally broken, to avoid cascades of errors.
    """
    c = _Collector()
    for k in files:
        if k not in FILES:
            c.warn(f"{k}.csv", None, None, f"'{k}' is not one of the expected files "
                                           f"({', '.join(v[0] for v in FILES.values())}) "
                                           f"and will be ignored.")
    rows = {k: _structure(c, k, files.get(k)) for k in FILES}

    curves = _check_curves(c, rows["curves"]) if rows["curves"] is not None else None
    vdate = _check_quotes(c, rows["quotes"], curves) if rows["quotes"] is not None else None
    holidays = _check_holidays(c, rows["holidays"], curves) if rows["holidays"] is not None else None
    fixings = _check_fixings(c, rows["fixings"], vdate) if rows["fixings"] is not None else None
    if rows["trades"] is not None:
        _check_trades(c, rows["trades"], curves, vdate, fixings, holidays)
    return c.issues


def read_csv_raw(path):
    """Read a CSV the way validate_book expects (all strings, blanks stay '')."""
    from .csv_io import drop_comment_rows          # skip '#' template example rows
    return drop_comment_rows(pd.read_csv(path, dtype=str, keep_default_na=False))


def validate_folder(folder) -> list[Issue]:
    """Convenience: validate <folder>/{curves,quotes,holidays,fixings,trades}.csv."""
    files = {}
    for key, (fname, _, _) in FILES.items():
        p = os.path.join(folder, fname)
        if not os.path.exists(p):
            files[key] = None
            continue
        try:
            files[key] = read_csv_raw(p)
        except pd.errors.EmptyDataError:
            files[key] = pd.DataFrame()
    return validate_book(files)


def has_errors(issues) -> bool:
    return any(i.severity == ERROR for i in issues)


def issues_to_frame(issues) -> pd.DataFrame:
    """Display table: errors first, then by file order and row."""
    cols = ["severity", "file", "row", "column", "message"]
    if not issues:
        return pd.DataFrame(columns=cols)
    order = {v[0]: i for i, v in enumerate(FILES.values())}
    df = pd.DataFrame([asdict(i) for i in issues])[cols]
    df["_s"] = (df["severity"] != ERROR).astype(int)
    df["_f"] = df["file"].map(order).fillna(len(order))
    df["_r"] = df["row"].fillna(0)
    df = df.sort_values(["_s", "_f", "_r"], kind="stable").drop(columns=["_s", "_f", "_r"])
    df["row"] = df["row"].astype("Int64")
    return df.reset_index(drop=True)
