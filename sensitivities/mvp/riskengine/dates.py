"""
Copied unchanged from v2_jax/dates.py (validated against QuantLib 1.44 in reconcile_v2.py).
Keep in sync deliberately: v2_jax/ is the frozen research version.
"""
"""
dates.py - v2 date layer, written from scratch (NO QuantLib).

Implements exactly the conventions v1 gets from QuantLib 1.44:
  * calendars: TARGET (EUR), US government-bond (USD), weekends-only (INR), each extended
    with the workbook's holiday list (holcals sheet), as v1 does with addHoliday();
  * business-day conventions: Following, ModifiedFollowing, Preceding, Unadjusted;
  * Calendar.advance(date, n, unit, convention, end_of_month) with QuantLib semantics
    (Days = business days; Weeks/Months/Years = calendar arithmetic, then adjust);
  * Schedule generation (Forward / Backward rule, convention, termination convention);
  * day counts Act/360, Act/365 (Fixed), Act/Act (ISDA), 30/360 (Bond Basis).

Dates are plain datetime.date objects. These rules are non-differentiable static data:
they only decide WHICH dates and accrual fractions enter the maths; JAX never sees them.
Every rule here is checked against v1 (QuantLib) in reconcile_v2.py, which is the only
place QuantLib is imported, and only as a test oracle.
"""
import calendar as _pycal
from datetime import date, timedelta
from functools import lru_cache

import pandas as pd

ONE_DAY = timedelta(days=1)


# --------------------------------------------------------------------------------------
# Calendar rules
# --------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def easter_sunday(y):
    """Gregorian Easter (anonymous Gregorian algorithm)."""
    a = y % 19
    b, c = divmod(y, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month = (h + l_ - 7 * m + 114) // 31
    day = (h + l_ - 7 * m + 114) % 31 + 1
    return date(y, month, day)


def _weekend(d):
    return d.weekday() >= 5          # Sat, Sun


def target_holiday(d):
    """TARGET: weekends, New Year, Good Friday, Easter Monday, 1 May, 25-26 Dec
    (+ 31 Dec in 1998, 1999, 2001), as QuantLib's TARGET calendar."""
    if _weekend(d):
        return True
    y, m, dd = d.year, d.month, d.day
    es = easter_sunday(y)
    return ((m == 1 and dd == 1)
            or (y >= 2000 and d in (es - 2 * ONE_DAY, es + ONE_DAY))
            or (y >= 2000 and m == 5 and dd == 1)
            or (m == 12 and dd == 25)
            or (y >= 2000 and m == 12 and dd == 26)
            or (m == 12 and dd == 31 and y in (1998, 1999, 2001)))


def us_govbond_holiday(d):
    """QuantLib UnitedStates(GovernmentBond) rules (SIFMA), for dates from 1990 on.
    Past special closings are irrelevant here: all priced dates are after the
    valuation date, and past holidays come from the workbook list anyway."""
    if _weekend(d):
        return True
    y, m, dd, w = d.year, d.month, d.day, d.weekday()   # w: Mon=0 ... Sun=6
    MON, FRI, THU = 0, 4, 3
    es = easter_sunday(y)
    return ((m == 1 and (dd == 1 or (dd == 2 and w == MON)))                      # New Year
            or (y >= 1983 and m == 1 and 15 <= dd <= 21 and w == MON)            # MLK
            or (m == 2 and 15 <= dd <= 21 and w == MON)                          # Washington
            # Good Friday, except when it is the first Friday of the month (US payrolls
            # release; SIFMA early close) - matches QuantLib 1.44 for 2015 onwards
            or (d == es - 2 * ONE_DAY and not (y >= 2015 and dd <= 7))
            or (m == 5 and dd >= 25 and w == MON)                                # Memorial
            or (y >= 2022 and m == 6 and (dd == 19 or (dd == 20 and w == MON)
                                          or (dd == 18 and w == FRI)))            # Juneteenth
            or (m == 7 and (dd == 4 or (dd == 5 and w == MON) or (dd == 3 and w == FRI)))  # Independence
            or (m == 9 and dd <= 7 and w == MON)                                 # Labor
            or (m == 10 and 8 <= dd <= 14 and w == MON)                          # Columbus
            or (m == 11 and (dd == 11 or (dd == 12 and w == MON)))               # Veterans
            or (m == 11 and 22 <= dd <= 28 and w == THU)                         # Thanksgiving
            or (m == 12 and (dd == 25 or (dd == 26 and w == MON) or (dd == 24 and w == FRI))))  # Christmas


BASE_RULES = {"TARGET": target_holiday, "USGovBond": us_govbond_holiday, "WeekendsOnly": _weekend}
BASE_FOR_CCY = {"EUR": "TARGET", "INR": "WeekendsOnly"}   # anything else -> USGovBond (as v1 map_hols)


class Calendar:
    """Base rule set + extra holidays. Mirrors ql.Calendar.addHoliday semantics."""

    def __init__(self, name, base, extra_holidays=()):
        self.name = name
        self._rule = BASE_RULES[base]
        self._extra = {pd.Timestamp(x).date() for x in extra_holidays if not pd.isna(x)}
        self._cache = {}

    def is_holiday(self, d):
        r = self._cache.get(d)
        if r is None:
            r = self._cache[d] = self._rule(d) or d in self._extra
        return r

    def is_business_day(self, d):
        return not self.is_holiday(d)

    def is_end_of_month(self, d):
        return d.month != self.adjust(d + ONE_DAY, "F").month

    def end_of_month(self, d):
        """Last business day of d's month."""
        last = date(d.year, d.month, _pycal.monthrange(d.year, d.month)[1])
        return self.adjust(last, "P")

    def adjust(self, d, conv):
        """conv: 'F' Following, 'MF' ModifiedFollowing, 'P' Preceding, 'MP', 'U' Unadjusted."""
        if conv == "U":
            return d
        if conv in ("F", "MF"):
            d1 = d
            while self.is_holiday(d1):
                d1 += ONE_DAY
            if conv == "MF" and d1.month != d.month:
                return self.adjust(d, "P")
            return d1
        if conv in ("P", "MP"):
            d1 = d
            while self.is_holiday(d1):
                d1 -= ONE_DAY
            if conv == "MP" and d1.month != d.month:
                return self.adjust(d, "F")
            return d1
        raise ValueError(conv)

    def advance(self, d, n, unit, conv="F", eom=False):
        """QuantLib Calendar::advance. unit in 'D','W','M','Y'."""
        if unit == "D":
            if n == 0:
                return self.adjust(d, conv)
            step = ONE_DAY if n > 0 else -ONE_DAY
            k = abs(n)
            while k > 0:
                d = d + step
                while self.is_holiday(d):
                    d = d + step
                k -= 1
            return d
        if unit == "W":
            return self.adjust(d + timedelta(days=7 * n), conv)
        d1 = add_months(d, n * (12 if unit == "Y" else 1))
        if eom and self.is_end_of_month(d):
            return self.end_of_month(d1)
        return self.adjust(d1, conv)


def add_months(d, n):
    """QuantLib Date + n*Months: same day, clipped to the month length."""
    y, m = divmod(d.month - 1 + n, 12)
    y += d.year
    m += 1
    return date(y, m, min(d.day, _pycal.monthrange(y, m)[1]))


def add_period(d, n, unit):
    """Date + Period on a null calendar (no adjustment)."""
    if unit == "D":
        return d + timedelta(days=n)
    if unit == "W":
        return d + timedelta(days=7 * n)
    return add_months(d, n * (12 if unit == "Y" else 1))


# --------------------------------------------------------------------------------------
# Periods / frequencies
# --------------------------------------------------------------------------------------
FREQ_PERIOD = {"Annual": (1, "Y"), "SemiAnnual": (6, "M"), "Semiannual": (6, "M"),
               "Quarterly": (3, "M"), "Monthly": (1, "M"), "Weekly": (1, "W")}
UNIT = {"D": "D", "W": "W", "M": "M", "Y": "Y"}


def period_months(n, unit):
    """Comparable length for 'tenor > 1Y' tests (months for M/Y; None for D/W)."""
    return n * 12 if unit == "Y" else (n if unit == "M" else None)


# --------------------------------------------------------------------------------------
# Schedule (QuantLib Schedule, no stub dates, no CDS rules)
# --------------------------------------------------------------------------------------
def schedule(start, end, tenor, cal, conv="MF", term_conv="MF", rule="F", eom=False):
    """tenor = (n, unit) or None for 'Once' (single period). Returns adjusted dates."""
    if tenor is None:
        dates = [start, end]
    else:
        n, unit = tenor
        if rule == "F":
            dates = [start]
            i = 1
            while True:
                t = add_period(start, i * n, unit)
                if t > end:
                    break
                if cal.adjust(dates[-1], conv) != cal.adjust(t, conv):
                    dates.append(t)
                i += 1
            if cal.adjust(dates[-1], term_conv) != cal.adjust(end, term_conv):
                dates.append(end)
        elif rule == "B":
            dates = [end]
            i = 1
            while True:
                t = add_period(end, -i * n, unit)
                if t < start:
                    break
                if cal.adjust(dates[-1], conv) != cal.adjust(t, conv):
                    dates.append(t)
                i += 1
            if cal.adjust(dates[-1], conv) != cal.adjust(start, conv):
                dates.append(start)
            dates.reverse()
        else:
            raise ValueError(rule)
        if eom:
            raise NotImplementedError("end-of-month schedules are not used by this model")
    # adjustments (QuantLib: first with convention, last with termination convention)
    out = list(dates)
    out[0] = cal.adjust(out[0], conv)
    out[-1] = cal.adjust(out[-1], term_conv)
    for i in range(1, len(out) - 1):
        out[i] = cal.adjust(out[i], conv)
    # QuantLib final safety checks (drop a next-to-last / second date that collapsed)
    if len(out) >= 3 and out[-2] >= out[-1]:
        del out[-2]
    if len(out) >= 3 and out[1] <= out[0]:
        del out[1]
    return out


# --------------------------------------------------------------------------------------
# Day counts
# --------------------------------------------------------------------------------------
def _act_act_isda(d1, d2):
    if d1 == d2:
        return 0.0
    if d1 > d2:
        return -_act_act_isda(d2, d1)
    y1, y2 = d1.year, d2.year
    dib1 = 366.0 if _pycal.isleap(y1) else 365.0
    dib2 = 366.0 if _pycal.isleap(y2) else 365.0
    s = y2 - y1 - 1.0
    s += (date(y1 + 1, 1, 1) - d1).days / dib1
    s += (d2 - date(y2, 1, 1)).days / dib2
    return s


def _thirty360_bond(d1, d2):
    dd1, dd2 = d1.day, d2.day
    if dd1 == 31:
        dd1 = 30
    if dd2 == 31 and dd1 == 30:
        dd2 = 30
    return (360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)) / 360.0


def year_fraction(dc, d1, d2):
    """dc labels as in the workbook: 'Act/360', 'Act/365', 'Act/Act', '30/360'."""
    if dc == "Act/365":
        return (d2 - d1).days / 365.0
    if dc == "Act/Act":
        return _act_act_isda(d1, d2)
    if dc == "30/360":
        return _thirty360_bond(d1, d2)
    return (d2 - d1).days / 360.0        # Act/360 (v1 map_dc default)


def to_date(x):
    return pd.Timestamp(x).date()
