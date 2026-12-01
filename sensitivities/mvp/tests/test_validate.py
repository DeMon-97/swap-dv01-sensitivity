"""
test_validate.py - one test per validation rule in riskengine/validate.py.

Every test starts from the hand-made clean book in fixtures/validate/clean/ (made-up numbers,
no real data), breaks one thing in memory, and checks that exactly the expected issue appears.

Run from sensitivities/ with either:
    .venv/bin/python -m pytest mvp/tests/test_validate.py
    .venv/bin/python mvp/tests/test_validate.py          (no pytest needed)
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                    # mvp/ -> import riskengine

from riskengine.validate import (ERROR, WARNING, has_errors, issues_to_frame,  # noqa: E402
                                 read_csv_raw, validate_book, validate_folder)

CLEAN = os.path.join(HERE, "fixtures", "validate", "clean")
KEYS = ("curves", "quotes", "holidays", "fixings", "trades")


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def clean_book():
    """Fresh copy of the clean book as raw string DataFrames."""
    return {k: read_csv_raw(os.path.join(CLEAN, f"{k}.csv")) for k in KEYS}


def set_cell(book, key, row, col, value):
    """row is 1-based (data row), as in Issue.row."""
    book[key].loc[row - 1, col] = value
    return book


def find(issues, severity, file, column=None, text="", row=None):
    """Issues matching all given criteria (text = case-insensitive substring of message)."""
    return [i for i in issues
            if i.severity == severity and i.file == file
            and (column is None or i.column == column)
            and (row is None or i.row == row)
            and text.lower() in i.message.lower()]


def expect(issues, severity, file, column=None, text="", row=None):
    hits = find(issues, severity, file, column, text, row)
    assert hits, (f"expected {severity} in {file} col={column} row={row} containing {text!r}; got:\n"
                  + "\n".join(f"  [{i.severity}] {i.message}" for i in issues))
    return hits[0]


def only(issues, severity, file, column=None, text="", row=None):
    """Exactly one issue in total, and it matches."""
    assert len(issues) == 1, "expected exactly one issue, got:\n" + "\n".join(
        f"  [{i.severity}] {i.message}" for i in issues)
    return expect(issues, severity, file, column, text, row)


# --------------------------------------------------------------------------------------
# Clean book and API helpers
# --------------------------------------------------------------------------------------
def test_clean_book_has_no_issues():
    issues = validate_book(clean_book())
    assert issues == [], [i.message for i in issues]
    assert validate_folder(CLEAN) == []


def test_helpers():
    book = clean_book()
    set_cell(book, "quotes", 2, "rate", "4.1")            # warning
    set_cell(book, "quotes", 3, "tenor", "6Mo")            # error
    issues = validate_book(book)
    assert has_errors(issues)
    assert not has_errors([i for i in issues if i.severity == WARNING])
    df = issues_to_frame(issues)
    assert list(df.columns) == ["severity", "file", "row", "column", "message"]
    assert df.iloc[0]["severity"] == ERROR and df.iloc[-1]["severity"] == WARNING
    assert issues_to_frame([]).empty


def test_message_style():
    book = set_cell(clean_book(), "quotes", 12, "tenor", "6Mo")
    i = only(validate_book(book), ERROR, "quotes.csv", "tenor", row=12)
    assert i.message == ("quotes.csv row 12: tenor '6Mo' is not recognised - use ON, TN, SN or a "
                         "number followed by D, W, M or Y (e.g. 6M).")


# --------------------------------------------------------------------------------------
# Structure
# --------------------------------------------------------------------------------------
def test_missing_required_file():
    book = clean_book(); book["trades"] = None
    only(validate_book(book), ERROR, "trades.csv", text="missing")


def test_optional_files_may_be_none():
    book = clean_book(); book["holidays"] = None
    book["trades"] = book["trades"][book["trades"].trade_id != "T-OIS-RUN"]
    book["fixings"] = None
    assert validate_book(book) == []


def test_empty_file():
    book = clean_book(); book["curves"] = pd.DataFrame()
    expect(validate_book(book), ERROR, "curves.csv", text="empty")


def test_header_only_file():
    book = clean_book(); book["quotes"] = book["quotes"].iloc[0:0]
    issues = validate_book(book)
    expect(issues, ERROR, "quotes.csv", text="no data rows")


def test_missing_column_with_rename_hint():
    book = clean_book(); book["quotes"] = book["quotes"].rename(columns={"tenor": "Tenor"})
    i = expect(validate_book(book), ERROR, "quotes.csv", "tenor", "missing")
    assert "'Tenor'" in i.message


def test_unknown_column_warns():
    book = clean_book(); book["trades"]["book_name"] = "X"
    only(validate_book(book), WARNING, "trades.csv", "book_name", "ignored")


def test_blank_row():
    book = clean_book()
    q = book["quotes"]; q.loc[len(q)] = [""] * len(q.columns)
    only(validate_book(book), ERROR, "quotes.csv", text="blank", row=13)


# --------------------------------------------------------------------------------------
# Types
# --------------------------------------------------------------------------------------
def test_non_iso_date():
    book = set_cell(clean_book(), "trades", 1, "start_date", "02/12/2026")
    only(validate_book(book), ERROR, "trades.csv", "start_date", "YYYY-MM-DD", row=1)


def test_impossible_date():
    book = set_cell(clean_book(), "holidays", 1, "date", "2026-02-30")
    expect(validate_book(book), ERROR, "holidays.csv", "date", "not a real calendar date")


def test_number_does_not_parse():
    book = set_cell(clean_book(), "trades", 1, "rec_notional", "10,000,000")
    i = only(validate_book(book), ERROR, "trades.csv", "rec_notional", "not a number")
    assert "thousands separators" in i.message


def test_percent_sign_in_rate():
    book = set_cell(clean_book(), "quotes", 2, "rate", "4.1%")
    i = only(validate_book(book), ERROR, "quotes.csv", "rate", "not a number")
    assert "0.035" in i.message


def test_settle_days_must_be_whole():
    book = set_cell(clean_book(), "quotes", 2, "settle_days", "1.5")
    only(validate_book(book), ERROR, "quotes.csv", "settle_days", "whole")


# --------------------------------------------------------------------------------------
# Rates as decimals
# --------------------------------------------------------------------------------------
def test_rate_looks_like_percentage():
    book = clean_book()
    set_cell(book, "quotes", 2, "rate", "4.1")
    set_cell(book, "trades", 1, "rec_fixed_rate", "3.85")
    set_cell(book, "fixings", 1, "rate", "4.3")
    issues = validate_book(book)
    assert not has_errors(issues)
    expect(issues, WARNING, "quotes.csv", "rate", "percentage")
    expect(issues, WARNING, "trades.csv", "rec_fixed_rate", "percentage")
    expect(issues, WARNING, "fixings.csv", "rate", "percentage")


# --------------------------------------------------------------------------------------
# Allowed values (enums from schema.py)
# --------------------------------------------------------------------------------------
def test_enum_values():
    cases = [("curves", 1, "curve_type", "Single"),
             ("curves", 1, "day_count", "ACT/360"),
             ("curves", 1, "interpolation", "Cubic"),
             ("curves", 4, "quote_type", "Basis"),
             ("quotes", 1, "instrument", "Depo"),
             ("quotes", 2, "rate_form", "Quarterly"),
             ("quotes", 2, "coupon_frequency", "Yearly"),
             ("trades", 1, "product", "Swap"),
             ("trades", 1, "rec_rate_type", "fixed"),
             ("trades", 1, "rec_frequency", "Weekly"),
             ("trades", 1, "pay_day_count", "Act/364"),
             ("trades", 1, "rec_principal_exchange", "Y")]
    for key, row, col, bad in cases:
        book = set_cell(clean_book(), key, row, col, bad)
        expect(validate_book(book), ERROR, f"{key}.csv", col, row=row)


def test_enum_case_hint():
    book = set_cell(clean_book(), "trades", 1, "rec_rate_type", "fixed")
    i = expect(validate_book(book), ERROR, "trades.csv", "rec_rate_type")
    assert "exactly as 'Fixed'" in i.message


def test_bad_tenors():
    for bad in ("6Mo", "0M", "M6", "1.5Y"):
        book = set_cell(clean_book(), "quotes", 2, "tenor", bad)
        expect(validate_book(book), ERROR, "quotes.csv", "tenor", "not recognised")


def test_bad_currency():
    book = set_cell(clean_book(), "curves", 3, "currency", "Euro")
    expect(validate_book(book), ERROR, "curves.csv", "currency", "3-letter")


def test_coupon_frequency_required_for_swaps():
    book = set_cell(clean_book(), "quotes", 2, "coupon_frequency", "")
    only(validate_book(book), ERROR, "quotes.csv", "coupon_frequency", "blank")


# --------------------------------------------------------------------------------------
# Single valuation date
# --------------------------------------------------------------------------------------
def test_mixed_valuation_dates():
    book = clean_book()
    set_cell(book, "quotes", 5, "valuation_date", "2026-11-27")
    set_cell(book, "quotes", 9, "valuation_date", "2026-11-27")
    i = only(validate_book(book), ERROR, "quotes.csv", "valuation_date", "same valuation_date")
    assert "2026-11-27 on rows 5, 9" in i.message and "2026-11-30" in i.message


# --------------------------------------------------------------------------------------
# Curve references
# --------------------------------------------------------------------------------------
def test_quote_references_unknown_curve():
    book = set_cell(clean_book(), "quotes", 1, "curve", "USD-SOFRR")
    expect(validate_book(book), ERROR, "quotes.csv", "curve", "not defined in curves.csv")


def test_trade_references_unknown_curve():
    book = set_cell(clean_book(), "trades", 2, "rec_forecast_curve", "USD-LIBOR")
    only(validate_book(book), ERROR, "trades.csv", "rec_forecast_curve", "not defined")


def test_parent_curve_missing():
    book = set_cell(clean_book(), "curves", 2, "discount_curve", "USD-OIS")
    only(validate_book(book), ERROR, "curves.csv", "discount_curve", "not defined")


def test_parent_curve_blank():
    book = set_cell(clean_book(), "curves", 4, "base_curve", "")
    expect(validate_book(book), ERROR, "curves.csv", "base_curve", "blank")


def test_parent_cycle():
    # USD-TERM3M (Multi) -> EUR-XCCY (Xccy) -> USD-TERM3M: a loop.
    book = clean_book()
    set_cell(book, "curves", 2, "discount_curve", "EUR-XCCY")
    set_cell(book, "curves", 4, "base_curve", "USD-TERM3M")
    i = expect(validate_book(book), ERROR, "curves.csv", text="loop")
    assert "USD-TERM3M -> EUR-XCCY -> USD-TERM3M" in i.message


def test_self_reference():
    book = set_cell(clean_book(), "curves", 2, "discount_curve", "USD-TERM3M")
    expect(validate_book(book), ERROR, "curves.csv", "discount_curve", "itself")


def test_irs_quote_needs_multicurve():
    book = set_cell(clean_book(), "quotes", 2, "instrument", "IRS")      # on USD-SOFR (Single)
    only(validate_book(book), ERROR, "quotes.csv", "instrument", "MultiCurve")


def test_ccs_quote_needs_crosscurrency_fixed():
    book = set_cell(clean_book(), "quotes", 9, "instrument", "CCS")      # on EUR-ESTR (Single)
    only(validate_book(book), ERROR, "quotes.csv", "instrument", "CrossCurrency")


def test_curve_without_quotes():
    book = clean_book()
    book["quotes"] = book["quotes"][book["quotes"].curve != "EUR-ESTR"].reset_index(drop=True)
    only(validate_book(book), ERROR, "curves.csv", "curve", "no quotes", row=3)


def test_duplicate_curve_name():
    book = set_cell(clean_book(), "curves", 3, "curve", "USD-SOFR")
    expect(validate_book(book), ERROR, "curves.csv", "curve", "defined twice")


# --------------------------------------------------------------------------------------
# Quotes
# --------------------------------------------------------------------------------------
def test_duplicate_tenor_on_curve():
    book = set_cell(clean_book(), "quotes", 3, "tenor", "1Y")
    only(validate_book(book), ERROR, "quotes.csv", "tenor", "already has a 1Y quote on row 2")


def test_equivalent_tenor_warns():
    book = set_cell(clean_book(), "quotes", 3, "tenor", "12M")
    only(validate_book(book), WARNING, "quotes.csv", "tenor", "same length")


def test_same_tenor_on_different_curves_is_fine():
    assert validate_book(clean_book()) == []     # 1Y on USD-SOFR, EUR-ESTR and EUR-XCCY


def test_special_tenor_settle_days_mismatch():
    book = set_cell(clean_book(), "quotes", 1, "settle_days", "1")
    only(validate_book(book), WARNING, "quotes.csv", "settle_days", "reported as 'TN'")


# --------------------------------------------------------------------------------------
# Trades
# --------------------------------------------------------------------------------------
def test_maturity_not_after_start():
    book = set_cell(clean_book(), "trades", 1, "maturity_date", "2026-12-02")
    only(validate_book(book), ERROR, "trades.csv", "maturity_date", "not after start_date")


def test_notional_must_be_positive():
    book = set_cell(clean_book(), "trades", 1, "pay_notional", "-10000000")
    only(validate_book(book), ERROR, "trades.csv", "pay_notional", "positive")


def test_trade_id_unique_and_present():
    book = set_cell(clean_book(), "trades", 2, "trade_id", "T-OIS-1")
    only(validate_book(book), ERROR, "trades.csv", "trade_id", "used twice")
    book = set_cell(clean_book(), "trades", 2, "trade_id", "")
    only(validate_book(book), ERROR, "trades.csv", "trade_id", "blank")


def test_fixed_leg_needs_fixed_rate():
    book = set_cell(clean_book(), "trades", 1, "rec_fixed_rate", "")
    only(validate_book(book), ERROR, "trades.csv", "rec_fixed_rate", "Fixed receive leg")


def test_float_leg_needs_forecast_curve_and_index():
    book = clean_book()
    set_cell(book, "trades", 1, "pay_forecast_curve", "")
    set_cell(book, "trades", 1, "pay_index", "")
    issues = validate_book(book)
    assert len(issues) == 2, [i.message for i in issues]
    expect(issues, ERROR, "trades.csv", "pay_forecast_curve", "Float pay leg")
    expect(issues, ERROR, "trades.csv", "pay_index", "Float pay leg")


def test_leg_currency_vs_curve_currency():
    book = set_cell(clean_book(), "trades", 3, "rec_discount_curve", "USD-SOFR")   # EUR leg
    only(validate_book(book), ERROR, "trades.csv", "rec_discount_curve", "USD curve but")


def test_fx_spot_positive():
    book = set_cell(clean_book(), "trades", 3, "fx_spot", "0")
    only(validate_book(book), ERROR, "trades.csv", "fx_spot", "positive")


def test_fx_spot_not_one_for_single_currency():
    book = set_cell(clean_book(), "trades", 1, "fx_spot", "1.08")
    only(validate_book(book), WARNING, "trades.csv", "fx_spot", "use 1")


def test_fx_spot_one_for_cross_currency():
    book = set_cell(clean_book(), "trades", 3, "fx_spot", "1")
    only(validate_book(book), WARNING, "trades.csv", "fx_spot", "units of USD per 1 EUR")


def test_single_currency_product_with_two_currencies():
    book = clean_book()
    for c, v in (("rec_currency", "EUR"), ("rec_discount_curve", "EUR-ESTR"), ("fx_spot", "1.08")):
        set_cell(book, "trades", 1, c, v)
    only(validate_book(book), WARNING, "trades.csv", "pay_currency", "same currency")


def test_matured_trade_warns():
    book = clean_book()
    set_cell(book, "trades", 1, "start_date", "2025-01-02")
    set_cell(book, "trades", 1, "maturity_date", "2026-11-30")
    book["trades"].loc[0, "pay_rate_type"] = "Fixed"          # avoid the running-trade check
    set_cell(book, "trades", 1, "pay_fixed_rate", "0.04")
    expect(validate_book(book), WARNING, "trades.csv", "maturity_date", "matured")


# --------------------------------------------------------------------------------------
# Running trades and fixings
# --------------------------------------------------------------------------------------
def test_running_trade_without_fixings_file():
    book = clean_book(); book["fixings"] = None
    only(validate_book(book), ERROR, "trades.csv", "rec_index", "upload fixings.csv", row=4)


def test_running_trade_index_not_in_fixings():
    book = set_cell(clean_book(), "trades", 4, "rec_index", "SOFR-1")
    only(validate_book(book), ERROR, "trades.csv", "rec_index", "no rows for index 'SOFR-1'")


def test_running_ois_missing_fixing_days():
    book = clean_book()
    f = book["fixings"]
    book["fixings"] = f[~f.date.isin(["2026-11-02", "2026-11-03"])].reset_index(drop=True)
    i = only(validate_book(book), WARNING, "trades.csv", "rec_index", "2 business day")
    assert "2026-11-02" in i.message


def test_running_ois_holiday_from_holidays_csv_not_flagged():
    book = clean_book()
    f = book["fixings"]
    book["fixings"] = f[f.date != "2026-11-02"].reset_index(drop=True)
    assert len(validate_book(book)) == 1
    book["holidays"].loc[len(book["holidays"])] = ["USD", "2026-11-02"]
    assert validate_book(book) == []


def test_running_term_rate_leg_needs_current_fixing():
    # Turn the running trade into an IRS on TERM3M, quarterly from 2026-10-15:
    # current period starts 2026-10-15, so a TERM3M fixing around 2026-10-13 is needed.
    book = clean_book()
    for c, v in (("product", "IRS"), ("rec_index", "TERM3M"), ("rec_forecast_curve", "USD-TERM3M"),
                 ("rec_frequency", "Quarterly")):
        set_cell(book, "trades", 4, c, v)
    book["fixings"].loc[len(book["fixings"])] = ["TERM3M", "2026-07-13", "0.0450"]
    only(validate_book(book), WARNING, "trades.csv", "rec_index", "no 'TERM3M' fixing between")
    book["fixings"].loc[len(book["fixings"])] = ["TERM3M", "2026-10-13", "0.0450"]
    assert validate_book(book) == []


def test_fixings_file_checks():
    book = clean_book()
    f = book["fixings"]
    f.loc[len(f)] = ["SOFR", "2026-10-15", "0.0431"]          # duplicate date
    f.loc[len(f)] = ["", "2026-10-16", "0.0431"]              # blank index
    f.loc[len(f)] = ["SOFR", "2026-12-15", "0.0431"]          # after valuation date
    issues = validate_book(book)
    expect(issues, ERROR, "fixings.csv", None, "two fixings for 2026-10-15")
    expect(issues, ERROR, "fixings.csv", "index", "blank")
    expect(issues, WARNING, "fixings.csv", "date", "after the valuation date")


def test_holidays_file_checks():
    book = clean_book()
    h = book["holidays"]
    h.loc[len(h)] = ["USD", "2026-12-24"]                     # duplicate
    h.loc[len(h)] = ["GBP", "2026-12-28"]                     # unused currency
    issues = validate_book(book)
    assert not has_errors(issues)
    expect(issues, WARNING, "holidays.csv", None, "listed twice")
    expect(issues, WARNING, "holidays.csv", "currency", "GBP")


# --------------------------------------------------------------------------------------
# Plain runner (no pytest needed)
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:                                # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
