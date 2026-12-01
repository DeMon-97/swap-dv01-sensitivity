"""
csv_io.py - read the MVP CSV files into clean pandas tables (types fixed, blanks -> None).

Only parsing lives here. Business-rule checks (unknown curve, bad tenor, ...) are the job of
the validation layer (step 3); the parsers below fail loudly on anything they cannot read.
"""
import os
from dataclasses import dataclass, field

import pandas as pd

from .schema import CURVE_COLUMNS, FIXING_COLUMNS, HOLIDAY_COLUMNS, QUOTE_COLUMNS, TRADE_COLUMNS


@dataclass
class MarketData:
    valuation_date: object      # datetime.date
    curves: pd.DataFrame        # CURVE_COLUMNS, row order = file order
    quotes: pd.DataFrame        # QUOTE_COLUMNS, row order = file order (sets DV01 column order)
    holidays: pd.DataFrame      # HOLIDAY_COLUMNS (may be empty)
    fixings: dict = field(default_factory=dict)   # index -> {date: rate}; only for running trades


def drop_comment_rows(df):
    """Drop example/comment rows: any row whose first cell starts with '#'.
    The blank templates ship one '#'-prefixed example row per file, so a tester can upload a
    template with the example still in it. Header row is never affected."""
    if df is None or df.empty:
        return df
    first = df.iloc[:, 0].astype(str).str.lstrip()
    return df[~first.str.startswith("#")].reset_index(drop=True)


def _read(path, columns, required=True):
    if not os.path.exists(path):
        if required:
            raise FileNotFoundError(path)
        return pd.DataFrame(columns=columns)
    df = drop_comment_rows(pd.read_csv(path, dtype=str, keep_default_na=False))
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{os.path.basename(path)}: missing columns {missing}")
    df = df[columns].apply(lambda s: s.str.strip())
    return df.replace({"": None})


def _date(x):
    return None if x is None else pd.Timestamp(x).date()


def _num(x):
    return None if x is None else float(x)


def load_fixings(path):
    """fixings.csv -> {index: {date: rate}}. Missing file -> {} (fine for new trades)."""
    df = _read(path, FIXING_COLUMNS, required=False)
    out = {}
    for _, r in df.iterrows():
        out.setdefault(r["index"], {})[_date(r["date"])] = float(r["rate"])
    return out


def load_market(folder):
    """Read curves.csv, quotes.csv and optional holidays.csv / fixings.csv from a folder."""
    curves = _read(os.path.join(folder, "curves.csv"), CURVE_COLUMNS)
    quotes = _read(os.path.join(folder, "quotes.csv"), QUOTE_COLUMNS)
    hols = _read(os.path.join(folder, "holidays.csv"), HOLIDAY_COLUMNS, required=False)
    quotes["valuation_date"] = quotes["valuation_date"].map(_date)
    quotes["settle_days"] = quotes["settle_days"].map(lambda x: int(float(x)))
    quotes["rate"] = quotes["rate"].map(_num)
    hols["date"] = hols["date"].map(_date)
    vds = set(quotes["valuation_date"])
    if len(vds) != 1:
        raise ValueError(f"quotes.csv: expected one valuation_date, found {sorted(vds)}")
    return MarketData(vds.pop(), curves, quotes, hols,
                      load_fixings(os.path.join(folder, "fixings.csv")))


def load_trades(path):
    df = _read(path, TRADE_COLUMNS)
    for c in ("start_date", "maturity_date"):
        df[c] = df[c].map(_date)
    for c in ("fx_spot", "rec_notional", "pay_notional", "rec_fixed_rate", "pay_fixed_rate",
              "rec_spread", "pay_spread"):
        df[c] = df[c].map(_num)
    for side in ("rec", "pay"):                 # blank spread = 0
        df[f"{side}_spread"] = df[f"{side}_spread"].fillna(0.0)
    df["fx_spot"] = df["fx_spot"].fillna(1.0)
    return df
