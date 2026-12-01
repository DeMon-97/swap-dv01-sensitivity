"""
workbook_to_csv.py - export the valuation workbook into the MVP CSV formats.

Used for the parity test (CSV route must equal the workbook route). The output contains the
workbook's real market data, so it is written to mvp/local_data/ which git never tracks
(the repository .gitignore only allows .py files). Do not share it.

Usage (from sensitivities/):
    .venv/bin/python mvp/tools/workbook_to_csv.py [out_folder]

[ASSUMPTION] principal_exchange is written as "Yes" on every leg. The original model (and
v1/v2) always books notional exchanges, even where the workbook says "No"; writing "Yes"
reproduces that exactly. For single-currency swaps the two exchanges cancel, so only the
cross-currency trade is affected.
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SENS = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, SENS)
sys.path.insert(0, os.path.join(SENS, "v2_jax"))

import inputs as I                                   # noqa: E402  workbook reader (cached)
from market_v2 import curve_header, pillar_label     # noqa: E402

DEFAULT_OUT = os.path.join(SENS, "mvp", "local_data", "workbook_book")
FREQ = {"Semiannual": "SemiAnnual", "SemiAnnual": "SemiAnnual", "Annual": "Annual",
        "Quarterly": "Quarterly", "Monthly": "Monthly"}
IRS_FREQS = ("Annual", "Semiannual", "Quarterly", "Monthly")   # v2 skips other IRS rows


def iso(x):
    return pd.Timestamp(x).date().isoformat()


def export(inp, out):
    os.makedirs(out, exist_ok=True)
    vd = iso(inp["control"]["Values"].iloc[0])

    curves, quotes = [], []
    for sheet, df in inp["curves"].items():
        h = curve_header(df)
        curves.append(dict(
            curve=h["name"], currency=h["curr"], curve_type=h["curve_type"], day_count=h["dc"],
            discount_curve=h["disc"] if h["curve_type"] == "MultiCurve" else "",
            base_curve=h["base"] if h["curve_type"] == "CrossCurrency" else "",
            quote_type=h["quote_type"] if h["curve_type"] == "CrossCurrency" else "",
            interpolation="Linear"))
        for _, r in df.iterrows():
            if pd.isna(r["AssetClass"]):
                continue
            ac = "Deposit" if r["AssetClass"] == "Tbill" else r["AssetClass"]
            if ac == "IRS" and r["CouponFreq"] not in IRS_FREQS:
                continue
            n, unit, sd = int(r["Amt"]), str(r["Tenor"]), int(r["SettDays"])
            quotes.append(dict(
                valuation_date=vd, curve=h["name"], instrument=ac, tenor=pillar_label(n, unit, sd),
                settle_days=sd, rate=repr(float(r["MktYield"])),
                rate_form="SemiAnnual" if r["YieldForm"] == "S/A" else "Annual",
                coupon_frequency="" if ac == "Deposit" or pd.isna(r["CouponFreq"]) else FREQ[r["CouponFreq"]],
                day_count=r["DayCount"] if ac == "Deposit" else ""))
    pd.DataFrame(curves).to_csv(os.path.join(out, "curves.csv"), index=False)
    pd.DataFrame(quotes).to_csv(os.path.join(out, "quotes.csv"), index=False)

    ctl, hc = inp["control"], inp["holcals"]
    hol = [dict(currency=ccy, date=iso(d)) for ccy in ("EUR", "USD", "INR")
           for d in hc[ctl[ccy].iloc[3]].dropna()]
    pd.DataFrame(hol).to_csv(os.path.join(out, "holidays.csv"), index=False)

    trades = []
    for _, r in inp["swaps"].iterrows():
        t = dict(trade_id=r["ID"], product=r["Type"], start_date=iso(r["ValueDate"]),
                 maturity_date=iso(r["MaturityDate"]), fx_spot=repr(float(r["SpotRate"])))
        for side, p in (("rec", "RL"), ("pay", "PL")):
            fixed = r[p + "RateType"] == "Fixed"
            t.update({
                f"{side}_currency": r[p + "Curr"],
                f"{side}_notional": repr(float(r[p + "Notional"])),
                f"{side}_rate_type": r[p + "RateType"],
                f"{side}_fixed_rate": repr(float(r[p + "RateValue"])) if fixed else "",
                f"{side}_index": "" if fixed else r[p + "Benchmark"],
                f"{side}_spread": "" if fixed else repr(float(r[p + "BenSpread"])),
                f"{side}_frequency": FREQ[r[p + "IntFreq"]],
                f"{side}_day_count": r[p + "RateDC"],
                f"{side}_discount_curve": r[p + "ValCurve"],
                f"{side}_forecast_curve": "" if fixed else r[p + "ProjCurve"],
                f"{side}_principal_exchange": "Yes",      # see [ASSUMPTION] above
            })
        trades.append(t)
    pd.DataFrame(trades).to_csv(os.path.join(out, "trades.csv"), index=False)
    return out


if __name__ == "__main__":
    out = export(I.load_inputs(), sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT)
    print("written", out)
