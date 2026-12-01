"""
inputs.py - read every sheet the model needs from the workbook ONCE and cache it.

The workbook is ~100 MB, so each pd.read_excel costs seconds. Risk runs rebuild curves
many times, so we read once and pickle the DataFrames (cache invalidated on file mtime).
Pure data - no QuantLib objects here, so the same inputs feed plain QuantLib and
QuantLib-Risks (XAD) builds.
"""
import os
import pickle
import warnings

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
# Market-data workbook (not in the repository). Default: valuation_workbook.xlsx in the
# project folder; set the DV01_WORKBOOK environment variable to use another path.
WORKBOOK = os.environ.get("DV01_WORKBOOK", os.path.join(PROJ, "valuation_workbook.xlsx"))
CACHE = os.path.join(HERE, "cache", "inputs.pkl")

# Same sheet order as mktc_list in ValuationModel-SEP-01.py. Order matters: later curves
# (ESTR-6M, the CSA curves) take earlier curves as discount / base curves.
CURVE_SHEETS = ["MKTC", "MKTC2", "MKTC3", "MKTC4", "MKTC5", "MKTC6"]


def load_inputs(workbook=WORKBOOK, use_cache=True):
    """Return dict of DataFrames: control, curves{sheet: df}, swaps, holcals, histrates."""
    mtime = os.path.getmtime(workbook)
    if use_cache and os.path.exists(CACHE):
        with open(CACHE, "rb") as fh:
            cached = pickle.load(fh)
        if cached.get("_mtime") == mtime and cached.get("_path") == workbook:
            return cached

    warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")
    rd = lambda s: pd.read_excel(workbook, sheet_name=s, engine="openpyxl")
    data = {
        "_mtime": mtime,
        "_path": workbook,
        "control": rd("Control"),
        "curves": {s: rd(s) for s in CURVE_SHEETS},
        "swaps": rd("Swaps"),
        "holcals": rd("holcals"),
        "histrates": rd("histrates"),
    }
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, "wb") as fh:
        pickle.dump(data, fh)
    return data
