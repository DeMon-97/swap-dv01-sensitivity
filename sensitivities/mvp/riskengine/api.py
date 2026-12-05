"""
api.py - the only engine surface the web app touches.

    load_book_from_folder(path)          -> Book
    load_book_from_uploads({name: bytes}) -> Book
    validate(book)                       -> list[Issue]   (empty if validate.py is absent)
    run_book(book)                       -> Results       (never raises; Results.error is a
                                                            plain-English message on failure)
    accuracy_check(book_or_results)      -> DataFrame     (AAD vs bump-and-reprice per trade)
    export_excel(results) / export_csv_zip(results) -> bytes

Design notes
  * A Book keeps the raw ALL-STRING tables exactly as uploaded. Validation runs on those; the
    engine parses them through csv_io (one parsing route for folders and uploads alike).
  * Compiled engines are cached by BOOK LAYOUT = every input except the quote values
    (curves, quote rows minus `rate`, holidays, fixings, trades). The engine's cashflow and
    curve "terms" depend only on dates/conventions/notionals, so a new set of quote values
    re-uses the compiled JAX functions and skips the ~seconds of tracing + XLA compile.
    [ASSUMPTION] Quote values enter the engine only through q (true for engine.py today:
    Terms hold dates and coefficients, never quote rates). The test suite checks that a
    cache hit with shifted quotes matches a fresh, uncached engine.
  * DV01 = curve-Jacobian AAD (dNPV/dz . dz/dq), the same maths as
    engine.aad_dv01_curve_jacobian, but jitted ONCE per cached engine (the engine function
    re-jits a new closure on every call). Units: NPV currency per +1bp in each quote.
  * Gamma (convexity) = d2 NPV / dq_i^2 per (1bp)^2 for every trade and quote, from
    engine.gamma_diag (forward-over-forward AD through the implicit-function rule), also
    jitted once per cached engine. Change in value for a move of N bp in one quote:
        dV ~= N * DV01 + 1/2 * N^2 * gamma
    [ASSUMPTION] Each quote moves on its own (diagonal gamma); cross-gammas between two
    quotes moving together are not computed.
  * Errors: anything raised while building or pricing is turned into a short sentence.
    No tracebacks reach the UI.
"""
from __future__ import annotations

import hashlib
import io
import os
import re
import tempfile
import threading
import time
import zipfile
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import csv_io
from . import market as M
from .schema import (CURVE_COLUMNS, FIXING_COLUMNS, HOLIDAY_COLUMNS, QUOTE_COLUMNS,
                     TRADE_COLUMNS)

# validate.py is written by a parallel session; degrade gracefully if it is missing/broken.
try:
    from . import validate as _V
except Exception:                                   # pragma: no cover - depends on checkout
    _V = None

# The book's files: key -> (file name, required?, columns)
FILES = {
    "curves": ("curves.csv", True, CURVE_COLUMNS),
    "quotes": ("quotes.csv", True, QUOTE_COLUMNS),
    "holidays": ("holidays.csv", False, HOLIDAY_COLUMNS),
    "fixings": ("fixings.csv", False, FIXING_COLUMNS),
    "trades": ("trades.csv", True, TRADE_COLUMNS),
}

# Accuracy-check tolerances. AAD is exact at the solution; a central 1bp bump differs from it
# only by O(h^2) convexity terms, so agreement should be far inside these.
# [ASSUMPTION] Pass if, for every quote, |AAD - bump| <= max(ABS_TOL, REL_TOL * the trade's
# largest |DV01| bucket). REL_TOL = 0.1% of the biggest bucket; ABS_TOL = 0.01 currency units.
ACC_REL_TOL = 1e-3
ACC_ABS_TOL = 1e-2

CACHE_SIZE = 8                                      # compiled book layouts kept in memory


# ======================================================================================
# Book
# ======================================================================================
@dataclass
class Book:
    name: str
    tables: dict                    # key -> raw DataFrame (all strings) or None if absent
    source: str = ""                # "folder: <path>" or "upload"
    load_errors: list = field(default_factory=list)   # files that could not be read at all

    def present(self):
        return [k for k, v in self.tables.items() if v is not None]


def _read_raw(buf_or_path):
    """Read a CSV as all strings, blanks stay '' (what validate_book expects)."""
    try:
        from .csv_io import drop_comment_rows      # skip '#' template example rows
        return drop_comment_rows(pd.read_csv(buf_or_path, dtype=str, keep_default_na=False,
                                             encoding="utf-8-sig"))
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def load_book_from_folder(path, name=None) -> Book:
    tables, errs = {}, []
    for key, (fname, _, _) in FILES.items():
        p = os.path.join(path, fname)
        if not os.path.exists(p):
            tables[key] = None
            continue
        try:
            tables[key] = _read_raw(p)
        except Exception as e:                                # unreadable file
            tables[key] = None
            errs.append(f"{fname}: could not be read as CSV ({_short(e)})")
    return Book(name or os.path.basename(os.path.normpath(path)), tables,
                f"folder: {path}", errs)


def _key_for_filename(fname):
    """'trades.csv' -> 'trades'. Also accepts e.g. 'book1_trades.csv' or 'Trades (2).csv'.
    [ASSUMPTION] A file is matched by the expected name appearing in its file name."""
    stem = re.sub(r"\.csv$", "", os.path.basename(fname).strip().lower())
    if stem in FILES:
        return stem
    hits = [k for k in FILES if re.search(rf"(^|[^a-z]){k}([^a-z]|$)", stem)]
    return hits[0] if len(hits) == 1 else stem


def load_book_from_uploads(files: dict, name="Uploaded book") -> Book:
    """files: {file name: bytes}. Unknown file names are kept so validation can warn."""
    tables = {k: None for k in FILES}
    errs = []
    for fname, data in files.items():
        key = _key_for_filename(fname)
        try:
            tables[key] = _read_raw(io.BytesIO(data))
        except Exception as e:
            errs.append(f"{fname}: could not be read as CSV ({_short(e)})")
    return Book(name, tables, "upload", errs)


# ======================================================================================
# Validation
# ======================================================================================
@dataclass
class _LoadIssue:                     # same fields as validate.Issue, used when it is absent
    file: str
    row: object
    column: object
    severity: str
    message: str


def validate(book: Book) -> list:
    """All issues for the book. Missing validate.py -> only basic presence checks."""
    issues = [_LoadIssue(m.split(":")[0], None, None, "error", m) for m in book.load_errors]
    if _V is not None:
        try:
            issues += _V.validate_book({k: v for k, v in book.tables.items()})
            return issues
        except Exception as e:                            # validator bug: do not block the run
            issues.append(_LoadIssue("(validation)", None, None, "warning",
                                     f"The validator stopped unexpectedly ({_short(e)}); "
                                     f"the engine will still check the book."))
    for key, (fname, required, _) in FILES.items():
        if required and book.tables.get(key) is None:
            issues.append(_LoadIssue(fname, None, None, "error", f"{fname}: file is missing."))
    return issues


def has_errors(issues) -> bool:
    return any(i.severity == "error" for i in issues)


def issues_frame(issues) -> pd.DataFrame:
    if _V is not None and all(isinstance(i, _V.Issue) for i in issues):
        return _V.issues_to_frame(issues)
    cols = ["severity", "file", "row", "column", "message"]
    return pd.DataFrame([{c: getattr(i, c) for c in cols} for i in issues], columns=cols)


# ======================================================================================
# Compiled-engine cache
# ======================================================================================
class _Compiled:
    """One engine + its jitted functions. Compile happens on the first call of each."""

    def __init__(self, engine):
        import jax
        from .engine import BP
        self.engine = engine
        self.compiled = False

        @jax.jit
        def dv01(q):        # same maths as engine.aad_dv01_curve_jacobian, jitted once
            Jq = jax.jacrev(engine._z_flat)(q)               # (nodes, quotes)  bootstrap
            Jz = jax.jacfwd(engine._npv_from_z)(engine._z_flat(q))   # (trades, nodes) pricing
            return Jz @ Jq * BP

        self.dv01 = dv01
        self.gamma = jax.jit(engine.gamma_diag)              # (trades, quotes) per bp^2
        self.lock = threading.Lock()                         # one run per engine at a time


_cache: "OrderedDict[str, _Compiled]" = OrderedDict()
_cache_lock = threading.Lock()


def _layout_key(book: Book) -> str:
    """Hash of everything except the quote values."""
    h = hashlib.sha256()
    for key in FILES:
        df = book.tables.get(key)
        if df is None:
            h.update(f"<{key}:none>".encode()); continue
        if key == "quotes" and "rate" in df.columns:
            df = df.drop(columns=["rate"])
        h.update(f"<{key}>".encode())
        h.update(df.to_csv(index=False).encode())
    return h.hexdigest()


def clear_cache():
    with _cache_lock:
        _cache.clear()


def cache_info():
    with _cache_lock:
        return {"layouts": len(_cache), "max": CACHE_SIZE}


# ======================================================================================
# Results
# ======================================================================================
@dataclass
class Results:
    ok: bool
    book_name: str
    error: str | None = None                      # plain-English reason when ok is False
    issues: list = field(default_factory=list)
    valuation_date: object = None
    npv: pd.DataFrame | None = None               # trade_id, product, currency, npv
    npv_by_ccy: pd.DataFrame | None = None        # currency, trades, npv
    dv01: pd.DataFrame | None = None              # tidy: trade_id, currency, curve, tenor, dv01
    ladder: pd.DataFrame | None = None            # index (curve, tenor) in quote order;
                                                  # one column per trade + "Total <CCY>" columns
    quotes: pd.DataFrame | None = None            # curve, tenor, instrument, rate (as input)
    zero_pillars: pd.DataFrame | None = None      # curve, date, t, zero_rate (pillar nodes)
    zero_curve: pd.DataFrame | None = None        # curve, date, t, zero_rate (dense, for lines)
    timings: dict = field(default_factory=dict)   # seconds: build, compile, npv, dv01, total
    cache_hit: bool = False
    max_residual: float | None = None             # worst bootstrap repricing error (rate units)
    notes: list = field(default_factory=list)
    # internal handles for accuracy_check (not part of the display contract)
    _compiled: object = None
    _q: object = None
    _aad: object = None
    _gamma: object = None                         # (trades, quotes), NPV per (1bp)^2

    @property
    def n_trades(self):
        return 0 if self.npv is None else len(self.npv)

    @property
    def n_quotes(self):
        return 0 if self.quotes is None else len(self.quotes)


def _short(e, n=300):
    s = str(e).strip().strip("'\"") or type(e).__name__
    return s if len(s) <= n else s[:n] + "..."


def _friendly(e, stage):
    """Exception -> one sentence for an analyst."""
    if isinstance(e, M.MissingFixings):
        return f"Missing fixings for a running trade. {_short(e)}"
    if isinstance(e, FileNotFoundError):
        return f"A required file is missing: {os.path.basename(str(e.filename or e))}."
    if isinstance(e, (ValueError, KeyError, TypeError)):
        what = f"unknown name {_short(e)}" if isinstance(e, KeyError) else _short(e)
        return f"Could not {stage}: {what}. Check the files against the templates."
    return f"Unexpected problem while trying to {stage} ({type(e).__name__}: {_short(e)})."


def _write_tables(book, folder):
    for key, (fname, _, _) in FILES.items():
        df = book.tables.get(key)
        if df is not None:
            df.to_csv(os.path.join(folder, fname), index=False)


def _parse_and_build(book):
    """Raw tables -> (Market, trades, Terms, trades_df) through the normal csv_io route."""
    with tempfile.TemporaryDirectory() as d:
        _write_tables(book, d)
        md = csv_io.load_market(d)
        tdf = csv_io.load_trades(os.path.join(d, "trades.csv"))
    ccys = set(tdf["rec_currency"]) | set(tdf["pay_currency"])
    mkt = M.build_market(md, ccys)
    trades, terms = M.build_trades(mkt, tdf)
    if not trades:
        raise ValueError("trades.csv has no trades")
    return mkt, trades, terms, tdf


def run_book(book: Book, skip_validation=False) -> Results:
    """Validate, build, price and compute AAD DV01. Never raises."""
    t_all = time.perf_counter()
    res = Results(ok=False, book_name=book.name)
    try:
        res.issues = [] if skip_validation else validate(book)
    except Exception as e:                                  # belt and braces
        res.notes.append(f"Validation skipped ({_short(e)}).")
    if _V is None:
        res.notes.append("Detailed validation is not installed; the engine checks the book instead.")
    if has_errors(res.issues):
        n = sum(i.severity == "error" for i in res.issues)
        res.error = f"The book has {n} validation error(s). Fix them and run again."
        return res

    # ---- build (python: schedules, calendars, cashflow terms) ----
    t0 = time.perf_counter()
    try:
        mkt, trades, terms, tdf = _parse_and_build(book)
    except Exception as e:
        res.error = _friendly(e, "read and build the book")
        return res
    t_build = time.perf_counter() - t0

    # ---- compiled engine: cache by layout ----
    key = _layout_key(book)
    try:
        from .engine import Engine
        with _cache_lock:
            comp = _cache.get(key)
            if comp is not None:
                _cache.move_to_end(key)
        hit = comp is not None and comp.compiled and comp.engine.keys == mkt.quote_keys()
        if not hit:
            comp = _Compiled(Engine(mkt, trades, terms))
        q = np.asarray(mkt.quote_values(), float)
        eng = comp.engine
        with comp.lock:
            import jax.numpy as jnp
            qj = jnp.asarray(q)
            t_compile = 0.0
            if not comp.compiled:                           # first call = trace + XLA compile
                t0 = time.perf_counter()
                eng.npv(qj).block_until_ready(); comp.dv01(qj).block_until_ready()
                comp.gamma(qj).block_until_ready()
                eng.curves(qj)
                t_compile = time.perf_counter() - t0
                comp.compiled = True
            t0 = time.perf_counter(); npv = np.asarray(eng.npv(qj).block_until_ready())
            t_npv = time.perf_counter() - t0
            t0 = time.perf_counter(); J = np.asarray(comp.dv01(qj).block_until_ready())
            t_dv01 = time.perf_counter() - t0
            t0 = time.perf_counter(); G = np.asarray(comp.gamma(qj).block_until_ready())
            t_gamma = time.perf_counter() - t0
            zs = [np.asarray(z) for z in eng.curves(qj)]
            resid = eng.max_residual(q)
        if not hit:
            with _cache_lock:
                _cache[key] = comp
                while len(_cache) > CACHE_SIZE:
                    _cache.popitem(last=False)
    except Exception as e:
        res.error = _friendly(e, "price the book")
        return res

    if not np.all(np.isfinite(npv)) or not np.all(np.isfinite(J)) or not np.all(np.isfinite(G)):
        res.error = ("The curves could not be built from these quotes (the bootstrap did not "
                     "converge). Check for rates in percent instead of decimals, or extreme values.")
        return res

    # ---- tables ----
    keys = eng.keys
    ids = [t.id for t in trades]
    ccy = [t.r_ccy for t in trades]
    product = dict(zip(tdf["trade_id"], tdf["product"]))
    res.valuation_date = mkt.eval_date
    res.npv = pd.DataFrame({"trade_id": ids, "product": [product.get(i) for i in ids],
                            "currency": ccy, "npv": npv})
    res.npv_by_ccy = (res.npv.groupby("currency", sort=True)
                      .agg(trades=("trade_id", "size"), npv=("npv", "sum")).reset_index())

    curves = [k[0] for k in keys]; tenors = [k[1] for k in keys]
    res.dv01 = pd.DataFrame({
        "trade_id": np.repeat(ids, len(keys)), "currency": np.repeat(ccy, len(keys)),
        "curve": curves * len(ids), "tenor": tenors * len(ids), "dv01": J.reshape(-1)})
    lad = pd.DataFrame(J.T, index=pd.MultiIndex.from_tuples(keys, names=["curve", "tenor"]),
                       columns=ids)
    for c in sorted(set(ccy)):                     # never add DV01s across currencies
        lad[f"Total {c}"] = lad[[i for i, cc in zip(ids, ccy) if cc == c]].sum(axis=1)
    res.ladder = lad

    qdf = book.tables["quotes"]
    res.quotes = pd.DataFrame({"curve": curves, "tenor": tenors, "rate": q})
    if qdf is not None and len(qdf) == len(keys):
        res.quotes.insert(2, "instrument", qdf["instrument"].values)

    res.zero_pillars, res.zero_curve = _zero_tables(eng, zs)
    res.max_residual = max(resid.values()) if resid else None
    res.timings = dict(build=t_build, compile=t_compile, npv=t_npv, dv01=t_dv01, gamma=t_gamma,
                       total=time.perf_counter() - t_all)
    res.cache_hit = hit
    res._compiled, res._q, res._aad, res._gamma = comp, q, J, G
    res.ok = True
    return res


def _zero_tables(eng, zs, n_dense=200):
    """Pillar zero rates and a dense line (continuously compounded, curve day count)."""
    import jax.numpy as jnp
    from .engine import zero_rate
    pil, dense = [], []
    for name, z in zip(eng.names, zs):
        c = eng.mkt.curves[name]
        T = eng.Ts[eng.cid[name]]
        for d, t, zz in zip(c.pillar_dates, T[1:], z):
            pil.append((name, d, t, float(zz)))
        ref = pd.Timestamp(c.ref)
        days = np.linspace(1, (pd.Timestamp(c.pillar_dates[-1]) - ref).days, n_dense).round()
        dates = sorted({(ref + pd.Timedelta(days=int(x))).date() for x in days})
        tt = np.array([c.time(d) for d in dates])
        zr = np.asarray(zero_rate(jnp.asarray(T), jnp.asarray(z), jnp.asarray(tt)))
        dense += [(name, d, t, float(r)) for d, t, r in zip(dates, tt, zr)]
    cols = ["curve", "date", "t", "zero_rate"]
    return pd.DataFrame(pil, columns=cols), pd.DataFrame(dense, columns=cols)


# ======================================================================================
# Accuracy check: AAD vs bump-and-reprice
# ======================================================================================
def accuracy_check(book_or_results, rel_tol=ACC_REL_TOL, abs_tol=ACC_ABS_TOL) -> pd.DataFrame:
    """Per trade: largest |DV01| bucket, max |AAD - bump| and max relative difference
    (diff / largest bucket), pass/fail. Bump = central difference, +/-1bp on each quote,
    through the same (cached) compiled pricer. Timings in df.attrs.
    Raises ValueError with a plain message if the book cannot be run."""
    res = book_or_results if isinstance(book_or_results, Results) else run_book(book_or_results)
    if not res.ok:
        raise ValueError(res.error or "The book could not be run.")
    from .engine import bump_dv01
    comp = res._compiled
    with comp.lock:
        b = bump_dv01(comp.engine, q=res._q)
    A, B = res._aad, b["dv01"]
    diff = np.abs(A - B)
    scale = np.max(np.abs(A), axis=1)
    max_abs = diff.max(axis=1)
    max_rel = max_abs / np.where(scale > 0, scale, 1.0)
    passed = max_abs <= np.maximum(abs_tol, rel_tol * scale)
    worst = [f"{res.dv01['curve'].iloc[j]} {res.dv01['tenor'].iloc[j]}"
             for j in diff.argmax(axis=1)]
    out = pd.DataFrame({
        "trade_id": res.npv["trade_id"], "currency": res.npv["currency"],
        "largest_dv01": scale, "max_abs_diff": max_abs, "max_rel_diff": max_rel,
        "worst_quote": worst, "pass": passed})
    out.attrs.update(t_bump=b["t_bump"], n_reprices=b["n_reprices"], t_aad=res.timings["dv01"],
                     rel_tol=rel_tol, abs_tol=abs_tol)
    return out


# ======================================================================================
# Export
# ======================================================================================
def _export_tables(res: Results, accuracy=None):
    t = OrderedDict()
    t["summary"] = pd.DataFrame({
        "item": ["book", "valuation_date", "trades", "quotes", "run_time_s", "compile_time_s"],
        "value": [res.book_name, str(res.valuation_date), res.n_trades, res.n_quotes,
                  round(res.timings.get("total", 0), 3), round(res.timings.get("compile", 0), 3)]})
    t["npv_by_currency"] = res.npv_by_ccy
    t["npv"] = res.npv
    t["dv01_ladder"] = res.ladder.reset_index()
    t["dv01_long"] = res.dv01
    if res._gamma is not None:                     # same layout as dv01_ladder
        g = res.ladder[[]].copy()
        ids = list(res.npv["trade_id"])
        for j, i in enumerate(ids):
            g[i] = res._gamma[j]
        for c in sorted(set(res.npv["currency"])):
            g[f"Total {c}"] = g[[i for i, cc in zip(ids, res.npv["currency"]) if cc == c]].sum(axis=1)
        t["gamma_ladder_per_bp2"] = g.reset_index()
    t["zero_rates"] = res.zero_pillars
    t["quotes"] = res.quotes
    if accuracy is not None:
        t["accuracy_check"] = accuracy
    if res.issues:
        t["validation"] = issues_frame(res.issues)
    return t


def export_excel(res: Results, accuracy=None) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df in _export_tables(res, accuracy).items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
    return buf.getvalue()


def export_csv_zip(res: Results, accuracy=None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, df in _export_tables(res, accuracy).items():
            z.writestr(f"{name}.csv", df.to_csv(index=False))
    return buf.getvalue()
