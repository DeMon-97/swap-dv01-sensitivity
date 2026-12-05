"""
server.py - the web app: a small Starlette JSON API around riskengine.api, plus the
static single-page front end in web/static/.

Run (from the mvp/ folder):
    python -m uvicorn web.server:app --host 127.0.0.1 --port 8501

Endpoints
    GET  /                       the page
    GET  /api/demos              the demo books (name, title, description, trade count)
    POST /api/run/demo/{name}    value a demo book
    POST /api/run/upload         value uploaded CSVs (multipart, field "files", repeated)
    GET  /api/export/{run_id}    Excel workbook of a finished run
    GET  /api/templates          the blank CSV templates as a zip
    GET  /healthz                liveness for Docker

Sharing with other computers
    Set APP_ACCESS_CODE to require a shared access code (sign-in page; see access.py).

Every run returns one JSON document with everything the four tabs need (see _payload).
Starlette is used directly (FastAPI is not needed for five routes); it, uvicorn and
python-multipart are the only web dependencies.
"""
from __future__ import annotations

import hashlib
import io
import os
import re
import statistics
import threading
import time
import uuid
import zipfile
from collections import OrderedDict

import numpy as np
from starlette.applications import Starlette
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from riskengine import api

HERE = os.path.dirname(os.path.abspath(__file__))
MVP = os.path.dirname(HERE)
STATIC = os.path.join(HERE, "static")
DEMO_DIR = os.path.join(MVP, "demo_data")
TEMPLATE_DIR = os.path.join(MVP, "templates")

MAX_UPLOAD_BYTES = 20 * 1024 * 1024          # per file; real books are far smaller
RUNS_KEPT = 20                               # finished runs kept for the Excel download
N_TIMED_REPRICES = 7                         # repricings timed for the bump estimate

_runs: "OrderedDict[str, api.Results]" = OrderedDict()
_runs_lock = threading.Lock()


# ======================================================================================
# Demo books
# ======================================================================================
def _demo_info(folder):
    """Title and one-line description from the book's README; trade count from trades.csv."""
    title, desc = folder, ""
    readme = os.path.join(DEMO_DIR, folder, "README.md")
    if os.path.exists(readme):
        lines = [l.strip() for l in open(readme, encoding="utf-8") if l.strip()]
        for l in lines:
            if l.startswith("# "):
                title = re.sub(r"^#\s*\d+\s*-\s*", "", l)
                break
        body = [l for l in lines if not l.startswith(("#", "**", "-"))]
        desc = body[0] if body else ""
    n = 0
    tp = os.path.join(DEMO_DIR, folder, "trades.csv")
    if os.path.exists(tp):
        n = sum(1 for l in open(tp, encoding="utf-8") if l.strip() and not l.startswith("#")) - 1
    return dict(id=folder, title=title, description=desc, trades=max(n, 0),
                running=os.path.exists(os.path.join(DEMO_DIR, folder, "fixings.csv")))


def _demo_folders():
    if not os.path.isdir(DEMO_DIR):
        return []
    return sorted(d for d in os.listdir(DEMO_DIR)
                  if os.path.isdir(os.path.join(DEMO_DIR, d)) and re.match(r"^\d\d_", d))


# ======================================================================================
# Run -> JSON
# ======================================================================================
def _f(x):
    """float, with NaN/inf -> None so the JSON stays valid."""
    x = float(x)
    return x if np.isfinite(x) else None


def _issues(issues):
    return [dict(severity=i.severity, file=i.file, row=i.row, column=i.column,
                 message=i.message) for i in issues]


def _timing(res):
    """AAD time as measured, and an ESTIMATE of bump-and-reprice.

    [ASSUMPTION] Bump-and-reprice is not run; it is estimated as
        2 x (number of quotes) x (time of one full revaluation),
    i.e. a central +/-1bp bump on every quote, each a full rebuild of all curves and a
    reprice of every trade. One revaluation is timed here on the same compiled pricer
    (median of N_TIMED_REPRICES), so both numbers come from identical code and hardware.
    """
    import jax.numpy as jnp
    comp, q = res._compiled, jnp.asarray(res._q)
    with comp.lock:
        ts = []
        for _ in range(N_TIMED_REPRICES):
            t0 = time.perf_counter()
            comp.engine.npv(q).block_until_ready()
            ts.append(time.perf_counter() - t0)
    one = statistics.median(ts)
    n = res.n_quotes
    return dict(aad_s=res.timings.get("dv01", 0.0), gamma_s=res.timings.get("gamma", 0.0),
                reprice_s=one, n_quotes=n,
                n_reprices=2 * n, bump_est_s=2 * n * one,
                compile_s=res.timings.get("compile", 0.0), cache_hit=res.cache_hit,
                total_s=res.timings.get("total", 0.0))


def _curves(res):
    """Per curve: pillars (tenor, instrument, quote, pillar date, zero) and a dense line."""
    eng = res._compiled.engine
    qdf = res.quotes
    out = []
    pos = 0
    for name in eng.names:
        c = eng.mkt.curves[name]
        n = len(c.keys)
        block = qdf.iloc[pos:pos + n].reset_index(drop=True)
        pos += n
        pil = res.zero_pillars[res.zero_pillars["curve"] == name].reset_index(drop=True)
        rows = []
        for i in range(len(pil)):
            h = c.order[i]                          # node i (sorted by date) <- quote h
            rows.append(dict(
                tenor=block.loc[h, "tenor"],
                instrument=block.loc[h, "instrument"] if "instrument" in block else "",
                quote=_f(block.loc[h, "rate"]),
                date=str(pil.loc[i, "date"]), t=_f(pil.loc[i, "t"]),
                zero=_f(pil.loc[i, "zero_rate"])))
        dense = res.zero_curve[res.zero_curve["curve"] == name]
        out.append(dict(name=name, currency=c.curr, type=c.curve_type, day_count=c.dc,
                        parents=list(c.parents), pillars=rows,
                        line=[[_f(t), _f(z)] for t, z in zip(dense["t"], dense["zero_rate"])]))
    return out


def _trades(res, book):
    raw = book.tables.get("trades")
    info = {}
    if raw is not None:
        for _, r in raw.iterrows():
            info[r.get("trade_id")] = r
    out = []
    for _, r in res.npv.iterrows():
        t = info.get(r["trade_id"])
        g = (lambda k: (t.get(k) if t is not None else "") or "")
        rec_fix = g("rec_rate_type") == "Fixed"
        out.append(dict(
            id=r["trade_id"], product=r["product"], currency=r["currency"],
            start=g("start_date"), maturity=g("maturity_date"),
            notional=_f(g("rec_notional") or 0),
            direction=("Receive fixed" if rec_fix else
                       "Pay fixed" if g("pay_rate_type") == "Fixed" else "Float/float"),
            npv=_f(r["npv"])))
    return out


def _payload(res, book):
    base = dict(ok=res.ok, book=res.book_name, error=res.error, issues=_issues(res.issues))
    if not res.ok:
        return base
    run_id = uuid.uuid4().hex[:12]
    with _runs_lock:
        _runs[run_id] = res
        while len(_runs) > RUNS_KEPT:
            _runs.popitem(last=False)
    keys = [[c, t] for c, t in zip(res.quotes["curve"], res.quotes["tenor"])]
    return dict(
        base, run_id=run_id, valuation_date=str(res.valuation_date),
        totals=[dict(currency=r["currency"], trades=int(r["trades"]), npv=_f(r["npv"]))
                for _, r in res.npv_by_ccy.iterrows()],
        trades=_trades(res, book),
        curves=_curves(res),
        quotes=keys,
        dv01=[[_f(v) for v in row] for row in np.asarray(res._aad)],   # [trade][quote], per 1bp
        gamma=[[_f(v) for v in row] for row in np.asarray(res._gamma)], # [trade][quote], per bp^2
        timing=_timing(res),
        max_residual=res.max_residual)


def _run(book):
    res = api.run_book(book)
    return JSONResponse(_payload(res, book))


# ======================================================================================
# Routes
# ======================================================================================
def _asset_version():
    """Short hash of app.css + app.js, added to their links in index.html so a browser
    never keeps an old copy after an update (they are otherwise cached by heuristics)."""
    h = hashlib.sha1()
    for f in ("app.css", "app.js"):
        with open(os.path.join(STATIC, f), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:10]


async def index(request):
    with open(os.path.join(STATIC, "index.html"), encoding="utf-8") as fh:
        page = fh.read()
    v = _asset_version()
    page = page.replace('/static/app.css"', f'/static/app.css?v={v}"').replace('/static/app.js"', f'/static/app.js?v={v}"')
    return HTMLResponse(page, headers={"Cache-Control": "no-cache"})


async def demos(request):
    return JSONResponse([_demo_info(d) for d in _demo_folders()])


def run_demo(request):                                 # sync: runs in the thread pool
    name = request.path_params["name"]
    if name not in _demo_folders():                     # only known folder names, no paths
        return JSONResponse(dict(ok=False, error="Unknown demo book."), status_code=404)
    info = _demo_info(name)
    book = api.load_book_from_folder(os.path.join(DEMO_DIR, name), name=info["title"])
    return _run(book)


async def run_upload(request):
    form = await request.form(max_files=10)
    files = {}
    for up in form.getlist("files"):
        if not hasattr(up, "read"):
            continue
        data = await up.read()
        if len(data) > MAX_UPLOAD_BYTES:
            return JSONResponse(dict(ok=False, error=f"{up.filename} is larger than 20 MB."),
                                status_code=413)
        files[os.path.basename(up.filename or "file.csv")] = data
    if not files:
        return JSONResponse(dict(ok=False, error="No files were uploaded."), status_code=400)
    book = api.load_book_from_uploads(files, name="Your uploaded book")
    from starlette.concurrency import run_in_threadpool
    return await run_in_threadpool(_run, book)


def export(request):
    with _runs_lock:
        res = _runs.get(request.path_params["run_id"])
    if res is None:
        return JSONResponse(dict(error="This result has expired. Run the book again."),
                            status_code=404)
    data = api.export_excel(res)
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", res.book_name).strip("_") or "book"
    return Response(data, media_type="application/vnd.openxmlformats-officedocument."
                                      "spreadsheetml.sheet",
                    headers={"Content-Disposition": f'attachment; filename="{safe}_risk.xlsx"'})


def templates(request):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(TEMPLATE_DIR)):
            if f.endswith((".csv", ".md")):
                z.write(os.path.join(TEMPLATE_DIR, f), f)
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="swap_risk_templates.zip"'})


async def healthz(request):
    return JSONResponse(dict(ok=True))


app = Starlette(routes=[
    Route("/", index),
    Route("/api/demos", demos),
    Route("/api/run/demo/{name}", run_demo, methods=["POST"]),
    Route("/api/run/upload", run_upload, methods=["POST"]),
    Route("/api/export/{run_id}", export),
    Route("/api/templates", templates),
    Route("/healthz", healthz),
    Mount("/static", StaticFiles(directory=STATIC), name="static"),
])

if os.environ.get("APP_ACCESS_CODE", "").strip():
    from web.access import AccessCode
    app = AccessCode(app, os.environ["APP_ACCESS_CODE"].strip())
