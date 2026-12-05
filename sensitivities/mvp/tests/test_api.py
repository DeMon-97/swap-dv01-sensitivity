"""
test_api.py - riskengine.api against the tiny illustrative fixture (tests/fixtures/api/)
and, when present, the demo books in mvp/demo_data/.

Run from sensitivities/:
    .venv/bin/python -m pytest mvp/tests/test_api.py -q
or without pytest:
    .venv/bin/python mvp/tests/test_api.py
"""
import glob
import io
import os
import sys
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MVP = os.path.dirname(HERE)
sys.path.insert(0, MVP)

from riskengine import api                                   # noqa: E402
from riskengine.engine import Engine, aad_dv01_curve_jacobian  # noqa: E402

FIX = os.path.join(HERE, "fixtures", "api")


def _fixture():
    return api.load_book_from_folder(FIX)


def test_run_fixture():
    res = api.run_book(_fixture())
    assert res.ok, res.error
    assert res.n_trades == 1 and res.n_quotes == 10
    assert list(res.npv.columns) == ["trade_id", "product", "currency", "npv"]
    assert np.isfinite(res.npv["npv"]).all()
    assert list(res.dv01.columns) == ["trade_id", "currency", "curve", "tenor", "dv01"]
    assert len(res.dv01) == res.n_trades * res.n_quotes
    assert "Total USD" in res.ladder.columns
    assert res.ladder.index.names == ["curve", "tenor"]
    # forward-starting 5Y receiver: risk concentrated in the 5Y bucket, negative (receive fixed)
    lad = res.ladder["FIX-OIS-1"]
    assert lad.abs().idxmax() == ("SOFR", "5Y") and lad[("SOFR", "5Y")] < 0
    assert res.max_residual < 1e-10
    assert len(res.zero_pillars) == 10 and len(res.zero_curve) > 50
    assert {"build", "compile", "npv", "dv01", "total"} <= set(res.timings)


def test_dv01_matches_engine_function():
    """api's once-jitted DV01 must equal engine.aad_dv01_curve_jacobian exactly."""
    res = api.run_book(_fixture())
    ref = aad_dv01_curve_jacobian(res._compiled.engine, q=res._q)["dv01"]
    assert np.max(np.abs(ref - res._aad)) < 1e-9


def test_accuracy_passes():
    acc = api.accuracy_check(_fixture())
    assert acc["pass"].all(), acc
    assert (acc["max_rel_diff"] < 1e-5).all()
    assert {"t_bump", "n_reprices"} <= set(acc.attrs)


def test_cache_hit_with_new_quotes_matches_fresh_engine():
    api.clear_cache()
    b = _fixture()
    first = api.run_book(b)
    assert not first.cache_hit and first.timings["compile"] > 0
    b.tables["quotes"]["rate"] = [f"{float(x) + 0.0025:.6f}" for x in b.tables["quotes"]["rate"]]
    second = api.run_book(b)
    assert second.cache_hit and second.timings["compile"] == 0
    assert not np.allclose(second.npv["npv"], first.npv["npv"])
    # uncached reference built from scratch for the shifted quotes
    mkt, trades, terms, _ = api._parse_and_build(b)
    eng = Engine(mkt, trades, terms)
    assert np.allclose(np.asarray(eng.npv(eng.q0)), second.npv["npv"], rtol=0, atol=1e-6)
    assert np.allclose(aad_dv01_curve_jacobian(eng)["dv01"], second._aad, rtol=0, atol=1e-8)


def test_uploads_route_equals_folder_route():
    files = {os.path.basename(p): open(p, "rb").read() for p in glob.glob(os.path.join(FIX, "*.csv"))}
    files["my_trades.csv"] = files.pop("trades.csv")           # loose name matching
    a = api.run_book(api.load_book_from_uploads(files))
    b = api.run_book(_fixture())
    assert a.ok, a.error
    assert np.allclose(a.npv["npv"], b.npv["npv"])


def test_missing_file_is_friendly():
    b = _fixture()
    b.tables["trades"] = None
    res = api.run_book(b)
    assert not res.ok and "Traceback" not in (res.error or "")
    assert api.has_errors(res.issues)


def test_bad_value_blocked_or_friendly():
    b = _fixture()
    b.tables["quotes"].loc[3, "tenor"] = "6Q"
    res = api.run_book(b)
    assert not res.ok and res.error and "Traceback" not in res.error
    # without validation the engine error must still be a sentence, not a traceback
    res2 = api.run_book(b, skip_validation=True)
    assert not res2.ok and "6Q" in res2.error


def test_exports():
    res = api.run_book(_fixture())
    acc = api.accuracy_check(res)
    x = api.export_excel(res, acc)
    sheets = pd.read_excel(io.BytesIO(x), sheet_name=None)
    assert {"summary", "npv", "dv01_ladder", "dv01_long", "zero_rates", "accuracy_check"} <= set(sheets)
    z = zipfile.ZipFile(io.BytesIO(api.export_csv_zip(res)))
    assert "npv.csv" in z.namelist()


def test_gamma_matches_full_revaluation():
    """N*DV01 + 1/2*N^2*gamma (all from the one AAD run) matches a full revaluation of a
    25bp move in each quote, and is much closer to it than N*DV01 alone."""
    import jax.numpy as jnp
    res = api.run_book(_fixture())
    assert res.ok, res.error
    eng, q = res._compiled.engine, np.asarray(res._q, float)
    base = np.asarray(eng.npv(jnp.asarray(q)))
    n = 25
    for i in range(len(q)):
        qb = q.copy(); qb[i] += n * 1e-4
        exact = np.asarray(eng.npv(jnp.asarray(qb))) - base
        lin = n * res._aad[:, i]
        quad = lin + 0.5 * n * n * res._gamma[:, i]
        scale = max(np.abs(exact).max(), 1.0)
        assert np.abs(quad - exact).max() <= 1e-4 * scale, (i, quad, exact)
        assert np.abs(quad - exact).max() <= np.abs(lin - exact).max() + 1e-6 * scale


def test_demo_books_if_present():
    """Every demo book (built by the demo-data session) runs and passes the accuracy check."""
    demos = sorted(d for d in glob.glob(os.path.join(MVP, "demo_data", "*")) if os.path.isdir(d))
    for d in demos:
        res = api.run_book(api.load_book_from_folder(d))
        assert res.ok, f"{os.path.basename(d)}: {res.error}"
        if res.n_trades <= 20:                     # bump check is O(quotes) reprices; keep it quick
            acc = api.accuracy_check(res)
            assert acc["pass"].all(), f"{os.path.basename(d)}:\n{acc}"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
