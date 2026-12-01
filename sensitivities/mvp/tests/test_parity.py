"""
test_parity.py - the CSV route must reproduce the validated workbook route.

Workbook route: inputs.py -> v2_jax/market_v2 -> v2_jax/engine_v2   (validated vs v1/QuantLib)
CSV route:      workbook_to_csv -> riskengine.csv_io -> riskengine.market -> riskengine.engine

Checks, in order of where a mismatch would come from:
  1. quote keys and values (same 127 quotes, same order)
  2. curve pillar dates and every curve-helper term (coefficients, dates, curves)
  3. every trade cashflow term
  4. NPVs and curve-Jacobian DV01 (must agree to round-off; they are the same arithmetic)

Needs the workbook locally. Run from sensitivities/:
    .venv/bin/python mvp/tests/test_parity.py
"""
import os
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MVP = os.path.dirname(HERE)
SENS = os.path.dirname(MVP)
sys.path[:0] = [SENS, os.path.join(SENS, "v2_jax"), MVP, os.path.join(MVP, "tools")]

import engine_v2 as E2                                  # noqa: E402
import inputs as I                                      # noqa: E402
import market_v2 as M2                                  # noqa: E402
import workbook_to_csv as W                             # noqa: E402
from riskengine import csv_io                           # noqa: E402
from riskengine import engine as E3                     # noqa: E402
from riskengine import market as M3                     # noqa: E402

TOL = 1e-12   # relative; identical arithmetic, so anything above round-off is a real bug


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / max(1.0, float(np.max(np.abs(b)))))


def test_parity():
    inp = I.load_inputs()

    # workbook route (v2 as validated)
    mkt2 = M2.build_market(inp)
    tr2, terms2 = M2.build_trades(inp, mkt2)
    eng2 = E2.Engine(mkt2, tr2, terms2)

    # CSV route
    with tempfile.TemporaryDirectory() as d:
        W.export(inp, d)
        md = csv_io.load_market(d)
        tdf = csv_io.load_trades(os.path.join(d, "trades.csv"))
    ccys = set(tdf["rec_currency"]) | set(tdf["pay_currency"])
    mkt3 = M3.build_market(md, ccys)
    tr3, terms3 = M3.build_trades(mkt3, tdf)
    eng3 = E3.Engine(mkt3, tr3, terms3)

    res = {}
    # 1. quotes
    assert eng2.keys == eng3.keys, "quote keys differ"
    res["quotes"] = rel(eng3.q0, eng2.q0)
    # 2. curves
    assert list(mkt2.curves) == list(mkt3.curves), "curve build order differs"
    for n in mkt2.curves:
        c2, c3 = mkt2.curves[n], mkt3.curves[n]
        assert c2.pillar_dates == c3.pillar_dates, f"{n}: pillar dates differ"
        assert c2.order == c3.order, f"{n}: helper order differs"
        assert [(g, p, f) for g, p, _, f in c2.terms.rows] == [(g, p, f) for g, p, _, f in c3.terms.rows], \
            f"{n}: curve terms (dates/curves) differ"
        res[f"terms {n}"] = rel([r[2] for r in c3.terms.rows], [r[2] for r in c2.terms.rows])
    # 3. trades
    assert [(g, p, f) for g, p, _, f in terms2.rows] == [(g, p, f) for g, p, _, f in terms3.rows], \
        "trade terms (dates/curves) differ"
    res["trade terms"] = rel([r[2] for r in terms3.rows], [r[2] for r in terms2.rows])
    # 4. results
    res["npv"] = rel(eng3.npv(eng3.q0), eng2.npv(eng2.q0))
    t0 = time.perf_counter()
    d3 = E3.aad_dv01_curve_jacobian(eng3)["dv01"]
    t3 = time.perf_counter() - t0
    d2 = E2.aad_dv01_curve_jacobian(eng2)["dv01"]
    res["dv01"] = rel(d3, d2)

    for k, v in res.items():
        print(f"  {k:<28} max rel diff {v:.1e}")
    print(f"  trades {len(tr3)}, quotes {len(eng3.keys)}, CSV-route DV01 incl. compile {t3:.2f}s")
    bad = {k: v for k, v in res.items() if v > TOL}
    assert not bad, f"parity FAILED: {bad}"
    print("PARITY PASS")


if __name__ == "__main__":
    test_parity()
