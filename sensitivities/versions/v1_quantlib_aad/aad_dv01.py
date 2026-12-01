"""
aad_dv01.py - STEP 3: bucketed DV01 by adjoint algorithmic differentiation (AAD).

Engine: QuantLibAAD 1.44 (= QuantLib-Risks; QuantLib 1.44 compiled with XAD, whose Real
type is an XAD active double). Its version matches the plain QuantLib 1.44 used for the
bump baseline, so the two methods share identical model code.

Procedure (one forward recording, then one reverse/adjoint pass per output):
  1. start a recording on an XAD tape;
  2. build the curves through the SAME curve_builder.build_market(), passing a quote
     factory that wraps each market quote in an XAD Real and registers it as a tape input
     (keyed by (curve, pillar));
  3. build the trades through the SAME pricer.build_trades() and evaluate every NPV
     -> this triggers all bootstraps (incl. parent curves) and records them on the tape;
  4. for each trade: clear adjoints, seed dNPV = 1, run computeAdjoints() once, and read
     dNPV/dq for EVERY quote at once. DV01 = dNPV/dq * 1bp.
     For cross-currency trades two extra passes give per-leg sensitivities in each leg's ccy.

[ASSUMPTION] Derivatives through the bootstrap's iterative root-finder are obtained by
recording the solver iterations on the tape (QuantLibAAD's default behaviour). At
convergence this matches the implicit-function derivative to within solver accuracy;
it is validated against bump-and-reprice in Steps 4-5.

[KNOWN ISSUE, found in Step 6] Do not run plain-QuantLib pricing BEFORE aad_dv01() in the
same Python process: the later adjoint pass then crashes (bus error). AAD first, or a separate
process per method (as build_output.py does), is safe and gives identical numbers.

Usage: python aad_dv01.py [curve ...]       (default: all curves, all trades + probes)
"""
import os
import sys
import time
import warnings

import pandas as pd

warnings.filterwarnings("ignore", category=DeprecationWarning)
import QuantLibAAD as qla                      # noqa: E402  (XAD-enabled QuantLib)
from xad.adj_1st import Real, Tape             # noqa: E402

from curve_builder import build_market         # noqa: E402
from inputs import load_inputs                 # noqa: E402
from pricer import build_trades                # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
BP = 1e-4


def val(x):
    """XAD Real -> float (plain floats pass through)."""
    return x.value if hasattr(x, "value") else float(x)


def aad_dv01(inputs, curves=None, trade_ids=None, risk_curves=None):
    """
    Returns dict: dv01 / leg_r / leg_p DataFrames (rows = trade, cols = (curve, pillar)),
    base NPVs, and timings: t_record (build + bootstrap + price, recorded),
    t_adjoint (all reverse passes), n_passes, tape_memory_bytes.
    """
    # XAD requires inputs to be registered BEFORE tape.newRecording(); inputs registered
    # afterwards get zero adjoints (verified). Quotes are created inside build_market, so
    # first do a cheap lazy pre-build (no bootstrap is triggered) to learn every
    # (curve, pillar) key and value, register them all, then record the real build.
    t0 = time.perf_counter()
    pre = build_market(inputs, qla, curves=curves)
    quote_vals = {k: val(pre.get_value(k)) for k in pre.quotes}
    del pre
    t_prebuild = time.perf_counter() - t0
    with Tape() as tape:
        reals = {k: Real(v) for k, v in quote_vals.items()}
        tape.registerInputs(list(reals.values()))
        tape.newRecording()

        def make_quote(key, v):
            assert abs(v - quote_vals[key]) < 1e-15, key   # same quote, same value
            return qla.SimpleQuote(reals[key])

        t1 = time.perf_counter()
        mkt = build_market(inputs, qla, curves=curves, make_quote=make_quote)
        trades = build_trades(inputs, mkt, ids=trade_ids)
        t_setup = time.perf_counter() - t1           # curve + trade construction
        t1 = time.perf_counter()
        tids = list(trades)
        npv = {t: trades[t].npv() for t in tids}          # forward sweep (recorded)
        pvr = {t: trades[t].pv_r() for t in tids}
        pvp = {t: trades[t].pv_p() for t in tids}
        for t in tids:
            tape.registerOutput(npv[t])
        xccy = [t for t in tids if trades[t].r_ccy != trades[t].p_ccy]
        for t in xccy:
            tape.registerOutput(pvr[t]); tape.registerOutput(pvp[t])
        t_first = time.perf_counter() - t1           # bootstraps + pricing, recorded on tape
        t_record = time.perf_counter() - t0

        keys = mkt.quote_keys(risk_curves)

        def adjoint(output):
            tape.clearDerivatives()
            output.derivative = 1.0
            tape.computeAdjoints()
            return {k: reals[k].derivative * BP for k in keys}

        t0 = time.perf_counter()
        dv01 = {t: adjoint(npv[t]) for t in tids}
        t_adj_npv = time.perf_counter() - t0
        leg_r = {t: adjoint(pvr[t]) for t in xccy}
        leg_p = {t: {k: -v for k, v in adjoint(pvp[t]).items()} for t in xccy}
        t_adjoint = time.perf_counter() - t0
        mem = tape.getMemory()

    to_df = lambda d: (pd.DataFrame(d).T.reindex(columns=keys)
                       .rename_axis(columns=["curve", "pillar"]))
    return dict(dv01=to_df(dv01).reindex(tids), leg_r=to_df(leg_r) if leg_r else None,
                leg_p=to_df(leg_p) if leg_p else None,
                base=pd.Series({t: val(v) for t, v in npv.items()}),
                t_record=t_record, t_prebuild=t_prebuild, t_setup=t_setup, t_first_price=t_first,
                t_adjoint=t_adjoint, t_adjoint_npv=t_adj_npv,
                n_passes=len(tids) + 2 * len(xccy), tape_memory_bytes=mem, n_inputs=len(reals))


def flat(df):
    out = df.copy()
    out.columns = [f"{c}|{p}" for c, p in df.columns]
    return out


def run_set(inputs, curves, suffix, title):
    print(f"\n######## {title} ########")
    res = aad_dv01(inputs, curves=curves)
    os.makedirs(OUT, exist_ok=True)
    flat(res["dv01"]).to_csv(os.path.join(OUT, f"aad_dv01{suffix}.csv"))
    if res["leg_r"] is not None:
        flat(res["leg_r"]).to_csv(os.path.join(OUT, f"aad_dv01_leg_receive{suffix}.csv"))
        flat(res["leg_p"]).to_csv(os.path.join(OUT, f"aad_dv01_leg_pay{suffix}.csv"))
    print(f"inputs on tape: {res['n_inputs']} | record (build+bootstrap+price): {res['t_record']:.3f}s | "
          f"{res['n_passes']} adjoint passes: {res['t_adjoint']*1e3:.1f} ms | "
          f"tape memory {res['tape_memory_bytes']/1e6:.1f} MB")
    print("Base NPVs: " + ", ".join(f"{t}={v:,.2f}" for t, v in res["base"].items()))
    pd.set_option("display.width", 220); pd.set_option("display.float_format", "{:,.2f}".format)
    print(res["dv01"].T.groupby(level="curve", sort=False).sum().T.to_string())
    return res


def main():
    from probes import with_probes_only
    curves = sys.argv[1:] or None
    inputs = load_inputs()
    run_set(inputs, curves, "", "REAL TRADES (AAD)")
    run_set(with_probes_only(inputs), curves, "_probes", "PROBE TRADES (AAD, validation only)")


if __name__ == "__main__":
    main()
