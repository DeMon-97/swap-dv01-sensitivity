"""
compare_v1_v2.py - v1 (QuantLib + QuantLibAAD) vs v2 (QuantLib-free, JAX): DV01 accuracy and
speed, on the real book, the validation probes, and synthetic books of 8-1000 trades.

Every method runs in its own fresh process (v1's two QuantLib libraries must not share a
process; v2 must run without QuantLib loaded at all - asserted in the v2 worker).

Methods
  v1 bump    QuantLib, central difference +/-1bp (and 10bp for the converged/Richardson value)
  v1 AAD     QuantLibAAD/XAD: one recorded build+price, one reverse pass per trade
  v2 AAD     JAX reverse mode through the whole model (jax.jacrev), one sweep per trade
  v2 AAD-CJ  JAX, chain rule at the curves: dz/dq once (implicit-function VJPs through the
             bootstrap) x dNPV/dz per trade (forward mode over curve nodes)
  v2 bump    v2's own central-difference bump (internal cross-check only)
All use bootstrap tolerance 1e-15 for v1 (Steps 4-6 setting); v2 Newton to its rounding floor.

Usage (from sensitivities/):  .venv/bin/python v2_jax/compare_v1_v2.py
Outputs: output_v2/compare_*.csv and v1_vs_v2_comparison.xlsx
"""
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT]

import numpy as np          # noqa: E402
import pandas as pd         # noqa: E402

OUT = os.path.join(ROOT, "output_v2")
XLSX = os.path.join(ROOT, "v1_vs_v2_comparison.xlsx")
ACC = 1e-15
BP = 1e-4
NOISE, REL_GATE, ABS_GATE = 1.0, 1e-6, 1e-4
N_SCALING = [8, 25, 50, 100, 250, 500, 1000]
REPEATS = 3


# ------------------------------- workers (fresh processes) -------------------------------
def _inputs(book):
    from inputs import load_inputs
    from probes import with_probes_only
    inp = load_inputs()
    if book == "probe":
        return with_probes_only(inp)
    if isinstance(book, int):
        from bench_scaling import synthetic_book
        inp = dict(inp); inp["swaps"] = synthetic_book(inp["swaps"], book)
    return inp


def w_v1_bump(book, h):
    import QuantLib as ql
    import curve_builder as cb
    from bump_dv01 import bump_dv01
    cb.BOOTSTRAP_ACCURACY = ACC
    inp = _inputs(book)
    t0 = time.perf_counter(); r = bump_dv01(inp, ql, h=h); tot = time.perf_counter() - t0
    return dict(dv01=r["dv01"] * (BP / h), leg_r=r["leg_r"] * (BP / h), leg_p=r["leg_p"] * (BP / h),
                base=r["base"], setup=r["t_setup"], risk=r["t_first_price"] + r["timing"], total=tot)


def w_v1_aad(book):
    import curve_builder as cb
    from aad_dv01 import aad_dv01
    cb.BOOTSTRAP_ACCURACY = ACC
    inp = _inputs(book)
    t0 = time.perf_counter(); r = aad_dv01(inp); tot = time.perf_counter() - t0
    return dict(dv01=r["dv01"], leg_r=r["leg_r"], leg_p=r["leg_p"], base=r["base"], setup=r["t_setup"],
                risk=r["t_prebuild"] + r["t_first_price"] + r["t_adjoint"], total=tot,
                adjoint=r["t_adjoint"], tape_MB=r["tape_memory_bytes"] / 1e6)


def w_v2(book, direct=True, legs=True, bump=False):
    import engine_v2 as E
    import market_v2 as M
    assert "QuantLib" not in sys.modules and "QuantLibAAD" not in sys.modules
    inp = _inputs(book)
    t0 = time.perf_counter()
    mkt = M.build_market(inp); trades, terms = M.build_trades(inp, mkt)
    t_static = time.perf_counter() - t0
    eng = E.Engine(mkt, trades, terms)
    ids = [t.id for t in trades]
    cols = pd.MultiIndex.from_tuples(eng.keys, names=["curve", "pillar"])
    df = lambda a: pd.DataFrame(a, index=ids, columns=cols)
    out = dict(static=t_static, ids=ids)
    if direct:
        best = None
        for _ in range(REPEATS):
            r = E.aad_dv01(eng, legs=legs)
            best = r if best is None or r["t_aad"] < best["t_aad"] else best
        out.update(dv01=df(best["dv01"]), compile=best["t_first_call"], aad=best["t_aad"],
                   price=best["t_price"], base=pd.Series(best["base"], index=ids))
        if legs:
            x = [i for i, t in enumerate(trades) if t.r_ccy != t.p_ccy]
            out["leg_r"] = df(best["leg_r"]).iloc[x]; out["leg_p"] = df(best["leg_p"]).iloc[x]
    best = None
    for _ in range(REPEATS):
        r = E.aad_dv01_curve_jacobian(eng)
        best = r if best is None or r["t_aad"] < best["t_aad"] else best
    out.update(dv01_cj=df(best["dv01"]), compile_cj=best["t_first_call"], aad_cj=best["t_aad"])
    if bump:
        b = E.bump_dv01(eng)
        out.update(dv01_bump=df(b["dv01"]), t_bump=b["t_bump"])
    return out


def iso(fn, *a, **k):
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
        return ex.submit(fn, *a, **k).result()


# ------------------------------- comparison -------------------------------
def gate_table(v2, ref1, conv, label):
    """Per trade: max rel diff vs reference (|ref|>1) and max abs diff on small buckets."""
    rows = []
    for t in v2.index:
        a, r, c = v2.loc[t], ref1.loc[t, v2.columns], conv.loc[t, v2.columns]
        big = r.abs() > NOISE
        rel = ((a - r).abs() / r.abs())[big].max()
        relc = ((a - c).abs() / r.abs())[big].max()
        small = (a - c).abs()[~big].max()
        rows.append(dict(set=label, trade=t, max_rel_vs_v1_aad=rel, max_rel_vs_v1_converged_bump=relc,
                         max_abs_small_buckets=small, total_dv01_v2=a.sum(), total_dv01_v1_aad=r.sum(),
                         gate="PASS" if (relc <= REL_GATE and small <= ABS_GATE) else "FAIL"))
    return pd.DataFrame(rows)


def run_book(book):
    v1b = iso(w_v1_bump, book, BP)
    v1b10 = iso(w_v1_bump, book, 10 * BP)
    v1a = iso(w_v1_aad, book)
    v2 = iso(w_v2, book, True, True, True)
    conv = (100 * v1b["dv01"] - v1b10["dv01"]) / 99
    g = gate_table(v2["dv01"], v1a["dv01"], conv, book)
    # internal v2 consistency + leg checks
    extra = dict(v2_direct_vs_cj=float((v2["dv01"] - v2["dv01_cj"]).abs().max().max()),
                 v2_aad_vs_v2_bump_rel=float(((v2["dv01"] - v2["dv01_bump"]).abs() / v1b["dv01"].abs())
                                             [v1b["dv01"].abs() > NOISE].max().max()),
                 base_npv_max_diff=float((v2["base"] - v1a["base"]).abs().max()))
    if "leg_r" in v2 and v1a["leg_r"] is not None:
        extra["leg_max_abs_diff"] = float(max((v2["leg_r"] - v1a["leg_r"][v2["leg_r"].columns]).abs().max().max(),
                                              (v2["leg_p"] - v1a["leg_p"][v2["leg_p"].columns]).abs().max().max()))
    timing = pd.DataFrame([
        dict(book=book, method="v1 bump & reprice (QuantLib)", setup_s=v1b["setup"], one_off_s=0.0, risk_s=v1b["risk"]),
        dict(book=book, method="v1 AAD (QuantLibAAD/XAD)", setup_s=v1a["setup"], one_off_s=0.0, risk_s=v1a["risk"]),
        dict(book=book, method="v2 AAD (JAX, direct)", setup_s=v2["static"], one_off_s=v2["compile"], risk_s=v2["aad"]),
        dict(book=book, method="v2 AAD (JAX, curve-Jacobian)", setup_s=v2["static"], one_off_s=v2["compile_cj"], risk_s=v2["aad_cj"]),
        dict(book=book, method="v2 bump & reprice (JAX)", setup_s=v2["static"], one_off_s=np.nan, risk_s=v2["t_bump"]),
    ])
    return dict(gate=g, extra=extra, timing=timing, v1a=v1a, v1b=v1b, conv=conv, v2=v2)


def scaling():
    v1 = pd.read_csv(os.path.join(ROOT, "output", "bench_scaling_trades.csv"))
    rows = []
    for n in N_SCALING:
        r = iso(w_v2, n, True, False, False)
        rows.append(dict(trades=n, v2_static_s=r["static"], v2_compile_direct_s=r["compile"], v2_aad_direct_s=r["aad"],
                         v2_compile_cj_s=r["compile_cj"], v2_aad_cj_s=r["aad_cj"]))
        print(rows[-1], flush=True)
    v2 = pd.DataFrame(rows)
    m = v1[["trades", "bump_setup_s", "bump_risk_s", "aad_setup_s", "aad_risk_s"]].rename(columns={
        "bump_setup_s": "v1_setup_s", "bump_risk_s": "v1_bump_risk_s", "aad_setup_s": "v1_aad_setup_s",
        "aad_risk_s": "v1_aad_risk_s"}).merge(v2, on="trades")
    return m


def flat(df):
    out = df.copy(); out.columns = [f"{c}|{p}" for c, p in df.columns]; out.index.name = "trade"
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {b: run_book(b) for b in ("real", "probe")}
    gate = pd.concat([res[b]["gate"] for b in res], ignore_index=True)
    timing = pd.concat([res[b]["timing"] for b in res], ignore_index=True)
    extra = pd.DataFrame([dict(book=b, **res[b]["extra"]) for b in res])
    sc = scaling()
    gate.to_csv(os.path.join(OUT, "compare_gate.csv"), index=False)
    timing.to_csv(os.path.join(OUT, "compare_timing.csv"), index=False)
    extra.to_csv(os.path.join(OUT, "compare_checks.csv"), index=False)
    sc.to_csv(os.path.join(OUT, "compare_scaling.csv"), index=False)
    rec = pd.read_csv(os.path.join(OUT, "reconcile_summary.csv")) if os.path.exists(
        os.path.join(OUT, "reconcile_summary.csv")) else pd.DataFrame()

    tmp = os.path.join(tempfile.gettempdir(), "v1_vs_v2_tmp.xlsx")
    with pd.ExcelWriter(tmp, engine="openpyxl") as xw:
        gate.to_excel(xw, sheet_name="DV01_Agreement", index=False)
        extra.to_excel(xw, sheet_name="Internal_Checks", index=False)
        timing.to_excel(xw, sheet_name="Timing", index=False)
        sc.to_excel(xw, sheet_name="Scaling", index=False)
        if len(rec):
            rec.to_excel(xw, sheet_name="Reconciliation", index=False)
        r = res["real"]
        flat(r["v2"]["dv01"]).to_excel(xw, sheet_name="v2_AAD")
        flat(r["v1a"]["dv01"][r["v2"]["dv01"].columns]).to_excel(xw, sheet_name="v1_AAD")
        flat(r["v1b"]["dv01"][r["v2"]["dv01"].columns]).to_excel(xw, sheet_name="v1_Bump")
        flat(r["v2"]["dv01"] - r["v1a"]["dv01"][r["v2"]["dv01"].columns]).to_excel(xw, sheet_name="v2_minus_v1_AAD")
        p = res["probe"]
        flat(p["v2"]["dv01"]).to_excel(xw, sheet_name="Probe_v2_AAD")
        flat(p["v2"]["dv01"] - p["v1a"]["dv01"][p["v2"]["dv01"].columns]).to_excel(xw, sheet_name="Probe_v2_minus_v1_AAD")
    from openpyxl import load_workbook
    from openpyxl.styles import Font
    wb = load_workbook(tmp)
    for ws in wb.worksheets:
        for c in ws[1]:
            c.font = Font(bold=True)
        ws.freeze_panes = "B2"
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = 16
    wb.save(tmp); shutil.copyfile(tmp, XLSX); os.remove(tmp)

    pd.set_option("display.width", 220)
    print(gate.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(extra.to_string(index=False, float_format=lambda v: f"{v:.2e}"))
    print(timing.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(sc.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nWritten {XLSX}")


if __name__ == "__main__":
    main()
