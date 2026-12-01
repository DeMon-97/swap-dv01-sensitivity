"""
bench_scaling.py - how bump-and-reprice and AAD costs scale with portfolio size and with
the number of risk factors (quotes).

[ASSUMPTION] SYNTHETIC BENCHMARK BOOK, NOT PART OF THE PORTFOLIO. Trades SYN#### are made by
cycling over the 8 real trades' conventions (Swaps sheet) and changing only the maturity
(random, 1-10Y, off-pillar) and the fixed rate (template rate +/- up to 50bp), with a fixed
random seed. They are priced only on the workbook's curves; no new market data is used.

Two scaling dimensions:
  A. Trades: N = 8 ... 500 synthetic trades, all 6 curves (127 quotes). Both methods measured.
  B. Quotes: with a fixed book (100 trades), bump only the quotes of k curves
     (risk_curves), from 15 up to 127 quotes. AAD always returns all 127 in one pass per
     trade, so its cost is the same in every row.

Each (method, N) measurement runs in its own fresh process (see the KNOWN ISSUE in
aad_dv01.py: plain QuantLib before QuantLibAAD in one process crashes the adjoint pass).
Times are wall-clock on this machine (Apple M2), best of REPEATS runs.
Bootstrap tolerance 1e-15 for both methods (as in the Step 6 output).

Each run is split into two phases, because they behave very differently:
  setup = build curve objects + construct trades (schedules, legs, historical fixings).
          Same work for both methods and independent of risk. In this prototype it grows
          faster than linearly with trade count [OBSERVATION: likely because pricer.py adds the
          historical fixings again for every trade, notifying all earlier coupons; a load-once
          fix would remove it, not done here to keep the validated pricer unchanged].
  risk  = everything after setup: bootstrap + base pricing + sensitivities.
          bump: first pricing + 2 x quotes reprices
          AAD : lazy pre-build (to register inputs) + recorded pricing + 1 adjoint pass/trade

Outputs: output/bench_scaling_trades.csv, output/bench_scaling_quotes.csv,
         output/bench_scaling.png
"""
import multiprocessing as mp
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=DeprecationWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
ACC = 1e-15
SEED = 20261124
N_TRADES = [8, 25, 50, 100, 250, 500, 1000]
N_FIXED_BOOK = 100
REPEATS = 2
QUOTE_SETS = [  # (label, risk curves bumped)
    ("MIBOR-USDCSA", ["MIBOR-ON-USDCSA"]),
    ("MIBOR-ON", ["MIBOR-ON-MKT"]),
    ("SOFR", ["SOFR-ON-MKT"]),
    ("ESTR-ON + ESTR-6M", ["ESTR-ON-MKT", "ESTR-6M-MKT"]),
    ("all but ESTR", ["MIBOR-ON-MKT", "SOFR-ON-MKT", "MIBOR-ON-USDCSA", "ESTR-ON-USDCSA"]),
    ("all 6 curves", None),
]


def synthetic_book(swaps, n, seed=SEED):
    """n synthetic trades cycling over the real trades' conventions (see module docstring)."""
    rng = np.random.default_rng(seed)
    base = swaps.reset_index(drop=True)
    rows = []
    for i in range(n):
        r = base.iloc[i % len(base)].copy()
        months = int(rng.integers(12, 121))
        r["MaturityDate"] = pd.Timestamp(r["ValueDate"]) + pd.DateOffset(months=months, days=int(rng.integers(0, 28)))
        fix = "RLRateValue" if r["RLRateType"] == "Fixed" else "PLRateValue"
        r[fix] = float(r[fix]) + float(rng.uniform(-0.005, 0.005))
        r["ID"] = f"SYN{i + 1:04d}"
        rows.append(r)
    out = pd.DataFrame(rows).reset_index(drop=True)
    out["Sr#"] = range(1001, 1001 + n)
    return out


def _inputs(n):
    from inputs import load_inputs
    inp = dict(load_inputs())
    inp["swaps"] = synthetic_book(inp["swaps"], n)
    return inp


def job_bump(n, risk_curves=None):
    import QuantLib as ql
    import curve_builder as cb
    from bump_dv01 import bump_dv01
    cb.BOOTSTRAP_ACCURACY = ACC
    inp = _inputs(n)
    t0 = time.perf_counter()
    r = bump_dv01(inp, ql, risk_curves=risk_curves)
    total = time.perf_counter() - t0
    return dict(total=total, setup=r["t_setup"], risk=r["t_first_price"] + r["timing"], loop=r["timing"],
                reprices=r["n_reprices"], quotes=r["dv01"].shape[1],
                dv01=r["dv01"] if n == N_FIXED_BOOK and risk_curves is None else None)


def job_aad(n):
    import curve_builder as cb
    from aad_dv01 import aad_dv01
    cb.BOOTSTRAP_ACCURACY = ACC
    inp = _inputs(n)
    t0 = time.perf_counter()
    r = aad_dv01(inp)
    total = time.perf_counter() - t0
    return dict(total=total, setup=r["t_setup"], risk=r["t_prebuild"] + r["t_first_price"] + r["t_adjoint"],
                record=r["t_record"], adjoint=r["t_adjoint"], passes=r["n_passes"],
                mem_mb=r["tape_memory_bytes"] / 1e6, quotes=r["n_inputs"],
                dv01=r["dv01"] if n == N_FIXED_BOOK else None)


def isolated(fn, *args):
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
        return ex.submit(fn, *args).result()


def best(fn, *args):
    runs = [isolated(fn, *args) for _ in range(REPEATS)]
    return min(runs, key=lambda r: r["risk"])


def main():
    os.makedirs(OUT, exist_ok=True)
    # ---- A. scaling in number of trades (127 quotes) ----
    rows, check = [], {}
    for n in N_TRADES:
        b, a = best(job_bump, n), best(job_aad, n)
        if n == N_FIXED_BOOK:
            check = dict(bump=b["dv01"], aad=a["dv01"])
        rows.append(dict(trades=n, quotes=a["quotes"],
                         bump_setup_s=b["setup"], bump_risk_s=b["risk"], bump_total_s=b["total"], bump_reprices=b["reprices"],
                         aad_setup_s=a["setup"], aad_risk_s=a["risk"], aad_total_s=a["total"],
                         aad_adjoint_s=a["adjoint"], aad_passes=a["passes"], aad_tape_MB=a["mem_mb"],
                         speedup_risk=b["risk"] / a["risk"], speedup_total=b["total"] / a["total"]))
        print(rows[-1], flush=True)
    tr = pd.DataFrame(rows)
    tr.to_csv(os.path.join(OUT, "bench_scaling_trades.csv"), index=False)

    # sanity: the synthetic book's risk agrees between methods
    d = (check["aad"][check["bump"].columns] - check["bump"])
    big = check["bump"].abs() > 1
    rel = (d.abs() / check["bump"].abs())[big].max().max()
    print(f"\nSanity ({N_FIXED_BOOK} synthetic trades): max |AAD-bump| = {d.abs().max().max():.2e}, "
          f"max rel (|DV01|>1, vs bump 1bp) = {rel:.2e}")

    # ---- B. scaling in number of bumped quotes (fixed book) ----
    a = best(job_aad, N_FIXED_BOOK)
    qrows = []
    for label, rc in QUOTE_SETS:
        b = best(job_bump, N_FIXED_BOOK, rc)
        qrows.append(dict(quote_set=label, quotes=b["quotes"], trades=N_FIXED_BOOK, bump_risk_s=b["risk"],
                          bump_reprice_loop_s=b["loop"], aad_risk_s=a["risk"], speedup_risk=b["risk"] / a["risk"],
                          bump_total_s=b["total"], aad_total_s=a["total"]))
        print(qrows[-1], flush=True)
    qt = pd.DataFrame(qrows).sort_values("quotes")
    qt.to_csv(os.path.join(OUT, "bench_scaling_quotes.csv"), index=False)
    pd.DataFrame([dict(n_trades=N_FIXED_BOOK, max_abs_diff=d.abs().max().max(), max_rel_diff=rel)]).to_csv(
        os.path.join(OUT, "bench_scaling_sanity.csv"), index=False)
    plot(tr, qt)


def plot(tr, qt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].loglog(tr.trades, tr.bump_risk_s, "o-", label="Bump & reprice: risk phase")
    ax[0].loglog(tr.trades, tr.aad_risk_s, "s-", label="AAD: risk phase")
    ax[0].loglog(tr.trades, tr.bump_setup_s, ":", color="grey", label="Trade setup (either method)")
    ax[0].set_xlabel("trades"); ax[0].set_ylabel("seconds"); ax[0].set_title("A. Cost vs book size (127 quotes)")
    ax[0].legend(); ax[0].grid(alpha=.3, which="both")
    ax[1].plot(qt.quotes, qt.bump_risk_s, "o-", label="Bump & reprice: risk phase")
    ax[1].plot(qt.quotes, qt.aad_risk_s, "s-", label="AAD: risk phase (all 127 quotes)")
    ax[1].set_xlabel("quotes bumped"); ax[1].set_ylabel("seconds"); ax[1].set_ylim(bottom=0)
    ax[1].set_title(f"B. Cost vs risk factors ({N_FIXED_BOOK} trades)"); ax[1].legend(); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "bench_scaling.png"), dpi=130)


if __name__ == "__main__":
    main()
