"""
bump_dv01.py - STEP 2: bucketed DV01 by bump-and-reprice (the baseline AAD must match).

For every quote in the curve registry:
    NPV_up   = NPV with quote + h
    NPV_down = NPV with quote - h
    DV01     = (NPV_up - NPV_down) / 2          # central difference, per 1bp (h = 1bp)
    Gamma    = NPV_up + NPV_down - 2*NPV_base   # 2nd-order term per (1bp)^2, diagnostics only

Mechanics: quotes are live ql.SimpleQuote objects, so setValue() notifies the helpers and
the affected curve(s) - and every curve built on top of them (e.g. ESTR-6M on ESTR-ON,
the CSA curves on SOFR) - re-bootstrap lazily on the next NPV() call. No rebuild needed.
Each quote is restored to its exact original value afterwards.

Units / sign:
  * DV01 is the change in trade NPV (holder view: PV_R - PV_P/spot, receive-leg ccy) for a
    +1bp move in the quoted rate.
  * For the cross-currency trade, per-leg DV01s in each leg's own ccy are also produced
    (receive leg: +dPV_R, pay leg: -dPV_P), so no FX assumption is needed to read them.

Usage:  python bump_dv01.py                    # all curves, all trades
        python bump_dv01.py MIBOR-ON-MKT       # subset of curves (plus their parents)
"""
import os
import sys
import time

import pandas as pd

from curve_builder import build_market
from inputs import load_inputs
from pricer import build_trades

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
BP = 1e-4


def bump_dv01(inputs, ql, curves=None, trade_ids=None, h=BP, risk_curves=None):
    """
    Returns dict of DataFrames (rows = trade, columns = MultiIndex (curve, pillar)):
      dv01, gamma, leg_r, leg_p    and   timing (seconds) / n_reprices.
    risk_curves: restrict the bumped quotes to these curves (default: all built curves).
    """
    t0 = time.perf_counter()
    mkt = build_market(inputs, ql, curves=curves)
    trades = build_trades(inputs, mkt, ids=trade_ids)
    t_setup = time.perf_counter() - t0               # curve + trade construction (no bootstrap yet)
    tids = list(trades)

    def snap():
        return ({t: trades[t].npv() for t in tids},
                {t: trades[t].pv_r() for t in tids},
                {t: trades[t].pv_p() for t in tids})

    t0 = time.perf_counter()
    base, _, _ = snap()                              # triggers the bootstraps + first pricing
    t_first = time.perf_counter() - t0
    keys = mkt.quote_keys(risk_curves)
    dv01, gamma, leg_r, leg_p = {}, {}, {}, {}
    t0 = time.perf_counter()
    for k in keys:
        v0 = mkt.get_value(k)
        mkt.set_value(k, v0 + h); up, rup, pup = snap()
        mkt.set_value(k, v0 - h); dn, rdn, pdn = snap()
        mkt.set_value(k, v0)
        dv01[k] = {t: (up[t] - dn[t]) / 2 for t in tids}
        gamma[k] = {t: up[t] + dn[t] - 2 * base[t] for t in tids}
        leg_r[k] = {t: (rup[t] - rdn[t]) / 2 for t in tids}
        leg_p[k] = {t: -(pup[t] - pdn[t]) / 2 for t in tids}
    elapsed = time.perf_counter() - t0

    to_df = lambda d: pd.DataFrame(d).reindex(index=tids)[keys].rename_axis(columns=["curve", "pillar"])
    return dict(dv01=to_df(dv01), gamma=to_df(gamma), leg_r=to_df(leg_r), leg_p=to_df(leg_p),
                base=pd.Series(base), timing=elapsed, t_setup=t_setup, t_first_price=t_first, n_reprices=2 * len(keys), mkt=mkt, trades=trades)


def parallel_check(inputs, ql, res, h=BP):
    """Sanity: bump every quote of one curve together (+/-1bp) and compare with the sum of
    that curve's bucket DV01s. Equal up to cross-gamma terms (tiny for 1bp)."""
    mkt, trades = res["mkt"], res["trades"]
    rows = []
    for cname in mkt.specs:
        keys = mkt.quote_keys([cname])
        v0 = {k: mkt.get_value(k) for k in keys}
        for k in keys: mkt.set_value(k, v0[k] + h)
        up = {t: tr.npv() for t, tr in trades.items()}
        for k in keys: mkt.set_value(k, v0[k] - h)
        dn = {t: tr.npv() for t, tr in trades.items()}
        for k in keys: mkt.set_value(k, v0[k])
        for t in trades:
            par = (up[t] - dn[t]) / 2
            bsum = res["dv01"].loc[t, cname].sum()
            rows.append((t, cname, par, bsum, par - bsum))
    return pd.DataFrame(rows, columns=["trade", "curve", "parallel_dv01", "sum_bucket_dv01", "diff"])


def flat(df):
    """MultiIndex columns -> 'curve|pillar' strings (for CSV / Excel)."""
    out = df.copy()
    out.columns = [f"{c}|{p}" for c, p in df.columns]
    return out


def main():
    import QuantLib as ql
    from probes import describe, with_probes_only
    curves = [a for a in sys.argv[1:] if not a.startswith("-")] or None
    inputs = load_inputs()
    run_set(inputs, ql, curves, "", "REAL TRADES")
    # Validation-only probe trades (probes.py) -> separate *_probes files, never mixed in.
    print("\n" + "=" * 100)
    print(describe().to_string(index=False))
    run_set(with_probes_only(inputs), ql, curves, "_probes", "PROBE TRADES (validation only)")


def run_set(inputs, ql, curves, suffix, title):
    print(f"\n######## {title} ########")
    res = bump_dv01(inputs, ql, curves=curves)
    os.makedirs(OUT, exist_ok=True)
    flat(res["dv01"]).to_csv(os.path.join(OUT, f"bump_dv01{suffix}.csv"))
    flat(res["gamma"]).to_csv(os.path.join(OUT, f"bump_gamma{suffix}.csv"))
    flat(res["leg_r"]).to_csv(os.path.join(OUT, f"bump_dv01_leg_receive{suffix}.csv"))
    flat(res["leg_p"]).to_csv(os.path.join(OUT, f"bump_dv01_leg_pay{suffix}.csv"))
    par = parallel_check(inputs, ql, res)
    par.to_csv(os.path.join(OUT, f"bump_parallel_check{suffix}.csv"), index=False)
    res["base"].to_csv(os.path.join(OUT, f"base_npv{suffix}.csv"), header=["NPV"])

    d = res["dv01"]
    print("Base NPVs: " + ", ".join(f"{t}={v:,.2f}" for t, v in res["base"].items()))
    n_q = d.shape[1]
    print(f"Bump-and-reprice: {n_q} quotes x {len(d)} trades, {res['n_reprices']} curve-shift "
          f"reprices in {res['timing']:.2f}s ({res['timing']/res['n_reprices']*1e3:.1f} ms each)")

    print("\nDV01 per trade, summed by curve (receive-leg ccy, per +1bp):")
    pd.set_option("display.width", 220); pd.set_option("display.float_format", "{:,.2f}".format)
    print(d.T.groupby(level="curve", sort=False).sum().T.to_string())

    print("\nTop-3 pillars per trade:")
    for t in d.index:
        s = d.loc[t]; top = s.abs().sort_values(ascending=False).index[:3]
        print(f"  {t}: " + ", ".join(f"{c} {p} = {s[(c, p)]:,.2f}" for c, p in top))

    for t, tr in res["trades"].items():
        if tr.r_ccy != tr.p_ccy:
            print(f"\n{t} per-leg DV01 by curve (own ccy): receive {tr.r_ccy} | pay {tr.p_ccy}")
            print(pd.DataFrame({f"{tr.r_ccy}_leg": res["leg_r"].loc[t].groupby(level="curve", sort=False).sum(),
                                f"{tr.p_ccy}_leg": res["leg_p"].loc[t].groupby(level="curve", sort=False).sum()})
                  .to_string())

    g = res["gamma"].abs().max().max()
    print(f"\nMax |gamma| (NPV_up+NPV_dn-2NPV_0) over all buckets: {g:.4f}  "
          f"-> one-sided bump error ~ gamma/2; central difference removes it")
    print(f"Parallel-vs-sum-of-buckets: max |diff| = {par['diff'].abs().max():.4f} "
          f"(max |parallel DV01| = {par['parallel_dv01'].abs().max():,.2f})")
    print(f"\nWritten to {OUT}/")


if __name__ == "__main__":
    main()
