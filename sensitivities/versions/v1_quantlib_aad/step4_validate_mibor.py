"""
step4_validate_mibor.py - STEP 4: AAD vs bump-and-reprice on MIBOR-ON-MKT only.

Scope: curve MIBOR-ON-MKT (20 quotes), trades OFS3 (INR OIS 5Y) and OFS4 (INR OIS 10Y),
plus the validation-only probe PRB3 (off-pillar INR OIS, gives risk on several pillars).

Checks:
  1. Pillar-by-pillar AAD vs central-difference bump (h = 1bp): abs and rel differences.
  2. Bump-size sweep h = 10bp ... 0.001bp to separate the two error sources of the bump:
       - truncation error of the central difference   ~ C * h^2   (shrinks as h -> 0)
       - round-off / bootstrap-solver noise           ~ eps / h   (grows as h -> 0)
     If AAD is right, |bump - AAD| should follow that V-shape with AAD as its limit.
  3. Richardson extrapolation of the bump (removes the h^2 term) compared with AAD.
  4. Timing of both methods for this subset.
  5. Everything is run twice: with QuantLib's default bootstrap tolerance (as the original
     model) and with a tight tolerance (TIGHT_ACC), to show the residual is solver tolerance.

Relative differences are only reported where |bump DV01| > 1 (currency units); below
that the bump result is dominated by solver noise (~3.5e-5) and a ratio is meaningless.
"""
import os
import time
import warnings

import pandas as pd

warnings.filterwarnings("ignore", category=DeprecationWarning)
import QuantLib as ql                           # noqa: E402

import curve_builder as cb                      # noqa: E402

from aad_dv01 import aad_dv01                   # noqa: E402
from bump_dv01 import bump_dv01                 # noqa: E402
from inputs import load_inputs                  # noqa: E402
from probes import with_probes_only             # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
CURVES = ["MIBOR-ON-MKT"]
BP = 1e-4
H_SWEEP = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7]       # 10bp, 1bp, 0.1bp, 0.01bp, 0.001bp
TIGHT_ACC = 1e-15                               # bootstrap solver tolerance for the tight run
NOISE = 1.0                                     # min |DV01| for a relative comparison


def run_case(inputs, ids):
    """AAD once, bump at each h. Returns dict with dataframes (rows=trade, cols=pillar)."""
    t0 = time.perf_counter()
    a = aad_dv01(inputs, curves=CURVES, trade_ids=ids)
    t_aad = time.perf_counter() - t0
    bumps, t_bump = {}, {}
    for h in H_SWEEP:
        t0 = time.perf_counter()
        r = bump_dv01(inputs, ql, curves=CURVES, trade_ids=ids, h=h)
        t_bump[h] = time.perf_counter() - t0
        bumps[h] = r["dv01"] * (BP / h)          # rescale to "per 1bp"
        if h == BP:
            base_bump, gamma, reprice_t = r["base"], r["gamma"], r["timing"]
    return dict(aad=a, bumps=bumps, t_aad=t_aad, t_bump=t_bump, base_bump=base_bump,
                gamma=gamma, reprice_t=reprice_t)


def pillar_table(aad, bump):
    rows = []
    for t in aad.index:
        for (c, p) in aad.columns:
            av, bv = aad.loc[t, (c, p)], bump.loc[t, (c, p)]
            rel = abs(av - bv) / abs(bv) if abs(bv) > NOISE else float("nan")
            rows.append((t, c, p, bv, av, av - bv, rel))
    return pd.DataFrame(rows, columns=["trade", "curve", "pillar", "bump_1bp", "aad",
                                       "abs_diff", "rel_diff"])


def main():
    base = load_inputs()
    for acc, tag in [(None, "default"), (TIGHT_ACC, "tight")]:
        print("\n" + "#" * 100 + f"\n# Bootstrap solver tolerance: {acc or 'QuantLib default (1e-12)'}\n" + "#" * 100)
        cb.BOOTSTRAP_ACCURACY = acc
        validate(base, tag)
    cb.BOOTSTRAP_ACCURACY = None


def validate(base, tag):
    cases = [("real", base, ["OFS3", "OFS4"]), ("probe", with_probes_only(base), ["PRB3"])]
    res = {name: run_case(inp, ids) for name, inp, ids in cases}

    aad = pd.concat([res[n]["aad"]["dv01"] for n in res])
    bumps = {h: pd.concat([res[n]["bumps"][h] for n in res]) for h in H_SWEEP}
    tbl = pillar_table(aad, bumps[BP])

    # Richardson on the central difference: D(h) = D + c h^2  ->  D = (4 D(h/2) - D(h)) / 3.
    # We use the 10bp and 1bp results: D = (100 D(1bp) - D(10bp)) / 99.
    rich = (100 * bumps[1e-4] - bumps[1e-3]) / 99
    tbl["bump_richardson"] = [rich.loc[t, (c, p)] for t, c, p in tbl[["trade", "curve", "pillar"]].values]
    tbl["aad_minus_rich"] = tbl["aad"] - tbl["bump_richardson"]

    os.makedirs(OUT, exist_ok=True)
    tbl.to_csv(os.path.join(OUT, f"step4_mibor_pillar_compare_{tag}.csv"), index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", "{:.6g}".format)
    print("=== Base NPVs (AAD vs plain QuantLib) ===")
    for n in res:
        for t, v in res[n]["aad"]["base"].items():
            print(f"  {t}: AAD {v:,.6f}  QL {res[n]['base_bump'][t]:,.6f}  diff {v - res[n]['base_bump'][t]:.2e}")

    print("\n=== Pillar-by-pillar, h = 1bp (non-zero pillars; |bump|>1e-3) ===")
    show = tbl[(tbl.bump_1bp.abs() > 1e-3) | (tbl.aad.abs() > 1e-3)]
    print(show.to_string(index=False))
    z = tbl[(tbl.bump_1bp.abs() <= 1e-3)]
    print(f"\n'Zero' pillars: {len(z)}  max |bump| {z.bump_1bp.abs().max():.2e}  "
          f"max |AAD| {z.aad.abs().max():.2e}")

    print("\n=== Bump-size sweep: max |bump(h) - AAD| over all pillars (per 1bp units) ===")
    sweep = []
    for h in H_SWEEP:
        d = (bumps[h] - aad)
        big = bumps[BP].abs() > NOISE
        sweep.append((h / BP, d.abs().max().max(), (d.abs() / bumps[BP].abs())[big].max().max(),
                      d.where(~big).abs().max().max()))
    sw = pd.DataFrame(sweep, columns=["h_bp", "max_abs_diff", "max_rel_diff(|DV01|>1)",
                                      "max_abs_diff_zero_pillars"])
    print(sw.to_string(index=False))
    sw.to_csv(os.path.join(OUT, f"step4_mibor_bump_sweep_{tag}.csv"), index=False)

    print("\n=== Richardson-extrapolated bump vs AAD ===")
    big = tbl.bump_1bp.abs() > NOISE
    print(f"  max |AAD - bump(1bp)|      = {tbl.abs_diff.abs().max():.3e}  "
          f"max rel = {tbl.rel_diff.max():.3e}")
    print(f"  max |AAD - Richardson|     = {tbl.aad_minus_rich.abs().max():.3e}  "
          f"max rel = {(tbl.aad_minus_rich.abs()[big] / tbl.bump_1bp.abs()[big]).max():.3e}")

    print("\n=== Gamma check at 1bp: predicted vs observed truncation ===")
    print(f"  max |gamma| = {pd.concat([res[n]['gamma'] for n in res]).abs().max().max():.4f} "
          "(central difference cancels gamma; the residual is the 3rd-order term ~ h^2)")

    print("\n=== Timing (this subset) ===")
    for n in res:
        a = res[n]["aad"]
        print(f"  {n}: AAD total {res[n]['t_aad']*1e3:.1f} ms (record {a['t_record']*1e3:.1f} ms, "
              f"{a['n_passes']} adjoint passes {a['t_adjoint']*1e3:.2f} ms, {a['n_inputs']} inputs) | "
              f"bump 1bp total {res[n]['t_bump'][BP]*1e3:.1f} ms "
              f"(40 reprices {res[n]['reprice_t']*1e3:.1f} ms)")


if __name__ == "__main__":
    main()
