"""
step5_validate_all.py - STEP 5: extend the AAD-vs-bump validation curve by curve.

Stages (each re-validated before the next; each stage builds the named curve PLUS its
parents and compares sensitivities to EVERY built quote, so parent-curve / chain-rule
entries are checked too):
  1. SOFR-ON-MKT          OFS5, OFS6            + probe PRB2
  2. ESTR-ON-MKT          OFS1, OFS2
  3. ESTR-6M-MKT          OFS7                  + probe PRB1   (parent ESTR-ON: chain rule)
  4. MIBOR-ON-USDCSA      OFS8                  + probes PRB4, PRB5 (parent SOFR; xccy legs)
  5. ALL curves           all 8 trades          + all 5 probes  (full registry, 127 quotes)

For each stage: NPV (holder view) DV01, plus per-leg DV01 in each leg's own currency for
cross-currency trades. Bump = central difference at 1bp; also a 10bp bump to form the
Richardson extrapolation (removes the h^2 truncation term).

[ASSUMPTION, from Step 4] Risk runs use a tight bootstrap tolerance (TIGHT_ACC = 1e-15).
With QuantLib's default (1e-12) AAD carries ~1e-4 "ghost" risk on structurally zero pillars
and the AAD-vs-bump gap is ~1e-6 relative; the default run is also reported for reference.

Gate: max relative |AAD - converged bump| <= 1e-6 over buckets with |bump DV01| > 1, and
max absolute |AAD - bump(1bp)| on the remaining (small/zero) buckets <= 1e-4.
"Converged bump" = Richardson extrapolation of the 10bp and 1bp central differences.
Why not bump(1bp) itself: on some small, strongly curved buckets (e.g. PRB1 ESTR-6M 3Y,
DV01 1.9) the 1bp central difference still carries h^2 truncation of ~4e-6 relative; a
bump-size sweep shows it falling exactly 100x per 10x smaller h (4e-4, 4e-6, 4e-8) towards
the AAD value. The raw 1bp comparison is still reported (max_rel).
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
BP = 1e-4
TIGHT_ACC = 1e-15
NOISE = 1.0            # |DV01| above which a relative difference is meaningful
REL_GATE, ABS_GATE = 1e-6, 1e-4

STAGES = [
    ("1 SOFR", ["SOFR-ON-MKT"], ["OFS5", "OFS6"], ["PRB2"]),
    ("2 ESTR", ["ESTR-ON-MKT"], ["OFS1", "OFS2"], []),
    ("3 ESTR-6M", ["ESTR-6M-MKT"], ["OFS7"], ["PRB1"]),
    ("4 CSA", ["MIBOR-ON-USDCSA"], ["OFS8"], ["PRB4", "PRB5"]),
    ("5 ALL", None, None, None),
]


def compare(stage, measure, aad, b1, b10):
    """Long table of one measure (npv / leg_r / leg_p): rows = (trade, curve, pillar)."""
    rich = (100 * b1 - b10) / 99
    df = pd.DataFrame({"bump_1bp": b1.stack(["curve", "pillar"], future_stack=True),
                       "aad": aad.stack(["curve", "pillar"], future_stack=True),
                       "bump_richardson": rich.stack(["curve", "pillar"], future_stack=True)})
    df.index.names = ["trade", "curve", "pillar"]
    df = df.reset_index()
    df.insert(0, "measure", measure); df.insert(0, "stage", stage)
    df["abs_diff"] = df.aad - df.bump_1bp
    df["rel_diff"] = (df.abs_diff.abs() / df.bump_1bp.abs()).where(df.bump_1bp.abs() > NOISE)
    df["aad_minus_rich"] = df.aad - df.bump_richardson
    return df


def run_inputs(inputs, curves, ids):
    t0 = time.perf_counter(); a = aad_dv01(inputs, curves=curves, trade_ids=ids); ta = time.perf_counter() - t0
    t0 = time.perf_counter(); b1 = bump_dv01(inputs, ql, curves=curves, trade_ids=ids); tb = time.perf_counter() - t0
    b10 = bump_dv01(inputs, ql, curves=curves, trade_ids=ids, h=10 * BP)
    scale = lambda d: d / 10                     # 10bp result expressed per 1bp
    base_diff = (a["base"] - b1["base"]).abs().max()
    out = [("npv", a["dv01"], b1["dv01"], scale(b10["dv01"]))]
    if a["leg_r"] is not None:
        x = list(a["leg_r"].index)
        out += [("leg_r", a["leg_r"], b1["leg_r"].loc[x], scale(b10["leg_r"].loc[x])),
                ("leg_p", a["leg_p"], b1["leg_p"].loc[x], scale(b10["leg_p"].loc[x]))]
    timing = dict(aad_total=ta, aad_record=a["t_record"], aad_adjoint=a["t_adjoint"],
                  n_passes=a["n_passes"], bump_total=tb, bump_reprice=b1["timing"],
                  n_reprices=b1["n_reprices"], n_inputs=a["n_inputs"], n_trades=len(a["base"]))
    return out, base_diff, timing


def run_stage(base, stage, curves, real_ids, probe_ids):
    tables, timings, bdiff = [], [], 0.0
    sets = [("real", base, real_ids)]
    if probe_ids is None or probe_ids:
        sets.append(("probe", with_probes_only(base), probe_ids))
    for kind, inp, ids in sets:
        out, bd, tm = run_inputs(inp, curves, ids)
        bdiff = max(bdiff, bd)
        tables += [compare(stage, m, a, b1, b10).assign(kind=kind) for m, a, b1, b10 in out]
        timings.append(dict(stage=stage, kind=kind, **tm))
    return pd.concat(tables, ignore_index=True), timings, bdiff


def summarise(t, bdiff):
    big = t.bump_1bp.abs() > NOISE
    rel = t.rel_diff.max()
    small = t.loc[~big, "abs_diff"].abs().max()
    rich_rel = (t.aad_minus_rich.abs()[big] / t.bump_1bp.abs()[big]).max()
    ok = (rich_rel <= REL_GATE) and (small <= ABS_GATE)
    return dict(buckets=len(t), nonzero=int(big.sum()), max_rel=rel, max_rel_vs_richardson=rich_rel,
                max_abs_small=small, max_abs_all=t.abs_diff.abs().max(), base_npv_diff=bdiff,
                gate="PASS" if ok else "FAIL")


def main():
    base = load_inputs()
    pd.set_option("display.width", 240); pd.set_option("display.float_format", "{:.3g}".format)
    os.makedirs(OUT, exist_ok=True)
    all_summ = []
    for acc, tag in [(TIGHT_ACC, "tight"), (None, "default")]:
        cb.BOOTSTRAP_ACCURACY = acc
        print("\n" + "#" * 110 + f"\n# Bootstrap tolerance: {acc or 'QuantLib default (1e-12)'}\n" + "#" * 110)
        tabs, times = [], []
        for stage, curves, real_ids, probe_ids in STAGES:
            t, tm, bd = run_stage(base, stage, curves, real_ids, probe_ids)
            tabs.append(t); times += tm
            s = summarise(t, bd)
            all_summ.append(dict(tolerance=tag, stage=stage, **s))
            curves_built = sorted(t.curve.unique())
            print(f"\n--- Stage {stage}: curves built {curves_built} | trades {sorted(t.trade.unique())}")
            print("    " + " | ".join(f"{k}={v:.2e}" if isinstance(v, float) else f"{k}={v}" for k, v in s.items()))
            if tag == "tight":
                # risk by curve for each trade and measure (AAD vs bump): the chain-rule view
                g = (t.groupby(["kind", "measure", "trade", "curve"], sort=False)[["bump_1bp", "aad"]].sum())
                g["diff"] = g.aad - g.bump_1bp
                g = g[(g.bump_1bp.abs() > 1e-6) | (g.aad.abs() > 1e-6)]
                print(g.to_string(float_format=lambda v: f"{v:,.6f}"))
        full = pd.concat(tabs, ignore_index=True)
        full.to_csv(os.path.join(OUT, f"step5_compare_{tag}.csv"), index=False)
        pd.DataFrame(times).to_csv(os.path.join(OUT, f"step5_timing_{tag}.csv"), index=False)
        if tag == "tight":
            print("\nTiming (tight tolerance):")
            print(pd.DataFrame(times).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    cb.BOOTSTRAP_ACCURACY = None
    summ = pd.DataFrame(all_summ)
    summ.to_csv(os.path.join(OUT, "step5_summary.csv"), index=False)
    print("\n=== Summary (gate: max_rel_vs_richardson <= 1e-6 for |DV01|>1, max_abs_small <= 1e-4) ===")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
