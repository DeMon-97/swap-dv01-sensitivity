"""
probes.py - VALIDATION-ONLY synthetic trades ("probes"). NOT part of the book.

Why: the 8 real trades sit exactly on curve pillars at par, so their bucketed risk is a
single pillar and every cross-curve sensitivity is exactly zero (see STEP2_notes.md). A
zero-vs-zero comparison can't show that AAD propagates through parent curves. Probes
are deliberately OFF-PILLAR (odd start/maturity dates) and OFF-MARKET (fixed rates not
equal to any quote), so their risk spreads over several pillars and onto discount and
parent curves.

[ASSUMPTION] Probes use NO new market data: they are priced only on the workbook's
curves. Each probe copies the conventions (columns) of a real trade from the Swaps sheet
and overrides only dates / fixed rate / notional. They are given IDs PRB* and are written
to separate output files (*_probes.*), never mixed with the real-trade results.
Forward-starting value dates mean no historical fixings are needed.
"""
import pandas as pd

# (probe id, template trade, overrides, what it is meant to exercise)
PROBES = [
    ("PRB1", "OFS7", dict(ValueDate="2026-09-15", MaturityDate="2034-03-15", RLRateValue=0.0250),
     "EUR 6M IRS, off-pillar 7.5Y fwd start, off-market: ESTR-6M pillars AND ESTR-ON "
     "(discounting + ESTR-6M bootstrap's dependence on ESTR-ON = chain rule)"),
    ("PRB2", "OFS6", dict(ValueDate="2026-11-16", MaturityDate="2032-05-17", PLRateValue=0.0350),
     "USD SOFR OIS, fwd start, 5.5Y off-pillar, off-market: interpolated SOFR risk"),
    ("PRB3", "OFS3", dict(ValueDate="2026-10-12", MaturityDate="2033-02-11", PLRateValue=0.0680),
     "INR MIBOR OIS, fwd start, 6.3Y off-pillar, off-market: multi-pillar MIBOR risk (Step 4)"),
    ("PRB4", "OFS8", dict(MaturityDate="2030-02-12", PLRateValue=0.0600),
     "USD SOFR / INR fixed CCS, 3.5Y off-pillar, off-market: multi-pillar CSA risk; "
     "SOFR risk expected ~0 (structural, see STEP2_notes)"),
    ("PRB5", "OFS8", dict(MaturityDate="2031-02-12", RLRateType="Fixed", RLRateValue=0.0400,
                          RLBenchmark=None, RLProjCurve=None, PLRateValue=0.0620),
     "USD fixed / INR fixed CCS, 4.5Y: risk on BOTH SOFR-ON (USD leg discounting) and "
     "MIBOR-ON-USDCSA in one trade (two currencies, two curves)"),
]


def probe_swaps(swaps):
    """DataFrame of probe rows in the Swaps-sheet format."""
    base = swaps.set_index("ID")
    rows = []
    for pid, tmpl, over, _ in PROBES:
        r = base.loc[tmpl].copy()
        for k, v in over.items():
            r[k] = pd.Timestamp(v) if k.endswith("Date") else v
        r.name = pid
        rows.append(r)
    out = pd.DataFrame(rows).rename_axis("ID").reset_index()
    out["Sr#"] = range(101, 101 + len(out))
    return out


def with_probes_only(inputs):
    """Copy of inputs whose Swaps sheet contains ONLY the probe trades."""
    d = dict(inputs)
    d["swaps"] = probe_swaps(inputs["swaps"])
    return d


def describe():
    return pd.DataFrame([(p, t, d) for p, t, _, d in PROBES], columns=["probe", "template", "purpose"])
