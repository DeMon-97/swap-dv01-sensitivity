"""
main.py - Swap DV01 Workbench (local Streamlit MVP for risk / treasury analysts).

Run:   cd mvp && ../.venv/bin/streamlit run app/main.py        (http://localhost:8501)

Everything runs on this machine. The only engine surface used is riskengine.api.
Feedback and usage events are appended to app/feedback/*.jsonl - nothing is sent anywhere.
"""
import json
import os
import sys
import tomllib
import uuid
from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MVP_DIR = os.path.dirname(APP_DIR)
sys.path.insert(0, MVP_DIR)

from riskengine import api  # noqa: E402

DEMO_DIR = os.path.join(MVP_DIR, "demo_data")
TEMPLATE_DIR = os.path.join(MVP_DIR, "templates")
FEEDBACK_DIR = os.path.join(APP_DIR, "feedback")
FEEDBACK_FILE = os.path.join(FEEDBACK_DIR, "feedback.jsonl")
USAGE_FILE = os.path.join(FEEDBACK_DIR, "usage.jsonl")
APP_VERSION = "0.1 (MVP)"

PAGES = ["Results", "Validation", "Accuracy check", "Feedback"]
CURVE_COLORS = ["#1F5AA6", "#D9822B", "#2E8B57", "#8E44AD", "#C0392B", "#16A085", "#7F8C8D"]


# ======================================================================================
# Config fallback: Streamlit reads .streamlit/config.toml from the working directory only.
# When launched as `cd mvp && streamlit run app/main.py` we apply app/.streamlit/config.toml's
# theme + telemetry options ourselves, then rerun once so the browser picks them up.
# ======================================================================================
def _apply_local_config():
    from streamlit import config as stc
    path = os.path.join(APP_DIR, ".streamlit", "config.toml")
    if not os.path.exists(path):
        return
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    changed = False
    wanted = {f"theme.{k}": v for k, v in cfg.get("theme", {}).items()}
    wanted["browser.gatherUsageStats"] = cfg.get("browser", {}).get("gatherUsageStats", False)
    for k, v in wanted.items():
        try:
            if stc.get_option(k) != v:
                stc.set_option(k, v, where_defined=path)
                changed = True
        except Exception:          # option unknown in this Streamlit version: ignore
            pass
    if changed and not st.session_state.get("_cfg_rerun"):
        st.session_state["_cfg_rerun"] = True
        st.rerun()


st.set_page_config(page_title="Swap DV01 Workbench", page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")
_apply_local_config()

st.markdown("""
<style>
  .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
  [data-testid="stMetric"] {background: #F3F6FA; border: 1px solid #E1E7EF; border-radius: 8px;
                            padding: 10px 14px;}
  [data-testid="stMetricLabel"] p {font-size: 0.82rem; color: #4A5668;}
  [data-testid="stMetricValue"] {font-size: 1.6rem;}
  .small-note {color: #5B6778; font-size: 0.85rem;}
  .banner {background:#FFF8E6; border:1px solid #F2D27A; border-radius:6px; padding:6px 10px;
           font-size:0.85rem; color:#6B5200; margin-bottom: 0.6rem;}
</style>""", unsafe_allow_html=True)


# ======================================================================================
# Local usage log (no personal data: a random per-browser-session id)
# ======================================================================================
def _append_jsonl(path, rec):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
    except OSError:
        pass                                        # logging must never break the app


def log_event(event, **kw):
    sid = st.session_state.setdefault("sid", uuid.uuid4().hex[:12])
    _append_jsonl(USAGE_FILE, dict(ts=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                   session=sid, event=event, app_version=APP_VERSION, **kw))


# ======================================================================================
# Helpers
# ======================================================================================
def demo_books():
    if not os.path.isdir(DEMO_DIR):
        return {}
    out = {}
    for d in sorted(os.listdir(DEMO_DIR)):
        p = os.path.join(DEMO_DIR, d)
        if os.path.isdir(p) and os.path.exists(os.path.join(p, "trades.csv")):
            out[d] = p
    return out


def demo_blurb(path):
    """First descriptive line of a demo README ('# 01 - Single USD SOFR OIS' -> title)."""
    rd = os.path.join(path, "README.md")
    if not os.path.exists(rd):
        return ""
    with open(rd, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                return line.lstrip("# ").strip()
    return ""


def pretty_demo(name):
    return name.split("_", 1)[-1].replace("_", " ") if name[:2].isdigit() else name


def fmt_money(x):
    v = round(float(x))
    return f"{v + 0:,.0f}"                 # + 0 turns -0 into 0


def fmt_short(x):
    """KPI tile value: 9,351,234 -> '9.35m' (exact figure goes in the tooltip)."""
    v, a = float(x), abs(float(x))
    if a >= 1e9:
        return f"{v / 1e9:,.2f}bn"
    if a >= 1e6:
        return f"{v / 1e6:,.2f}m"
    if a >= 1e4:
        return f"{v / 1e3:,.1f}k"
    return fmt_money(v)


def compact(v):
    """Heatmap cell label: 1234567 -> '1.2m', 5400 -> '5k', tiny -> ''."""
    if pd.isna(v) or abs(v) < 0.5:
        return ""
    a = abs(v)
    return (f"{v / 1e6:.1f}m" if a >= 1e6 else f"{v / 1e3:.0f}k" if a >= 1e3 else f"{v:.0f}")


def tenor_years(t):
    """Sort key for tenor labels: ON < TN < SN < 1W < 1M < ... < 30Y."""
    special = {"ON": 1 / 365, "TN": 2 / 365, "SN": 3 / 365}
    if t in special:
        return special[t]
    try:
        n, u = int(t[:-1]), t[-1]
        return n * {"D": 1 / 365, "W": 7 / 365, "M": 1 / 12, "Y": 1.0}[u]
    except (ValueError, KeyError):
        return 1e9


@st.cache_data(show_spinner=False)
def build_exports(_res, key, _acc, acc_key):
    """Excel + CSV zip bytes, cached per results (keys are just cache tags)."""
    return api.export_excel(_res, _acc), api.export_csv_zip(_res, _acc)


# ======================================================================================
# Sidebar: choose a book
# ======================================================================================
with st.sidebar:
    st.markdown("### 📈 Swap DV01 Workbench")
    st.caption("NPV and bucketed DV01 for interest-rate and cross-currency swaps, "
               "computed on this machine.")
    source = st.radio("Book source", ["Demo book", "Upload CSVs"], horizontal=True,
                      key="source")
    book, book_sig = None, None
    if source == "Demo book":
        demos = demo_books()
        if not demos:
            st.info("No demo books found in mvp/demo_data/. Upload your own CSVs instead.")
        else:
            name = st.selectbox("Demo book", list(demos), format_func=pretty_demo)
            blurb = demo_blurb(demos[name])
            if blurb:
                st.caption(blurb)
            st.markdown('<div class="banner">Demo books use illustrative numbers, '
                        'not real market quotes.</div>', unsafe_allow_html=True)
            book_sig = ("demo", name)
            if st.session_state.get("book_sig") != book_sig:
                st.session_state["book"] = api.load_book_from_folder(demos[name], pretty_demo(name))
            book = st.session_state.get("book")
    else:
        ups = st.file_uploader("CSV files (curves, quotes, trades; optional holidays, fixings)",
                               type=["csv"], accept_multiple_files=True)
        if ups:
            files = {u.name: u.getvalue() for u in ups}
            book_sig = ("upload", tuple(sorted((k, len(v), hash(v)) for k, v in files.items())))
            if st.session_state.get("book_sig") != book_sig:
                st.session_state["book"] = api.load_book_from_uploads(files)
            book = st.session_state.get("book")
            st.caption("Loaded: " + ", ".join(sorted(files)))
        else:
            st.caption("Drop the CSV files of one book here. Start from the templates below.")

    # templates
    with st.expander("CSV templates", expanded=(source == "Upload CSVs")):
        if os.path.isdir(TEMPLATE_DIR):
            tmpl = sorted(f for f in os.listdir(TEMPLATE_DIR) if f.endswith(".csv"))
            for f in tmpl:
                with open(os.path.join(TEMPLATE_DIR, f), "rb") as fh:
                    st.download_button(f"⬇ {f}", fh.read(), file_name=f, mime="text/csv",
                                       key=f"tmpl_{f}", use_container_width=True)
            if not tmpl:
                st.caption("No templates available yet.")
        else:
            st.caption("Templates are not available in this build.")

    st.divider()
    page = st.radio("View", PAGES, key="page")
    st.caption(f"Version {APP_VERSION} · runs locally · no data leaves this machine")

# a new book resets results
if book_sig != st.session_state.get("book_sig"):
    st.session_state["book_sig"] = book_sig
    for k in ("results", "accuracy", "issues"):
        st.session_state.pop(k, None)
    if book is not None:
        log_event("book_loaded", source=book_sig[0],
                  book=book.name if book_sig[0] == "demo" else "upload",
                  files=book.present())

if st.session_state.get("last_page") != page:
    st.session_state["last_page"] = page
    log_event("screen_visit", screen=page)


# ======================================================================================
# Run (validation first; errors block, warnings don't)
# ======================================================================================
def run_current():
    with st.spinner("Pricing the book… the first run of a new book layout compiles the "
                    "model (a few seconds); later runs are fast."):
        res = api.run_book(book)
    st.session_state["results"] = res
    st.session_state["run_id"] = uuid.uuid4().hex          # cache tag for exports
    st.session_state["issues"] = res.issues
    st.session_state.pop("accuracy", None)
    n_err = sum(i.severity == "error" for i in res.issues)
    n_warn = sum(i.severity == "warning" for i in res.issues)
    log_event("run", ok=res.ok, validation_errors=n_err, validation_warnings=n_warn,
              trades=res.n_trades, quotes=res.n_quotes, cache_hit=res.cache_hit,
              run_s=round(res.timings.get("total", 0), 3) if res.ok else None)


# header
st.markdown("## Swap DV01 Workbench")
if book is None:
    st.info("Choose a demo book or upload CSV files in the sidebar to start.")
    if page != "Feedback":
        st.stop()
else:
    c1, c2 = st.columns([5, 1])
    with c1:
        st.markdown(f"**Book:** {book.name}  "
                    f"<span class='small-note'>· files: {', '.join(book.present()) or 'none'}</span>",
                    unsafe_allow_html=True)
    with c2:
        clicked = st.button("▶ Run", type="primary", use_container_width=True)
    # run outside the narrow button column so the spinner message gets the full width
    if clicked or "results" not in st.session_state:
        run_current()                               # also auto-runs a newly chosen book

res = st.session_state.get("results")
issues = st.session_state.get("issues", [])
n_err = sum(i.severity == "error" for i in issues)
n_warn = sum(i.severity == "warning" for i in issues)

if res is not None and not res.ok and page != "Validation":
    st.error(res.error)
    if n_err:
        st.caption("Open **Validation** in the sidebar to see each problem and how to fix it.")
elif n_warn and page == "Results":
    st.warning(f"{n_warn} validation warning(s) - results are shown, but have a look "
               f"under **Validation**.")
for note in (res.notes if res is not None else []):
    st.caption(note)


# ======================================================================================
# Pages
# ======================================================================================
def page_results(res):
    if res is None or not res.ok:
        return
    t = res.timings
    # ---- KPI tiles ----
    tiles = [(f"NPV · {r.currency}", fmt_short(r.npv),
              f"Book NPV {fmt_money(r.npv)} {r.currency} over {r.trades} trade(s)")
             for r in res.npv_by_ccy.itertuples()]
    tiles += [("Trades", f"{res.n_trades}", None), ("Market quotes", f"{res.n_quotes}", None),
              ("Run time", f"{t['total']:.2f} s",
               "compiled this run" if t["compile"] > 0 else "re-used compiled model")]
    per_row = 4                                        # keeps numbers readable on laptops
    for r0 in range(0, len(tiles), per_row):
        cols = st.columns(per_row)
        for col, (lab, val, sub) in zip(cols, tiles[r0:r0 + per_row]):
            with col:
                st.metric(lab, val, help=sub)
    st.caption(f"Valuation date {res.valuation_date:%d %b %Y} · NPV in each trade's receive-leg "
               f"currency · DV01 = change in NPV for a +1bp move in one market quote · "
               f"compile {t['compile']:.2f}s, NPV {t['npv'] * 1e3:.1f}ms, "
               f"DV01 {t['dv01'] * 1e3:.1f}ms")

    tab_npv, tab_dv01, tab_curve, tab_exp = st.tabs(
        ["NPV by trade", "DV01 ladder", "Zero curves", "Export"])

    # ---- NPV ----
    with tab_npv:
        df = res.npv.rename(columns={"trade_id": "Trade", "product": "Product",
                                     "currency": "Currency", "npv": "NPV"})
        tot = res.ladder.drop(columns=[c for c in res.ladder if c.startswith("Total ")])
        df["Total DV01"] = tot.sum(axis=0).values
        df["NPV"] = df["NPV"].round(2) + 0.0            # no "-0.00" for at-par trades
        st.dataframe(df, hide_index=True, use_container_width=True,
                     height=min(38 + 35 * len(df), 520),
                     column_config={"NPV": st.column_config.NumberColumn(format="%,.2f"),
                                    "Total DV01": st.column_config.NumberColumn(
                                        format="%,.2f", help="Sum of the trade's DV01 ladder "
                                                             "(parallel +1bp in all quotes)")})

    # ---- DV01 ----
    with tab_dv01:
        ccys = list(res.npv_by_ccy["currency"])
        options = [f"Book total · {c}" for c in ccys] + list(res.npv["trade_id"])
        a, b = st.columns([2, 3])
        with a:
            sel = st.selectbox("Show DV01 for", options,
                               help="Book totals are per currency: DV01s in different "
                                    "currencies are never added together.")
        curves_all = list(dict.fromkeys(res.ladder.index.get_level_values("curve")))
        col = f"Total {sel.split(' · ')[1]}" if sel.startswith("Book total") else sel
        # default filter = curves this selection actually has risk to
        exposed = res.ladder[col].abs().groupby(level="curve", sort=False).max()
        default = [c for c in curves_all if exposed.get(c, 0) > 1e-9] or curves_all
        with b:
            curves = st.multiselect("Curves", curves_all, default=default, key=f"curves_{col}")
        unit = sel.split(" · ")[1] if sel.startswith("Book total") else \
            res.npv.set_index("trade_id").loc[sel, "currency"]
        lad = res.ladder[col].reset_index().rename(columns={col: "dv01"})
        lad = lad[lad["curve"].isin(curves)]
        if lad.empty:
            st.info("Pick at least one curve.")
        else:
            lad["bucket"] = lad["curve"] + " " + lad["tenor"]
            colors = {c: CURVE_COLORS[i % len(CURVE_COLORS)] for i, c in enumerate(curves_all)}
            fig = px.bar(lad, x="bucket", y="dv01", color="curve", color_discrete_map=colors,
                         labels={"dv01": f"DV01 ({unit} per +1bp)", "bucket": ""},
                         hover_data={"dv01": ":,.2f", "bucket": False})
            fig.update_layout(template="plotly_white", height=380, bargap=0.25,
                              margin=dict(l=10, r=10, t=70, b=10),
                              legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0, title=None),
                              title=dict(text=f"DV01 ladder · {sel}", font=dict(size=14)))
            fig.update_xaxes(categoryorder="array", categoryarray=list(lad["bucket"]),
                             tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)

            # heatmap: curve x tenor (tenors sorted by length)
            tenors = sorted(lad["tenor"].unique(), key=tenor_years)
            hm = lad.pivot_table(index="curve", columns="tenor", values="dv01",
                                 aggfunc="sum").reindex(index=[c for c in curves_all
                                                               if c in curves], columns=tenors)
            zmax = float(abs(hm.fillna(0).values).max()) or 1.0
            heat = go.Figure(go.Heatmap(
                z=hm.values, x=tenors, y=list(hm.index), zmin=-zmax, zmax=zmax,
                colorscale=[[0, "#B2182B"], [0.5, "#F7F7F7"], [1, "#2166AC"]],
                text=[[compact(v) for v in row] for row in hm.values],
                texttemplate="%{text}", textfont=dict(size=10), hovertemplate="%{y} %{x}: %{z:,.2f}<extra></extra>",
                colorbar=dict(title=unit)))
            heat.update_layout(template="plotly_white", height=110 + 40 * len(hm),
                               margin=dict(l=10, r=10, t=30, b=10),
                               title=dict(text="DV01 heatmap (curve × tenor; blue = gains when "
                                               "rates rise)", font=dict(size=14)))
            st.plotly_chart(heat, use_container_width=True)

            with st.expander("Ladder table (all trades)"):
                show = res.ladder[res.ladder.index.get_level_values("curve").isin(curves)]
                st.dataframe(show.style.format("{:,.2f}"), use_container_width=True)

    # ---- zero curves ----
    with tab_curve:
        sel_c = st.multiselect("Curves ", list(res.zero_curve["curve"].unique()),
                               default=list(res.zero_curve["curve"].unique()), key="zc_curves")
        zc = res.zero_curve[res.zero_curve["curve"].isin(sel_c)]
        zp = res.zero_pillars[res.zero_pillars["curve"].isin(sel_c)]
        fig = go.Figure()
        all_c = list(res.zero_curve["curve"].unique())
        for c in sel_c:
            color = CURVE_COLORS[all_c.index(c) % len(CURVE_COLORS)]
            d = zc[zc["curve"] == c]
            fig.add_trace(go.Scatter(x=d["date"], y=d["zero_rate"] * 100, mode="lines", name=c,
                                     line=dict(color=color, width=2),
                                     hovertemplate="%{x|%d %b %Y}: %{y:.3f}%<extra>" + c + "</extra>"))
            p = zp[zp["curve"] == c]
            fig.add_trace(go.Scatter(x=p["date"], y=p["zero_rate"] * 100, mode="markers",
                                     name=f"{c} pillars", showlegend=False,
                                     marker=dict(color=color, size=6),
                                     hovertemplate="pillar %{x|%d %b %Y}: %{y:.3f}%<extra>"
                                                   + c + "</extra>"))
        fig.update_layout(template="plotly_white", height=440, margin=dict(l=10, r=10, t=70, b=10),
                          yaxis_title="Zero rate (%, continuous)", xaxis_title=None,
                          legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0),
                          title=dict(text="Bootstrapped zero curves", font=dict(size=14)))
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Linear zero rates between pillars (dots). Worst quote repricing error in the "
                   f"bootstrap: {res.max_residual:.1e}.")

    # ---- export ----
    with tab_exp:
        acc = st.session_state.get("accuracy")
        xlsx, zbytes = build_exports(res, st.session_state.get("run_id"), acc,
                                     None if acc is None else st.session_state.get("acc_id"))
        stem = f"dv01_{res.book_name.replace(' ', '_')}_{res.valuation_date:%Y%m%d}"
        e1, e2 = st.columns(2)
        with e1:
            if st.download_button("⬇ Excel workbook (.xlsx)", xlsx, file_name=f"{stem}.xlsx",
                                  mime="application/vnd.openxmlformats-officedocument."
                                       "spreadsheetml.sheet", use_container_width=True):
                log_event("export", kind="xlsx")
        with e2:
            if st.download_button("⬇ CSV files (.zip)", zbytes, file_name=f"{stem}_csv.zip",
                                  mime="application/zip", use_container_width=True):
                log_event("export", kind="csv")
        st.caption("Includes summary, NPV by trade and currency, DV01 ladder (wide and long), "
                   "zero rates, quotes" + (", accuracy check" if acc is not None else
                                           ". Run the accuracy check first to include it."))


def page_validation():
    st.markdown("### Validation")
    if book is None:
        return
    if not issues:
        if res is not None and res.ok:
            st.success("No problems found in the input files.")
        elif res is not None:
            st.error(res.error)
        return
    if n_err:
        st.error(f"{n_err} error(s) must be fixed before the book can run"
                 + (f"; {n_warn} warning(s) to review." if n_warn else "."))
    else:
        st.warning(f"{n_warn} warning(s). The book still runs; check these are intended.")
    df = api.issues_frame(issues)
    st.dataframe(df, hide_index=True, use_container_width=True,
                 column_config={"message": st.column_config.TextColumn(width="large"),
                                "severity": st.column_config.TextColumn(width="small")})
    st.caption("Row numbers count data rows (row 1 = first line after the header).")


def page_accuracy(res):
    st.markdown("### Accuracy check: AAD vs bump-and-reprice")
    st.markdown("We recompute every DV01 the slow, classic way (re-price each trade with each "
                "quote moved up and down by 1bp) and compare it with the fast AAD numbers; "
                "**they should agree to within 0.1% of each trade's largest bucket.**")
    if res is None or not res.ok:
        st.info("Run a book first.")
        return
    n_rep = 2 * res.n_quotes
    if st.button(f"Run accuracy check ({n_rep} full re-pricings)", type="primary"):
        with st.spinner("Bumping and re-pricing every quote…"):
            try:
                acc = api.accuracy_check(res)
                st.session_state["accuracy"] = acc
                st.session_state["acc_id"] = uuid.uuid4().hex
                log_event("accuracy_check", passed=int(acc["pass"].sum()), trades=len(acc),
                          t_bump=round(acc.attrs["t_bump"], 3))
            except ValueError as e:
                st.error(str(e))
    acc = st.session_state.get("accuracy")
    if acc is None:
        return
    n_pass = int(acc["pass"].sum())
    if n_pass == len(acc):
        st.success(f"PASS · all {len(acc)} trade(s) agree. Largest difference "
                   f"{acc['max_rel_diff'].max():.1e} of the trade's largest DV01 bucket.")
    else:
        st.error(f"{len(acc) - n_pass} of {len(acc)} trade(s) differ by more than the tolerance.")
    a = acc.attrs
    m1, m2, m3 = st.columns(3)
    m1.metric("AAD DV01 time", f"{a['t_aad'] * 1e3:.1f} ms")
    m2.metric("Bump-and-reprice time", f"{a['t_bump']:.2f} s", help=f"{a['n_reprices']} re-pricings of the same compiled model")
    m3.metric("AAD speed-up", f"{a['t_bump'] / max(a['t_aad'], 1e-9):,.0f}×")
    st.dataframe(acc, hide_index=True, use_container_width=True, column_config={
        "largest_dv01": st.column_config.NumberColumn("largest |DV01|", format="%,.2f"),
        "max_abs_diff": st.column_config.NumberColumn("max |AAD − bump|", format="%.2e"),
        "max_rel_diff": st.column_config.NumberColumn("max diff / largest", format="%.2e"),
        "worst_quote": "worst quote", "pass": st.column_config.CheckboxColumn("pass")})
    st.caption(f"Tolerance: |AAD − bump| ≤ max({a['abs_tol']}, {a['rel_tol']:.1%} × largest "
               f"|DV01|) for every quote. Bump = central difference, ±1bp.")


def page_feedback():
    st.markdown("### Feedback")
    st.caption("Saved on this machine only (app/feedback/feedback.jsonl). Thank you!")
    with st.form("feedback", clear_on_submit=True):
        rating = st.select_slider("How useful is this tool for your work?",
                                  options=[1, 2, 3, 4, 5], value=4,
                                  format_func=lambda v: {1: "1 · not useful", 2: "2", 3: "3",
                                                         4: "4", 5: "5 · very useful"}[v])
        useful = st.text_area("What was useful?")
        missing = st.text_area("What was missing or confusing?")
        role = st.selectbox("Your role (optional)", ["", "Risk analyst", "Treasury",
                                                     "Front office / trading", "Quant",
                                                     "Other"])
        email = st.text_input("Email (optional)",
                              help="Only if you are happy for us to follow up.")
        if st.form_submit_button("Send feedback", type="primary"):
            _append_jsonl(FEEDBACK_FILE, dict(
                ts=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                session=st.session_state.get("sid"), app_version=APP_VERSION,
                rating=rating, useful=useful.strip(), missing=missing.strip(), role=role,
                email=email.strip() or None,
                book=(book.name if book is not None and book.source != "upload" else
                      ("upload" if book is not None else None))))
            log_event("feedback_submitted", rating=rating)
            st.success("Thanks - your feedback was saved.")


if page == "Results":
    page_results(res)
elif page == "Validation":
    page_validation()
elif page == "Accuracy check":
    page_accuracy(res)
else:
    page_feedback()
