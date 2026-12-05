/* Swap Risk Workbench - front end. Plain JS, no build step, no chart library:
   the two charts (zero curve, DV01 bars) are drawn as SVG by hand. */
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const state = {
  demos: [], demo: null, files: new Map(), res: null,
  curve: 0, ccy: null, view: "trade", pick: "book", bp: 1,
  sort: { npv: { key: null, dir: 1 }, trade: { key: "absdv01", dir: -1 } },
};

/* ------------------------------------------------------------------ formatting */
const nf0 = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
const nf2 = new Intl.NumberFormat("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const MINUS = "−";
function num(v, dp) {
  if (v == null || !isFinite(v)) return "";
  const a = Math.abs(v);
  const s = (dp === 2 || (dp == null && a < 10 && a > 0)) ? nf2.format(a) : nf0.format(a);
  return (v < 0 && s !== "0" && s !== "0.00" ? MINUS : "") + s;
}
const sign = (v) => (v > 0 ? "pos" : v < 0 ? "neg" : "dim");
const pct = (v, dp = 3) => (v == null ? "" : (v * 100).toFixed(dp) + "%");
function secs(s) {
  if (s == null) return "";
  if (s < 0.001) return (s * 1e6).toFixed(0) + " µs";
  if (s < 1) return (s * 1000).toFixed(s < 0.01 ? 2 : 0) + " ms";
  return s.toFixed(s < 10 ? 2 : 1) + " s";
}
const short = (iso) => iso || "";

/* ------------------------------------------------------------------ tooltip */
const tip = $("#tip");
function showTip(e, html) {
  tip.innerHTML = html; tip.hidden = false;
  const r = tip.getBoundingClientRect();
  let x = e.clientX + 14, y = e.clientY + 14;
  if (x + r.width > innerWidth - 8) x = e.clientX - r.width - 14;
  if (y + r.height > innerHeight - 8) y = e.clientY - r.height - 14;
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
const hideTip = () => { tip.hidden = true; };

/* ------------------------------------------------------------------ tabs */
const TABS = ["data", "curves", "valuation", "risk"];
function setTab(name) {
  $$(".tick").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
  TABS.forEach((t) => { $("#tab-" + t).hidden = t !== name; });
  $("#proof").hidden = !state.res || name === "data";
  hideTip();
  window.scrollTo(0, 0);
  if (name === "curves") drawCurveChart();
}
$$(".tick").forEach((b) => b.addEventListener("click", () => setTab(b.dataset.tab)));
$(".axis").addEventListener("keydown", (e) => {
  if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
  const enabled = $$(".tick").filter((b) => !b.disabled);
  const i = enabled.indexOf(document.activeElement);
  if (i < 0) return;
  const next = enabled[(i + (e.key === "ArrowRight" ? 1 : enabled.length - 1)) % enabled.length];
  next.focus(); setTab(next.dataset.tab);
});

/* ------------------------------------------------------------------ data tab */
// When the app is shared behind an access code, an expired session answers 401:
// go back to the sign-in page, then return here.
function toSignin(resp) {
  if (resp.status !== 401) return false;
  location.href = "/signin?next=" + encodeURIComponent(location.pathname);
  return true;
}
async function loadDemos() {
  try {
    const resp = await fetch("/api/demos");
    if (toSignin(resp)) return;
    state.demos = await resp.json();
  } catch { state.demos = []; }
  const ul = $("#demos");
  ul.innerHTML = state.demos.map((d) => `
    <li class="demo" role="option" tabindex="0" aria-selected="false" data-id="${esc(d.id)}">
      <span class="demo-title">${esc(d.title)}</span>
      <span class="demo-count">${d.trades} trade${d.trades === 1 ? "" : "s"}</span>
      <span class="demo-desc">${esc(d.description)}</span>
    </li>`).join("");
  $$(".demo", ul).forEach((li) => {
    const pick = () => {
      state.demo = li.dataset.id;
      $$(".demo", ul).forEach((x) => x.setAttribute("aria-selected", String(x === li)));
      $("#run-demo").disabled = false;
    };
    li._pick = pick;
    li.addEventListener("click", pick);
    li.addEventListener("dblclick", () => { pick(); runDemo(); });
    li.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); if (e.key === "Enter") runDemo(); }
    });
  });
  const first = $(".demo", ul);
  if (first && !state.demo) first._pick();
}

const FILES = [
  ["curves", "curves.csv", true], ["quotes", "quotes.csv", true], ["trades", "trades.csv", true],
  ["holidays", "holidays.csv", false], ["fixings", "fixings.csv", false],
];
function fileKey(name) {
  const stem = name.toLowerCase().replace(/\.csv$/, "").trim();
  const hits = FILES.filter(([k]) => stem === k || new RegExp(`(^|[^a-z])${k}([^a-z]|$)`).test(stem));
  return hits.length === 1 ? hits[0][0] : null;
}
function renderFileCheck() {
  const have = new Set([...state.files.keys()].map(fileKey));
  $("#filecheck").innerHTML = FILES.map(([k, f, req]) => {
    const ok = have.has(k);
    const cls = ok ? "have" : !req ? "opt" : state.files.size ? "miss" : "todo";
    return `<li class="${cls}"><span class="mark">${ok ? "✓" : req ? "–" : ""}</span>
      <span>${f}${req ? "" : " <span class='dim'>(optional)</span>"}</span></li>`;
  }).join("");
  const unknown = [...state.files.keys()].filter((n) => !fileKey(n));
  if (unknown.length) {
    $("#filecheck").insertAdjacentHTML("beforeend",
      `<li class="miss" style="grid-column:1/-1"><span class="mark">?</span><span>Not recognised: ${esc(unknown.join(", "))}</span></li>`);
  }
  $("#run-upload").disabled = !FILES.filter((x) => x[2]).every(([k]) => have.has(k));
}
function addFiles(list) {
  for (const f of list) if (/\.csv$/i.test(f.name)) state.files.set(f.name, f);
  renderFileCheck();
}
$("#file").addEventListener("change", (e) => addFiles(e.target.files));
const drop = $("#drop");
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => addFiles(e.dataTransfer.files));

function setStatus(text, kind = "") {
  const s = $("#status"); s.className = "status " + kind; s.textContent = text;
}
function renderIssues(issues) {
  const box = $("#issues");
  if (!issues || !issues.length) { box.innerHTML = ""; return; }
  const sorted = [...issues].sort((a, b) => (a.severity === "error" ? 0 : 1) - (b.severity === "error" ? 0 : 1));
  const shown = sorted.slice(0, 60);
  box.innerHTML = `<div class="issues">${shown.map((i) => `
    <div class="issue"><span class="sev ${esc(i.severity)}">${i.severity === "error" ? "Error" : "Warning"}</span>
    <span>${esc(i.message)}</span></div>`).join("")}</div>
    ${sorted.length > shown.length ? `<p class="note">and ${sorted.length - shown.length} more.</p>` : ""}`;
}

async function run(url, opts, label) {
  $("#run-demo").disabled = $("#run-upload").disabled = true;
  setStatus(`Valuing ${label}. The first run of a new book takes a few seconds to set up.`, "busy");
  renderIssues([]);
  let r;
  try {
    const resp = await fetch(url, { method: "POST", ...opts });
    if (toSignin(resp)) return;
    r = await resp.json();
  } catch (e) {
    r = { ok: false, error: "The app did not respond. Check that it is still running, then try again." };
  }
  $("#run-demo").disabled = !state.demo;
  renderFileCheck();
  if (!r.ok) {
    setStatus(r.error || "The book could not be valued.", "err");
    renderIssues(r.issues);
    return;
  }
  const w = (r.issues || []).filter((i) => i.severity === "warning").length;
  setStatus(`Valued ${r.book}.` + (w ? ` ${w} data warning${w > 1 ? "s" : ""} listed below.` : ""));
  renderIssues(r.issues);
  showResults(r);
}
function runDemo() {
  if (!state.demo) return;
  const d = state.demos.find((x) => x.id === state.demo);
  run(`/api/run/demo/${encodeURIComponent(state.demo)}`, {}, d ? d.title : "the demo book");
}
$("#run-demo").addEventListener("click", runDemo);
$("#run-upload").addEventListener("click", () => {
  const fd = new FormData();
  for (const [name, f] of state.files) fd.append("files", f, name);
  run("/api/run/upload", { body: fd }, "your files");
});

/* ------------------------------------------------------------------ results */
function showResults(r) {
  state.res = r;
  state.curve = 0;
  state.pick = "book";
  const ccys = r.totals.map((t) => t.currency);
  if (!ccys.includes(state.ccy)) state.ccy = ccys[0];
  $$(".tick").forEach((b) => { b.disabled = false; });
  $("#bookline").textContent = `${r.book}, valued on ${r.valuation_date}`;
  const dl = $("#download"); dl.hidden = false; dl.href = `/api/export/${r.run_id}`;
  renderCurves(); renderValuation(); renderRisk(); renderProof();
  setTab("valuation");
}

/* ---------------- curves */
function renderCurves() {
  const r = state.res;
  const nq = r.curves.reduce((a, c) => a + c.pillars.length, 0);
  $("#curves-lede").textContent =
    `${r.curves.length} curve${r.curves.length > 1 ? "s" : ""} built from ${nq} market quotes. ` +
    `Each point is one quote's tenor, and the curve reprices every quote exactly.`;
  $("#curve-list").innerHTML = r.curves.map((c, i) => `
    <li><button data-i="${i}" aria-current="${i === state.curve}">
      <span class="cname">${esc(c.name)}</span>
      <span class="cmeta">${esc(c.currency)}, ${c.pillars.length} tenors</span></button></li>`).join("");
  $$("#curve-list button").forEach((b) => b.addEventListener("click", () => {
    state.curve = +b.dataset.i;
    $$("#curve-list button").forEach((x) => x.setAttribute("aria-current", String(x === b)));
    renderCurveDetail();
  }));
  renderCurveDetail();
}
const TYPE_TEXT = { SingleCurve: "Single curve (discounts and projects itself)",
  MultiCurve: "Projection curve, discounted on another curve", CrossCurrency: "Cross-currency basis curve" };
function renderCurveDetail() {
  const c = state.res.curves[state.curve];
  $("#curve-head").innerHTML = `
    <span>Currency <b>${esc(c.currency)}</b></span>
    <span>Type <b>${esc(TYPE_TEXT[c.type] || c.type)}</b></span>
    <span>Day count <b>${esc(c.day_count)}</b></span>
    ${c.parents.length ? `<span>Uses <b>${esc(c.parents.join(", "))}</b></span>` : ""}`;
  $("#pillar-table").innerHTML = `
    <thead><tr><th>Tenor</th><th>Instrument</th><th class="num">Market quote</th>
      <th>Pillar date</th><th class="num">Zero rate</th></tr></thead>
    <tbody>${c.pillars.map((p) => `<tr><td class="strong">${esc(p.tenor)}</td><td>${esc(p.instrument)}</td>
      <td class="num">${pct(p.quote, 4)}</td><td>${esc(p.date)}</td><td class="num">${pct(p.zero, 4)}</td></tr>`).join("")}
    </tbody>`;
  drawCurveChart();
}
function niceTicks(lo, hi, n = 5) {
  const span = hi - lo || 1, raw = span / n, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n) || mag * 10;
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12; v += step) out.push(+v.toFixed(10));
  return out;
}
function drawCurveChart() {
  const host = $("#curve-chart");
  if (!state.res || $("#tab-curves").hidden) return;
  const c = state.res.curves[state.curve];
  const W = Math.max(320, host.clientWidth - 24), H = Math.round(Math.min(340, Math.max(220, W * 0.36)));
  const m = { l: 52, r: 16, t: 10, b: 34 };
  const pts = c.pillars.filter((p) => p.t != null && p.zero != null);
  const xs = c.line.map((d) => d[0]).concat(pts.map((p) => p.t));
  const ys = c.line.map((d) => d[1] * 100).concat(pts.map((p) => p.zero * 100));
  const xmax = Math.max(...xs), ylo = Math.min(...ys), yhi = Math.max(...ys);
  const pad = (yhi - ylo) * 0.12 || 0.25;
  const yt = niceTicks(ylo - pad, yhi + pad, 5), y0 = yt[0], y1 = yt[yt.length - 1];
  const xt = niceTicks(0, xmax, Math.min(8, Math.max(3, Math.round(W / 110))));
  const X = (t) => m.l + (t / (xt[xt.length - 1] || xmax)) * (W - m.l - m.r);
  const Y = (v) => m.t + (1 - (v - y0) / (y1 - y0)) * (H - m.t - m.b);
  const path = c.line.map((d, i) => `${i ? "L" : "M"}${X(d[0]).toFixed(1)},${Y(d[1] * 100).toFixed(1)}`).join("");
  host.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Zero rate curve for ${esc(c.name)}">
    ${yt.map((v) => `<line class="gridline" x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}"/>
      <text class="lbl" x="${m.l - 8}" y="${Y(v) + 4}" text-anchor="end">${v.toFixed(2)}%</text>`).join("")}
    <line class="axisline" x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}"/>
    ${xt.map((t) => `<text class="lbl" x="${X(t)}" y="${H - m.b + 18}" text-anchor="middle">${t}y</text>`).join("")}
    <path class="line" d="${path}"/>
    ${pts.map((p, i) => `<circle class="pt" data-i="${i}" cx="${X(p.t)}" cy="${Y(p.zero * 100)}" r="4"/>`).join("")}
    <rect class="hit" x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}"/>
  </svg>`;
  const svg = $("svg", host), hit = $(".hit", host), dots = $$(".pt", host);
  hit.addEventListener("mousemove", (e) => {
    const b = svg.getBoundingClientRect(), x = (e.clientX - b.left) * (W / b.width);
    let best = 0, bd = Infinity;
    pts.forEach((p, i) => { const d = Math.abs(X(p.t) - x); if (d < bd) { bd = d; best = i; } });
    dots.forEach((d, i) => d.classList.toggle("on", i === best));
    const p = pts[best];
    showTip(e, `<b>${esc(p.tenor)}</b> ${esc(p.instrument)}<br>Market quote ${pct(p.quote, 4)}<br>Zero rate ${pct(p.zero, 4)}<br>${esc(p.date)}`);
  });
  hit.addEventListener("mouseleave", () => { dots.forEach((d) => d.classList.remove("on")); hideTip(); });
}
let rz; addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(() => { drawCurveChart(); if (state.view === "chart") renderRiskBody(); }, 120); });

/* ---------------- valuation */
function renderValuation() {
  const r = state.res;
  $("#totals").innerHTML = r.totals.map((t) => `
    <div class="total"><span class="total-val ${sign(t.npv)}">${esc(t.currency)} ${num(t.npv, 0)}</span>
    <span class="total-lbl">Total value of ${t.trades} ${t.currency} trade${t.trades > 1 ? "s" : ""}</span></div>`).join("");
  renderNpvTable();
}
const NPV_COLS = [
  ["id", "Trade", ""], ["product", "Product", ""], ["direction", "Direction", ""],
  ["notional", "Notional", "num"], ["start", "Start", ""], ["maturity", "Maturity", ""],
  ["currency", "Ccy", ""], ["npv", "Value (NPV)", "num"],
];
function sortRows(rows, s) {
  if (!s.key) return rows;
  return [...rows].sort((a, b) => {
    const x = a[s.key], y = b[s.key];
    return (typeof x === "number" ? x - y : String(x).localeCompare(String(y))) * s.dir;
  });
}
function headCells(cols, s, table) {
  return cols.map(([k, label, cls]) => `<th class="${cls} sortable" data-k="${k}" tabindex="0"
    ${s.key === k ? `aria-sort="${s.dir > 0 ? "ascending" : "descending"}"` : ""}>${label}</th>`).join("");
}
function wireSort(table, s, rerender) {
  $$("th.sortable", table).forEach((th) => {
    const go = () => { const k = th.dataset.k; s.dir = s.key === k ? -s.dir : (th.classList.contains("num") ? -1 : 1); s.key = k; rerender(); };
    th.addEventListener("click", go);
    th.addEventListener("keydown", (e) => { if (e.key === "Enter") go(); });
  });
}
function renderNpvTable() {
  const q = $("#trade-filter").value.trim().toLowerCase();
  const rows = sortRows(state.res.trades.filter((t) => !q ||
    [t.id, t.product, t.direction, t.currency].join(" ").toLowerCase().includes(q)), state.sort.npv);
  const t = $("#npv-table");
  t.innerHTML = `<thead><tr>${headCells(NPV_COLS, state.sort.npv)}</tr></thead>
    <tbody>${rows.map((x) => `<tr><td class="strong">${esc(x.id)}</td><td>${esc(x.product)}</td>
      <td>${esc(x.direction)}</td><td class="num">${num(x.notional, 0)}</td><td>${short(x.start)}</td>
      <td>${short(x.maturity)}</td><td>${esc(x.currency)}</td>
      <td class="num ${sign(x.npv)}">${num(x.npv, 0)}</td></tr>`).join("")}</tbody>`;
  wireSort(t, state.sort.npv, renderNpvTable);
}
$("#trade-filter").addEventListener("input", renderNpvTable);

/* ---------------- risk */
// Change in value when ONE quote moves by N bp, everything else fixed. Both terms come
// from the single AAD run (DV01 per 1bp, gamma per 1bp^2), so the slider never calls
// the server:  dV = N * DV01 + 1/2 * N^2 * gamma
function riskData() {
  const r = state.res, ccy = state.ccy, N = state.bp;
  const idx = r.trades.map((t, i) => (t.currency === ccy ? i : -1)).filter((i) => i >= 0);
  const qs = r.quotes.map((_, j) => j).filter((j) => idx.some((i) => Math.abs(r.dv01[i][j]) > 1e-9));
  const lin = (i, j) => N * r.dv01[i][j];
  const cvx = (i, j) => 0.5 * N * N * (r.gamma ? r.gamma[i][j] : 0);
  const v = (i, j) => lin(i, j) + cvx(i, j);
  const total = qs.map((j) => idx.reduce((a, i) => a + v(i, j), 0));
  return { r, ccy, idx, qs, total, v, lin, cvx, N, mv: bpLabel(N) };
}
const bpLabel = (n) => (n > 0 ? "+" : n < 0 ? MINUS : "") + Math.abs(n) + "bp";
const bpWords = (n) => `${n < 0 ? "falls" : "rises"} by ${Math.abs(n)} basis point${Math.abs(n) === 1 ? "" : "s"} (${(Math.abs(n) / 100).toFixed(2)}%)`;

/* the rate-move slider (0 is skipped: it would show nothing) */
const bpIn = $("#bp"), bpOut = $("#bp-out");
function setBp(n, fromSlider) {
  n = Math.max(-100, Math.min(100, Math.round(n))) || (state.bp > 0 ? -1 : 1);
  state.bp = n;
  if (!fromSlider || +bpIn.value !== n) bpIn.value = n;
  bpOut.textContent = bpLabel(n);
  paintBp(n);
  $$("#bp-presets button").forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.bp === n)));
  if (state.res) renderRiskBody();
}
function paintBp(n) {
  // filled part of the track runs from 0 to the move, in % of the input width
  // (the thumb centre travels over width minus one thumb, hence the 9px correction)
  const at = (v) => `calc(9px + (100% - 18px) * ${(v + 100) / 200})`;
  bpIn.style.setProperty("--lo", at(Math.min(0, n)));
  bpIn.style.setProperty("--hi", at(Math.max(0, n)));
  bpIn.setAttribute("aria-valuetext", `${n > 0 ? "+" : n < 0 ? "minus " : ""}${Math.abs(n)} basis point${Math.abs(n) === 1 ? "" : "s"}`);
}
paintBp(state.bp);
bpIn.addEventListener("input", () => setBp(+bpIn.value, true));
$$("#bp-presets button").forEach((b) => b.addEventListener("click", () => setBp(+b.dataset.bp)));
function renderRisk() {
  const ccys = state.res.totals.map((t) => t.currency);
  $("#ccy-seg").innerHTML = ccys.map((c) => `<button role="radio" data-ccy="${esc(c)}" aria-checked="${c === state.ccy}">${esc(c)} trades</button>`).join("");
  $("#ccy-seg").hidden = ccys.length < 2;
  $$("#ccy-seg button").forEach((b) => b.addEventListener("click", () => {
    state.ccy = b.dataset.ccy; state.pick = "book";
    $$("#ccy-seg button").forEach((x) => x.setAttribute("aria-checked", String(x === b)));
    renderRiskBody();
  }));
  renderRiskBody();
}
$$("#view-seg button").forEach((b) => b.addEventListener("click", () => {
  state.view = b.dataset.view;
  $$("#view-seg button").forEach((x) => x.setAttribute("aria-checked", String(x === b)));
  renderRiskBody();
}));
$("#trade-pick").addEventListener("change", (e) => { state.pick = e.target.value; renderRiskBody(); });

function renderRiskBody() {
  const d = riskData();
  $("#risk-lede").textContent =
    `Change in value, in ${d.ccy}, if one market quote ${bpWords(d.N)} and everything else stays the same. ` +
    `Positive means the position gains.`;
  const pick = $("#trade-pick");
  pick.hidden = state.view !== "chart";
  pick.innerHTML = `<option value="book">All ${esc(d.ccy)} trades</option>` +
    d.idx.map((i) => `<option value="${i}" ${String(i) === state.pick ? "selected" : ""}>${esc(d.r.trades[i].id)}</option>`).join("");
  pick.value = state.pick;
  const body = $("#risk-body");
  hideTip();
  if (!d.qs.length) { body.innerHTML = `<p class="note">These trades have no rate sensitivity.</p>`; return; }
  ({ trade: riskByTrade, ladder: riskLadder, heat: riskHeat, chart: riskChart })[state.view](d, body);
}
const qlabel = (r, j) => `${r.quotes[j][0]} ${r.quotes[j][1]}`;

function riskByTrade(d, body) {
  const rows = d.idx.map((i) => {
    const v = d.qs.map((j) => d.v(i, j));
    let k = 0; v.forEach((x, n) => { if (Math.abs(x) > Math.abs(v[k])) k = n; });
    const tot = v.reduce((a, b) => a + b, 0), t = d.r.trades[i];
    const cx = d.qs.reduce((a, j) => a + d.cvx(i, j), 0);
    return { id: t.id, product: t.product, maturity: t.maturity, npv: t.npv, dv01: tot, absdv01: Math.abs(tot),
             cvx: cx, big: qlabel(d.r, d.qs[k]), bigv: v[k] };
  });
  const cols = [["id", "Trade", ""], ["product", "Product", ""], ["maturity", "Maturity", ""],
    ["npv", "Value (NPV)", "num"], ["dv01", `Change, each quote ${d.mv}`, "num"], ["cvx", "of which convexity", "num"],
    ["big", "Largest single exposure", ""], ["bigv", "Amount", "num"]];
  const s = state.sort.trade;
  const sorted = sortRows(rows, s);
  const sumN = rows.reduce((a, x) => a + x.npv, 0), sumD = rows.reduce((a, x) => a + x.dv01, 0),
        sumC = rows.reduce((a, x) => a + x.cvx, 0);
  body.innerHTML = `<div class="table-wrap tall"><table class="grid" id="bytrade">
    <thead><tr>${headCells(cols, s.key === "absdv01" ? { key: "dv01", dir: -1 } : s)}</tr></thead>
    <tbody>${sorted.map((x) => `<tr><td class="strong">${esc(x.id)}</td><td>${esc(x.product)}</td><td>${x.maturity}</td>
      <td class="num ${sign(x.npv)}">${num(x.npv, 0)}</td><td class="num ${sign(x.dv01)}">${num(x.dv01)}</td>
      <td class="num dim">${num(x.cvx)}</td><td>${esc(x.big)}</td><td class="num ${sign(x.bigv)}">${num(x.bigv)}</td></tr>`).join("")}</tbody>
    <tfoot><tr><td>All ${esc(d.ccy)} trades</td><td></td><td></td><td class="num ${sign(sumN)}">${num(sumN, 0)}</td>
      <td class="num ${sign(sumD)}">${num(sumD)}</td><td class="num dim">${num(sumC)}</td><td></td><td></td></tr></tfoot></table></div>
    <p class="note">"Change, each quote ${d.mv}" adds up the effect of moving each quote on its own. "Of which convexity" is the part that
      ${d.N < 0 ? MINUS : ""}${Math.abs(d.N)}&nbsp;×&nbsp;DV01 alone would miss.</p>`;
  wireSort($("#bytrade"), s, () => renderRiskBody());
}

function groupByCurve(d) {
  const groups = [];
  d.qs.forEach((j, n) => {
    const c = d.r.quotes[j][0];
    if (!groups.length || groups[groups.length - 1].curve !== c) groups.push({ curve: c, rows: [] });
    groups[groups.length - 1].rows.push({ j, n });
  });
  return groups;
}
function riskLadder(d, body) {
  const ids = d.idx.map((i) => d.r.trades[i].id);
  body.innerHTML = `<div class="table-wrap tall"><table class="grid">
    <thead><tr><th class="sticky">Quote</th><th class="num">All ${esc(d.ccy)} trades</th>
      ${ids.map((x) => `<th class="num">${esc(x)}</th>`).join("")}</tr></thead>
    <tbody>${groupByCurve(d).map((g) => `<tr class="group"><td class="sticky">${esc(g.curve)}</td><td colspan="${ids.length + 1}"></td></tr>` +
      g.rows.map(({ j, n }) => `<tr><td class="sticky strong">${esc(d.r.quotes[j][1])}</td>
        <td class="num strong ${sign(d.total[n])}">${num(d.total[n])}</td>
        ${d.idx.map((i) => { const v = d.v(i, j); return `<td class="num ${Math.abs(v) < 0.005 ? "dim" : sign(v)}">${Math.abs(v) < 0.005 ? "–" : num(v)}</td>`; }).join("")}
      </tr>`).join("")).join("")}</tbody>
    <tfoot><tr><td class="sticky">Total</td><td class="num ${sign(sum(d.total))}">${num(sum(d.total))}</td>
      ${d.idx.map((i) => { const v = d.qs.reduce((a, j) => a + d.v(i, j), 0); return `<td class="num ${sign(v)}">${num(v)}</td>`; }).join("")}</tr></tfoot>
  </table></div>`;
}
const sum = (a) => a.reduce((x, y) => x + y, 0);

// Colour scale top = 95th percentile of the non-zero sizes, so one huge bucket does not
// wash every other cell out to white (cells above it are simply fully saturated).
function scaleMax(vals) {
  const a = vals.map(Math.abs).filter((x) => x > 0.005).sort((x, y) => x - y);
  return a.length ? a[Math.min(a.length - 1, Math.floor(a.length * 0.95))] : 0;
}
function heatColor(v, max) {
  if (!max || !v) return "#f2f2f0";
  const a = Math.min(1, Math.abs(v) / max) ** 0.5;
  const [r, g, b] = v > 0 ? [14, 124, 116] : [181, 72, 59];
  const mix = (c, n) => Math.round(242 + (c - 242) * a);
  return `rgb(${mix(r)},${mix(g)},${mix(b)})`;
}
function riskHeat(d, body) {
  const ids = d.idx.map((i) => d.r.trades[i].id);
  const cells = []; d.idx.forEach((i) => d.qs.forEach((j) => cells.push(d.v(i, j))));
  const mt = scaleMax(cells), mT = scaleMax(d.total);
  body.innerHTML = `<div class="table-wrap tall"><table class="grid heat" id="heat">
    <thead><tr><th class="sticky">Quote</th><th class="rot"><span>All ${esc(d.ccy)}</span></th>
      ${ids.map((x) => `<th class="rot"><span>${esc(x)}</span></th>`).join("")}</tr></thead>
    <tbody>${d.qs.map((j, n) => `<tr><td class="sticky">${esc(qlabel(d.r, j))}</td>
      <td class="cell wide" data-n="${n}" data-i="-1" style="background:${heatColor(d.total[n], mT)}"></td>
      ${d.idx.map((i) => `<td class="cell" data-n="${n}" data-i="${i}" style="background:${heatColor(d.v(i, j), mt)}"></td>`).join("")}
    </tr>`).join("")}</tbody></table></div>
    <div class="legend"><span>Loses value</span><span class="ramp"></span><span>Gains value</span>
      <span>, for ${d.mv} in one quote. Darker is larger. Hover a cell for the amount.</span></div>`;
  $("#heat").addEventListener("mousemove", (e) => {
    const td = e.target.closest("td.cell"); if (!td) { hideTip(); return; }
    const n = +td.dataset.n, i = +td.dataset.i, j = d.qs[n];
    const ii = i < 0 ? d.idx : [i];
    const L = ii.reduce((a, t) => a + d.lin(t, j), 0), C = ii.reduce((a, t) => a + d.cvx(t, j), 0);
    showTip(e, `<b>${esc(i < 0 ? "All " + d.ccy + " trades" : d.r.trades[i].id)}</b><br>${esc(qlabel(d.r, j))} ${d.mv}<br>${tipAmount(d, L, C)}`);
  });
  $("#heat").addEventListener("mouseleave", hideTip);
}

function riskChart(d, body) {
  const ii = state.pick === "book" ? d.idx : [+state.pick];
  const vals = d.qs.map((j, n) => (state.pick === "book" ? d.total[n] : d.v(+state.pick, j)));
  const W = Math.max(340, body.clientWidth || 900);
  const lo = Math.min(0, ...vals), hi = Math.max(0, ...vals);
  const yt = niceTicks(lo, hi, 5), y0 = Math.min(yt[0], lo), y1 = Math.max(yt[yt.length - 1], hi);
  const groups = groupByCurve(d), gap = 14;
  const slot0 = (W - 82 - gap * (groups.length - 1)) / vals.length;
  const rot = slot0 < 34;                         // narrow bars: tenor labels turned 60 degrees
  const H = rot ? 380 : 340, m = { l: Math.max(56, 16 + 7.4 * Math.max(...yt.map((v) => num(v, 0).length))), r: 12, t: 14, b: rot ? 92 : 62 };
  const n = vals.length, slot = (W - m.l - m.r - gap * (groups.length - 1)) / n;
  const Y = (v) => m.t + (1 - (v - y0) / (y1 - y0 || 1)) * (H - m.t - m.b);
  const bw = Math.max(2, Math.min(28, slot - 2));
  let x = m.l, bars = "", labels = "", seps = "";
  groups.forEach((g, gi) => {
    const gx0 = x;
    g.rows.forEach(({ j, n: k }) => {
      const v = vals[k], yA = Y(Math.max(v, 0)), yB = Y(Math.min(v, 0));
      bars += `<rect class="bar ${v >= 0 ? "bar-pos" : "bar-neg"}" data-k="${k}" x="${(x + (slot - bw) / 2).toFixed(1)}" y="${yA.toFixed(1)}"
        width="${bw.toFixed(1)}" height="${Math.max(0.5, yB - yA).toFixed(1)}" rx="1.5"/>`;
      const lx = (x + slot / 2).toFixed(1), ly = H - m.b + 15;
      if (!rot) labels += `<text class="lbl" x="${lx}" y="${ly}" text-anchor="middle">${esc(d.r.quotes[j][1])}</text>`;
      else if (slot >= 9) labels += `<text class="lbl" x="${lx}" y="${ly - 4}" text-anchor="end" transform="rotate(-60 ${lx} ${ly - 4})">${esc(d.r.quotes[j][1])}</text>`;
      x += slot;
    });
    labels += `<text class="grouplbl" x="${((gx0 + x) / 2).toFixed(1)}" y="${H - m.b + (rot ? 76 : 36)}" text-anchor="middle">${esc(g.curve)}</text>`;
    if (gi < groups.length - 1) { seps += `<line class="gridline" x1="${x + gap / 2}" x2="${x + gap / 2}" y1="${m.t}" y2="${H - m.b}"/>`; x += gap; }
  });
  body.innerHTML = `<div class="chart"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="DV01 by quote">
    ${yt.map((v) => `<line class="gridline" x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}"/>
      <text class="lbl" x="${m.l - 8}" y="${Y(v) + 4}" text-anchor="end">${num(v, 0)}</text>`).join("")}
    ${seps}<line class="zero" x1="${m.l}" x2="${W - m.r}" y1="${Y(0)}" y2="${Y(0)}"/>${bars}${labels}</svg></div>
    <p class="note">Bars show the ${esc(d.ccy)} change for ${d.mv} in each quote${slot < 9 ? ". Hover a bar for its tenor" : ""}.</p>`;
  const svg = $("svg", body);
  svg.addEventListener("mousemove", (e) => {
    const b = e.target.closest(".bar"); $$(".bar", svg).forEach((x) => x.classList.toggle("on", x === b));
    if (!b) { hideTip(); return; }
    const k = +b.dataset.k;
    const j = d.qs[k], L = ii.reduce((a, t) => a + d.lin(t, j), 0), C = ii.reduce((a, t) => a + d.cvx(t, j), 0);
    showTip(e, `<b>${esc(qlabel(d.r, j))}</b> ${d.mv}<br>${tipAmount(d, L, C)}`);
  });
  svg.addEventListener("mouseleave", () => { hideTip(); $$(".bar", svg).forEach((x) => x.classList.remove("on")); });
}

function tipAmount(d, L, C) {
  return `${d.ccy} <b>${num(L + C)}</b><br><span class="tip-dim">${d.N < 0 ? MINUS : ""}${Math.abs(d.N)} × DV01: ${num(L)}<br>Convexity: ${num(C)}</span>`;
}

/* ---------------- AAD proof note */
function renderProof() {
  const t = state.res.timing, r = state.res;
  const nT = r.trades.length, nQ = t.n_quotes;
  const x = t.bump_est_s / Math.max(t.aad_s, 1e-9);
  const w = (s) => Math.max(1, (78 * s) / Math.max(t.bump_est_s, t.aad_s)).toFixed(1);  // leave room for the time label
  $("#proof").innerHTML = `
    <p><b>How the risk was calculated.</b> All ${nf0.format(nT * nQ)} sensitivities (${nT} trade${nT > 1 ? "s" : ""} × ${nQ} quotes)
      came from one adjoint (AAD) pass in <b>${secs(t.aad_s)}</b>. Bump-and-reprice would need ${nf0.format(t.n_reprices)} full revaluations:
      about <b>${secs(t.bump_est_s)}</b>, estimated from one revaluation timed at ${secs(t.reprice_s)}.
      That makes AAD roughly <b>${x >= 10 ? nf0.format(x) : x.toFixed(1)}× faster</b> here.
      Convexity (gamma) for every trade and quote took a further ${secs(t.gamma_s)} in the same run,
      so the rate slider recalculates nothing: each figure is N × DV01 + ½ × N² × gamma.
      ${t.compile_s > 0 ? `The first run of this book layout also included a one-off ${secs(t.compile_s)} setup.` : ""}</p>
    <div class="bars" aria-hidden="true">
      <span>AAD</span><span class="bar-row"><span class="b b-aad" style="width:${w(t.aad_s)}%"></span><span class="t">${secs(t.aad_s)}</span></span>
      <span>Bump (estimate)</span><span class="bar-row"><span class="b b-bump" style="width:${w(t.bump_est_s)}%"></span><span class="t">${secs(t.bump_est_s)}</span></span>
    </div>`;
}

loadDemos();
renderFileCheck();
