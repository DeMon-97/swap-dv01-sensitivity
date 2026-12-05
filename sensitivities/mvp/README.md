# Swap DV01 Tool – Tester Guide

Thank you for testing this tool. This guide explains what it does, how to start
it on your own computer, and how to tell us what you think. No programming
knowledge is needed beyond copying one command into a terminal.

---

## 1. What the tool does

You give it a book of interest-rate swaps plus the market quotes used to build
the curves. It returns:

- the **NPV** of each trade, and
- the **bucketed DV01**: how much each trade (and the whole book) changes in
  value when each individual market quote moves by one basis point (0.01%).

DV01 is reported against the **market quotes you supply** (deposits, OIS, IRS,
cross-currency basis), so the buckets line up with the instruments your desk
actually hedges with. All buckets are computed in a single pass using
algorithmic differentiation (AAD), rather than by bumping each quote and
repricing, which keeps large books fast. Results can be viewed as tables and
charts and exported to Excel.

The app has four tabs along the top: **Data** (pick a demo book or upload
your CSVs), **Curves** (the tenors and zero rates of each curve built),
**Valuation** (NPV per swap) and **Risk** (DV01 per quote, shown by trade, as a
tenor ladder, as a heatmap or as a chart).

On the Risk tab a **rate move** slider (from -100bp to +100bp) shows the change in
value for a move of that size in each quote. The same AAD run also computes
**convexity** (gamma), so each figure is N x DV01 + 1/2 x N^2 x gamma and
moving the slider does not re-run the model. Each quote moves on its own; the
effect of two quotes moving together (cross-gamma) is not included. The Excel
download has a gamma_ladder_per_bp2 sheet next to the DV01 ladder.

### What it supports (and what it does not)

| Supported | Not supported in this version |
|---|---|
| **OIS** (e.g. SOFR, €STR, MIBOR overnight) | Options, swaptions, caps/floors |
| **IRS** – fixed vs term-rate float (e.g. EUR 6M) | Amortising or accreting notionals |
| **Cross-currency swaps** (fixed or float legs, with or without principal exchange) | Inflation, CMS, basis swaps between two indices of the same currency |
| Running (seasoned) trades, using past fixings you supply | Curve interpolation other than **linear on zero rates** |
| Day counts: Act/360, Act/365, Act/Act, 30/360 | Other day counts or stub conventions |
| Frequencies: Annual, SemiAnnual, Quarterly, Monthly | Credit/funding adjustments (CVA, FVA etc.) |

Other limits to keep in mind:

- **Curves use linear interpolation of zero rates only.** Your official system
  may use a different method (e.g. monotone convex, log-linear discount
  factors), so small differences in NPV and in how DV01 spreads across
  neighbouring buckets are expected.
- Holiday calendars: common weekend/holiday rules are built in; add any local
  holidays your book needs in `holidays.csv` (see the templates).
- Inputs the tool does not understand are **rejected with a message**, never
  silently guessed. If something you expected to work is rejected, that is
  valuable feedback for us.
- This is a test version. Please do not use its numbers for official risk
  reporting, limits or P&L.

---

## 2. Your data never leaves your computer

- The tool runs entirely on your machine. It is opened in your web browser at
  `http://localhost:8501`, but "localhost" means *this computer*: nothing is
  sent over the internet.
- It is set up so other computers on your network cannot connect to it.
- Nothing is uploaded anywhere, and the tool sends no usage statistics. Files
  you "upload" go only to the tool running on your own computer.
- The internet is needed during the first start, to download the required
  software packages. After that the tool works offline (the page then uses
  your system font instead of its web font).
- This changes only if you choose to share one copy with your team (see
  "Sharing one copy with your team" below): uploaded files then go to the
  computer running that copy.

---

## 3. Starting the tool

Open a terminal in this folder (the one containing this README):

- **Mac:** open the *Terminal* app, type `cd ` (with a space), drag this folder
  onto the Terminal window, and press Enter.
- **Windows:** open this folder in File Explorer, click the address bar, type
  `powershell` and press Enter.

Then choose **one** of the two options below.

### Option A – Python (recommended)

You need **Python 3.12 or newer** ([python.org/downloads](https://www.python.org/downloads/);
on Windows tick *"Add python.exe to PATH"* during installation).

**Mac / Linux:**

```bash
./run.sh
```

**Windows (PowerShell):**

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

The first start creates a private Python environment in a `.venv` folder here
and downloads the packages, which takes a few minutes. Later starts take a few
seconds. Your browser should open automatically; if not, go to
**http://localhost:8501**. To stop the tool, go back to the terminal and press
**Ctrl+C**.

### Option B – Docker (if you already use Docker)

With Docker Desktop running:

```bash
docker compose up --build
```

Then open **http://localhost:8501**. Stop with **Ctrl+C**, then
`docker compose down`.

---

## Sharing one copy with your team

One person (the **host**) runs the tool; everyone else only opens a link in
their browser (Chrome, Edge or Safari, on Windows or Mac). They install
nothing. On the office network each person types a shared **access code**
once; it lasts 12 hours. The HTTPS server (Option 2) is open by default.

### Option 1 – On your office network (quickest)

The host starts the tool as in section 3, adding `--share`:

**Mac:**

```bash
./run.sh --share
```

**Windows (PowerShell):**

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1 -Share
```

The terminal prints what to send people, for example:

```
==> Sharing on this network. Send people this link and code:
      http://192.168.31.212:8501
      access code: k7pq-2mxa
```

- A new random code is made on every start. To keep the same one, set it
  yourself: `APP_ACCESS_CODE=your-code ./run.sh --share` (Windows:
  `$env:APP_ACCESS_CODE='your-code'` first).
- The first time, macOS asks whether Python may *accept incoming network
  connections*: click **Allow**. On Windows, allow Python on **Private
  networks** when the firewall asks.
- The tool is only available while the host's terminal is open and the
  computer is on. A Mac is kept awake while it runs; plug it in.
- People must be on the same network (office Wi-Fi, cable or VPN). Guest
  Wi-Fi often blocks connections between computers; ask IT if the link does
  not open.
- Traffic is plain http, so use this only on a trusted office network.

With Docker instead of Python (Mac or Windows):

```bash
MVP_BIND=0.0.0.0 APP_ACCESS_CODE=your-code docker compose up --build -d
```

Send `http://<host's IP address>:8501` and the code. Stop with
`docker compose down`.

### Option 2 – On a server with HTTPS (always on, works from anywhere)

For a copy that stays up without anyone's laptop, use a small Linux server
(a cloud VM or an office machine; about 2 CPUs and 4 GB memory is a
reasonable start, an estimate rather than a measured minimum) with Docker
installed, a web address (DNS name) pointing at it, and ports 80 and 443
open. On the server:

```bash
git clone https://github.com/DeMon-97/swap-dv01-sensitivity.git
cd swap-dv01-sensitivity/sensitivities/mvp/deploy
DOMAIN=risk.example.com docker compose up --build -d
```

People then open `https://risk.example.com` and use the tool straight away;
there is no sign-in. The HTTPS certificate is obtained and renewed
automatically.

- **Anyone who can reach the address can use the tool.** Put the server where
  only your team can reach it (office network, VPN, or a firewall rule
  allowing only your office's addresses). To require a shared code instead,
  add `APP_ACCESS_CODE=your-code` in front of the command.

- Update to a new version: `git pull`, then run the same `docker compose up`
  line again.
- If you use a code, change it by running the line again with the new code.
  Everyone is signed out and needs the new code.
- Logs: `docker compose logs -f`. Stop: `docker compose down`.

### What happens to uploaded files on a shared copy

- Files go to the host computer or server, are read for that one valuation,
  and are not saved to disk.
- Results of the last 20 valuations are kept in memory for the Excel
  download, behind a random link only the person who ran them has. A restart
  clears them.
- There are no individual accounts: anyone with the code (or, on an open
  server, anyone who can reach it) can use the tool.

---

## 4. Try a demo book first

Before loading your own trades, please run at least one of the ready-made demo
books (all data in them is invented). In the app, pick a demo book and run it.
They are in the `demo_data/` folder, each with its own short `README.md`:

| Demo book | What it shows |
|---|---|
| `01_single_sofr_ois` | One USD SOFR OIS – the simplest possible case |
| `02_eur_6m_irs_book` | EUR IRS book on a 6M curve, discounted off €STR (multi-curve) |
| `03_inr_mibor_ois_book` | INR MIBOR OIS book with local holidays |
| `04_usd_inr_ccs` | USD/INR cross-currency swap |
| `05_mixed_100_trade_book` | 100 mixed trades – shows speed on a larger book |
| `06_running_trades_with_fixings` | Seasoned trades that need past fixings |

Check that the results look sensible to you: signs, magnitudes, which buckets
carry the risk.

## 5. Then use your own book

1. Copy the CSV templates from the `templates/` folder, or use **Download
   blank templates** on the Data tab.
2. Fill them in from your own system:

   | File | Contents |
   |---|---|
   | `curves.csv` | One row per curve: currency, type, day count, parent curves |
   | `quotes.csv` | One row per market quote (the DV01 buckets) |
   | `trades.csv` | One row per swap, receive leg and pay leg side by side |
   | `holidays.csv` | Optional extra holidays per currency |
   | `fixings.csv` | Only for running trades: past index fixings |

   Rates are decimals (3.5% = `0.035`) and dates are `YYYY-MM-DD`.
3. Load the files in the app and run.
4. If you can, compare a few trades with your official system and tell us
   about any differences.

---

## 6. Telling us what you think

Email your comments, screenshots or the Excel download (**Download Excel**, top
right) to the person who sent you this tool. Please remove anything you are not
allowed to share first – the tool never sends anything by itself.

---

## 7. Troubleshooting

**The first run of a new book is slow (a few seconds), then it is fast.**
Expected. The engine compiles optimised code the first time it sees a new
*book layout* (a new combination of curves, quote counts and trade structures).
This costs roughly **3 seconds per new layout**. Re-running the same book, or a
book with the same layout and different numbers, is then near-instant.
Restarting the tool clears this cache.

**"Python 3.12 or newer was not found"**
Install Python from [python.org/downloads](https://www.python.org/downloads/)
and open a *new* terminal window. On a Mac you can check what you have with
`python3 --version`.

**Windows: "running scripts is disabled on this system"**
Use exactly the command in section 3, which includes
`-ExecutionPolicy Bypass` for this one script only.

**Mac: "permission denied: ./run.sh"**
Run `bash run.sh` instead, or once run `chmod +x run.sh`.

**Package installation fails behind a corporate proxy**
Ask IT for your proxy address, then before running the script:
`export HTTPS_PROXY=http://proxy.yourbank:8080` (Mac/Linux) or
`$env:HTTPS_PROXY="http://proxy.yourbank:8080"` (Windows), and try again.

**"Address already in use" / port 8501 is busy**
Another copy is probably still running – close the other terminal window. Or
use a different port: `MVP_PORT=8502 ./run.sh` (Mac/Linux) or
`$env:MVP_PORT="8502"; .\run.ps1` (Windows), then open
`http://localhost:8502`.

**The browser did not open**
Open http://localhost:8501 yourself.

**Something is broken after an update**
Delete the `.venv` folder in this directory and start again; it will be
rebuilt from scratch.

**My file is rejected**
Read the message – it names the file, row and column. Compare with the
matching file in `templates/` and the demo books. If you believe the row is
valid, please tell us (section 6).

---

## For the technically curious

- The engine is in `riskengine/` (Python + JAX). The web app is in `web/`
  (`server.py` plus a plain HTML/JS page in `web/static/`).
- `./run.sh --setup-only` (or `run.ps1 -SetupOnly`) prepares the environment
  without starting the app.
