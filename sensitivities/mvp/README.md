# Swap DV01 Tool – Tester Guide

Thank you for testing this tool. This guide explains what it does, how to start
it on your own computer, and how to send us your feedback. No programming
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
  valuable feedback.
- This is a test version. Please do not use its numbers for official risk
  reporting, limits or P&L.

---

## 2. Your data never leaves your computer

- The tool runs entirely on your machine. It is opened in your web browser at
  `http://localhost:8501`, but "localhost" means *this computer*: nothing is
  sent over the internet.
- It is set up so other computers on your network cannot connect to it.
- Streamlit's (the web framework's) anonymous usage statistics are switched off.
- Nothing is uploaded anywhere. The only file the tool writes is your feedback
  file (section 6), and it stays on your computer until **you** choose to send it.
- The internet is needed **only once**, during the first start, to download the
  required software packages. After that the tool works offline.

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
`docker compose down`. Your feedback file is kept between runs.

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

1. Copy the CSV templates from the `templates/` folder (the app may also offer
   them for download).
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

## 6. Sending feedback

Use the feedback form in the app. Each submission is added to this file on
your computer:

```
app/feedback/feedback.jsonl
```

(inside this folder; it is a plain text file you can open with any text editor
to see exactly what it contains).

**To send it back:** attach `app/feedback/feedback.jsonl` to an email to the
person who sent you this tool. Please read it first and remove anything you
are not allowed to share – the tool never sends it automatically.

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

**Docker on Linux: feedback cannot be saved**
The container runs as an unprivileged user. Make the folder writable once:
`mkdir -p app/feedback && chmod a+rwx app/feedback`. (Not needed on Mac or
Windows with Docker Desktop.)

**My file is rejected**
Read the message – it names the file, row and column. Compare with the
matching file in `templates/` and the demo books. If you believe the row is
valid, tell us via the feedback form.

---

## For the technically curious

- The engine is in `riskengine/` (Python + JAX). The app is in `app/`.
- `./run.sh --setup-only` (or `run.ps1 -SetupOnly`) prepares the environment
  without starting the app.
