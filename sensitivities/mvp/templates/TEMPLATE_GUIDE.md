# Upload template guide

Upload a folder of CSV files: `curves.csv`, `quotes.csv` and `trades.csv` are required.
`holidays.csv` is optional. `fixings.csv` is needed only when a trade started before the
valuation date. Each template has the header and one example line that starts with `#`.
**Delete the `#` line before uploading.** It is there only to show the format.

For a complete worked set, see `mvp/demo_data/` (illustrative numbers, not market quotes).

General rules
- Rates and spreads are **decimals**: 3.75% is `0.0375` and 25bp is `0.0025`.
- Dates are ISO: `YYYY-MM-DD`.
- Leave a cell **blank** when it does not apply. Do not write `N/A` or `0`.
- Names are case-sensitive. A curve name used in quotes.csv or trades.csv must match the
  name in curves.csv exactly.
- Allowed values: day counts `Act/360`, `Act/365`, `Act/Act`, `30/360`. Frequencies
  `Annual`, `SemiAnnual`, `Quarterly`, `Monthly`.

---

## curves.csv: one row per curve

| column | meaning | example |
|---|---|---|
| curve | Your name for the curve. This name labels the DV01 ladder. | `SOFR-ON` |
| currency | ISO code. It also picks the holiday calendar: USD uses US government-bond rules, EUR uses TARGET, INR uses weekends only plus holidays.csv. Any other currency gets US rules. | `USD` |
| curve_type | `SingleCurve`: an OIS/discount curve built from its own quotes. `MultiCurve`: a forecast curve, such as a 6M curve, whose IRS quotes are discounted on another curve. `CrossCurrency`: a collateralised discount curve built from CCS quotes against a base curve. | `MultiCurve` |
| day_count | Basis for curve time and for OIS/CCS quote accruals. | `Act/360` |
| discount_curve | `MultiCurve` only: the curve that discounts its IRS quotes. Blank otherwise. | `ESTR-ON` |
| base_curve | `CrossCurrency` only: the curve of the other currency, usually USD SOFR. Blank otherwise. | `SOFR-ON` |
| quote_type | `CrossCurrency` only: `Fixed`, meaning the quote is the fixed rate in this curve's currency against flat base-curve float. Blank otherwise. | `Fixed` |
| interpolation | `Linear` (linear in zero rates) is the only option. | `Linear` |

Parent curves (discount_curve, base_curve) must also appear in the file. Row order does not
matter, because parents are built first.

## quotes.csv: one row per market quote (each becomes a DV01 bucket)

| column | meaning | example |
|---|---|---|
| valuation_date | Must be the same on every row. | `2026-06-15` |
| curve | A curve from curves.csv. | `SOFR-ON` |
| instrument | `Deposit`, `OIS` (SingleCurve), `IRS` (MultiCurve only), or `CCS` (CrossCurrency only). | `OIS` |
| tenor | `ON`, `TN`, `SN`, or a number plus D, W, M or Y. | `5Y` |
| settle_days | Business days from the valuation date to the start date. Use 0 for ON, 1 for TN, 2 for T+2 spot (1 for INR OIS). | `2` |
| rate | The quote, as a decimal. | `0.0370` |
| rate_form | `Annual`, or `SemiAnnual` if the quote is semi-annually compounded (it is converted). | `Annual` |
| coupon_frequency | Swap coupon frequency for OIS/IRS/CCS. For IRS it applies to both legs, so a 6M curve uses `SemiAnnual`. Blank for deposits. OIS quotes of 1Y or shorter are single-period whatever you enter. | `Annual` |
| day_count | Deposit accrual basis. Blank for swaps, which use the curve's day_count. | `Act/360` |

Pitfalls: two quotes on one curve must not end on the same date. For example, `12M` and
`1Y` on the same curve clash. An OIS quote cannot start on the last business day of a
month.

## holidays.csv: optional extra holidays

| column | meaning | example |
|---|---|---|
| currency | Calendar to extend. | `INR` |
| date | Holiday date. | `2026-10-02` |

These are added on top of the built-in rules. **INR has no built-in holidays**, so list
them here; weekends are always closed. The demo INR list is short and illustrative.

## fixings.csv: past index fixings (only for trades already running)

| column | meaning | example |
|---|---|---|
| index | Must match `rec_index` / `pay_index` in trades.csv. | `SOFR` |
| date | Fixing date. | `2026-06-12` |
| rate | Published fixing, as a decimal. | `0.0391` |

Overnight indices (OIS legs) need **every business day** from the current period's start up to
the day before the valuation date. Term indices (IRS/CCS legs) need the fixing for the current
period, which is 2 business days before it starts. A fixing dated on the valuation date itself
is forecast from the curve, so you do not need to supply it. If any fixings are missing, the
app lists the exact dates.

## trades.csv: one row per swap, receive leg then pay leg

| column | meaning | example |
|---|---|---|
| trade_id | Unique ID. | `MY-TRADE-001` |
| product | `OIS`: float leg compounds the overnight rate. `IRS` / `CCS`: float leg is a term rate fixed 2 business days before each period. | `OIS` |
| start_date / maturity_date | Unadjusted dates. Coupons roll forward from start_date and are adjusted Modified Following. | `2026-06-17` |
| fx_spot | **Pay currency per 1 unit of receive currency**: 85 if you receive USD and pay INR. Use 1 for single-currency trades. NPV is reported in the receive currency. | `85` |
| rec_… / pay_… | The same 11 fields for each leg: | |
| ・currency | Leg currency. | `USD` |
| ・notional | Leg notional. For a CCS, give the INR leg notional in INR (USD notional × fx). | `10000000` |
| ・rate_type | `Fixed` or `Float`. | `Fixed` |
| ・fixed_rate | Fixed legs only, as a decimal. Blank on float legs. | `0.0375` |
| ・index | Float legs only: fixing index name (SOFR, ESTR, MIBOR, EURIBOR6M…). It links to fixings.csv. | `SOFR` |
| ・spread | Float legs: spread over the index, as a decimal. Blank means 0. | `0` |
| ・frequency | Coupon frequency of this leg. | `Annual` |
| ・day_count | Accrual basis of this leg. | `Act/360` |
| ・discount_curve | Curve that discounts this leg. For the INR leg of a USD-collateralised CCS, use the CrossCurrency curve. | `SOFR-ON` |
| ・forecast_curve | Float legs: curve that projects the index. Blank on fixed legs. | `SOFR-ON` |
| ・principal_exchange | `Yes` exchanges notional at start and maturity (normal for CCS); `No` otherwise. | `No` |

Direction: "pay fixed" means the fixed leg goes in the `pay_` columns and the float leg in
the `rec_` columns.
