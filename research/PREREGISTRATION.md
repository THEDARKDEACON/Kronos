# Research pre-registration: dynamic control of Kronos, momentum, FinBERT and macro

Committed before any macro-vs-factor relationship was computed. Results that
deviate from this plan must be reported as exploratory.

## Question

Can an observable market state ("macro") predict which cross-sectional factor
will work next week, well enough to beat a static blend?

Factors (cross-sectional, scored weekly on the PIT S&P 500):

| Factor | Definition |
|---|---|
| Kronos | Kronos-small `Score` (mean / std of 10 sampled 5-day paths) |
| Momentum | 12-1 month return (`signals/baselines.momentum_12_1`) |
| FinBERT | Added in a later stage once historical text exists (SEC 8-K filings) |

Macro is the **controller**, not a cross-sectional factor.

## Already known (not hypotheses)

From `state/experiments/kronos_oos_eval.md` and the IC-dynamics check on
2024-06-03..2026-11-09 (128 weeks):

- Weekly ICs: Kronos +0.015, momentum +0.022, static 50/50 blend +0.029.
- ~90% of weekly IC variance is real time variation, but IC has no
  autocorrelation (lag 1 and 4 ≈ 0).
- Kronos and momentum weekly ICs correlate −0.53.
- Switching to the factor with the better trailing 8-week IC: −0.016 vs static
  +0.027. Trailing-IC control is not supported.

## Data

- Weekly signal dates: Mondays (`W-MON`); 5-day forward returns from the
  last close on or before the date (same as `research/oos_eval.py`).
- Universe: PIT S&P 500 snapshots (annual since 2010, then dated snapshots);
  prices from yfinance (auto-adjusted). Delisted names missing from yfinance
  are a known survivorship limitation, equal across factors.
- Macro state at date t, using only data available at t:
  - `vix`: log of ^VIX close on or before t (primary state variable)
  - `drawdown`: SPY close / 252-day high − 1
  - `mkt_1m`: SPY 21-day return
  - `term`: FRED T10Y2Y, last value on or before t − 1 business day
  - `credit`: FRED BAA10Y, last value on or before t − 1 business day
  - `regime`: `signals.macro_regime.MacroRegimeDetector` label (2024+ only)

## Primary hypotheses (one-sided, α = 0.05, Newey-West SE with 4 lags)

- **H1 (2024-06-03..2026-11-09, 128 weeks).** The weekly IC spread
  D_t = IC_Kronos,t − IC_Momentum,t increases with `vix` at t.
  Test: OLS of D_t on standardized `vix`; slope > 0.
- **H2 (2010-01-04..2024-05-27, momentum only).** Momentum's weekly IC
  decreases with `vix` at t (momentum crashes in high-volatility states;
  Daniel & Moskowitz 2016, Barroso & Santa-Clara 2015).
  Test: OLS of IC_Momentum,t on standardized `vix`; slope < 0.

## Secondary (exploratory; Holm-corrected within the family, all reported)

Each of `drawdown`, `mkt_1m`, `term`, `credit` (and `regime` as categorical,
2024+ only) against each of IC_Kronos, IC_Momentum and D_t, in the window(s)
where the data exist. Two-sided.

## Decision rule

- Proceed to a macro-conditional controller (stage 2) only if H1 or H2 holds.
- Otherwise: conclude these macro variables do not predict factor efficacy;
  keep the static blend; move to FinBERT (stage 3).

## Stage 2 (pre-specified, run only if the decision rule allows)

Walk-forward over 2024-06-03..2026-11-09, expanding window, first 52 weeks
for fitting, evaluation on weeks 53–128 (76 weeks). Controllers:

1. Static 50/50 rank blend (baseline; the frozen production signal)
2. Trailing 8-week IC weighting
3. VIX-conditional: Kronos weight = clip(0.5 + b·z(vix_t), 0, 1), where b is
   the D_t-on-z(vix) slope fitted on data before t, scaled so that a 1-SD move
   in predicted D shifts the weight by 0.25

Metric: mean weekly IC of the combined score on weeks 53–128; paired t-test
of each controller vs static. With weekly IC std ≈ 0.15, only differences
above ≈ 0.035 are detectable; smaller gains will read as "no difference".

## Test log

Every test run on this data, including before this document:

| Date | Test | Result |
|---|---|---|
| 2026-11-22 | Kronos Predicted_Return / Score / −Pred_Std IC (OOS) | +0.013 / +0.016 / −0.012 |
| 2026-11-22 | Baselines: momentum, reversal, low-vol IC (OOS) | +0.020 / −0.009 / −0.015 |
| 2026-11-22 | Kronos residual IC after baselines | +0.012 to +0.014 (t ≈ 1.4–1.6) |
| 2026-11-22 | 50/50 Kronos Score + momentum blend | +0.029 (t 2.27) |
| 2026-11-22 | IC persistence and trailing-8w switching | AC ≈ 0; switching −0.016 |
| 2026-11-22 | H1: spread vs VIX (128 wk) | slope −0.016/SD, t −0.59, p 0.72 — not supported |
| 2026-11-22 | H2: momentum IC vs VIX (752 wk, 2010–2024) | slope +0.004/SD, t +0.50, p 0.69 — not supported |
| 2026-11-22 | Secondary family (19 tests) | none significant after Holm (min raw p 0.083) |
| | **Decision** | Stop macro-controller line; keep static blend; next: FinBERT (stage 3) |

Results: `state/experiments/macro_control/report.md` (`python -m research.macro_control test`).
Survivorship: 570 of 768 long-window tickers have yfinance history (341 names/week in 2010
rising to 482 in 2024).
