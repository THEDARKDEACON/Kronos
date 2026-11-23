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

## Stage 3: FinBERT on SEC 8-K text (pre-registered 2026-11-22, before any filing was downloaded)

### Text and score

- Source: SEC EDGAR 8-K filings of PIT S&P 500 members (CIK via SEC
  `company_tickers.json`; names without a current CIK are missing, like the
  price survivorship gap).
- Document: the EX-99.x press-release exhibit if present, else the primary
  document. HTML stripped; split into sentences; keep sentences with >= 6
  alphabetic words and >= 50% alphabetic characters; drop sentences containing
  "forward-looking"; score the first 60 kept sentences.
- Model: ProsusAI/finbert. Sentence score = P(positive) − P(negative);
  document tone = mean over scored sentences.
- Timing: a filing belongs to signal date t if accepted in (t − 7 days, t] by
  16:00 ET on t (later acceptances roll to the next week). The forward return
  starts at the close on t, so the tone is known before the return window.
- Weekly cross-section: tone of the most recent qualifying filing per name;
  weeks with fewer than 20 names are skipped.

### Primary hypotheses (one-sided, α = 0.05, Newey-West SE with 4 lags)

- **H3 (2010-01-04..2026-11-09).** Earnings-release tone predicts the next
  5-day return: for names with an Item 2.02 8-K in the 7-day window, mean
  weekly rank IC of tone vs forward return > 0.
- **H4 (2024-06-03..2026-11-09).** Tone adds information beyond the existing
  factors: within the same names, rank tone residualized on the ranks of
  Kronos Score, 12-1 momentum and 5-day reversal (OLS each week); mean weekly
  rank IC of the residual > 0.

### Secondary (exploratory; Holm-adjusted within this family, all reported)

1. H3 with a 30-day window.
2. H3 using all 8-K items (not only 2.02), 2024-06..2026-11 only.
3. H4-long: residual on momentum and reversal only, 2010-01..2026-11.
4. Filter mode as in production (`sentiment_filter_z: -1.5`), 2024+: among
   the static blend's top quintile, forward return of names with tone z < −1.5
   (z within the week's covered names) minus the rest of the top quintile;
   mean < 0 expected.
5. Tone IC vs VIX (macro conditioning), full sample.

### Decision rule

- Add FinBERT to the blend for paper trading only if H3 and H4 both hold;
  the weight would then be fixed in a new pre-registration before use.
- If H3 holds but H4 does not: tone is real but redundant with the existing
  factors; keep the frozen blend.
- If H3 fails: FinBERT on filings does not predict returns here; keep the
  frozen blend and leave FinBERT as a live-collection experiment (NewsAPI).

## Stages 4–6 (pre-registered 2026-11-23, before any of these outcomes was computed)

Common: weekly Monday dates and PIT S&P 500 as above; yfinance auto-adjusted
prices; Newey-West SEs; one-sided α = 0.05 for primaries; Holm within each
stage's secondary family. Kronos inputs are the saved OOS signals
(2024-06-03..2026-11-09, Kronos-small, 10 samples, 5-day paths).

### Stage 4: Kronos as a volatility forecaster

- Target: realized 5-day volatility RV = sqrt(sum of squared daily log
  returns) over the 5 sessions after the signal close.
- Forecasts (all for the same 5-day window, known at the signal close):
  Kronos = `Pred_Std` (std of 5-day returns across the 10 sampled paths);
  HIST = 60-day daily return std × sqrt(5); EWMA = RiskMetrics λ = 0.94
  daily variance × 5, square-rooted.
- **H5 (incremental information).** Each week, cross-sectional OLS of
  log RV on log HIST and log Kronos; mean weekly coefficient on log Kronos > 0.
- **H6 (accuracy).** After walk-forward scale calibration (each forecast
  multiplied by the median RV/forecast ratio over the prior 26 weeks; first 26
  weeks used only for calibration), Kronos has lower mean weekly QLIKE loss
  than HIST (QLIKE = RV²/F² − ln(RV²/F²) − 1); one-sided test on the weekly
  loss difference HIST − Kronos > 0.
- Secondary: H5 and H6 against EWMA instead of HIST; weekly Spearman
  correlation of each forecast with RV (Kronos vs HIST difference);
  50/50 log-average of Kronos and HIST vs HIST alone (QLIKE).

### Stage 5: signal persistence and rebalance frequency

- Signal: the frozen static blend (50/50 percentile ranks of Kronos Score and
  12-1 momentum); components reported alongside.
- **H7.** The blend's weekly rank IC against the 21-trading-day forward
  return is > 0 (NW lags 6, since weekly 21-day windows overlap).
- Net-of-cost comparison (decision, not a significance test): equal-weight
  top quintile minus the equal-weight universe, held 1 week (rebalanced weekly)
  vs held 4 weeks (rebalanced every 4th week, four staggered start weeks
  averaged), cost 5 bps per side on traded weight (stress: 10 bps).
- Decision: if H7 holds and the 4-week scheme's net excess at 5 bps is at least
  the weekly scheme's, switch the frozen spec's rebalance to every 4 weeks
  before paper trading starts (paper_start_date is still unset); otherwise keep
  weekly.
- Secondary: IC at 10 and 15 days; the same comparison at 10 bps.

### Stage 6: earnings releases traded at the next open

- Events: Item 2.02 8-Ks of PIT S&P 500 members, 2010-01..2026-11, with a
  FinBERT tone (stage 3 scores). Entry session = the first session whose open
  follows the acceptance time: releases before 09:30 ET → same day; at or after
  16:00 ET → next session; intraday releases (09:30–16:00) excluded.
- Return: market-adjusted entry-session open-to-close return (stock minus SPY,
  same session). Gap: market-adjusted previous close to entry open.
- **H8.** Tone predicts the open-to-close return: the rank correlation of tone
  with that return, computed within each calendar quarter, has mean > 0 across
  quarters (NW lags 1).
- **H9.** Tone adds beyond the overnight gap: same test on tone ranks
  residualized on gap ranks within each quarter.
- Secondary: 5-session hold (open entry to close of the 5th session);
  2024+ only; tone vs gap by year (FinBERT read over time); a long-only rule
  buying events whose tone exceeds the prior quarter's 80th percentile,
  open-to-close adjusted return net of 10 bps round trip, mean > 0.
- Decision: if H8 and H9 hold, design an event-driven paper strategy in a new
  pre-registration; otherwise the release text offers nothing tradable at the
  open for daily data.

## Stage 7: daily rebalancing (pre-registered 2026-11-23, before any daily signal was generated)

Motivation: the production design intended daily rebalancing; stage 5 tested
only weekly vs 4-weekly.

- Signals: Kronos-small with the frozen settings (10 samples, T 1.0,
  top_p 0.9, 360-bar context, 5-step paths), generated for every NYSE session
  2024-06-03..2026-11-13 on the PIT S&P 500, same seeds and batching as the
  weekly run (Monday outputs must reproduce the saved weekly signals). From each
  set of paths: `Score5` (mean / std of the 5-day return, the frozen signal) and
  `Score1` (mean / std of the day-1 return). Momentum 12-1 recomputed daily.
- Daily blend = 50/50 percentile ranks of `Score5` and momentum.
- Schemes on the same daily grid, equal-weight top quintile minus the
  equal-weight universe, next-session close-to-close returns, cost on traded
  weight: (a) daily rebalance with the daily blend; (b) the adopted 4-week
  scheme (target refreshed every 20 sessions, 20 staggered starts averaged).
- **H10 (decision).** Daily rebalancing beats the 4-week scheme net of
  5 bps per side: mean daily difference (a − b) > 0, one-sided, NW lags 5.
- **H11.** Kronos's fresh next-day forecast predicts the next session:
  mean daily rank IC of `Score1` vs the 1-session return > 0, one-sided,
  NW lags 5.
- Decision: switch the frozen spec to daily rebalancing only if H10 holds
  (p < 0.05). If H11 holds but H10 does not, the next-day signal is real but
  not worth its trading costs in this construction.
- Secondary (Holm): H10 at 10 bps; daily blend IC vs 1-session return; `Score5`
  daily IC vs 1-session return; `Score1` IC vs 5-session return.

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

| 2026-11-23 | H3: 8-K earnings-release tone IC (322 wk with ≥ 20 names, 2010–2026) | −0.011, t −1.24, p 0.89 — not supported; 95% upper bound +0.004 |
| 2026-11-23 | H4: tone residual on Kronos, momentum, reversal (46 wk, 2024–2026) | −0.033, t −1.45, p 0.93 — not supported |
| 2026-11-23 | FinBERT secondary family (5 tests) | none significant after Holm; filter-mode gap +0.006 (flagged names did *better*, 22 wk) |
| | **Decision** | H3 fails: keep the frozen blend; FinBERT stays a live NewsAPI collection experiment |

FinBERT results: `state/experiments/finbert/report.md` (`python -m research.finbert_study test`);
52,819 8-K filings (39,890 earnings releases), 99% scored from the EX-99 press release.

| 2026-11-23 | H5: Kronos Pred_Std adds to historical vol (128 wk) | coef +0.059, t +9.62 — **supported** (also vs EWMA, t +9.99) |
| 2026-11-23 | H6: Kronos alone more accurate than historical vol (QLIKE, 102 wk) | Kronos 1.80 vs HIST 0.89; t −6.08 — not supported; 50/50 combo also worse than HIST |
| 2026-11-23 | H7: blend IC at 21 days (125 wk) | +0.031, t +1.76, p 0.039 — **supported**; IC ≈ 0.03 at 5/10/15/21 days |
| 2026-11-23 | Weekly vs 4-weekly rebalance, net excess p.a. | 5 bps: +4.61% vs +4.78%; 10 bps: +3.00% vs +4.15% |
| | **Decision (stage 5)** | Refresh the frozen blend's target every 4 weeks (pipeline and live IC stay weekly) |

Stages 4–5: `state/experiments/stages_4_6/stage4_vol.md`, `stage5_decay.md`; identical results under
system Python (pandas 2.2.2) and the repo .venv (pandas 3.1.1).

| 2026-11-23 | H8: tone vs entry-session open-to-close (34,438 releases, 68 quarters) | IC +0.021, t +3.54 — **supported** |
| 2026-11-23 | H9: tone beyond the overnight gap | IC +0.019, t +3.21 — **supported** |
| 2026-11-23 | Stage 6 secondary | 5-session hold IC +0.025 (t +4.49, Holm p 0.000); 2024+ IC +0.024 (t +1.46, n.s.); long-only top-tone rule +0.06%/event net of 10 bps (t +1.23, n.s.) |
| | **Decision (stage 6)** | Design an event-driven paper strategy in a new pre-registration. Note: tone-vs-gap weakens in 2025–2026 (+0.058, +0.026) |

Stage 6: `state/experiments/stages_4_6/stage6_event.md`.
Survivorship: 570 of 768 long-window tickers have yfinance history (341 names/week in 2010
rising to 482 in 2024).
