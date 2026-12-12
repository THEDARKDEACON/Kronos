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

## Stage 8: momentum vol-scaling (pre-registered 2026-11-26, before any scaled blend IC was computed)

Motivation: literature that does *not* support a VIX→weekly-IC macro controller
still supports Barroso & Santa-Clara / Moreira & Muir **volatility scaling of the
momentum factor itself** (scale exposure when *that factor's* realized variance is
high). This stage tests that object only. The frozen 50/50 blend weights in
`signals/blend.py` (`FROZEN_SPEC`) are **not** changed by this stage.

### Construction (known at the signal close; no peeking)

- Universe / calendar: same weekly Mondays and PIT S&P 500 as stages 4–5;
  Kronos inputs are the saved OOS signals (2024-06-03..2026-11-09).
- Daily momentum WML return: each session, 12-1 momentum among names with
  history; equal-weight top quintile minus equal-weight bottom quintile;
  next-session close-to-close return of that long–short book.
- Realized factor vol at Monday t: σ̂_t = sqrt(252 · mean(r²)) over the prior
  126 WML daily returns ending on or before t (six-month window, Barroso-style).
- Scale: s_t = clip(σ* / σ̂_t, 0, 2.0) with target σ* = 0.40 annualized
  (Barroso's ex-ante target). First Mondays without 126 prior WML days are
  dropped from evaluation (calibration / warm-up only).
- Cross-sectional scores (percentile ranks within the week):
  - `frozen` = 0.5 · rank(Kronos Score) + 0.5 · rank(momentum_12_1)
  - `mom_vol_scaled` = 0.5 · rank(Kronos Score) + 0.5 · s_t · rank(momentum_12_1)
  Names and Kronos inputs identical; only the momentum leg's contribution is scaled.

### Primary hypothesis (one-sided, α = 0.05, Newey-West SE with 4 lags)

- **H12 (2024-06-03..2026-11-09).** Mean weekly rank IC of `mom_vol_scaled` vs
  the 5-day forward return exceeds that of `frozen`: mean(IC_scaled − IC_frozen) > 0.

### Decision rule (does **not** retune blend weights)

- Touch production only if H12 holds **and** the 4-week top-quintile net excess
  (equal-weight top quintile minus equal-weight universe, 5 bps per side, four
  staggered starts averaged — same scheme as stage 5) of `mom_vol_scaled` is at
  least that of `frozen`.
- If both clear: add a *fixed* momentum-leg scale rule to a new pre-registration
  before changing `FROZEN_SPEC` (this stage still does not edit the frozen file).
- Otherwise: keep the frozen static blend unchanged; report vol-scaling as
  unsupported in this construction.

### Secondary (exploratory; Holm-corrected within this family, all reported)

1. Long-window (2010-01-04..2024-05-27) raw WML vs vol-scaled WML: difference in
   annualized Sharpe of daily WML returns (mechanism check of Barroso on this
   universe; not a gate on the blend).
2. Moreira–Muir-style scale s_t = clip((σ*)² / σ̂_t², 0, 2.0) in the OOS blend;
   same paired IC test as H12.
3. H12 using 21-day forward returns (NW lags 6).
4. Correlation of s_t with VIX at t (descriptive; expected negative).

Runner: `python -m research.mom_vol_scale test`
Outputs: `state/experiments/mom_vol_scale/`.

## Stage 9: performance levers (pre-registered 2026-11-26, before any Stage 9 gate metric was computed)

Motivation: Stage 8 showed that stuffing an **uncalibrated** Barroso scale into blend
weights (σ\*=0.40) fails H12. Literature and the local levers note still support
testing **outside-blend** risk sleeves, Kronos path ensembles, Pred_Std overlays,
construction K, and a monthly LLM tilt on **momentum candidates only** — without
thawing `signals/blend.py` `FROZEN_SPEC` until a gate’s decision rule clears and a
*new* fixed rule is pre-registered.

Gates run in order A→E. Primary scoreboard for portfolio gates (unless noted):
**4-week equal-weight top-quintile** (or stated K), **5 bps/side**, staggered starts
averaged; report **excess vs SPY** and **net Sharpe** of weekly strategy−SPY
excess; also report EW-universe excess for continuity with stages 5–8.
Window: weekly Mondays **2024-06-03..2026-11-09**, PIT S&P 500, saved OOS Kronos
signals unless a gate regenerates Mondays.

**Non-goals:** FinBERT/FinSense weekly residual in the blend; daily full rebalance;
dynamic IC-IR retargeting as production; cap-weighted top-quintile as primary
(descriptive secondary only); edits to `FROZEN_SPEC` in this stage.

### Shared frozen book

- `frozen` score = 0.5 · rank(Kronos Score) + 0.5 · rank(momentum_12_1).
- Default selection: equal-weight top quintile; hold **4 weeks** (stage 5).
- Costs: 5 bps primary; 10 bps stress in secondary families.

### Gate A — calibrated vol sleeve (outside blend weights) — H13

- Daily WML and σ̂_t as in stage 8 (126-day window).
- Target σ\* = **median pre-OOS WML vol** on 2010-01-04..2024-05-27 (documented
  ≈ 0.142; compute once from saved WML and freeze the scalar in the report).
- After forming the frozen EW top-quintile, scale **portfolio gross**:
  `gross_t = clip(σ*/σ̂_t, 0.25, 1.0)` (risk-off only; no leverage > 1).
- Moreira–Muir `gross_t = clip((σ*)²/σ̂_t², 0.25, 1.0)` is secondary only.
- **H13.** Net Sharpe of (strategy−SPY) weekly excess under the Barroso sleeve
  exceeds that of the unscaled frozen book (one-sided, NW lags 4).
- **Decision:** sleeve is a risk-overlay *candidate* only if H13 holds **and**
  4-week SPY excess at 5 bps ≥ frozen baseline. No blend-weight edit.

### Gate B — path ensemble N=30 — H14

- Generate Monday-only Kronos-small signals with **sample_count=30**, T=1.0,
  top_p=0.9, lookback 400 (same Score contract as N=10). Store under
  `state/experiments/performance_levers/signals_n30/`.
- Validate overlapping Mondays: report mean |Score_n30 − Score_n10| and corr
  (expect high corr, not equality).
- **H14.** Mean weekly rank IC (5-day forward) of the frozen blend using N=30
  Score exceeds that using N=10 (paired difference > 0, one-sided, NW lags 4).
- **Decision:** keep N=30 for research Score if H14 holds **and** 4-week SPY
  excess at 5 bps ≥ N=10 book; production `sample_count` only via a later fixed
  prereg.

### Gate C — Pred_Std soft overlay — H15

- Each Monday, z_t = cross-sectional median `Pred_Std` from the active Kronos
  signal file (N=10 baseline; N=30 only as stacked secondary if Gate B cleared).
- Calibration (fixed before OOS test evaluation): hold out the first **26** OOS
  Mondays; set **κ = 0.5** and **z0 = median(z)** on that warm-up; evaluate on
  the remaining Mondays only. (If a true pre-2024-06 Pred_Std panel exists later,
  replace warm-up with that panel and re-state z0 — do not peek at test weeks.)
- `gross_t = clip(1 − κ · max(z_t − z0, 0), 0.5, 1.0)`.
- **H15.** Net Sharpe of (strategy−SPY) excess under the Pred_Std overlay exceeds
  the unscaled frozen book on the evaluation Mondays (one-sided, NW lags 4).
- **Decision:** same pattern as H13 (Sharpe + SPY excess ≥ baseline).

### Gate D — construction at fixed 4-week cadence — H16

- Variants (≤3): **top quintile EW** (baseline), **top 40 EW**, **top decile EW**.
- **H16.** At least one non-baseline variant has higher SPY excess at 5 bps than
  baseline; winner = max excess among variants with Sharpe ≥ baseline − 0.05.
- **Decision:** construction change needs H16 **and** 10 bps SPY excess not worse
  than baseline by more than 1 percentage point annualized. Selection count only
  (outside `FROZEN_SPEC`).

### Gate E — monthly LLM tilt on momentum candidates — H17

- Run only after A–D reports exist; requires a headline/news panel
  (`python -m research.performance_levers news`).
- Each month: take names in the top half of 12-1 momentum (PIT universe); apply
  an LLM sentiment tilt with Anic-style defaults **η = 5**, keep top-50 by tilted
  score, **value (cap) weights** among those names. Does **not** enter the Kronos
  rank blend.
- **H17.** Net Sharpe of the mom+LLM monthly book exceeds a momentum-only
  top-half → top-50 value-weight control on the same months (one-sided).
- **Decision:** mom-only overlay candidate if H17 holds; never weekly filing NLP
  in the frozen blend.

### Secondary (exploratory; Holm within each gate’s family)

- Gate A: Moreira sleeve; 10 bps; EW-universe excess; descriptive corr(gross, VIX).
- Gate B: IC at 21 days; max |Score| diff diagnostics; 10 bps SPY excess.
- Gate C: stacked A+C gross; 10 bps; warm-up sensitivity descriptive.
- Gate D: turnover of each K; cap-weighted top-quintile descriptive vs SPY.
- Gate E: 2 bps cost stress; equal-weight among top-50 instead of value weights.

Runner: `python -m research.performance_levers {baseline,vol_sleeve,path_n,pred_std,construction,news,llm_tilt,all}`
HPC (Gate B generate): `scripts/hpc_queue_path_n.sh`
Outputs: `state/experiments/performance_levers/`.

## Stage 10: win rate and gains (steps A–E; pre-registered 2026-11-28, before any A–E outcome was computed)

Goal (user, 2026-11-28): raise the win rate **and** the size of gains.

**Win rate:** share of 4-week holding periods (20 sessions) in which the book's
net-of-cost return beats the benchmark, averaged over the 4 staggered start
weeks. **Benchmark:** SPY for the S&P 500; IJH (S&P 400) and IJR (S&P 600)
in the holdout. **IR:** annualized mean / std of 4-week net excess (× √13).
**Costs:** 5 bps per side on traded weight. **Baseline:** the frozen research
book (equal-weight top quintile of the frozen 50/50 blend, 4-week hold).
**Guardrail for every step:** annualized net excess vs benchmark not below
the step it builds on. Steps A and B are selected on the S&P 500 window
2024-06-03..2026-11-09 (already used by ~30 tests) and count only once step C
confirms them on fresh universes.

### Step A — benchmark-aware construction
- Buckets: GICS sector × size tercile within sector (market cap at t;
  "Unknown" sector is its own sector). Bucket weight = the bucket's share of
  universe market cap (cap-weighted universe ≈ SPY).
- Within each bucket: the top 20% of names by frozen blend score (at least 1),
  cap-weighted among the selected names. Fully invested, long-only.
- **Keep A** if, vs the baseline: 4-week win rate higher **and** IR higher
  **and** net excess not lower.

### Step B — conviction (agreement) inside A's buckets
- Agreement names: Kronos Score and 12-1 momentum both in the top third of
  the universe at t. Within each bucket take k_b = ceil(q × bucket size) names,
  agreement names first (by blend score), filling with the next-best blend
  names if needed; cap-weighted within bucket. Variants q ∈ {0.10, 0.20}.
- **Keep B** (at the q with the highest net excess among variants whose IR ≥
  A's IR) if its net excess exceeds A's; otherwise keep A.

### Amendment 1 (2026-11-28, after A/B results, before A2 is run) — step A2
A failed (win rate 42.7% vs baseline 53.2%; IR −0.30 vs +0.40). An exploratory
size-tercile check showed the blend's IC is similar in small, mid and large
names (0.022 / 0.041 / 0.034), so the likely cause is concentration from
cap-weighting inside buckets (a few mega-caps dominate). **A2** keeps A's
buckets and bucket weights but **equal-weights the selected names within each
bucket**. A2 is post hoc: it is evaluated once on the S&P 500 window with A's
keep rule (vs baseline), and if kept it replaces "the chosen design" for
steps C–E only; step C remains the deciding test.

### Step C — fresh-universe confirmation
- Universes: S&P 400 and S&P 600 members from the Wikipedia constituent lists
  as archived (Wayback Machine) on or before 2024-06-03; membership held
  static (no future additions); names without yfinance history drop out.
- Kronos-small with the frozen settings on Mondays 2024-06-03..2026-11-09,
  generated on one machine (the laptop), Monday outputs verified
  reproducible on a rerun sample; 12-1 momentum from the same prices.
- Apply the baseline and the design chosen by A/B, benchmarked to IJH / IJR.
- **H19.** Pooled over both universes, the chosen design's mean 4-week net
  excess vs its benchmark > 0 (one-sided, NW lags 4 on the weekly-start
  series).
- **H20 (reported).** Chosen design's 4-week win rate vs benchmark and IR,
  each compared with the baseline on the same universe.
- **Adopt in production** only if H19 holds **and** the chosen design's IR ≥
  the baseline's IR in both holdout universes. Adoption itself needs a fixed
  construction rule committed before the code change.

### Step D — meta-labeling (secondary model predicting winners)
- Candidate pool per bucket: the top 40% by blend score. Label: candidate's
  20-session return beats the benchmark. Features known at t: Kronos Score,
  Pred_Std, momentum 12-1, 5-day reversal, 60-day vol, blend rank, size rank,
  sector, distance to 52-week high, log VIX.
- Model: gradient-boosted trees (`sklearn` HistGradientBoostingClassifier,
  default hyper-parameters, fixed seed), walk-forward: refit every 4 weeks on
  labels whose 20-session window closed before t (≥ 20-session embargo);
  first prediction after 52 weeks of labels.
- Use: within each bucket select the chosen design's k_b names by predicted
  P(win) instead of blend score.
- **Keep D** if it raises IR vs the chosen design on the S&P 500 walk-forward
  weeks **and** on both holdout universes (model trained on S&P 500 only, not
  refit on the holdout), with net excess not lower.

### Step E — LLM momentum check (forward-only)
- From the first collection date onward, each Monday: names entering the
  S&P 500 top quintile of 12-1 momentum vs the prior week; up to 10 recent
  headlines per name (NewsAPI, prior 14 days). Claude Opus 5.5 (training data
  to about June 2026, so every collection date is post-cutoff) returns a
  continuation score in [−1, 1] via structured output. Scores are stored before
  outcomes exist.
- After ≥ 26 collected weeks: **H21.** Rank IC of the score vs the 20-session
  net excess return over SPY among entrants > 0 (one-sided, NW lags 4).
  **Keep E** if H21 holds and dropping entrants with score < 0 from the chosen
  book raises its IR over the collected weeks.

Runners: `python -m research.winrate {ab,a2,holdout_universe,holdout_prices,holdout_signals,holdout,meta}`.
Step E was withdrawn (see the stage 10 log).

## Stage 11: S&P 1500 shadow book (pre-registered 2026-12-02, forward-only; no data exists yet)

Motivation (decided after seeing stage 10 step C, so the holdout cannot confirm
it): the frozen strategy showed IR ≈ 0.6 on S&P 400/600 vs 0.4 on the S&P 500;
a wider universe gives more independent bets.

- **Book:** the frozen strategy unchanged (frozen blend, optimizer, 4-week
  target refresh, overlays) on the current S&P 500 + S&P 400 + S&P 600
  constituents (Wikipedia lists, refreshed daily; forward-only, so membership
  is point-in-time when recorded). `KRONOS_MODE=dry` — **no orders**. Separate
  state directory, so it never touches the paper book's state.
- **Start:** the same week as the paper run (`live_ic.paper_start_date`); same
  live-IC recording (one observation per ISO week, first session).
- **H22 (26 weeks).** Mean weekly live rank IC of the shadow book's blend > 0
  (one-sided, NW lags 4).
- **H23 (26 weeks, reported).** Paired weekly IC difference, S&P 1500 shadow
  minus S&P 500 paper book, mean > 0 (one-sided, NW lags 4).
- **Simulated net excess:** shadow target books held between refreshes,
  costs 5 bps (S&P 500 names) / 10 bps (S&P 400) / 15 bps (S&P 600) per side,
  vs SPY; compared with the paper book over the same weeks.
- **Decision (≥ 26 weeks):** propose moving the paper book to the S&P 1500 only
  if H22 holds **and** the H23 mean ≥ 0 **and** the shadow's simulated net
  excess ≥ the paper book's. Otherwise keep the S&P 500. The stage-10 live-IC
  gate for the paper book is unaffected.

## Stage 12: production-construction expectation backtest (descriptive, 2026-12-03)

Not a hypothesis test: it sets expectations for the paper run and checks that the
production book is the strategy that was tested. Replays `pipeline.core.run_pipeline`
(frozen blend, optimizer, macro overlay, regime halt) on the saved weekly signals with
`run_production`'s execution rules (4-week refresh, drawdown ladder, turnover limiter,
off-cycle rules), cached macro/VIX data as of each date, 5 bps, vs SPY. Three
constructions: `optimizer` (production as configured), `ew_quintile_overlay` (the tested
research book scaled by the overlay's gross target) and `ew_quintile_full`.

Found while building it (before the run): (1) `should_halt_trading` read VIX as of *now*,
so any replay saw today's VIX — fixed to use the analysed date; (2) as configured, the
optimizer invests ~9–18% of capital because its L2 penalty (0.1) dwarfs the blend's
IC-scaled expected returns (~0.1% per 5 days); without L2 it hits the gross cap with ~20
names at the 5% cap. Either way the production book differs from the tested book.

Decision: before paper trading starts, the production construction should match a
construction whose backtest is known; the user chooses between them from this report.
A gate-checking schedule is simulated alongside (`research/gate_sim.py`).

**Gate amendment (2026-12-03, before paper trading started; no live data exists):** the
live-IC gate is judged only at weeks 13, 26, 39, … (`check_every_weeks: 13`), and a stop or
confirmation at a check stays in force. Simulation (`research/gate_sim.py`, 20,000 paths):
weekly checking wrongly stops a strategy with the backtest's IC 28% of the time within two
years; quarterly 21%. The week-26 "mean IC ≤ 0" rule causes most wrongful stops (moving it
to week 52 would cut them to 12% while stopping a zero-edge strategy within two years 70%
vs 76% of the time) — left unchanged pending the user's decision.

## Stage 13: new edge candidates (pre-registered 2026-12-11, before any stage-13 metric was computed)

Goal: find a change to the frozen book that adds net excess return. Three candidates,
each judged against the frozen baseline (EW top fifth by the Kronos + 12-1 momentum
rank blend, 4-week holds). No result here changes `FROZEN_SPEC` or the running paper
book. A supported candidate becomes a dry shadow book, and is considered for the paper
book only at a paper-gate review. Code: `research/stage13.py`.

Before this registration the only stage-13-related computation was the exploratory
rule-cost replay (`research/rule_cost.py`, 2026-12-11). It toggled execution rules on
the frozen book and computed none of the signals below.

### Data (all already on disk unless stated)
- OOS / trading windows: S&P 500 (PIT members, saved Kronos signals, 2024-06-03..2026-11-09,
  benchmark SPY) and the stage-10 holdouts S&P 400 / S&P 600 (static Wayback membership,
  HPC Kronos signals, benchmarks IJH / IJR). Prices as in `research/winrate.py`.
- Long window (signal-level tests, no Kronos): S&P 500 PIT members, closes 2008-11..2024-06
  (`macro_control/closes_long.parquet`), SPY from `macro_closes.parquet`; Mondays 2010-01-04..2024-05-13.
- Earnings releases: 8-K filings with Item 2.02. S&P 500 from `finbert/filings.parquet`; for S&P
  400/600 the same EDGAR submissions index is fetched for the holdout tickers (new download,
  dates and items only, before any candidate is evaluated).

### Signals (known at the signal Monday's close, row i)
- **RM, residual momentum** (Blitz, Huij & Martens 2011, market-model version): daily simple
  returns over rows (i−252, i−21]; OLS on the universe benchmark's daily returns
  (SPY / IJH / IJR); RM = sum of residuals / std of residuals. At least 200 valid days, else missing.
- **EAR, earnings-announcement return** (Chan, Jegadeesh & Lakonishok 1996; Brandt et al. 2008):
  for the latest Item 2.02 filing, reaction session s = the filing day if accepted before 16:00
  New York time on a session day, else the next session. EAR = (P[s+1]/P[s−1] − 1) −
  (B[s+1]/B[s−1] − 1). Used only if s+1 ≤ i and i − s ≤ 63 rows, else missing.

### Candidates (weights; everything else equals the baseline)
- **V1 resmom**: blend = pct-rank(Kronos Score) + pct-rank(RM); RM replaces 12-1 momentum.
- **V2 ear**: blend = pct-rank(Kronos) + pct-rank(12-1 mom) + pct-rank(EAR), equal weights;
  names with missing EAR get rank 0.5.
- **V3 buffer**: baseline ranking. Names already held stay while their blend pct-rank ≥ 0.70
  (if more than n//5 qualify, keep the n//5 with the highest blend). Fill with the
  highest-ranked unheld names up to n//5. Equal weight.

### Primary hypotheses (one-sided, Holm across H22a–c at α = 0.05)
For each candidate: 4-week net excess return (5 bps per side, 4 staggered starts, the
`research/winrate.py` evaluator) minus the baseline's, per period, averaged over offsets
by start date. Per universe, then pooled as the mean of S&P 500, S&P 400 and S&P 600 by
start date. Newey-West SE with 4 lags (same as H19).
- **H22a**: V1 − baseline > 0. **H22b**: V2 − baseline > 0. **H22c**: V3 − baseline > 0.

### Secondary (reported; Holm within the family)
- **H20**: long window, weekly Spearman IC with the next-20-session return, RM IC − 12-1 mom IC > 0.
- **H21**: long window, EAR IC > 0 (names with EAR only).
- Per-universe win rate vs benchmark, net excess p.a., IR, turnover; the OOS-window ICs of RM and EAR.

### Amendment 1 (2026-12-11, before any stage-13 metric was computed)
As registered, RM is identically zero: OLS residuals with an intercept sum to zero over
the window they were fitted on. Blitz et al. avoid this by fitting over 36 months and
summing over 12-1 months, but the OOS price files start 2022-08 (~440 rows before
2024-06). So RM is redefined on the same rows (i−252, i−21]:
RM = Σ (r_t − β̂ m_t) / σ̂_e = n·α̂ / σ̂_e, i.e. the scaled market-model alpha over the
formation window: stock momentum net of its beta-implied market move, per unit of
idiosyncratic vol. Everything else is unchanged.

### Decision rule
- Holm-supported H22 → build that candidate as a dry shadow book next to the paper book.
  No change to the paper book before a paper-gate review.
- Not supported → rejected, whatever the point estimates. If H20/H21 hold and all three
  universes point the same way, note it as "watch" only.
- Combinations of candidates are exploratory and labelled as such.

## Stage 14: bigger and fine-tuned Kronos (pre-registered 2026-12-11, before any stage-14 data, training or signal)

Kronos-large is not public (NeoQuasar publishes mini, small and base; `NeoQuasar/Kronos-large`
returns 401), so the largest testable model is **Kronos-base** (102M parameters vs small's 25M).
Two upgrades are compared with the frozen Kronos-small in the frozen blend. No result here
changes `FROZEN_SPEC` or the paper book. A supported arm becomes a dry shadow book.
Code: `research/kronos_finetune.py`, `research/stage14.py`.

### Arms (all signals generated on the HPC, GPU 0, one code path)
Settings are the frozen spec: 10 samples, T 1.0, top-p 0.9, 400-row context, 5-day horizon,
per-ticker seeds, Mondays 2024-06-03..2026-11-09, S&P 500 (PIT members) and the stage-10
S&P 400/600 holdout.
- **S** (control): Kronos-small, pretrained, regenerated on GPU 0. The laptop S&P 500 signals are
  not used: HPC and laptop samples differ, so every arm comes from one machine.
- **B**: Kronos-base, pretrained, same tokenizer (Kronos-Tokenizer-base).
- **F**: Kronos-small with the predictor fine-tuned; the tokenizer is frozen.

### Fine-tuning protocol (F), fixed before any training
- Data: daily OHLCV (yfinance, auto-adjusted; amount = close × volume, as at inference) for every
  ticker in the S&P 500 PIT snapshots, 2008-01-01..2024-05-24. S&P 400/600 data is not used.
- Samples: windows of 406 rows (400 context + 5 + 1), normalized with the first 400 rows' mean/std
  and clipped at ±5, as `KronosPredictor` does at inference. Time features as `calc_time_stamps`.
- Split by target date. Training windows end on or before 2023-05-31. Validation windows end in
  2023-06-01..2024-05-24, and validation loss is the next-token loss on the last 5 positions only
  (the forecast horizon). No row on or after 2024-05-28 is ever a training input or target.
- AdamW (β 0.9/0.95, weight decay 0.1), peak learning rate 4e-5 (the repo's daily-panel setting),
  OneCycle; batch 32; epochs of 2,000 steps, at most 10. Validation on a fixed 4,000-window sample
  after each epoch. Keep the best checkpoint; stop after 2 epochs without improvement. Seed 100.

### Primary hypotheses (one-sided, Holm across H23–H24 at α = 0.05)
The stage-13 evaluator: the blend (pct-rank Kronos Score + pct-rank 12-1 momentum, EW top fifth,
4-week holds, 4 staggered starts, 5 bps per side), with the arm's Score in place of S's. Paired
difference in 4-week net excess per period vs the S-arm blend, averaged over offsets by start
date, pooled as the mean over S&P 500 / 400 / 600, Newey-West SE with 4 lags.
- **H23**: blend(B) − blend(S) > 0.
- **H24**: blend(F) − blend(S) > 0.

### Secondary (reported; Holm within the family)
- Kronos Score alone: weekly Spearman IC with the 5-day forward return, arm − S, pooled (NW 4).
- Per-universe stats (win rate, net excess, IR) per arm. The S arm's agreement with the original
  signals (Score correlation). F's best epoch and validation loss vs the pretrained model's.

### Decision rule
- Holm-supported H23/H24 → dry shadow book with that model. For B, also measure production
  inference time on the laptop GPU (base is ~4× small). No paper-book change before a gate review.
- Not supported → rejected. Kronos-large is retested only if it is ever released.

## Stage 15: FinBERT earnings-release event strategy (pre-registered 2026-12-11, before any stage-15 metric, holdout text or holdout tone)

Stage 6 found that FinBERT tone of Item 2.02 press releases predicts the entry-session
open-to-close move (H8, IC +0.021) and the 5-session move (IC +0.025) on the S&P 500. This stage
turns that into a tradable rule, picks its form on the S&P 500 (already seen in stage 6) and tests
the one chosen form on S&P 400/600 releases that have never been scored. Nothing here changes the
paper book. Code: `research/stage15.py`.

### Events and signal (both universes, same code)
- Events: Item 2.02 8-Ks accepted before 09:30 ET (entry = that day's session, or the next one) or
  at/after 16:00 ET (entry = the next session); intraday releases excluded (stage 6 `entry_index`).
- Tone: the stage-3 FinBERT tone (ProsusAI/finbert, EX-99 press-release sentences cleaned by
  `extract_sentences`, mean P(positive) − P(negative)), unchanged code.
- Tone percentile: share of the same universe's events whose entry date is in
  [entry − 91 calendar days, entry − 1 day] with a lower tone. Needs ≥ 200 such events, else the
  event is skipped. **Top** = percentile ≥ 0.80; **bottom** = percentile ≤ 0.20.
- Returns from yfinance auto-adjusted opens and closes, market-adjusted with SPY over the same
  window (entry open → exit close). Cost: 10 bps per side on each stock leg (20 bps round trip);
  the SPY hedge leg is not charged.

### Variants (selected on the S&P 500)
- **LS1**: long top, short bottom; hold entry open → entry close.
- **LS5**: long top, short bottom; hold entry open → close of the 5th session.
- **L1**: long top only (SPY-hedged); 1 session.
- **L5**: long top only (SPY-hedged); 5 sessions.

Per-leg net return = side × market-adjusted return − 0.0020. Monthly statistic m_t = mean net
return of all legs entered in calendar month t (months with < 10 legs dropped).
**Selection:** on the stage-6 S&P 500 events (2010-01..2026-11), the variant with the largest
Newey-West t (4 lags) of mean m_t. If that variant's mean is ≤ 0, the line stops here: no holdout test.

### Holdout data
Stage-10 S&P 400/600 tickers (Wayback snapshot 2024-01-20). Item 2.02 8-Ks 2009-12..2026-11
re-indexed from EDGAR with accession numbers; text, cleaning and FinBERT scoring with the stage-3
code; opens/closes from yfinance 2009-11..2026-11. Events where the same ticker and entry date are
already in the S&P 500 set are dropped. Survivorship: membership is one 2024 snapshot, so
2010–2023 events come from companies that were still in the indices in 2024.

### Primary hypothesis (one-sided, α = 0.05)
- **H25**: the selected variant's mean m_t on the holdout is > 0 (NW, 4 lags).

### Secondary (reported; Holm within the family)
- The other three variants on the holdout.
- Selected variant: holdout from 2024-01 only (membership-clean); holdout at 20 bps per side;
  S&P 500 from 2024-06 only.
- Descriptive: by-year mean per leg, legs per year, and a sleeve simulation (each leg gets 2% of
  sleeve capital at entry; annual return, volatility, Sharpe, max gross) on both universes.

### Decision rule
- H25 holds → build a **dry** shadow event book: EDGAR polled before the open (~09:10 ET), FinBERT
  scores, the would-be orders logged but not sent; own state directory; the paper book is untouched.
  FinBERT is a small classifier, not a generative LLM, but it is a model-based text signal, so any
  paper or live trading of it needs the user's explicit approval.
- Not supported → the FinBERT earnings-release line is closed.

## Stage 16: ETF trend sleeve vs T-bills (pre-registered 2026-12-12, before any stage-16 price was downloaded or metric computed)

Goal set by the user: smaller drawdowns. The stock book is fully invested with beta ~1, so it falls
with the market. Holding fewer stocks and more T-bills already shrinks drawdowns, so a trend sleeve
has to beat that. SPY stands in for the stock book, because Kronos cannot be tested fairly before
2024-06. Nothing here changes `FROZEN_SPEC` or the paper book. Code: `research/stage16.py`.

### Portfolios (rebalanced together, monthly)
- **TREND**: 80% SPY + 20% trend sleeve.
- **BILLS** (benchmark): 80% SPY + 20% T-bills.

### Trend sleeve (fixed; no parameter is selected on results)
- Eight ETFs, 1/8 of the sleeve each: SPY, EFA, EEM (stocks), VNQ (real estate), IEF, TLT
  (Treasuries), GLD (gold), DBC (commodities).
- At each month-end close, an ETF is held if its adjusted close is above the mean of its last 10
  month-end adjusted closes (including the current one); otherwise its share earns the T-bill rate.
- Trades execute at the close of the next session. Weights drift between rebalances.
- Cost: 5 bps per side on every ETF trade, including SPY, in all portfolios. T-bill trades are free.

### Data and period
yfinance auto-adjusted daily closes; T-bill rate = ^IRX / 252 per session, using the previous
session's value. First signal 2006-12-29 (DBC's listing in 2006-02 sets the start); results
2007-01..2026-11. All eight ETFs are still listed and were picked today, so the list has some hindsight.

### Primary hypothesis and pass bar (full period, net of costs)
- **H26**: TREND beats BILLS on **both** (a) a smaller maximum drawdown (daily closes) **and**
  (b) a higher Sharpe ratio (monthly returns in excess of T-bills, × √12).
- Strength of evidence, reported next to the verdict: one-sided p for the Sharpe difference from a
  paired stationary bootstrap of months (mean block 12, 10,000 resamples, seed 16; p = share of
  resamples with difference ≤ 0). p < 0.05 = "statistically supported"; otherwise a pass is
  labelled "pass, not statistically significant".

### Secondary (descriptive; cannot change the verdict)
- **STATIC**: 80% SPY + 20% in the same eight ETFs always held. TREND vs STATIC separates the trend
  rule from plain diversification.
- SPY alone; the trend sleeve alone; the sleeve's monthly correlation with SPY.
- Halves 2007–2016 and 2017–2026; falls 2007-10-09..2009-03-09, 2020-02-19..2020-03-23 and
  2022-01-03..2022-10-12; calendar years.
- Lookbacks of 6, 8 and 12 months; cost of 10 bps per side.

### Decision rule
- Fails (a) or (b) → rejected; if the user wants smaller drawdowns, the simple tool is a T-bill share.
- Passes → a candidate for a **dry** shadow sleeve. Any change to the paper book needs the user's
  explicit approval.

## Stage 17: weekly market exit and buy-back rule (pre-registered 2026-12-12, before the 1926–2006 data was downloaded or any return of the rule computed)

Question from the user: should the whole stock book step aside when the market falls? Stage 16 kept
80% in stocks throughout, so it did not answer this. Nothing here changes `FROZEN_SPEC` or the paper
book. Code: `research/stage17.py`.

**Already seen.** The weekly check and the 2% buffer were chosen after counting exits, false alarms and
exit timing of five schedules on SPY 2007–2026 (no strategy returns). 2007–2026 therefore cannot
confirm the rule. The primary period ends in 2006.

### Rule (RULE)
- Check at the last close of each week: S&P 500 index (^GSPC) vs the mean of its last 200 closes.
- **Sell** everything to T-bills if the close is more than 2% below the average. **Buy back** if it is
  more than 2% above. In between, keep the current state. The state runs from the first day the
  average exists, starting invested.
- Sales trade in full at the close of the next session. Purchases follow the live limiter: half at the
  next session's close, the rest one session later.

### Benchmark (FIXED)
A constant stock / T-bill mix, rebalanced monthly, whose stock share is RULE's average stock share over
the same period. It isolates timing from simply holding less stock.

### Data
- Returns: Ken French daily factors, market total return (Mkt-RF + RF, dividends included) and RF for
  T-bills. This is the whole US market, not the S&P 500 or the Kronos book.
- Signal: ^GSPC daily closes (yfinance). Cost: 5 bps per side on stock trades, both portfolios. Real
  trading costs before the 1990s were higher. Taxes are ignored.

### Primary hypothesis and pass bar (1960-01..2006-12, net of costs)
- **H27**: RULE beats FIXED on **both** (a) a smaller maximum drawdown (daily closes) **and** (b) a
  higher Sharpe ratio (monthly returns in excess of T-bills, × √12).
- Strength of evidence as in stage 16: paired stationary bootstrap of months (mean block 12, 10,000
  resamples, seed 16), one-sided p for the Sharpe difference; p < 0.05 = "statistically supported",
  otherwise a pass is "pass, not statistically significant".

### Secondary (descriptive; cannot change the verdict)
- The same comparison on 1929–1959 and on 2007 to the end of the data.
- Buy back at the average without a buffer; buffers of 0%, 1% and 3%; averages of 150 and 250 days;
  daily checks; the monthly 10-month average; 20 bps per side. Each against its own FIXED mix.
- Fully invested stocks; exits per year; share of round trips that bought back above the sale price;
  returns in major falls.
- The Kronos book, 2024-07..2026-11 (no execution rules, 4 starts), with and without RULE.

### Decision rule
- Fails (a) or (b) → rejected: no market exit rule; the stock share is the tool for smaller drawdowns.
- Passes, and 2007+ also passes both → a candidate to build and run **dry**. Passes but 2007+ fails
  either → "not confirmed on recent data": no build. Any change to the paper book needs the user's
  explicit approval.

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
| 2026-11-23 | Rebalance frequency, net excess p.a. | 5 bps: daily +1.38% / weekly +4.61% / 4-week +4.78%; 10 bps: daily −4.47% / weekly +3.00% / 4-week +4.15% |
| | **Decision (stage 5)** | Refresh the frozen blend's target every 4 weeks (pipeline and live IC stay weekly) |

Stages 4–5: `state/experiments/stages_4_6/stage4_vol.md`, `stage5_decay.md`; identical results under
system Python (pandas 2.2.2) and the repo .venv (pandas 3.1.1).
Daily figures above are from stage 7 (added after that run); weekly / 4-week are stage 5.

| 2026-11-23 | H8: tone vs entry-session open-to-close (34,438 releases, 68 quarters) | IC +0.021, t +3.54 — **supported** |
| 2026-11-23 | H9: tone beyond the overnight gap | IC +0.019, t +3.21 — **supported** |
| 2026-11-23 | Stage 6 secondary | 5-session hold IC +0.025 (t +4.49, Holm p 0.000); 2024+ IC +0.024 (t +1.46, n.s.); long-only top-tone rule +0.06%/event net of 10 bps (t +1.23, n.s.) |
| | **Decision (stage 6)** | Design an event-driven paper strategy in a new pre-registration. Note: tone-vs-gap weakens in 2025–2026 (+0.058, +0.026) |

Stage 6: `state/experiments/stages_4_6/stage6_event.md`.
Survivorship: 570 of 768 long-window tickers have yfinance history (341 names/week in 2010
rising to 482 in 2024).

| 2026-11-24 | H10: daily − 4-week net excess (616 sessions, 5 bps) | −0.00008/day, t −1.21, p 0.886 — not supported |
| 2026-11-24 | H11: Score1 IC vs next session | +0.0067, t +2.11, p 0.017 — **supported** |
| 2026-11-24 | Daily vs 4-week net excess p.a. (daily grid) | 5 bps: +1.38% vs +3.49%; 10 bps: −4.47% vs +2.88% |
| | **Decision (stage 7)** | Next-day Kronos signal is real but not worth daily costs; keep the 4-week refresh |

Stage 7: `state/experiments/daily/stage7.md` (`python -m research.daily_signals test`).

| 2026-11-26 | H12: Barroso mom-vol-scaled blend IC − frozen IC (116 wk) | +0.0021, t +0.39, p 0.349 — not supported |
| 2026-11-26 | 4-week net excess p.a. (5 bps) | frozen +7.97% / scaled +10.47% (not a gate without H12) |
| 2026-11-26 | Secondary: Moreira IC diff; IC21 diff; long WML Sharpe raw→scaled | +0.0007 / −0.0032; Sharpe +0.01 → +0.14; corr(s,VIX)+0.15 |
| | **Decision (stage 8)** | Keep frozen static blend; do not change `FROZEN_SPEC`. Note: mean σ̂≈0.19 vs target 0.40 so median s_t hit the 2.0 cap (test mostly up-weighted momentum). |

Stage 8: `state/experiments/mom_vol_scale/report.md` (`python -m research.mom_vol_scale test`).

| 2026-11-26 | Stage 9 Gate A (H13): calibrated vol sleeve vs SPY Sharpe | σ*=0.142; Sharpe +0.62→+0.01, Δmean −0.00098, t −2.06, p 0.980 — **not supported** |
| 2026-11-27 | Stage 9 Gate B (H14): N=30 vs N=10 blend IC | ΔIC −0.0011, t −1.01, p 0.844; Score corr 0.92; SPY excess +5.70% vs +5.17% — **not supported** |
| 2026-11-26 | Stage 9 Gate C (H15): Pred_Std gross overlay | κ=0.5, z0=0.0334; Sharpe ~unchanged, p 0.795 — **not supported** |
| 2026-11-26 | Stage 9 Gate D (H16): construction K @ 4 weeks | winner top40: SPY excess +5.92% vs quintile +5.17% (5bps); 10bps ok — **supported** |
| — | Stage 9 Gate E (H17): monthly LLM mom tilt | *skipped* — empty `news_monthly.parquet` |
| | **Decision (stage 9)** | No vol / Pred_Std / N=30 Score; top40 construction is a selection-count candidate only (no `FROZEN_SPEC` edit). Gate E still needs news panel. |

Stage 9: `state/experiments/performance_levers/` (`python -m research.performance_levers all`).

### Audit and unlogged runs (added 2026-11-28)

| Date | Test | Result |
|---|---|---|
| 2026-11-28 | Stage 7 reproducibility audit (`python -m research.daily_signals validate`) | 13 locally generated Mondays reproduce the weekly signals exactly; the 106 HPC-generated Mondays do not (Score corr median 0.92, min 0.83). The pre-registered reproduction condition is **not met** for HPC days. Stage 7's comparisons stay internally consistent (both schemes use the same daily files), so its decision stands, but the 10-sample Kronos Score carries Monte Carlo noise: two draws correlate ≈ 0.92 (Gate B saw the same N=10 vs N=30). |
| 2026-11-26 | FinSense 8-K tone (**exploratory, not pre-registered**; `research/finsense_retarget.py`) | Weekly tone IC −0.019 (t −0.83, 46 wk); residual on Kronos+momentum+reversal −0.022 (t −1.11) — not supported. This repeats the stage-3 weekly design, not the stage-6 next-session design, so whether a newer reader restores the 2025–2026 event signal is still untested. |
| 2026-11-26 | Dynamic IC-IR retargeting of Kronos/momentum/FinSense (exploratory) | 4-week, 5 bps: +4.27% vs static 50/50 +3.95% p.a. (weekly grid); no significance test; mean weights 0.45 / 0.48 / 0.07. |
| 2026-11-26 | Frozen blend vs SPY (exploratory; `research/spy_cap_eval.py`) | EW top quintile, 4-week, 5 bps: +3.90% p.a. over SPY (t +0.65); cap-weighted +2.34% (t +0.37). Not significant over 128 weeks. |

Notes on stage 9:
- Gate D's H16 is a point-estimate rule (best of three variants), not a significance test; the top-40 vs top-quintile gap (+0.75% p.a.) is well inside the noise of these t ≈ 0.6 strategies. Production already passes 40 candidates (`portfolio.top_k: 40`) to the optimizer, so no change follows.
- Gate E: scoring 2024-06..2026-11 headlines with an LLM trained after those dates exposes the test to training-data look-ahead. Before populating `news_monthly.parquet`, amend this registration to restrict the window to months after the scoring model's training cutoff (or use anonymized text) and state which.
- Record integrity: the stage 8–9 registrations, code and results were first committed together on 2026-11-28, so git history cannot show that the registrations preceded the runs; the dates written above are the record. Future stages: commit the registration before running.
- Comparable scoreboards differ by window and benchmark (frozen 4-week excess: +4.78% stage 5, EW universe, 128 wk; +7.97% stage 8, 116 wk; +5.17% stage 9 vs SPY); compare numbers only within one report.

### Stage 10 log

| Date | Test | Result |
|---|---|---|
| 2026-11-28 | Step A: bucketed cap-weighted construction (S&P 500, 4-week vs SPY) | win 42.7% vs baseline 53.2%; net −2.06% vs +3.68% p.a.; IR −0.30 vs +0.40 — **not kept** |
| 2026-11-28 | Step B: agreement q=0.10 / 0.20 | win 47.6% / 42.7%; net −1.12% / −3.27%; IR −0.19 / −0.48 — not kept (A not kept) |
| | **Decision (A/B)** | Chosen design = baseline; A2 registered as amendment 1 |
| 2026-11-28 | Exploratory: blend 20-day IC by size tercile | small +0.022, mid +0.041, large +0.034 (no size concentration of the edge) |
| 2026-11-28 | Amendment 1, A2: buckets with equal weight within bucket | win 52.4% vs 53.2%; net +3.43% vs +3.68%; IR +0.43 vs +0.40; TE 7.7% vs 9.2% — **not kept** |
| | **Decision** | Chosen design for C–E = baseline (EW top quintile). Step D adapts to it: select the baseline's k = n/5 names from the top 40% by blend, ranked by P(win), equal weight |
| 2026-11-28 | Step D: walk-forward meta-labeling, S&P 500 (72 weeks from 2025-06-30) | win 50.0% vs baseline 51.5%; net +0.08% vs +4.75% p.a.; IR −0.04 vs +0.51 — **not kept** (S&P 500 condition failed; holdout reported for completeness) |
| 2026-11-28 | Step E: LLM momentum check | **Withdrawn by the user before any data was collected** (no LLM in the trading process); collector removed. No result. |
| 2026-11-28 | Step C amendment (before any holdout outcome) | Holdout signals moved from the laptop to the HPC (waam-hpc, GPU 1) at the user's request. All 128 Mondays are generated on the HPC (laptop partial output discarded); code checksums identical on both machines; reproducibility checked by an HPC rerun sample. Survivorship: 872 of 1,001 members have yfinance prices (840 usable). |
| 2026-12-02 | Step C reproducibility (3 Mondays rerun on the HPC) | max |diff| 0, corr 1.000000 — condition met |
| 2026-12-02 | Step C, S&P 400 baseline vs IJH | win 54.8%; net +4.04% p.a.; IR +0.62 |
| 2026-12-02 | Step C, S&P 600 baseline vs IJR | win 62.1%; net +4.17% p.a.; IR +0.61 |
| 2026-12-02 | **H19** pooled 4-week net excess > 0 | +0.32% per period, t +1.45, p 0.074 — **not supported** at 5% (same sign and size as the S&P 500; survivorship: 129 of 1,001 members lack prices) |
| 2026-12-02 | Step D on holdout | not met (S&P 600 meta win 35.3%, IR −0.00); D stays not kept |
| | **Decision (stage 10)** | No construction or selection change. The frozen strategy's edge is directionally confirmed on fresh universes but not significant; continue to the paper run |
| 2026-12-03 | Stage 12 (descriptive): production optimizer as configured, production rules | win 32.3% vs SPY; −13.24% p.a. excess; +2.89% p.a. vs SPY +17.03%; avg gross 15% |
| 2026-12-03 | Stage 12: tested EW top-quintile book × macro-overlay gross | win 42.7%; −5.97% p.a.; avg gross 82%; max DD −13.9% |
| 2026-12-03 | Stage 12: tested EW top-quintile book, fully invested (production rules otherwise) | win 51.6%; +1.31% p.a.; IR +0.15; avg gross 97%; max DD −15.9% (research book without the execution rules: +3.68%) |
| | **Finding (stage 12)** | Production as configured is mostly cash and is not the tested strategy; the macro overlay's de-grossing cost ~7% p.a. here. Construction for the paper run to be chosen by the user before it starts |
| 2026-12-03 | **Decisions (user, before paper start)** | (1) Frozen blend construction = tested EW top-quintile book, fully invested (`FROZEN_SPEC` construction `ew_top_quintile`, gross 1.0); optimizer and macro-overlay gross cuts not used; regime halts, drawdown ladder, turnover limiter kept. (2) Live-IC gate: "mean ≤ 0" stop applies from week 52 (was 26); quarterly checks |
| 2026-12-03 | Stage 12 re-run on commit 53f8d93 (HPC) | production book now reproduces the tested EW book exactly: win 51.6% vs SPY, +1.31% p.a., IR +0.15, max DD −15.9%, 95 names, gross 97% — the paper run's expectation |
| 2026-12-03 | Pre-start checks | Safety tests pass (kill switch, ladder 10%/15%, no churn); end-to-end dry runs pass (paper: 90 names EW, 100% gross; shadow: 295 names). **Paper run and stage 11 shadow book start 2026-12-03** (`live_ic.paper_start_date`); the paper account's 61 legacy positions (incl. shorts) are closed by the first run |

### Stage 13 log

| Date | Test | Result |
|---|---|---|
| 2026-12-11 | Holdout earnings index (EDGAR Item 2.02) | 13,971 filings for 845 of 1,003 holdout tickers (no current CIK for the rest → EAR missing, rank 0.5) |
| 2026-12-11 | Baseline reproduction | S&P 500 / 400 / 600: +3.68% / +4.04% / +4.17% p.a., win 53.2% / 54.8% / 62.1% — identical to stage 10 |
| 2026-12-11 | **H22a** V1 resmom − baseline, pooled | +0.10% p.a. (t +0.08, p 0.468, Holm 1.000); 500 −0.65%, 400 +1.22%, 600 −0.27% — **not supported** |
| 2026-12-11 | **H22b** V2 ear − baseline, pooled | −2.72% p.a. (t −1.59, p 0.944, Holm 1.000); negative in all three universes — **not supported** |
| 2026-12-11 | **H22c** V3 buffer − baseline, pooled | −0.19% p.a. (t −0.26, p 0.604, Holm 1.000); turnover per rebalance 0.98 → 0.70 — **not supported** |
| 2026-12-11 | H20 (long window 2010–2024, 750 wk): RM IC − mom IC | +0.0018 (t +0.36, Holm p 0.721) — not supported; mom IC +0.0038, RM +0.0057 |
| 2026-12-11 | H21: EAR 20-session IC | +0.0012 (t +0.27, Holm p 0.721) — not supported |
| | **Decision (stage 13)** | All three candidates rejected; no shadow book, no "watch" (H20/H21 fail). `FROZEN_SPEC` and the paper book unchanged |

Stage 13: `state/experiments/stage13/report.md` (`python -m research.stage13 test`).
| 2026-12-11 | Rule-cost replay (exploratory, `research/rule_cost.py`) | No rules +3.70%; all rules with the daily limiter (production) +1.68%; absolute ladder alone −11.9% (sold the April 2025 bottom, stays flat without a manual reset); relative ladder alone +3.58%; all rules with the relative ladder +3.25%. Max DD −15.9% in every variant |
| | **Decision (user, 2026-12-11, paper run day 2)** | Drawdown ladder measured on equity / SPY (`config/strategy.yaml` `drawdown_basis: relative`), same 10% / 15% thresholds; falls back to absolute if SPY is unavailable. No ladder event had occurred in the paper run before the change |

### Stage 14 log

| Date | Test | Result |
|---|---|---|
| 2026-12-12 | Signals (HPC GPU 0) | 128 Mondays per arm and universe, no NaN. Arm S vs the original signals, median Score correlation: S&P 500 (laptop) 0.916, holdout (HPC GPU 1) 1.000 |
| 2026-12-11 | Fine-tuning (F) | Validation loss 3.0112 pretrained → 2.4474 at epoch 4 (stopped after epoch 6) |
| 2026-12-12 | **H23** blend(B) − blend(S), pooled | −0.82% p.a. (t −0.49, p 0.687, Holm 1.000); 500 +0.87%, 400 −2.47%, 600 −0.86% — **not supported** |
| 2026-12-12 | **H24** blend(F) − blend(S), pooled | −2.28% p.a. (t −1.47, p 0.929, Holm 1.000); negative in all three universes — **not supported** |
| 2026-12-12 | Secondary: Kronos-only 5-day IC, arm − S | B −0.0142 (t −1.88), F −0.0123 (t −1.54); Holm 1.000 both |
| | **Decision (stage 14)** | B and F rejected; no shadow book. `FROZEN_SPEC` stays on pretrained Kronos-small. Lower validation loss did not improve the ranking signal |

Stage 14: `state/experiments/stage14/report.md` (`python -m research.stage14 test`).

### Stage 15 log

| Date | Test | Result |
|---|---|---|
| 2026-12-11 | Selection on the S&P 500 (34,438 events) | LS1 −0.113% (t −2.19), LS5 −0.213% (t −2.37), L1 −0.049% (t −0.92), **L5 +0.050% (t +0.50) selected** |
| 2026-12-12 | Holdout events | 45,026 from 838 tickers (3,054 S&P 500 overlaps dropped) |
| 2026-12-12 | **H25** L5 on the holdout | +0.174% net per leg (180 months, 8,922 legs, t +1.71, p 0.044) — **holds** |
| 2026-12-12 | Secondary (Holm) | LS1 −0.102%, LS5 +0.008%, L1 +0.051%; L5 from 2024-01 +0.220% (t +0.66); L5 at 20 bps per side −0.026% (t −0.25); L5 S&P 500 from 2024-06 −0.062% (t −0.20). All Holm p 1.000 |
| 2026-12-12 | Sleeve simulation (L5, 2% per leg) | Holdout +1.70% p.a., vol 4.41%, Sharpe 0.39; S&P 500 +0.39% p.a., Sharpe 0.14 |
| 2026-12-12 | Exploratory, post hoc (not pre-registered) | Holdout L5 by period: 2010–17 +0.284% (t +2.14), 2018–23 +0.016% (t +0.11), 2024–26 +0.220% (t +0.66). Clipping 5-day returns at ±20%: +0.129% (t +1.31, p 0.095). Gross top quintile − all other events: holdout +0.379% (t +3.31), S&P 500 +0.083% (t +0.91). Break-even cost ≈ 19 bps per side |
| | **Decision (stage 15)** | H25 holds, so the rule allows a **dry** shadow event book. Evidence is marginal: cost-sensitive, weak after 2017, and 2010–2023 events carry survivorship bias. No paper or live trading without the user's explicit approval |

Stage 15: `state/experiments/stage15/report.md` (`python -m research.stage15 test`).

### Stage 16 log

| Date | Test | Result |
|---|---|---|
| 2026-12-12 | Data | Eight ETFs, no gaps; ^IRX 3 missing sessions (filled forward). 239 months, 2007-01-03..2026-11-30 |
| 2026-12-12 | **H26** TREND vs BILLS | (a) max drawdown −46.8% vs −46.6%: **fails**; (b) Sharpe 0.657 vs 0.638: passes (difference +0.019, 90% CI −0.015..+0.049, p 0.179) — **rejected** |
| 2026-12-12 | Return and volatility | TREND +9.67% p.a. at 16.3%; BILLS +9.01% at 15.5%; SPY alone +10.62% at 19.6%, max drawdown −55.2% |
| 2026-12-12 | Falls, TREND / BILLS | 2008 −46.7% / −46.6%; 2020 −27.6% / −27.4%; 2022 −20.5% / −19.7% |
| 2026-12-12 | Secondary (descriptive) | TREND − STATIC Sharpe +0.032 (p 0.040). Sleeve alone +4.93% p.a., max drawdown −11.7%, correlation with SPY 0.52. Lookbacks of 6 / 8 / 12 months: max drawdown −46.4% / −46.9% / −46.3%, Sharpe 0.667 / 0.660 / 0.661. The verdict uses the registered 10 months only |
| 2026-12-12 | Exploratory, after the rejection (`research/kronos_trend_mix.py`): the real Kronos book, 2024-07-01..2026-11-09, mean of 4 starts | Return p.a. / Sharpe / max drawdown: 100% book +20.9% / 1.17 / −17.4%; 80% book + 20% trend +19.1% / 1.20 / −14.9%; 80% book + 20% T-bills +17.5% / 1.17 / −13.9%; SPY +16.0% / 0.96 / −18.8%. Trend had the larger drawdown than T-bills in 4 of 4 starts; Sharpe difference +0.03 (p 0.27–0.40). One market fall only; the verdict is unchanged |
| 2026-12-12 | Exploratory, same window with the live rules (regime halts, daily relative ladder, daily limiter; production's own functions) | 100% book +19.8% p.a. / Sharpe 1.11 / max drawdown −17.3%; + 20% trend +18.2% / 1.15 / −14.9%; + 20% T-bills +16.6% / 1.11 / −13.8%. Trend's drawdown larger than T-bills' in 4 of 4 starts. The relative ladder halved the book in 3 of 4 starts (Oct 2025–Jan 2026, the book lagging a rising SPY by 11–12%), costing ~0.9 of the ~1.1 points p.a. lost to the rules. With 20% T-bills, account equity / SPY falls 12–14% from its peak in all 4 starts, so a ladder on the whole account would fire: it must be measured on the stock book only |
| | **Decision (stage 16)** | H26 rejected: no shadow sleeve, paper book unchanged. For smaller drawdowns, the simple tool is a T-bill share |

Stage 16: `state/experiments/stage16/report.md` (`python -m research.stage16 test`).

### Stage 17 log

| Date | Test | Result |
|---|---|---|
| 2026-12-12 | Data | French daily market and RF 1927-12-30..2026-10-30; 1,085 sessions without ^GSPC are all pre-1952 Saturdays. Correlation with the S&P 500 price return since 1953: 0.987 |
| 2026-12-12 | **H27** RULE vs FIXED (69% stocks), 1960–2006 | (a) max drawdown −30.2% vs −34.5%: passes; (b) Sharpe 0.405 vs 0.380: passes (difference +0.024, 90% CI −0.153..+0.224, p 0.420) — **pass, not statistically significant** |
| 2026-12-12 | Secondary periods, RULE / FIXED / stocks | 2007–2026: +9.88% / +9.03% / +11.03% p.a., Sharpe 0.743 / 0.645 / 0.641, max drawdown −19.9% / −44.1% / −54.6%. 1929–1959: Sharpe 0.604 / 0.398 / 0.398, max drawdown −50.2% / −64.7% / −84.1% |
| 2026-12-12 | Falls where RULE lost more than FIXED | 1987 (−28.9% vs −23.1%) and 1998 (−20.8% vs −14.4%); smaller loss in the other 11 |
| 2026-12-12 | Variants beating their FIXED mix on both | 8 of 9 in 1960–2006 (not the 150-day average); 8 of 9 in 2007–2026 (not the 250-day average) |
| 2026-12-12 | Kronos book 2024-07..2026-10, mean of 4 starts | RULE +13.9% p.a. / Sharpe 0.78 / max drawdown −8.3%; FIXED +20.4% / 1.21 / −16.1%; full book +21.8% / 1.21 / −17.5%; 2 exits |
| 2026-12-12 | Exploratory, post hoc | Max drawdown is smaller in every split, but the Sharpe gain is not robust: 1960–82 0.269 vs 0.214; 1983–2006 0.521 vs 0.548; 2009-07..2026-10 0.826 vs 0.923; 2007+ with the signal on dividend-adjusted SPY 0.636 vs 0.645 |
| 2026-12-12 | Rule state today | OUT since the 2026-11-20 check (close 6,910, 6.0% below the average); 2026-12-11 close 7,066, 4.2% below |
| 2026-12-12 | Forward dry log started (approved by the user) | `scripts/market_exit_log.py`, Saturdays 06:00 New York, append-only `state/market_exit/signals.jsonl`. First entry: week ending 2026-12-11, OUT. Descriptive: no gate is tied to it, and it places no orders |
| | **Decision (stage 17)** | By the registered rule: a candidate to build and run **dry**. It lowers drawdowns; it has not been shown to improve the return for the risk. No change to the paper book without the user's explicit approval |

Stage 17: `state/experiments/stage17/report.md` (`python -m research.stage17 test`).

### Exploratory runs, 2026-12-12 (not pre-registered; no decision rests on them alone)

| Question | Result |
|---|---|
| Which benchmark? Book minus index ETF / equal-weight universe / momentum-only top fifth, pooled over S&P 500/400/600 | +4.0% p.a. (p 0.070) / +4.2% (p 0.062) / +2.8% (p 0.271) |
| Drawdown ladder on RSP instead of SPY (momentum-only book 2010–2024, 645 overlapping one-year runs; criteria set before running) | Rejected. Healthy strategy halved: SPY 14%, RSP 17%; failing strategy sold off: SPY 68%, RSP 61%. RSP only looked better in 2024–2026. Ladder stays on SPY |
| S&P 1500 book vs the S&P 500 book, 2024-06..2026-11, arm-S signals, both vs SPY | 5 bps per side: +1.8% vs +3.5% p.a. (difference −1.7%, t −0.64); 10 bps: +1.1% vs +2.9%; 20 bps: −0.1% vs +1.6%. Stage 11's forward test and decision rule are unchanged |
| Fundamentals data check (standards set first: every year since 2010 with prices for ≥ 95% and published fundamentals for ≥ 90% of S&P 500 members; gaps not mostly failures or buyouts). No returns computed | **Fails as set.** yfinance prices cover 67% of members in 2010, 78% in 2016, 96% in 2024; Alpaca lifts 2016–2024 to 99% (nothing for 2015). SEC XBRL income, equity, assets and shares public by 1 January: 97–99% of members in 2016–2026 (pre-2016 not checked; a few name matches uncertain). Gaps include First Republic and Signature Bank, for which no SEC filings were found. Earlier 2010–2024 results used yfinance prices only and so carry survivorship bias |
