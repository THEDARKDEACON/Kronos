# Kronos performance levers papers

Scope: PDFs fetched for improving a frozen 50/50 Kronos Score + 12-1 momentum long-only equity system (2-year post-2024-06 OOS only for Kronos; no multi-agent production change without proof). Downloads live in `/home/gareth-joel/Downloads/Kronos/papers/quantpaper/` (see `MANIFEST.json`).

## Which downloads succeeded and where are the PDFs?

### Takeaway
All 15 targeted papers downloaded successfully as official open PDFs (14 from arXiv; 1 open institutional PDF for Fan et al. vol-scaling comparison). Zero paywall bypasses were used; no HTML fallbacks were required.

### Cited Findings
- ACT PDF: `ACT_anti_crosstalk.pdf`, arXiv [2604.20204](https://arxiv.org/pdf/2604.20204.pdf); QuantPaper [0e5555b2…](https://www.quantpaper.com/paper/0e5555b2-b642-4b9b-8ab1-e20678ca94d9)
- LLM-enhanced momentum PDF: `LLM_enhanced_momentum_ChatGPT.pdf`, arXiv [2510.26228](https://arxiv.org/pdf/2510.26228.pdf); QuantPaper [6b3629ad…](https://quantpaper.com/paper/6b3629ad-d011-463b-8444-aa1dd2f2cf53); also on SSRN abstract [5680782](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5680782)
- DeltaLag PDF: `DeltaLag_lead_lag.pdf`, arXiv [2511.00390](https://arxiv.org/pdf/2511.00390.pdf); QuantPaper [cf1cc93f…](https://quantpaper.com/paper/cf1cc93f-6f43-487c-a97a-9f3d6e71a6e1)
- BlindTrade PDF: `BlindTrade_anonymization.pdf`, arXiv [2603.17692](https://arxiv.org/pdf/2603.17692.pdf); QuantPaper [ba5a7fbd…](https://quantpaper.com/paper/ba5a7fbd-f5fe-464b-a9dd-4ff3fb316ce7)
- AlphaCrafter PDF: `AlphaCrafter_multi_agent.pdf`, arXiv [2605.05580](https://arxiv.org/pdf/2605.05580.pdf)
- Ozechi comparative DL portfolio PDF: `Ozechi_DL_portfolio_optimization.pdf`, arXiv [2604.24486](https://arxiv.org/pdf/2604.24486.pdf); QuantPaper [9ddd6efc…](https://quantpaper.com/paper/9ddd6efc-16c1-4586-b79b-d6c6bb58641d)
- QuantCode-Bench PDF: `QuantCode_Bench.pdf`, arXiv [2604.15151](https://arxiv.org/pdf/2604.15151.pdf); QuantPaper [89944498…](https://www.quantpaper.com/paper/89944498-a0ec-4f5c-bdb3-4904928843c9)
- In-Context Learning Under Regime Change PDF: `InContext_Learning_Regime_Change.pdf`, arXiv [2604.16988](https://arxiv.org/pdf/2604.16988.pdf); QuantPaper [6b481c82…](https://www.quantpaper.com/paper/6b481c82-6c50-4841-9bea-52b6f4143d54)
- SBCA PDF: `SBCA_BERT_actor_critic.pdf`, arXiv [2605.01384](https://arxiv.org/pdf/2605.01384.pdf); QuantPaper [1fb1c992…](https://www.quantpaper.com/paper/1fb1c992-3366-4bd6-beb1-574bea4f42d2)
- TIPS PDF: `TIPS_inductive_prior_synthesis.pdf`, arXiv [2603.16985](https://arxiv.org/pdf/2603.16985.pdf)
- MM-DREX PDF: `MM_DREX_LLM_experts.pdf`, arXiv [2509.05080](https://arxiv.org/pdf/2509.05080.pdf); QuantPaper [88861867…](https://quantpaper.com/paper/88861867-1fab-4df0-bfa7-41b660806986)
- LLM hedge-fund review PDF: `LLM_hedge_fund_stock_forecasting_review.pdf`, arXiv [2605.05211](https://arxiv.org/pdf/2605.05211.pdf)
- Vol/momentum hybrid on QuantPaper `3e2be51a`: `LTR_cross_sectional_vol_scaled_momentum.pdf`, arXiv [2012.07149](https://arxiv.org/pdf/2012.07149.pdf); QuantPaper [3e2be51a…](https://quantpaper.com/paper/3e2be51a-f2f6-4378-8a90-ee8609733871)
- Additional open vol-scaling comparison: `Fan_vol_scaling_momentum_comparison.pdf` from [QUB Pure](https://pureadmin.qub.ac.uk/ws/files/139425062/volatility_scaling_in_momentum_Dec_17.pdf)
- Kronos foundation PDF: `Kronos_foundation_model.pdf`, arXiv [2508.02739](https://arxiv.org/pdf/2508.02739.pdf) (was not already present under `papers/`)

### Inferences
- The local corpus is complete enough for offline reading of all priority items (≥8 requirement exceeded; 15 PDFs).
- QuantPaper UUID `3e2be51a` is an LTR ranking paper with vol targeting, not a pure Barroso/Santa-Clara vol-scale paper; Fan et al. was added as the clean open PDF for constant vs dynamic vol scaling.

### Gaps
- Exact author list for TIPS and the hedge-fund LLM review was not re-parsed from PDF metadata into the notes (IDs/URLs are authoritative).
- No dedicated QuantPaper page was required for TIPS / Kronos / Fan / hedge-fund review; those were resolved via arXiv / open institutional PDF.

## What performance ideas are most relevant to a frozen 50/50 Kronos + 12-1 momentum long-only book?

### Takeaway
Highest-leverage, proof-friendly ideas for the current system are: (1) news/LLM conditioning of *existing* momentum names (not replacing Kronos), (2) volatility scaling / target-vol overlays on the momentum sleeve, (3) ranking-objective improvements over pointwise scores, and (4) regime/change-point awareness—while multi-agent production changes remain high-risk without OOS proof.

### Cited Findings
- **LLM × momentum (closest analog to current book):** ChatGPT-enhanced 12-1 long-only S&P500 momentum improved OOS Sharpe from 0.79 → 1.06 and Sortino 0.93 → 1.28 (Jan 2024–Mar 2025, after model cutoff), with lower vol/MDD; optimal setup monthly rebalance, 1-day news lookback, basic prompt, top-50, value weights, weight multiplier 5 — [QuantPaper summary](https://quantpaper.com/paper/6b3629ad-d011-463b-8444-aa1dd2f2cf53); [arXiv:2510.26228](https://arxiv.org/abs/2510.26228)
- Authors note OOS is short (~15 months) and alpha vs baseline is only ~10% significant — [arXiv HTML](https://arxiv.org/html/2510.26228)
- **Vol scaling + momentum:** Poh et al. LTR momentum uses vol-normalized returns/MACD features and scales to 15% target vol; LambdaMART Sharpe 2.156 vs classical momentum 0.551 — [QuantPaper 3e2be51a](https://quantpaper.com/paper/3e2be51a-f2f6-4378-8a90-ee8609733871); [arXiv:2012.07149](https://arxiv.org/abs/2012.07149)
- Fan et al. find constant volatility scaling (Barroso & Santa-Clara style) more efficient than dynamic Daniel–Moskowitz scaling in a 55-futures cross-section, with CVS XSMOM ~15.3% annual return in their study — [QUB PDF](https://pureadmin.qub.ac.uk/ws/files/139425062/volatility_scaling_in_momentum_Dec_17.pdf)
- **Ranking vs regression:** ACT reports CSI300 IC 0.0692 / ICIR 0.6955 / RankIC 0.0786 / RankICIR 0.7810 and CSI500 backtest AR 0.4579, IR 2.5944, Sharpe 2.6696 after temporal disentanglement + structural purification — [QuantPaper ACT](https://www.quantpaper.com/paper/0e5555b2-b642-4b9b-8ab1-e20678ca94d9); [arXiv:2604.20204](https://arxiv.org/abs/2604.20204)
- DeltaLag’s dynamic pair-specific lead-lag via sparsified cross-attention reports avg AR 0.247 / 0.333 / 0.230 on S&P500 / NASDAQ / NYSE with Sharpe >2.1, beating fixed-lag by 48–81% AR — [QuantPaper DeltaLag](https://quantpaper.com/paper/cf1cc93f-6f43-487c-a97a-9f3d6e71a6e1); [arXiv:2511.00390](https://arxiv.org/abs/2511.00390)
- **Regime / ICL without retraining:** Dudley et al. show transformers can approximate Bayesian model averaging under unknown change points; encoding known FOMC timing improves pretrained forecasts of EFFR and S&P500 vol without retraining — [arXiv:2604.16988](https://arxiv.org/abs/2604.16988)
- **Kronos itself:** tokenizer + AR pretrain on >12B K-lines / 45 exchanges; zero-shot RankIC +93% vs leading TSFM and +87% vs best non-pretrained; −9% MAE vol forecast; +22% synthetic fidelity — [arXiv:2508.02739](https://arxiv.org/abs/2508.02739)

### Inferences
- For a *frozen* Kronos score sleeve, the lowest-friction experiments are overlays that leave Kronos weights intact: LLM news filter/tilt on the momentum sleeve; target-vol scaling of the momentum (or blended) sleeve; optional rank-fusion of Kronos score with 12-1 ranks.
- Lead-lag (DeltaLag) and ACT-style graph purification are more invasive (new models / China-focused or daily pair graphs) and need separate OOS proof before touching production.
- Multi-agent stacks (AlphaCrafter, BlindTrade, MM-DREX) show attractive headline Sharpes but introduce regime dependency, cost/leakage hazards, and violate the “no multi-agent without proof” constraint.

### Gaps
- No paper directly studies a 50/50 Kronos Score + 12-1 long-only hybrid; all relevance is by analogy.
- Cost, capacity, and US-equity long-only constraints are unevenly reported across papers (esp. MM-DREX / AlphaCrafter live windows).

## What do the multi-agent / LLM-trading papers claim, and why are they lower priority for production?

### Takeaway
Multi-agent and anonymized-LLM systems report strong short-window Sharpes, but evidence quality, costs, and regime dependence make them research-only until matched by the project’s 2y post-2024-06 OOS protocol.

### Cited Findings
- BlindTrade: anonymized multi-agent + SemGAT + PPO-DSR; 2025 YTD Sharpe 1.40±0.22 vs SPY 0.64 / momentum 0.89; graph ablation ΔSharpe −0.78; extended 2024–25 shows underperformance in 2024 bull (Sharpe 0.34 vs SPY 1.70) — [QuantPaper BlindTrade](https://quantpaper.com/paper/ba5a7fbd-f5fe-464b-a9dd-4ff3fb316ce7); [arXiv:2603.17692](https://arxiv.org/abs/2603.17692)
- AlphaCrafter: Miner/Screener/Trader harness; CSI300 backtest Sharpe ~1.53 and live Sharpe ~0.70; S&P500 live AR ~9.26%, Sharpe ~0.72 — [arXiv:2605.05580](https://arxiv.org/abs/2605.05580)
- MM-DREX: VLM router over trend/reversal/breakout/positioning experts; reports beating 15 baselines across stocks/futures/crypto on return/Sharpe/MDD — [arXiv:2509.05080](https://arxiv.org/html/2509.05080v2); QuantPaper [88861867…](https://quantpaper.com/paper/88861867-1fab-4df0-bfa7-41b660806986)
- SBCA: gated BERT sentiment + Actor-Critic with turnover/downside penalties; outperforms EW / B&H / market on multi-asset US stocks 2012–2022 — [arXiv:2605.01384](https://arxiv.org/abs/2605.01384)
- QuantCode-Bench: even frontier LLMs only ~70–76% Judge Pass single-turn on executable Backtrader strategies; agentic repair reaches ~95–98% — [arXiv:2604.15151](https://arxiv.org/abs/2604.15151)
- Hedge-fund LLM review stresses leakage control, costs/capacity, and transparent non-LLM baselines — [arXiv:2605.05211](https://arxiv.org/abs/2605.05211)
- Ozechi et al.: Transformer+GNN best for vol/MDD control, but well-calibrated MVO still highest cumulative return/Sharpe in their 2015–2023 study — [QuantPaper Ozechi](https://quantpaper.com/paper/9ddd6efc-16c1-4586-b79b-d6c6bb58641d); [arXiv:2604.24486](https://arxiv.org/abs/2604.24486)
- TIPS: distill multiple attention-mask inductive biases into one student; avg SR 1.454 / AR 0.907 across CSI300/500, NI225, SP500; +55%/+9%/+16% vs strong ensemble on AR/SR/Calmar with 38% of ensemble inference cost — [arXiv:2603.16985](https://arxiv.org/html/2603.16985)

### Inferences
- QuantCode-Bench is useful as a *tooling* caution (LLM-generated strategy code fails semantics more than syntax), not as an alpha source.
- Ozechi’s result that calibrated classical MVO can beat fancy DL on return/Sharpe supports keeping simple overlays unless OOS proves otherwise.
- TIPS is closer to Kronos-style foundation modeling (inductive bias / regime alignment) than to agentic trading; relevant if revisiting Kronos internals later, not for near-term 50/50 production.

### Gaps
- Independent replication of BlindTrade / AlphaCrafter / MM-DREX under this repo’s OOS rules was not attempted.
- Transaction-cost and capacity assumptions for MM-DREX were not verified from primary PDF beyond secondary commentary.

## Practical experiment backlog suggested by the downloaded corpus

### Takeaway
The download set supports a staged backlog: prove simple momentum overlays first; only then consider ranking/lead-lag/model changes; keep multi-agent behind an evidence gate.

### Cited Findings
- LLM news tilt on 12-1 candidates with OOS after model cutoff is the design that most closely mirrors the current long-only momentum sleeve — [arXiv:2510.26228](https://arxiv.org/abs/2510.26228)
- Constant target-vol scaling is a standard, low-parameter momentum risk overlay in LTR (15% target) and Fan et al. (CVS preferred) — [arXiv:2012.07149](https://arxiv.org/abs/2012.07149); [QUB PDF](https://pureadmin.qub.ac.uk/ws/files/139425062/volatility_scaling_in_momentum_Dec_17.pdf)
- Ranking losses / RankIC objectives outperform pointwise MSE for cross-sectional books in ACT, DeltaLag, and Poh et al. — [arXiv:2604.20204](https://arxiv.org/abs/2604.20204); [arXiv:2511.00390](https://arxiv.org/abs/2511.00390); [arXiv:2012.07149](https://arxiv.org/abs/2012.07149)
- Regime markers (e.g., known event timing) can improve pretrained forecasts without weight updates — [arXiv:2604.16988](https://arxiv.org/abs/2604.16988)
- Kronos paper’s own RankIC / vol-forecast claims define the frozen model’s documented strengths — [arXiv:2508.02739](https://arxiv.org/abs/2508.02739)

### Inferences
- Suggested order under the project constraint: (A) target-vol scale momentum sleeve; (B) optional LLM news filter on momentum candidates; (C) rank-blend Kronos score with 12-1; (D) research-only ACT/DeltaLag/TIPS; (E) multi-agent only after A–C fail and OOS proof exists.
- All candidate changes should be scored on the same 2-year post-2024-06 OOS window used for Kronos.

### Gaps
- This note does not contain new backtest numbers for the Kronos hybrid; it only maps paper claims to experiment ideas.
- “TIPS” naming collision with inflation-linked bonds was resolved to the transformer distillation paper [2603.16985](https://arxiv.org/abs/2603.16985); if a different TIPS paper was intended, it was not identified.
