# Financial foundation models, candlestick forecasting, and discrete tokenization

Literature notes compiled against Kronos (Shi et al., arXiv:2508.02739; AAAI 2026) as baseline. Status labels: **SUPPORTS**, **CHALLENGES**, or **MIXED** relative to the four Kronos-aligned claims in the assignment. Prefer primary arXiv/SSRN/journal URLs. Preprint status noted where peer review is unclear or not found.

---

## What evidence exists for/against financial K-line foundation models?

### Takeaway
Finance-native K-line pretraining (Kronos, KiT, DualCast, DIVINE) shows positive RankIC/portfolio evidence in authors’ own benchmarks, but general-purpose TSFMs (TimesFM, Chronos, MOMENT, Lag-Llama) often fail or barely beat random walk on equity returns; independent studies caution that zero-shot transfer and even large FMs do not reliably dominate classical or tree baselines after honest evaluation.

### Cited Findings

**Baseline — Kronos (SUPPORTS claim 1 in-authors’ tests)**
- Shi, Fu, Chen, Zhao, Xu, Zhang, Li (2025/2026). *Kronos: A Foundation Model for the Language of Financial Markets*. arXiv:2508.02739; AAAI 2026 (ACM DOI 10.1609/aaai.v40i30.39730). Decoder-only Transformer pretrained on >12B K-line records from 45 exchanges; hierarchical BSQ discrete tokens; zero-shot price/return/volatility/generation. Claims +93% RankIC vs leading TSFM and +87% vs best non-pretrained baseline; −9% MAE volatility; +22% generative fidelity. — [arXiv abs](https://arxiv.org/abs/2508.02739); [HTML](https://arxiv.org/html/2508.02739); [AAAI](https://dl.acm.org/doi/abs/10.1609/aaai.v40i30.39730)
- Kronos ablation Table 2: discrete Kronos_small price RankIC **0.0254** vs continuous Direct-AR **0.0149** and Prob-AR **0.0102** (same parameter budget class). — [arXiv HTML](https://arxiv.org/html/2508.02739)
- Kronos authors themselves state general-purpose TSFMs often underperform specialized non-pretrained models on financial K-lines due to low SNR, non-stationarity, and under-representation of finance in pretraining corpora. — [arXiv HTML](https://arxiv.org/html/2508.02739)

**Supporting adjacent K-line / finance FMs**
- Luciferbobo et al. (2026). *KiT: A Foundation Model for Financial Time-Series Forecasting using Diffusion Transformers*. arXiv:2609.34507 (**preprint**). Critiques AR K-line models (incl. Kronos) for error accumulation and discrete loss of continuous geometry; proposes continuous log-ratio OHLCV + flow matching. Reports mean return RankIC **0.057** and volatility RankIC **0.66** across three markets × seven resolutions; beats Kronos-base-FT mean return RankIC 0.0521. — [arXiv](https://arxiv.org/abs/2609.34507); [HTML](https://arxiv.org/html/2609.34507)
- DualCast (2026). *Dual-Path Language Model for Bimodal Financial Time-Series Forecasting*. arXiv:2609.38197 (**preprint**). Discrete AFE-RVQ shape+scale tokens on frozen Qwen3-8B; competitive/superior MAPE vs Chronos-2, TimesFM-2.5, Moirai-2.0 especially at long horizons. — [arXiv](https://arxiv.org/abs/2609.38197); [HTML](https://arxiv.org/html/2609.38197)
- STORM (2024). *Spatio-Temporal Factor Model Based on Dual VQ-VAEs*. arXiv:2412.09468. Dual VQ-VAE discrete codebooks for temporal/cross-sectional stock factors; argues discretization aids orthogonality, factor selection, noise reduction for trading tasks. — [arXiv HTML](https://arxiv.org/html/2412.09468)
- DIVINE (2026). *Simple Cross-Market Stock Pretraining via Diverse Indicator Reconstruction*. arXiv:2610.02866 (**preprint**). Small (0.05M) indicator-reconstruction encoder beats much larger Kronos-small on average long-only SR/CR across six equity markets (DIVINE 1.396/1.790 vs Kronos-small 1.256/1.404); Kronos-base (99.7M) worse than Kronos-small on their average (1.154/1.228). — [arXiv HTML](https://arxiv.org/html/2610.02866)

**Challenging — general TSFMs on finance / OOS skepticism**
- Re(Visiting) Time Series Foundation Models in Finance (2025). arXiv:2511.18578 (**preprint**). Large panel of daily excess returns (94 countries, ~34y). **Off-the-shelf Chronos/TimesFM generally perform poorly**; zero-shot Chronos Large R²_OOS as low as −46.86% (5-day window); finance-native pretraining narrows but does not consistently beat CatBoost (gross EW L/S SR ~5.7–6.7). Authors caution against uncritical AI adoption; frictionless daily portfolios overstate implementable performance. — [arXiv](https://arxiv.org/abs/2511.18578)
- Noguer i Alonso & Franklin (2026). *Pretrained Time-Series Foundation Models for Financial Return Forecasting*. arXiv:2606.27100 (**preprint**). TimesFM-2.5/Moirai-2.0/Chronos win 8/10 ranking tasks vs scratch nets on five US equities, but gains over random walk are small/sparse; Diebold–Mariano rejects only for Chronos on AMZN and Moirai on GOOG. Conclude TSFMs are useful priors, **not universal alpha engines**. — [arXiv](https://arxiv.org/abs/2606.27100)
- Bank of England / Stucki slides (2026). Real-time macro+FX+equity-index forecasting: all TSFM families have median relRMSFE >1 vs ARIMA; Lag-Llama median ~1.86, MOMENT ~2.37; TimeGPT closest to benchmarks. — [BoE PDF](https://www.bankofengland.co.uk/-/media/boe/files/events/2026/y-stucki-slides.pdf)
- Kourntidis (2025–26 thesis). MSFT case: Naïve/ARIMA strongest short-horizon and 2022 downturn; TimesFM/Chronos help mainly at longer horizons / short training windows — **regime-dependent, not uniform win**. — [LIACS thesis PDF](https://theses.liacs.nl/pdf/2025-2026-KourntidisDDimitrios.pdf)
- Controlled comparison of DL for multi-horizon financial forecasting (2026). arXiv:2603.16886. Equal-budget HPO: ModernTCN / PatchTST competitive; Transformers not automatically best on raw OHLCV. — [arXiv HTML](https://arxiv.org/html/2603.16886)

**General TSFM papers (architecture context; finance transfer MIXED/weak)**
- Ansari et al. (2024). *Chronos: Learning the Language of Time Series*. arXiv:2403.07815. Mean-scale + uniform bin quantization; T5-style AR; strong general benchmarks. — [arXiv](https://arxiv.org/abs/2403.07815)
- Das et al. (2024). *TimesFM* (Google). Continuous patch decoder-only (cited across Kronos/ReVisiting). — referenced in [Kronos](https://arxiv.org/html/2508.02739); [ReVisiting](https://arxiv.org/abs/2511.18578)
- Goswami et al. (2024). *MOMENT*; Rasul et al. (2023). *Lag-Llama* — cited as underperformers in BoE and Kronos finance baselines. — [BoE slides](https://www.bankofengland.co.uk/-/media/boe/files/events/2026/y-stucki-slides.pdf)

### Inferences
- Claim 1 (“decoder-only multi-exchange K-line FM beats classical methods”) is **conditionally supported** by Kronos/KiT/DualCast author benchmarks and **challenged** when the FM is generic (Chronos/TimesFM zero-shot) or when strong tree/econometric baselines and honest OOS protocols are used (ReVisiting; Noguer; BoE).
- Domain-specific pretraining and K-line-aware representation appear more decisive than “foundation model” branding or parameter count (DIVINE 0.05M > Kronos-base on their SR average).
- KiT simultaneously **supports** finance-native K-line FMs and **challenges** Kronos’s AR+discrete design choice.

### Gaps
- Few fully independent replications of Kronos RankIC tables on held-out exchanges with public code and fixed seeds.
- Limited peer-reviewed (non-AAAI) long-horizon live trading studies for K-line FMs with realistic costs.
- KiT/DualCast/DIVINE are 2026 preprints; treat as provisional until venue confirmation.

---

## Does discrete tokenization help or hurt financial forecasting?

### Takeaway
Within Kronos’s own ablations, hierarchical discrete BSQ + sequential coarse→fine AR clearly beats continuous AR variants; Chronos/DualCast/STORM also use discrete tokens productively. Counter-evidence: KiT argues discrete tokens destroy continuous candle geometry and AR accumulates error, and continuous log-ratio diffusion beats Kronos on their RankIC panel; TimesFM’s continuous patches remain competitive on non-finance and some finance rankings.

### Cited Findings

**SUPPORTS discrete / hierarchical quantization**
- Kronos Table 2 ablation: discrete sequential Kronos_small IC/RankIC (price 0.0431/0.0254; return 0.0665/0.0622) ≫ continuous Direct-AR (0.0212/0.0149) and Prob-AR (0.0179/0.0102); Kronos-Parallel (discrete but concurrent subtokens) intermediate (price RankIC 0.0226). Authors: “discrete-space models markedly outperform continuous alternatives.” — [arXiv HTML](https://arxiv.org/html/2508.02739)
- Kronos uses BSQ (Zhao, Xiong, Krähenbühl 2024) hierarchical coarse/fine bits to keep vocabulary tractable while reducing quantization error; larger vocab improves reconstruction and forecast RankIC in their Fig. 6. — [arXiv HTML](https://arxiv.org/html/2508.02739)
- Chronos (Ansari et al. 2024): scaling + uniform quantization into fixed bins enables LM-style CE training; widely cited TSFM success story (general domains). — [arXiv](https://arxiv.org/abs/2403.07815)
- DualCast (2026): argues quantization is “particularly appealing” for finance so price and news share one AR vocabulary; AFE-RVQ separates shape vs scale to avoid forcing heterogeneous phenomena into one codebook. — [arXiv HTML](https://arxiv.org/html/2609.38197)
- STORM (2024): VQ discrete codebooks claimed to improve factor orthogonality, selection, and noise filtering vs continuous FactorVAE-style latents. — [arXiv HTML](https://arxiv.org/html/2412.09468)

**CHALLENGES discrete / AR tokenization**
- KiT (2026): “discrete tokenization loses continuous price geometry and autoregressive decoding accumulates error over the horizon” (citing Arora et al. 2022 on exposure bias); continuous invertible 5D log-ratio state + non-AR path generation yields higher RankIC than Kronos-base / Kronos-base-FT on their test window. Ablation: raw OHLCV RankIC 0.0209, close-only 0.0183 vs log-ratio 0.0571. — [arXiv HTML](https://arxiv.org/html/2609.34507)
- ReVisiting (2025): TimesFM keeps continuous representations (patch regression) rather than discrete tokens; still among models that can produce positive long-window portfolio signals after finance-native training, while discrete Chronos zero-shot is often catastrophic on R²_OOS. — [arXiv](https://arxiv.org/abs/2511.18578)
- Chronos itself notes a limitation: prediction range restricted to bin centers; extreme moves clipped to edge bins. — [arXiv](https://arxiv.org/abs/2403.07815)

### Inferences
- Claim 2 is **supported inside Kronos-like AR LM setups** (discrete helps CE training and their ablations) but **not a universal law**: continuous, scale-free candle encodings + non-AR generators can beat discrete Kronos when the generative paradigm changes (KiT).
- “Discrete helps” is entangled with objective (CE vs MSE/NLL), hierarchy, and whether multi-path sampling is used; Kronos Monte Carlo path averaging improves IC/RankIC without retraining — [arXiv HTML](https://arxiv.org/html/2508.02739).

### Gaps
- No third-party paper isolates “same backbone, discrete vs continuous only” on a public equity RankIC benchmark outside author labs.
- Quantization error vs alpha decay under transaction costs is rarely quantified.

---

## Do FM-based cross-sectional scores survive transaction costs / OOS scrutiny?

### Takeaway
Author RankIC for Kronos-style scores is in the ~0.015–0.06 range depending on task/horizon — economically interesting gross, fragile net. Independent TSFM studies show gross long–short edges that shrink or vanish with costs, daily turnover, and look-ahead-safe protocols; local Kronos project pre-registration reports weekly Rank IC ~0.015 and blend gains, with net excess sensitive to rebalance frequency and cost assumptions.

### Cited Findings

**SUPPORTS weak but positive cross-sectional signal (claim 3)**
- Kronos paper: price-series forecasting RankIC improvements of 93%/87% vs TSFM/non-pretrained SOTA; ablation RankICs ~0.01–0.025 for continuous/discrete variants on their price task; multi-sample path averaging raises IC/RankIC. Score construction via mean/std of sampled paths is consistent with their inference section (stochastic sampling + average decoded continuous values). — [arXiv HTML](https://arxiv.org/html/2508.02739)
- KiT: mean return RankIC **0.0571**, IC **0.0491** (test window 2026-01-01 to 2026-04-10 across markets/resolutions) — higher than Kronos on that panel, but short calendar window. — [arXiv HTML](https://arxiv.org/html/2609.34507)
- Project pre-registration (internal to this repo, not peer-reviewed): weekly ICs Kronos **+0.015**, momentum **+0.022**, static 50/50 blend **+0.029**; Kronos–momentum weekly IC correlation **−0.53**. — local file `research/PREREGISTRATION.md` (path on disk; not a public paper)
- Same pre-reg: at 5 bps costs, net excess p.a. daily +1.38% / weekly +4.61% / 4-week +4.78%; at 10 bps, daily **−4.47%** / weekly +3.00% / 4-week +4.15% → decision to refresh frozen blend every 4 weeks. — `research/PREREGISTRATION.md`

**CHALLENGES survival after costs / OOS rigor**
- ReVisiting (2025): portfolio metrics are daily-rebalanced EW L/S **before transaction costs**; authors explicitly warn results are comparative ranking measures, not implementable performance, because daily turnover implies large costs. Zero-shot TSFMs far below CatBoost gross SR. Public checkpoint evaluation risks look-ahead if pretraining corpora overlap test years. — [arXiv](https://arxiv.org/abs/2511.18578)
- Noguer i Alonso & Franklin (2026): ranking wins ≠ statistically reliable alpha; RW skill rare under DM tests. — [arXiv](https://arxiv.org/abs/2606.27100)
- DIVINE (2026): main tables exclude costs; Appendix F.4 claims DIVINE keeps highest average SR/CR under “realistic” costs (details in appendix). Kronos remains a strong but not dominant external reference; larger Kronos-base underperforms Kronos-small — scaling ≠ better alpha. — [arXiv HTML](https://arxiv.org/html/2610.02866)
- Leakage-safe LLM strategy discovery (2026). arXiv:2608.27734: best IS Sharpe 1.69 collapses to OOS Sharpe **0.18** vs buy-and-hold +40.8%; DSR fails certification after accounting for N≈102 trials. — [arXiv HTML](https://arxiv.org/html/2608.27734)
- Lopez et al. ChatGPT news scores (Lopez-Lira & Tang, 2023– updated). arXiv:2304.07619: strong OOS daily predictability from headlines, but headline Sharpe **3.28 without transaction costs**; short leg drives much of the return — liquidity/cost caveats apply. — [arXiv HTML](https://arxiv.org/html/2304.07619v5)

**Claim 4 — blend with 12-1 momentum (SUPPORTS via theory + local evidence; limited FM-specific papers)**
- FreshQuants signal-combination notes: for equal-weight z-scored signals, \(IC_c=(IC_A+IC_B)/\sqrt{2+2\rho}\); **negative ρ increases blend IC** more than uncorrelated signals. — [FreshQuants](https://www.freshquants.com/learn/qt.alpha-signals.signal-combination)
- Quant Memo: equal-weight blend of weak ICs (~0.02–0.03) with low pairwise correlation is hard to beat; flexible ML blends often overfit. — [Quant Memo](https://quantmemo.com/concepts/blending-alpha-signals-with-machine-learning)
- Project pre-reg: Kronos–momentum IC correlation **−0.53** and blend IC **0.029 > max(0.015, 0.022)** matches diversification math (claim 4). — `research/PREREGISTRATION.md`
- Gu, Kelly, Xiu (2020). *Empirical Asset Pricing via Machine Learning*. RFS. Trees/NNs improve risk-premium measurement; momentum among dominant signals; VW L/S NN Sharpe 1.35 OOS (characteristic-based ML, not TS FM). Supports “ML + classical factors can work” more than “frozen K-line FM Score” specifically. — [RFS](https://academic.oup.com/rfs/article/33/5/2223/5758276); [NBER](https://www.nber.org/papers/w25398)

### Inferences
- Claim 3 (~0.015 weekly Rank IC from frozen FM Score) is **plausible and matches Kronos-scale RankICs and this project’s logged OOS**, but public peer-reviewed confirmation of *that exact* Score definition (mean/std of sampled paths, weekly cross-section, S&P 500 PIT) was not found outside the project.
- Claim 4 is **well-supported by portfolio theory** when IC correlation is negative; the project’s −0.53 Kronos–momentum IC correlation is a strong diversification case. Academic FM papers rarely report this specific blend.
- Cost survival is the binding constraint: same signal can look excellent gross and negative net at daily turnover (ReVisiting warning; pre-reg 10 bps daily).

### Gaps
- No published paper found that independently verifies Kronos Score weekly Rank IC ≈ 0.015 on US equities with costs.
- KiT RankIC window is only ~3 months in 2026 — high risk of period luck.
- Transaction-cost methodologies differ (bps assumptions, ADV participation, shorting costs) across papers → hard to compare “survives costs” claims.

---

## Classic critiques of ML alpha (Arnott / Harvey / Lopez de Prado) — how relevant to Kronos-style FMs?

### Takeaway
Highly relevant. Multiple-testing, backtest overfitting, iterated “OOS,” thin independent periods, and file-drawer effects apply directly to foundation-model RankIC leaderboards, hyperparameter/vocab/sampling choices, and blend construction — especially when many checkpoints and horizons are tried before reporting.

### Cited Findings
- Harvey, Liu, Zhu (2016). *… and the Cross-Section of Expected Returns*. RFS. Hundreds of factors; with data mining, usual t>2 is inadequate; recommend **t > 3.0** hurdle; argue most claimed findings in financial economics are likely false. — [Duke PDF](https://people.duke.edu/~charvey/Research/Published_Papers/P118_and_the_cross.PDF)
- Harvey & Liu (2020). *False (and Missed) Discoveries in Financial Economics*. Journal of Finance. Double-bootstrap FDR hurdles for Type I/II tradeoffs. — [Wiley](https://onlinelibrary.wiley.com/doi/10.1111/jofi.12951)
- Arnott, Harvey, et al. *A Backtesting Protocol in the Era of Machine Learning*. Warn that ML cross-validation fails when data are thin (monthly/quarterly equity strategies); “iterated out-of-sample is not out-of-sample”; refrain from tweaking after OOS failure. — [Duke PDF](https://people.duke.edu/~charvey/Research/Published_Papers/P138_A_backtesting_protocol.pdf)
- Arnott/Harvey media summary: ML dangerous when data thin; economic foundation should modulate significance thresholds. — [Duke media PDF](https://people.duke.edu/~charvey/Media/2019/RN_January_24_2019.pdf)
- Factor zoo census (Harvey & Liu working paper): 400+ published factors; publication bias and file drawer inflate expectations vs live trading. — [PDF](https://www.private-banking-magazin.de/uploads/fm/1580216067-A%20Census%20of%20the%20Factor%20Zoo.pdf)
- Bailey, Borwein, Lopez de Prado, Zhu (2014/2017). *The Probability of Backtest Overfitting* (PBO / CSCV). High simulated performance easy after few trials; without reporting trial count, investors cannot assess overfitting; under memory effects, overfitting → **negative** expected OOS returns. — [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2326253); [Bailey PDF](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf)
- Bailey et al. *Pseudo-Mathematics and Financial Charlatanism* (Notices AMS 2014). Backtest overfitting misleads capital allocation. — [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2308659)
- Significance / JRSS (2021). Backtest overfitting as selection bias under multiple testing; many funds may be statistical mirages. — [Oxford Academic](https://academic.oup.com/jrssig/article/18/6/22/7038278)
- Gu–Kelly–Xiu (2020) remains the strongest **supportive** peer-reviewed ML asset-pricing result (nonlinear interactions; careful OOS), but uses characteristics panels — not frozen K-line FMs — and still faces multiple-testing scrutiny when many architectures are compared. — [RFS](https://academic.oup.com/rfs/article/33/5/2223/5758276)

### Inferences
- A RankIC of ~0.015 weekly with t≈2 on ~100 weeks would be **borderline under Harvey’s t>3 culture**, especially after many undocumented trials (vocab size, sample count, blend weights, horizons).
- Kronos’s many baselines (25 models), vocab ablations, and sample-count sweeps are exactly the setting PBO/CSCV was designed for — trial counts should be logged.
- Finance-native expanding-window pretraining (ReVisiting) is closer to Arnott–Harvey protocol than single frozen public checkpoint evaluated on overlapping years.
- Negative IC correlation with momentum (claim 4) is a mitigating economic prior (diversification story), which Harvey/Arnott argue can justify a lower evidentiary bar than pure data-mined signals — but does not eliminate cost and multiple-testing issues.

### Gaps
- No public PBO/CSCV analysis specifically for Kronos Score or the 50/50 Kronos+momentum blend.
- Unclear how many unpublished negative FM–finance experiments exist (file drawer), biasing the preprint literature toward positive RankIC claims.

---

## Claim-by-claim scorecard (synthesis)

| Claim | Verdict | Strongest support | Strongest challenge |
|---|---|---|---|
| 1. Decoder-only multi-exchange K-line FM beats classical methods | **MIXED** | Kronos AAAI/arXiv; KiT; DualCast | ReVisiting; Noguer; BoE; DIVINE (small non-AR encoder beats larger Kronos) |
| 2. Quantize OHLCV (VQ/BSQ hierarchical) + AR is sound | **MIXED → lean support in AR-LM family** | Kronos discrete vs continuous ablation; DualCast; Chronos; STORM | KiT continuous diffusion; TimesFM continuous patches; Chronos bin clipping |
| 3. Frozen FM Score Rank IC ~0.015 weekly | **PLAUSIBLE, thinly published** | Kronos RankIC scale; project pre-reg +0.015 | Independent public verification missing; costs/turnover can erase edge |
| 4. Static blend with 12-1 momentum raises IC via negative IC correlation | **SUPPORTED (theory + local OOS)** | Blend IC math; pre-reg ρ=−0.53, blend IC 0.029 | Few peer-reviewed FM+momentum blend papers; cost-aware live tests scarce |

---

## Practical limitations checklist (non-stationarity, look-ahead, overfitting)

- **Non-stationarity / low SNR**: Kronos, KiT, ReVisiting, Noguer all emphasize this as the core difficulty; generic TSFM inductive biases misalign. — [Kronos](https://arxiv.org/html/2508.02739); [ReVisiting](https://arxiv.org/abs/2511.18578)
- **Look-ahead**: Public TSFM checkpoints may have seen evaluation-era series; ReVisiting flags this for zero-shot/fine-tune vs from-scratch expanding windows. — [arXiv](https://arxiv.org/abs/2511.18578)
- **Overfitting / multiple testing**: Harvey t>3; Lopez de Prado PBO; LLM strategy paper IS→OOS collapse. — [Harvey PDF](https://people.duke.edu/~charvey/Research/Published_Papers/P118_and_the_cross.PDF); [PBO SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2326253); [arXiv:2608.27734](https://arxiv.org/html/2608.27734)
- **FM/LLM price predictors fail OOS**: ReVisiting (zero-shot poor); Noguer (sparse RW skill); BoE (relRMSFE>1); LLM discovery collapse; thesis regime dependence. ChatGPT-*news* predictability is a different modality than K-line FM price predictors. — sources above + [ChatGPT paper](https://arxiv.org/html/2304.07619v5)
