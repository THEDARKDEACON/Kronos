# QuantPaper literature vs Kronos fork architecture

**Architecture under review (frozen production fork):**
1. Frozen static 50/50 blend of time-series foundation-model cross-sectional Score + classical 12-1 momentum (NOT multi-agent, NOT RL allocator, NOT macro controller)
2. Long-only equity portfolio with vol targeting, beta band, turnover constraints; 4-week target refresh
3. Optional / rejected for production: macro-regime switching between factors; FinBERT in the blend; IC-adaptive weights; daily rebalance
4. Kronos itself: tokenizer + autoregressive Transformer on K-lines; Score = mean_path_return / path_std

**Catalog primary source:** [Quant Paper](https://quantpaper.com/) (homepage latest papers, Apr–May 2026). Supplemental arXiv links followed where QuantPaper pages pointed to primary papers.

**Verdict legend (tied to Kronos fork):** SUPPORT = evidence favors keeping the frozen simple hybrid / rejecting complexity; CHALLENGE = evidence favors architectures the fork rejected (multi-agent, RL allocator, regime switching, FinBERT blend, daily adaptive reweighting); MIXED = supports some fork choices and challenges others.

---

## Which QuantPaper papers argue for more complex (multi-agent, RL, bilevel, cross-modal) architectures vs simple blends?

### Takeaway
The current QuantPaper homepage heavily features multi-agent, RL, bilevel, and cross-modal systems that claim large gains over static/classical baselines—on paper this **CHALLENGES** the Kronos fork’s refusal of multi-agent/RL/macro controllers—but several comparative and review papers simultaneously show standalone DRL/LLM-agent pipelines are fragile, while constrained classical optimization and simple hybrids remain competitive.

### Cited Findings

**Multi-agent / regime-adaptive (CHALLENGE frozen static blend & rejected macro controller)**

- **AlphaCrafter: A Full-Stack Multi-Agent Framework for Cross-Sectional Quantitative Trading** — Yishuo Yuan, Jiayi Sheng, Sirui Zeng, Jiaqi Wang, Jiaheng Liu — published 5/7/2026 — [QuantPaper](https://www.quantpaper.com/paper/de915b3e-87fd-4c5b-99a8-177b20c2b88c) | [arXiv:2605.05580](https://arxiv.org/abs/2605.05580). Three agents (Miner / Screener / Trader) run a closed hypothesis–validation–execution loop: LLM factor discovery, **regime-conditioned factor ensembles**, and risk-constrained execution. Live Sharpe ~0.70 (CSI 300) / ~0.72 (S&P 500); backtest Sharpe 1.53 / 1.20; ablations show removing Screener raises MDD and dynamic factor curation is needed to fight alpha decay. **Verdict: CHALLENGE** — directly argues against a frozen 50/50 static blend and against rejecting regime-aware factor switching; also argues for daily adaptive factor curation vs 4-week static refresh of a fixed blend.
- **Safe Bilevel Delegation (SBD)** — Yuan Sun — 4/30/2026 — [QuantPaper](https://quantpaper.com/paper/bb1c09aa-d6ac-42d6-8b88-3876b0bc0941). Formalizes runtime delegation in hierarchical multi-agent systems as bilevel optimization with continuous delegation degree and probabilistic safety constraints; includes a planned S&P 500 financial risk-control instantiation; empirical validation listed as future work. **Verdict: CHALLENGE (aspirational)** — pushes complexity/safety machinery for multi-agent stacks the fork does not use; does not yet provide trading P&L evidence.
- **MM-DREX** — Yang Chen et al. — 9/5/2025 — [QuantPaper](https://quantpaper.com/paper/88861867-1fab-4df0-bfa7-41b660806986). VLM router over candlestick + OHLCV + text allocates weights to four specialized experts (trend/reversal/breakout/positioning); SFT then RL; dynamic routing beats static/uniform weighting (e.g. 25.75% vs 15.94% return in reported ablation); removing visual modality hurts returns. **Verdict: CHALLENGE** — argues for regime routing and multimodal candlestick experts vs a frozen two-factor blend.
- **QuantAgent** — Fei Xiong et al. — 9/12/2025 — [QuantPaper](https://quantpaper.com/paper/104753e4-7ffc-4e24-9913-9c6ac23f0723). Multi-agent LLM HFT stack on structured OHLC + candlestick patterns (Indicator/Pattern/Trend/Risk agents). **Verdict: CHALLENGE** relative to non-agent Kronos scoring, but scope is HFT/intraday—not the fork’s 4-week equity book.

**RL / cross-modal portfolio optimizers (CHALLENGE frozen allocator simplicity; MIXED on constraints)**

- **SBCA: Cross-Modal BERT-driven Actor-Critic for Multi-Asset Portfolio Optimization** — Jinfeng Pan, Jiahao Chen — 5/2/2026 — [QuantPaper](https://www.quantpaper.com/paper/1fb1c992-3366-4bd6-beb1-574bea4f42d2). BERT text sentiment gated-fused with price features; Actor-Critic continuous weights; reward includes downside-risk and **turnover penalties**; beats equal-weight / buy-and-hold / market on 11-year U.S. data; ablations credit both fusion and Actor-Critic. **Verdict: CHALLENGE** FinBERT/BERT rejection and RL-allocator rejection; **SUPPORT** embedding turnover/risk constraints in the objective (aligns with fork’s vol/beta/turnover controls, even if mechanism differs).
- **A Meta Reinforcement Learning Approach to Goals-Based Wealth Management** — Sanjiv R. Das, Harshad Khadilkar et al. — 5/4/2026 — [QuantPaper](https://www.quantpaper.com/paper/69f20ac8-17cd-47da-bfd2-04cd4bf01049). Dual-agent PPO MetaRL pre-trained on synthetic GBWM problems; ~97.8% of DP optimal utility; claims robustness to capital-market regime changes even when trained on one regime. **Verdict: MIXED** — **CHALLENGE** “RL is too complex/fragile” narrative in a wealth-management setting; **weak relevance** to cross-sectional equity alpha (goals/utility vs stock ranking).
- **Optimal Investment and Entropy-Regularized Learning Under Stochastic Volatility Models with Portfolio Constraints** — Thai Nguyen, Pertiny Nkuize — 4/24/2026 — [QuantPaper](https://www.quantpaper.com/paper/fd79e576-d455-4426-81cb-397eee027888). Continuous-time entropy-regularized RL under stochastic vol with portfolio constraints; optimal exploratory policy is truncated Gaussian; actor–critic PDE interpretation. **Verdict: CHALLENGE** philosophical simplicity of frozen rules-based allocation; **SUPPORT** explicit portfolio constraints / vol-aware control as first-class design (parallel to fork’s vol targeting).
- **Deep Reinforcement Learning for Optimal Portfolio Allocation: A Comparative Study with Mean-Variance Optimization** — Srijan Sood, Kassiani Papasotiriou, Marius Vaiciulis, Tucker Balch — 2/19/2026 — [QuantPaper](https://quantpaper.com/paper/7df661dd-8271-4c95-b51a-6d4bb1a15aa2). PPO + Differential Sharpe vs MVO on S&P 500 sector indices 2012–2021: DRL avg return 12.11% vs 6.53%, Sharpe 1.17 vs 0.68, **lower turnover**. **Verdict: CHALLENGE** rejecting RL allocator.
- **SNAPO: Smooth Neural Adjoint Policy Optimization…** — Dmitri Goloubentsev, Natalija Karpichina — 5/7/2026 — [QuantPaper](https://www.quantpaper.com/paper/b522447c-2108-4931-89c5-c5c905adb3dc). Differentiable-simulation neural optimal control with smooth constraints; pension ALM demo. **Verdict: MIXED / low relevance** — sophisticated control, not cross-sectional equity ranking; does not directly refute a frozen score blend.

**Counterweight: complexity does not always win (SUPPORT simple hybrids / constrained classical)**

- **Comparative Evaluation of Modern Deep Learning Methodologies for Portfolio Optimization** — Samuel Ozechi, Banjo Francis, Wisdom Yakanu, Joe Wayne Byers — 4/27/2026 — [QuantPaper](https://quantpaper.com/paper/9ddd6efc-16c1-4586-b79b-d6c6bb58641d). Across equities/ETFs/bonds 2015–2023, Transformer+GNN hybrids gave best stability (lowest vol/drawdown), but **MVO with well-calibrated inputs delivered highest cumulative return and Sharpe**; standalone DRL underperformed from limited structural awareness. **Verdict: SUPPORT** frozen classical+ML hybrid philosophy and constrained classical portfolio construction over end-to-end RL allocators.
- **QuantCode-Bench** — Alexey Khoroshilov, Alexey Chernysh, Orkhan Ekhtibarov, Nini Kamkia, Dmitry Zmitrovich — 4/16/2026 — [QuantPaper](https://www.quantpaper.com/paper/89944498-a0ec-4f5c-bdb3-4904928843c9). 400 Backtrader codegen tasks; frontier LLMs ~70–76% single-turn Judge Pass, 95–98% with multi-turn repair; failures cluster on trading logic / no trades / API misuse—not syntax. **Verdict: SUPPORT** not using LLM-generated trading code / LLM agent “write the strategy” pipelines; **CHALLENGE** only if the fork later depended on LLM codegen for live strategies (it does not).
- **A Review of Large Language Models for Stock Price Forecasting from a Hedge-Fund Perspective** — Olivia Zhang, Zhilin Zhang — 4/10/2026 — [QuantPaper](https://quantpaper.com/paper/dd9d7cad-46e6-44de-b161-d9c9c69e9f96). Sentiment-only signals often near chance and **sign-reverse across regimes**; multi-agent systems can reduce hallucinations but depend on data quality; short eval horizons and illiquidity premiums often erase paper profits; advocates risk-adjusted metrics and non-LLM baselines. **Verdict: SUPPORT** rejecting FinBERT-in-blend for production and skepticism of multi-agent LLM trading claims; **MIXED** on regime detection (review advocates it, while fork’s macro controller failed).

### Inferences
- Homepage “latest papers” are biased toward complex systems (AlphaCrafter, SBCA, MetaRL, MM-DREX). Treating that catalog as a popularity contest would push the fork toward multi-agent + regime switching.
- Where head-to-heads include well-calibrated classical optimizers (Comparative Evaluation) or production pitfalls (LLM hedge-fund review, QuantCode-Bench), the frozen fork’s simplicity looks comparatively rational.
- Papers that beat simple baselines often still retain Kronos-like risk machinery (turnover penalties, Sharpe/vol objectives, long-only constraints)—so the fork’s **portfolio overlay** is less contested than its **frozen signal blend**.

### Gaps
- No QuantPaper paper was found that evaluates a **frozen 50/50 TS-FM + 12-1 momentum** blend specifically against AlphaCrafter-style agents on the same universe/costs.
- Live trading evidence for AlphaCrafter exists on QuantPaper/arXiv summaries, but independent replication is not available in this pass.
- SBD’s finance results are pre-registered, not yet reported.

---

## Which papers support frozen/simple classical+ML hybrids?

### Takeaway
Support for “classical factor + ML score, constrained long-only book” is stronger than support for a literally **frozen 50/50** weight: several papers endorse hybrid classical+ML / classical+LLM overlays and constrained MVO-style construction, while others show adaptive (IC/regime/LLM) weighting beats static baselines—so the fork’s hybrid **form** is supported more than its **frozen weights** and **4-week non-adaptive** policy.

### Cited Findings

**SUPPORT (hybrid classical + ML / constrained portfolio)**

- **Comparative Evaluation… (Ozechi et al., 4/27/2026)** — [QuantPaper](https://quantpaper.com/paper/9ddd6efc-16c1-4586-b79b-d6c6bb58641d): MVO with calibrated inputs beat standalone DRL on return/Sharpe; hybrids helped risk. **SUPPORT** classical+ML over pure RL allocator.
- **Deep Learning for Portfolio Optimization** — Zihao Zhang, Stefan Zohren, Stephen Roberts — 5/27/2020 — [QuantPaper](https://www.quantpaper.com/paper/31cb7ab5-77b5-44a7-8276-223dd17c452f): end-to-end Sharpe maximization with **volatility scaling**; ETF universe. **MIXED** — supports vol targeting (fork overlay) but end-to-end learned weights **CHALLENGE** frozen 50/50 score blend.
- **ACT: Anti-Crosstalk Learning for Cross-Sectional Stock Ranking…** — Juntao Li, Liang Zhang — 4/22/2026 — [QuantPaper](https://www.quantpaper.com/paper/0e5555b2-b642-4b9b-8ab1-e20678ca94d9). Temporal disentanglement (trend/fluctuation/shock) + structural purification for cross-sectional ranking; CSI300 IC 0.0692 / RankIC 0.0786; CSI500 portfolio AR 0.4579, IR 2.59, Sharpe 2.67 vs 16 baselines. **SUPPORT** deep cross-sectional ranking as a first-stage score (analogous to Kronos Score) feeding portfolio construction—not multi-agent trading. Does **not** require RL allocator.
- **LLM-enhanced momentum (Anic, Barbon, Seiz, Zarattini, 10/30/2025)** — [QuantPaper](https://quantpaper.com/paper/6b3629ad-d011-463b-8444-aa1dd2f2cf53). Classical **12-1 momentum** long-only S&P 500 + LLM news scores for selection/weight tilt; OOS Sharpe 1.06 vs 0.79 baseline; **optimal monthly rebalance**, concentrated book, transaction-cost robust at 2 bps. **SUPPORT** classical momentum backbone and monthly (not daily) cadence; **CHALLENGE** rejecting news/LLM (FinBERT-class) overlays and pure frozen 50/50 without adaptive tilt.
- **Exploring the Synergy of Quantitative Factors and Newsflow Representations…** — Tian Guo, Emmanuel Hauptmann — 10/17/2025 — [QuantPaper](https://quantpaper.com/paper/23df22d5-5fa5-433a-8147-c1d702439477). Factors (value/momentum/quality) + fine-tuned LLM news embeddings beat either alone (reported Sharpe 1.8 vs 1.2 factors-only / 1.4 news-only). **SUPPORT** classical+ML hybrid form; **CHALLENGE** FinBERT/news rejection.
- **Sentiment trading with large language models** — Kemal Kirtac, Guido Germano — 12/26/2024 — [QuantPaper](https://www.quantpaper.com/paper/b1350848-bcb5-4a7a-b3c0-0cbfedf4aa1f). OPT/BERT/FinBERT long-short news strategies; FinBERT Sharpe 2.07 vs OPT 3.05. **CHALLENGE** FinBERT rejection if one trusts long-short daily news alpha; **weak SUPPORT** for production long-only 4-week books (different horizon/style).
- **QuantCode-Bench (4/16/2026)** — [QuantPaper](https://www.quantpaper.com/paper/89944498-a0ec-4f5c-bdb3-4904928843c9): **SUPPORT** not relying on LLM algorithmic-trading codegen.
- **LLM hedge-fund review (Zhang & Zhang, 4/10/2026)** — [QuantPaper](https://quantpaper.com/paper/dd9d7cad-46e6-44de-b161-d9c9c69e9f96): **SUPPORT** skepticism of sentiment-in-production and multi-agent LLM P&L claims; favors risk-adjusted metrics and non-LLM baselines.

**Papers that specifically pressure frozen / non-adaptive weights**

- AlphaCrafter Screener + alpha-decay analysis: dynamic factor curation needed to maintain IC — [QuantPaper](https://www.quantpaper.com/paper/de915b3e-87fd-4c5b-99a8-177b20c2b88c) | [arXiv](https://arxiv.org/abs/2605.05580). **CHALLENGE** frozen 50/50 forever.
- MM-DREX: dynamic routing >> static/uniform — [QuantPaper](https://quantpaper.com/paper/88861867-1fab-4df0-bfa7-41b660806986). **CHALLENGE** frozen blend.
- TIPS (Transformer with Inductive Prior Synthesis) — Yu-Chen Den et al. — 3/17/2026 — [QuantPaper](https://quantpaper.com/paper/4d07d6fa-d55a-4c7b-9d2b-3685a5725040): different regimes favor different inductive biases; naive merge incurs a “merging penalty”; distilled student adapts bias by regime. **CHALLENGE** one static blend across regimes; **SUPPORT** single-model inference efficiency vs large ensembles.

### Inferences
- Best literature alignment for the fork: **(A)** deep/cross-sectional Score for ranking + **(B)** classical momentum as co-signal + **(C)** long-only constrained portfolio with vol/turnover controls + **(D)** monthly-ish rebalance.
- Weakest literature alignment: **literally frozen 50/50** and categorical rejection of any adaptive/news overlay—many hybrids that “work” adapt slowly (monthly) rather than daily IC chasing.
- Rejecting **daily rebalance** is relatively well supported (LLM-momentum optimal monthly; turnover constraints ubiquitous).

### Gaps
- No paper reports an ablation of **fixed vs IC-adaptive** weights specifically for a Kronos-like path-return/path-std score + 12-1 momentum.
- Limited QuantPaper coverage of pure “do nothing adaptive; freeze weights” as a positive result (most papers sell adaptation).

---

## Papers on in-context learning under regime change — implications for the failed macro controller?

### Takeaway
“In-Context Learning Under Regime Change” implies regime adaptation helps **when change-point side information is encoded into the model’s context** (e.g., positional encoding)—not when an external macro controller poorly estimates regimes and hard-switches factors. That frames the failed macro controller as a **side-information / detection quality** problem rather than proof that regime awareness is worthless, and is **MIXED** for the fork’s rejection of macro switching.

### Cited Findings

- **In-Context Learning Under Regime Change** — Carson Dudley, Yutong Bi, Xiaofeng Liu, Samet Oymak — 4/18/2026 — [QuantPaper](https://www.quantpaper.com/paper/6b481c82-6c50-4841-9bea-52b6f4143d54). Formalizes in-context change-point detection; transformers can approximate Bayesian model-averaged predictors for piecewise-linear tasks; required attention complexity scales with uncertainty about the change point; synthetic transformers match oracle LS / BMA; encoding change-point info via positional encoding improves pretrained foundation models **without retraining**; ~25% MAE cut in disease forecasting; linear PE helps financial **volatility** forecasting around FOMC. **Verdict: MIXED** — **CHALLENGES** “ignore regimes entirely” if good change-point features exist; **SUPPORTS** rejecting a brittle external macro switcher if that switcher supplies **noisy/wrong** regime labels (theory: worse side info → harder/more capacity-hungry adaptation). Also more about forecasting/vol than cross-sectional equity factor rotation.
- **AlphaCrafter Screener** — [QuantPaper](https://www.quantpaper.com/paper/de915b3e-87fd-4c5b-99a8-177b20c2b88c): regime-conditioned ensembles improve live risk-adjusted returns vs static baselines. **CHALLENGE** failed-controller → never-try-again.
- **TIPS** — [QuantPaper](https://quantpaper.com/paper/4d07d6fa-d55a-4c7b-9d2b-3685a5725040): regimes favor different inductive biases; distillation avoids merging penalty. **CHALLENGE** single frozen blend; suggests softer adaptation than hard macro switches.
- **DoubleAdapt** (distribution-shift meta-learners for stock trends) — Lifan Zhao, Shuming Kong, Yanyan Shen — 6/16/2023 — [QuantPaper](https://quantpaper.com/paper/646d337d-e01f-42ba-b1c0-8d4187aa26f8). Bi-level data/model adapters for incremental stock forecasting; strong IC/RankIC/excess return on CSI 300/500 vs rolling retrain. **CHALLENGE** totally static models under shift; method is meta-adaptation, not macro factor switching.
- **MM-DREX** — [QuantPaper](https://quantpaper.com/paper/88861867-1fab-4df0-bfa7-41b660806986): router trained to classify uptrend/downtrend/consolidation then RL-optimize experts. **CHALLENGE** abandoning regime routing after one failed controller design.
- **LLM hedge-fund review** — [QuantPaper](https://quantpaper.com/paper/dd9d7cad-46e6-44de-b161-d9c9c69e9f96): markets alternate random-walk vs predictable regimes; advocates regime-switch detection; sentiment signs flip by regime. **MIXED** — supports detecting regimes, supports caution on sentiment controllers.
- **MetaRL GBWM** — [QuantPaper](https://www.quantpaper.com/paper/69f20ac8-17cd-47da-bfd2-04cd4bf01049): claims robustness to capital-market regime changes without retraining. **MIXED** for equity alpha controllers (different problem).

### Inferences
- Implication for failed macro controller: literature does **not** say “static blend always wins”; it says **adaptation needs high-quality change-point/regime features inside the predictor (or a well-validated Screener)**. A failed hand-crafted macro switch is consistent with “bad side information hurts,” which the Dudley et al. complexity results foreshadow.
- Safer middle path suggested by papers (not currently in production fork): soft in-context / distilled regime adaptation or slow ensemble curation—not daily hard switches or FinBERT macro overlays.
- Kronos as a frozen foundation-model Score already does some distributional averaging via pretraining; ICL-under-regime-change suggests **explicit PE / change-point tokens** could help path forecasts around known events (FOMC)—orthogonal to factor-level macro switching.

### Gaps
- No paper evaluates the Kronos fork’s specific failed macro controller design.
- Dudley et al. real-world finance experiment is **volatility around FOMC**, not cross-sectional long-only equity factor rotation.
- Unclear whether Kronos tokenization already provides enough non-stationary capacity that external regime tags add little IC.

---

## Any papers validating or critiquing candlestick / time-series deep models for equities?

### Takeaway
Candlestick/OHLCV deep and foundation models are actively validated on QuantPaper (ACT ranking, MM-DREX vision routing, price-series tokenization reviews, Kronos arXiv FM), supporting Kronos-style K-line tokenization + AR Transformers as a **signal engine**; critiques focus on metric misalignment, hyperparameter/binning sensitivity, costs, and overclaiming—not on “K-line Transformers never work.” Cross-sectional ranking papers **SUPPORT** Score-then-rank; multi-agent candlestick systems **CHALLENGE** using Kronos only as a frozen blend input without routing.

### Cited Findings

**Validating TS / candlestick / tokenization approaches (SUPPORT Kronos core)**

- **Kronos: A Foundation Model for the Language of Financial Markets** — arXiv 8/2025 — [arXiv:2508.02739](https://arxiv.org/abs/2508.02739) (primary; not a QuantPaper homepage card in this scrape). K-line (OHLCVA) tokenizer via Binary Spherical Quantization into coarse/fine subtokens; autoregressive decoder-only Transformer next-token prediction; hierarchical reconstruction. Direct architectural ancestor of the fork’s Score = mean_path_return / path_std. **Verdict: SUPPORT** Kronos modeling choice itself.
- **ACT** — [QuantPaper](https://www.quantpaper.com/paper/0e5555b2-b642-4b9b-8ab1-e20678ca94d9): strong CSI equity ranking/portfolio results from temporal component modeling of stock sequences. **SUPPORT** deep temporal models for cross-sectional equities (same job as Kronos Score).
- **ITS-Mina** — Pourya Zamanvaziri, Amirhossein Sadr, Aida Pakniyat, Dara Rahmati — 4/30/2026 — [QuantPaper](https://www.quantpaper.com/paper/4f341d86-410e-4ae3-8d2d-dcc5b7ce12ee). All-MLP multivariate TS forecasting with iterative refinement + external attention; SOTA-competitive on Traffic/Electricity/ETT benchmarks vs Transformers (Informer/Autoformer/FEDformer) and MLP baselines. Mentions financial analysis as application domain but **benchmarks are not equity portfolios**. **Verdict: MIXED / weak SUPPORT** for non-Transformer TS FMs; limited equity trading evidence.
- **TIPS** — [QuantPaper](https://quantpaper.com/paper/4d07d6fa-d55a-4c7b-9d2b-3685a5725040): Transformer students for CSI300/500, NI225, SP500 with ranking-oriented Spearman loss; strong Sharpe/annual return vs ensembles. **SUPPORT** equity TS Transformers for ranking/portfolio.
- **MM-DREX** — [QuantPaper](https://quantpaper.com/paper/88861867-1fab-4df0-bfa7-41b660806986): removing candlestick visual modality cuts returns ~22% in ablation. **SUPPORT** candlestick information content; **CHALLENGE** Kronos-only tabular K-line tokens without vision/routing (different encoding).
- **QuantAgent** — [QuantPaper](https://quantpaper.com/paper/104753e4-7ffc-4e24-9913-9c6ac23f0723): multimodal candlestick pattern agent on OHLC; directional accuracy claims (e.g. up to ~80% SPX case study). **MIXED** — validates chart patterns as inputs; agent wrapping **CHALLENGES** fork simplicity; HFT focus.

**Critiques / cautions (MIXED–SUPPORT production conservatism)**

- **LLM hedge-fund review** — [QuantPaper](https://quantpaper.com/paper/dd9d7cad-46e6-44de-b161-d9c9c69e9f96): price-series tokenization LLMs can show spectacular paper metrics (example cited: 119% annual return, Sharpe 6.5) but are **sensitive to binning design and hyperparameters**; eval horizons often too short; costs/illiquidity erase edge; MSE/accuracy ≠ trading objective. **Verdict: MIXED** — validates tokenization research direction while **SUPPORTING** the fork’s constrained, cost-aware, risk-adjusted production wrapper around Kronos Score.
- **Comparative Evaluation (Ozechi et al.)** — [QuantPaper](https://quantpaper.com/paper/9ddd6efc-16c1-4586-b79b-d6c6bb58641d): Transformers help especially in hybrids for risk; pure DL allocation not automatically best. **SUPPORT** using TS FM as signal not as sole allocator.
- **QuantCode-Bench** — [QuantPaper](https://www.quantpaper.com/paper/89944498-a0ec-4f5c-bdb3-4904928843c9): **SUPPORT** not equating LLM fluency with executable trading edge.

### Inferences
- Literature broadly **supports Kronos-as-score** (tokenize + AR TS model → cross-sectional ranking feature) more than it supports any particular downstream multi-agent/RL stack.
- Critiques bite hardest when teams ship tokenization models **without** turnover/vol/beta constraints, long enough OOS, and trading-aligned metrics—areas the fork already emphasizes.
- Vision-candlestick routers (MM-DREX) suggest residual alpha in chart structure beyond tabular OHLC tokens; that is an optional research branch, not a refutation of Kronos tabular K-lines.

### Gaps
- Kronos foundation-model paper was not found as a first-class QuantPaper homepage card in this research pass; validation here leans on arXiv primary + QuantPaper neighbors (ACT, TIPS, tokenization review).
- Few papers study **Score = mean_path_return / path_std** specifically as the aggregation of AR path samples.
- Limited critique focused narrowly on candlestick deep models failing in equities after costs at monthly horizons.

---

## Paper-level verdict card (quick reference)

| Paper | Date | Link(s) | Verdict vs frozen Kronos fork |
|---|---|---|---|
| AlphaCrafter | 2026-05-07 | [QP](https://www.quantpaper.com/paper/de915b3e-87fd-4c5b-99a8-177b20c2b88c), [arXiv](https://arxiv.org/abs/2605.05580) | **CHALLENGE** static blend, rejected regime switching, infrequent refresh |
| SNAPO | 2026-05-07 | [QP](https://www.quantpaper.com/paper/b522447c-2108-4931-89c5-c5c905adb3dc) | **MIXED** / low relevance |
| MetaRL GBWM | 2026-05-04 | [QP](https://www.quantpaper.com/paper/69f20ac8-17cd-47da-bfd2-04cd4bf01049) | **MIXED** (RL works in GBWM; not XS equity) |
| SBCA | 2026-05-02 | [QP](https://www.quantpaper.com/paper/1fb1c992-3366-4bd6-beb1-574bea4f42d2) | **CHALLENGE** FinBERT + RL rejection; **SUPPORT** turnover/risk penalties |
| Safe Bilevel Delegation | 2026-04-30 | [QP](https://quantpaper.com/paper/bb1c09aa-d6ac-42d6-8b88-3876b0bc0941) | **CHALLENGE** (aspirational multi-agent safety stack) |
| ITS-Mina | 2026-04-30 | [QP](https://www.quantpaper.com/paper/4f341d86-410e-4ae3-8d2d-dcc5b7ce12ee) | **MIXED** weak TS-FM support; non-equity benches |
| Comparative DL Portfolio | 2026-04-27 | [QP](https://quantpaper.com/paper/9ddd6efc-16c1-4586-b79b-d6c6bb58641d) | **SUPPORT** classical+ML / MVO over standalone DRL |
| Entropy-regularized RL + SV | 2026-04-24 | [QP](https://www.quantpaper.com/paper/fd79e576-d455-4426-81cb-397eee027888) | **CHALLENGE** anti-RL simplicity; **SUPPORT** constraints/vol |
| ACT ranking | 2026-04-22 | [QP](https://www.quantpaper.com/paper/0e5555b2-b642-4b9b-8ab1-e20678ca94d9) | **SUPPORT** deep XS ranking Score without multi-agent |
| ICL Under Regime Change | 2026-04-18 | [QP](https://www.quantpaper.com/paper/6b481c82-6c50-4841-9bea-52b6f4143d54) | **MIXED** for failed macro controller |
| QuantCode-Bench | 2026-04-16 | [QP](https://www.quantpaper.com/paper/89944498-a0ec-4f5c-bdb3-4904928843c9) | **SUPPORT** not using LLM trading-codegen agents |
| LLM HF review | 2026-04-10 | [QP](https://quantpaper.com/paper/dd9d7cad-46e6-44de-b161-d9c9c69e9f96) | **SUPPORT** FinBERT/multi-agent skepticism; **MIXED** regimes |
| TIPS | 2026-03-17 | [QP](https://quantpaper.com/paper/4d07d6fa-d55a-4c7b-9d2b-3685a5725040) | **CHALLENGE** frozen single bias/blend; **SUPPORT** compact TS Transformers |
| DRL vs MVO (Sood et al.) | 2026-02-19 | [QP](https://quantpaper.com/paper/7df661dd-8271-4c95-b51a-6d4bb1a15aa2) | **CHALLENGE** rejecting RL allocator |
| LLM-enhanced momentum | 2025-10-30 | [QP](https://quantpaper.com/paper/6b3629ad-d011-463b-8444-aa1dd2f2cf53) | **SUPPORT** 12-1 + monthly cadence; **CHALLENGE** news-overlay rejection |
| Factors + LLM newsflow | 2025-10-17 | [QP](https://quantpaper.com/paper/23df22d5-5fa5-433a-8147-c1d702439477) | **SUPPORT** hybrid form; **CHALLENGE** FinBERT rejection |
| MM-DREX | 2025-09-05 | [QP](https://quantpaper.com/paper/88861867-1fab-4df0-bfa7-41b660806986) | **CHALLENGE** static blend; **SUPPORT** candlestick signal value |
| QuantAgent | 2025-09-12 | [QP](https://quantpaper.com/paper/104753e4-7ffc-4e24-9913-9c6ac23f0723) | **MIXED** (OHLC/candles useful; multi-agent HFT not fork) |
| Sentiment trading LLMs | 2024-12-26 | [QP](https://www.quantpaper.com/paper/b1350848-bcb5-4a7a-b3c0-0cbfedf4aa1f) | **CHALLENGE** FinBERT rejection (daily L/S setting) |
| Kronos FM (arXiv) | 2025-08 | [arXiv](https://arxiv.org/abs/2508.02739) | **SUPPORT** tokenizer + AR K-line Transformer core |
| DL Portfolio Opt (Zhang/Zohren/Roberts) | 2020-05-27 | [QP](https://www.quantpaper.com/paper/31cb7ab5-77b5-44a7-8276-223dd17c452f) | **SUPPORT** vol scaling; **CHALLENGE** frozen weights |
| DoubleAdapt | 2023-06-16 | [QP](https://quantpaper.com/paper/646d337d-e01f-42ba-b1c0-8d4187aa26f8) | **CHALLENGE** fully static under distribution shift |

---

## Cross-cutting answers (for report writer)

1. **Complex vs simple:** QuantPaper’s newest cluster (AlphaCrafter, SBCA, MM-DREX, MetaRL, SBD) argues for multi-agent / RL / cross-modal / bilevel stacks and **CHALLENGES** the fork’s static simplicity. Comparative DL portfolio work, QuantCode-Bench, and the hedge-fund LLM review **SUPPORT** keeping complexity out of production.
2. **Frozen classical+ML hybrids:** Strongest SUPPORT is for **hybrid form** (deep XS score + classical momentum + constrained long-only + ~monthly turnover discipline). Weakest SUPPORT is for **literally frozen 50/50** and never adapting.
3. **Regime / failed macro controller:** ICL-under-regime-change + AlphaCrafter/TIPS imply regime side information can help if high quality and softly encoded; a failed hard macro switch does not license permanent regime-blindness, nor does it require resurrecting the same controller.
4. **Candlestick/TS deep models:** ACT, TIPS, Kronos arXiv, MM-DREX ablations **SUPPORT** K-line/TS deep scores for equities; critiques warn about costs, horizons, and mistaking tokenization leaderboards for deployable alpha—consistent with the fork’s constrained portfolio wrapper.
