# Factor Timing, Momentum Crashes, VIX Conditioning, and Static Blends vs Kronos Architecture

**Fork context (evaluated against literature):** Hypothesis that observable macro state (VIX, SPY drawdown, yield curve, credit spreads) can predict which cross-sectional factor works next week well enough to beat a static blend → **FAILED**. H1 (Kronos−momentum IC spread rises with VIX) → **FAIL**. H2 (momentum IC falls with VIX) → **FAIL** in weekly cross-section. Decision: freeze static 50/50 percentile-rank blend of Kronos Score + 12-1 momentum; no macro controller; 4-week target refresh (daily rebalance fails net of 5bps). Known: Kronos↔momentum IC corr ≈ −0.53; trailing-IC switching fails; IC has little autocorrelation.

**SUPPORT / REJECT legend (relative to fork findings & decisions):**
- **SUPPORTS fork** = literature agrees timing/VIX-IC links fail, or that static equal blends / lower-frequency refresh are preferred.
- **REJECTS fork / challenges** = literature finds successful timing, VIX/vol predicts weak momentum, or dynamic schemes beat static blends — often at different horizons/universes (noted explicitly).

---

## Does literature support that VIX predicts momentum underperformance (and at what horizon/universe)?

### Takeaway
Monthly WML crash literature strongly links **panic states** (prior market declines + high ex ante volatility + contemporaneous market rebound) to severe momentum losses, but that evidence is about **multi-month long-short portfolio returns**, not weekly cross-sectional IC conditioned on VIX alone — so Kronos H2 FAIL at weekly CS IC does **not** cleanly contradict Daniel–Moskowitz / Barroso–Santa-Clara.

### Cited Findings
- Momentum crashes are partly forecastable: they occur in panic states following market declines when market volatility is high, and are contemporaneous with market rebounds; an implementable dynamic strategy based on forecasts of momentum’s mean and variance approximately **doubles** alpha and Sharpe vs static WML — [Daniel & Moskowitz, “Momentum Crashes,” *Journal of Financial Economics* 122 (2016) 221–247](https://kentdaniel.net/papers/published/jfe_16.pdf); [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0304405X16301490); [NBER WP 20439](https://www.nber.org/papers/w20439).
- Crashes are **not** Poisson jumps over minutes/days: they take place slowly over **multiple months**; e.g., July–Aug 1932 and Mar–May 2009 clusters — [Daniel & Moskowitz 2016 PDF](https://kentdaniel.net/papers/published/jfe_16.pdf).
- Following major market declines, loser-decile betas can rise above ~3 and winner betas fall below ~0.5; when the market rebounds quickly, WML crashes via conditionally large **negative beta** — [Daniel & Moskowitz 2016](https://kentdaniel.net/papers/published/jfe_16.pdf).
- Related earlier evidence: momentum premium falls after negative three-year market returns ([Cooper, Gutierrez & Hameed 2004](https://kentdaniel.net/papers/published/jfe_16.pdf) cited therein) and is low when market volatility is high ([Stivers & Sun 2010](https://kentdaniel.net/papers/published/jfe_16.pdf) cited therein).
- Barroso & Santa-Clara: momentum risk is highly variable and predictable (realized-variance AR(1) **OOS R² ≈ 57.8%**); scaling WML to ~12% target vol nearly doubles Sharpe (**0.53 → 0.97**), cuts excess kurtosis (**18.24 → 2.68**) and improves skew (**−2.47 → −0.42**) — [“Momentum Has Its Moments,” *JFE* 116 (2015) 111–120](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2041429); [PDF](https://thetabruv.com/risorse/cta/32-barroso-momentum-has-its-moments.pdf).
- After calm (turbulent) periods, next-year momentum Sharpe averages ~**1.72** (~much lower after high prior risk) — [Barroso & Santa-Clara PDF](https://thetabruv.com/risorse/cta/32-barroso-momentum-has-its-moments.pdf).
- Moreira & Muir: scaling monthly factor exposure by inverse of prior-month realized variance produces large alphas across market, value, **momentum**, profitability, ROE, investment, BAB, and FX carry — [“Volatility-Managed Portfolios,” *Journal of Finance* 72 (2017) 1611–1644](https://amoreira2.github.io/alan-moreira.github.io/VolPortfolios_published.pdf); [NBER WP 22208](https://www.nber.org/papers/w22208); [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2659431).
- Universe/horizon in crash papers: primarily **US CRSP monthly (and daily) WML**, 12-2 formation, monthly rebalance; robustness claimed across international equities and other asset classes — [Daniel & Moskowitz 2016](https://kentdaniel.net/papers/published/jfe_16.pdf).
- Short-horizon VIX literature more often forecasts **VIX itself or VIX-futures returns**, not equity momentum IC: e.g., latent factors from short-term VIX futures predict **daily/weekly VIX-futures returns** (weekly adj. R² ≈ 1.41% for strongest factor) — [Journal of Financial Econometrics abstract](https://academic.oup.com/jfec/article/24/5/nbag027/9027850). Macro-level models struggle to predict abrupt VIX spikes — [Deng et al. working paper PDF](https://kexin-deng.github.io/data/VolatilitySpikepaper.pdf).

### Inferences
- **REJECTS fork H2 at face value / SUPPORTS classical crash story:** High-vol / post-crash rebound states predict poor **monthly WML portfolio** returns; vol-scaling of momentum exposure works in published tests.
- **SUPPORTS fork H2 FAIL under horizon/object mismatch:** Predicting next-week **cross-sectional IC** from VIX level is a different estimand than forecasting rare multi-month WML crashes or scaling leverage by realized WML variance. Daniel–Moskowitz emphasize duration over months and the **joint** condition (prior decline + high vol + rebound), not VIX-alone → weekly IC.
- **Architecture implication:** Literature supports **risk-managing momentum exposure** (scale down when *momentum’s own* vol is high) more cleanly than a **macro controller that rotates Kronos vs momentum** using VIX. Kronos freezing the static blend while *not* implementing Barroso/Moreira-style vol scaling is only partially aligned with crash literature.
- Kronos H1 (spread rises with VIX) has **little direct published analogue**; closest is that other factors (e.g., value) often do relatively better when momentum crashes, which motivates static hedges — not weekly VIX→IC-spread timing.

### Gaps
- No high-quality published result found that directly tests **VIX → next-week equity cross-sectional momentum IC** in a modern long-only / mid-cap universe matching Kronos; absence of that test limits how strongly weekly H2 FAIL “rejects” crash papers.
- Limited public evidence on whether **yield curve / credit spreads / SPY drawdown** jointly forecast weekly factor IC (most timing papers use valuations, factor momentum, or vol of the factor itself).

---

## How often do factor-timing / regime-switching strategies fail OOS vs static blends?

### Takeaway
Across AQR/JOIM and Wharton practitioner-academic work, factor timing often looks mildly promising in-sample but **adds little or is erased by costs/estimation error out of sample**, especially versus an already-diversified static multi-factor book — **SUPPORTING** Kronos’s failed macro-timing hypothesis and freeze of a static blend.

### Cited Findings
- Asness, Chandra, Ilmanen, Israel: valuation-based (“contrarian”) factor timing looks promising at first glance but is **deceptively difficult**; in a multi-style portfolio that already includes value, value-timing adds intermittent suboptimal value exposure and can **reduce diversification / fail to improve Sharpe** — [“Contrarian Factor Timing is Deceptively Difficult,” *Journal of Portfolio Management* 43(5) 2017](https://doi.org/10.3905/jpm.2017.43.5.072); [AQR interview PDF](https://www.aqr.com/-/media/AQR/Documents/Insights/Interviews/AQRPAJan18Asness-31518.pdf).
- Factor portfolios’ high turnover makes valuation timing harder than market timing: today’s constituents differ materially months later — [AQR interview PDF](https://www.aqr.com/-/media/AQR/Documents/Insights/Interviews/AQRPAJan18Asness-31518.pdf).
- Ilmanen, Israel, Lee, Moskowitz, Thapar: century of evidence across four factors × six asset classes; meaningful time variation in risk-adjusted premia appears **unrelated to macroeconomic risks**; timing strategies show **relatively modest predictability that likely fails to overcome implementation costs**. Full-model OOS information ratio ≈ **0.31** vs in-sample ≈ **0.89**; OOS timing raises static diversified Sharpe only **1.48 → 1.51** (optimal timing weight ~17%), with implied break-even cost ≈ **1.8 bps** per dollar traded — [“How Do Factor Premia Vary Over Time? A Century of Evidence,” *Journal of Investment Management* 19(4) 2021](https://www.aqr.com/-/media/AQR/Documents/Journal-Articles/JOIM_How-Do-Factor-Premia-Vary-Over-Time.pdf?sc_lang=en).
- Same paper: factor-momentum timing weaker than valuation timing; combining many timing signals helps in-sample more than OOS — [JOIM PDF](https://www.aqr.com/-/media/AQR/Documents/Journal-Articles/JOIM_How-Do-Factor-Premia-Vary-Over-Time.pdf?sc_lang=en).
- Bender, Sun, Thomas, Zdorovtsov: historical linkages between factors and Sentiment/Valuation/Trend/Economic/Financial predictors exist, but **horizon is critical**; pitfalls include **time-varying causal links**, hindsight cherry-picking, and data revisions. Example: credit-spread widening preceded good Value in 2000–01 but bad Value in 2008–09 (beta composition differed). Predictors significant 1970–90 often fail 1990–2010 — [“The Promises and Pitfalls of Factor Timing,” Jacobs Levy Center / Wharton, Apr 2017 PDF](https://jacobslevycenter.wharton.upenn.edu/wp-content/uploads/2017/08/The-Promises-and-Pitfalls-of-Factor-Timing-1.pdf).
- Arnott, Beck, Kalesnik (Research Affiliates): active timing of smart-beta/factor tilts can look good over discovery periods but is weaker after discovery / OOS; trend-chasing among smart-beta strategies can **cost ~30 bps** vs sticking with the average strategy — [“Timing ‘Smart Beta’ Strategies? Of Course!” SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3040956); [RAFI PDF](https://www.rafi.com/content/dam/ra/publications/pdf/541-timing-smart-beta.pdf).
- **Counter-evidence (dynamic *within-factor* risk management succeeds):** Daniel–Moskowitz dynamic momentum and Barroso/Moreira vol-scaling **do** beat static WML on Sharpe — but these are **leverage/vol timing of one factor**, not macro rotation across heterogeneous alphas — [Daniel & Moskowitz 2016](https://kentdaniel.net/papers/published/jfe_16.pdf); [Barroso & Santa-Clara](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2041429); [Moreira & Muir 2017](https://amoreira2.github.io/alan-moreira.github.io/VolPortfolios_published.pdf).
- Asness et al. find only **modest links** of value/momentum to classic macro (business cycle, consumption, default); liquidity risk matters more — [“Value and Momentum Everywhere,” *Journal of Finance* 68 (2013) 929–985](http://docs.lhpedersen.com/ValMomEverywhere.pdf); [Wiley](https://onlinelibrary.wiley.com/doi/10.1111/jofi.12021).

### Inferences
- **SUPPORTS fork (macro factor timing FAILED; freeze static blend):** Ilmanen et al. and Asness et al. are the closest large-sample OOS analogues: modest gross timing edge, costs/estimation kill it vs static diversified factors; macro variables are weak predictors of factor premia.
- **Partial REJECT of a blanket “timing never works” reading:** Volatility-managed and crash-conditioned *momentum* strategies repeatedly work in academic samples — so the literature rejects **macro rotation of which signal to use**, more than it rejects **risk scaling of momentum**.
- **Horizon caveat:** Published timing tests are usually **monthly/quarterly factor returns**, not next-week IC. Kronos’s weekly failure is consistent with (not identical to) the OOS timing skepticism.

### Gaps
- No meta-analysis found that quantifies a single “failure rate %” of regime-switching strategies OOS; evidence is paper-by-paper.
- Few studies evaluate **LLM/RL regime routers** with the same multi-decade, multi-asset rigor as Ilmanen et al. (see QuantPaper section).

---

## Evidence for combining weakly correlated alphas statically (equal weight) vs IC-adaptive weights?

### Takeaway
Negative correlation between complementary signals (classic value↔momentum ≈ **−0.53**) makes a **static 50/50 blend** a first-best diversification device in the literature; equal/naive weights often beat estimated “optimal” / IC-adaptive weights OOS because IC and covariance estimates are noisy — **strongly SUPPORTING** Kronos’s frozen 50/50 percentile-rank blend and the observation that trailing-IC switching fails.

### Cited Findings
- Asness, Moskowitz, Pedersen: value and momentum premia are pervasive; **value and momentum are negatively correlated within and across asset classes**; they explicitly study a **50/50 COMBO** \(r^{COMBO}_t = 0.5 r^{VALUE}_t + 0.5 r^{MOM}_t\); negative correlation “increases Sharpe ratios significantly”; for one reported residual construction they obtain **−0.53** correlation between value and momentum (and −0.28 in another highlighted residual series) — [“Value and Momentum Everywhere,” *JoF* 2013 PDF](http://docs.lhpedersen.com/ValMomEverywhere.pdf). **Note:** Kronos reports Kronos↔momentum IC corr ≈ **−0.53** — same magnitude as the classic value–momentum residual correlation in that paper.
- Same paper: examining value and momentum **jointly** is more informative than either alone; Japan’s “momentum failure” is mirrored by value strength — motivating static combination rather than abandoning one leg — [JoF 2013 PDF](http://docs.lhpedersen.com/ValMomEverywhere.pdf).
- DeMiguel, Garlappi, Uppal: of 14 optimized mean-variance strategies across 7 datasets, **none consistently beats naive 1/N** OOS on Sharpe, CE return, or turnover; estimation error offsets optimization gains; ~**3000 months** of data needed for 25 assets (6000 for 50) before sample MV could beat 1/N — [“Optimal Versus Naive Diversification,” *Review of Financial Studies* 22 (2009) 1915–1953](https://academic.oup.com/rfs/article-abstract/22/5/1915/1592901); [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1376199).
- Grinold–Kahn / FLAM logic: optimal blend weights \(w \propto \Sigma^{-1}\mathrm{IC}\) when moments are known; with estimated ICs, SE of a decade-long IC is order **0.2/√T** (≈ IC itself), so fitted IC weights can look better in-sample and worse OOS vs equal weights — [riskhub worked example](https://riskhub.org/blogs/combining-alpha-signals-with-risk-models); [Arithmion factor construction notes](https://arithmion.com/learn/en/depth-portfolio-construction/factor-portfolio-construction/).
- Practitioner synthesis: equal weight is the robust default; shrink IC weights toward 1/K; high pairwise correlation makes sophisticated blends fragile to correlation estimation error — [HalleyTech “Combining Weak Alphas”](https://halleytech.substack.com/p/combining-weak-alphas-math-for-quants).
- Daily IC series for common factors show **near-zero autocorrelation** at lags 1/5/21/63 (mostly inside noise band), so trailing IC does **not** predict next-period IC magnitude — [alpha research notes with IC ACF table](https://ahmernadeem.com/assets/research/04_alpha_research.html).

### Inferences
- **SUPPORTS fork static 50/50:** Asness et al. COMBO architecture is the closest academic precedent; negative corr (~−0.5) is exactly when equal static blending shines.
- **SUPPORTS fork “trailing-IC switching fails”:** Low IC autocorrelation + DeMiguel estimation-error logic imply IC-adaptive / trailing-IC switches are mostly noise trading.
- **REJECTS pure “never weight by skill” dogma only in population:** If true ICs and Σ were known and stable, IC/Σ⁻¹ weights dominate; literature says that knowledge is not available at useful horizons for live trading.

### Gaps
- Direct academic papers on **percentile-rank signal blends** (vs return-factor COMBO portfolios) are thinner; most evidence is on factor-return diversification or score-level IC math rather than rank-blend specifics.
- Limited published horse-race of **ICIR-weighted vs equal-weight** for exactly two signals with corr ≈ −0.5 at weekly horizons.

---

## Optimal rebalancing / turnover literature for equity long-only quant?

### Takeaway
Asset-allocation and quant implementation literature both warn that **too-frequent calendar rebalancing is dominated after costs**; daily rebalance is often worst, while annual or threshold/no-trade-band rules dominate — **SUPPORTING** Kronos’s finding that daily refresh fails at 5bps and that a **~4-week target refresh** is a more plausible operating point (though 4 weeks is still more frequent than classic 60/40 advice).

### Cited Findings
- Vanguard utility-based study: among calendar rules, **annual** rebalancing is optimal for typical stock/bond mixes; **daily is the most inefficient**; certainty-fee equivalent of annual vs daily ≈ **51 bps**; too frequent raises TC/taxes, too infrequent drifts from risk target — [“Rational rebalancing,” Vanguard research Oct 2022 PDF](https://www.vanguardsouthamerica.com/content/dam/intl/americas/documents/latam/en/2022/10/mx-sa-2558523-rational-rebalancing-an-analytical-approach.pdf).
- Kirby & Ostdiek (JPM): for dynamic allocation using return forecasts, monthly rebalancing wins when unit TC ≲ **~50 bps**; annual wins when costs higher; annual can still beat benchmarks at costs well above **400 bps** — [“Return Predictability and Dynamic Asset Allocation: How Often Should Investors Rebalance?” *Journal of Portfolio Management* 40(4) 2014](https://doi.org/10.3905/jpm.2014.40.4.016).
- Dimensional: for US 60/40 (1979–2019), **quarterly ≈ 2× annual turnover**; tolerance-band / composition-based rules beat calendar rules on the turnover–tracking-error frontier; rebalancing choice does **not** reliably raise expected returns — [“Finding Your Balance,” Dimensional](https://www.dimensional.com/us-en/insights/finding-your-balance-tradeoffs-and-decisions-in-portfolio-rebalancing).
- NBIM: calendar and threshold rebalancing beat a drifting mix; monthly calendar induces high turnover vs annual; no-trade bands cut TC ~**60%** vs continuous rebalancing in their calibration (~4 bps/year TC at ~6% band) — [“Empirical Analysis of Rebalancing Strategies,” NBIM Discussion Note 3-2012](https://www.nbim.no/globalassets/documents/dicussion-paper/2012/discussionnote_3-12-final.pdf); [“No-Trade Band Rebalancing Rules” NBIM PDF](https://www.nbim.no/contentassets/8cb41f89dce345f5a6a295238f7872fb/no-trade-band-rebalancing-rules-expected-returns-and-transaction-costs.pdf).
- Ilmanen et al. timing break-even (~**1.8 bps**/\$ traded) shows even tiny costs erase modest dynamic edges — [JOIM 2021 PDF](https://www.aqr.com/-/media/AQR/Documents/Journal-Articles/JOIM_How-Do-Factor-Premia-Vary-Over-Time.pdf?sc_lang=en).
- QuantPaper BlindTrade ablation: RL cost-aware execution cuts turnover from **~139%/day to ~1.7%/day**, described as essential for profitability — [BlindTrade on QuantPaper](https://quantpaper.com/paper/ba5a7fbd-f5fe-464b-a9dd-4ff3fb316ce7).

### Inferences
- **SUPPORTS fork “daily fails at 5bps; prefer slower refresh”:** At 5bps round-trip, literature’s cost frontier strongly favors lower turnover; Vanguard explicitly ranks daily worst among calendar rules.
- **4-week refresh is a compromise**, not the textbook optimum for strategic 60/40 (often annual/bands). For **signal-driven long-only quant**, monthly-ish rebalance is common in academic factor construction (Daniel–Moskowitz/Barroso form portfolios monthly) and is more defensible than daily.
- **Partial REJECT if alpha decays very fast:** If Kronos IC half-life were days, literature on return predictability would push toward more frequent trading *gross*; net of 5bps, that only pays if gross edge clears the cost hurdle (Kirby–Ostdiek logic).

### Gaps
- Most cited rebalancing papers are **asset-class 60/40**, not single-stock long-only quant with cross-sectional rank signals; turnover math differs (many small names vs two ETFs).
- Sparse published optimization of **exactly 1-week vs 4-week vs monthly** signal refresh under 5bps for ML/alternative-data scores.

---

## Why trailing IC switching often fails — and QuantPaper.com regime / RL / portfolio papers

### Takeaway
Trailing-IC switches fail when period IC has **little autocorrelation** and estimated skill is noisy; QuantPaper.com regime/RL papers often **claim** dynamic/regime methods beat static baselines, but samples are short, methods are complex, and several results are **regime-dependent or high-turnover** — so they **challenge** Kronos’s “no controller” decision only weakly relative to multi-decade AQR evidence.

### Cited Findings — trailing IC / estimation
- Daily factor IC autocorrelations near zero across lags → trailing IC does not time factor *quality*; at best it slowly orients sign — [IC ACF diagnostics](https://ahmernadeem.com/assets/research/04_alpha_research.html).
- Overlapping-horizon IC series are serially correlated for *statistical* reasons (label overlap), which inflates naive t-stats; HAC/Newey–West needed — [ML4T HAC-IC](https://www.ml4trading.io/docs/diagnostic/methods/hac-ic/); [Journal of Asset Management on time-varying IC](https://link.springer.com/article/10.1057/s41260-022-00295-9).
- Bender et al.: predictor–factor links are **time-varying**; in-sample significant macros fail OOS — [Promises and Pitfalls PDF](https://jacobslevycenter.wharton.upenn.edu/wp-content/uploads/2017/08/The-Promises-and-Pitfalls-of-Factor-Timing-1.pdf).
- DeMiguel et al.: optimized weights lose to 1/N OOS — [RFS 2009](https://academic.oup.com/rfs/article-abstract/22/5/1915/1592901).

### Cited Findings — QuantPaper.com / related arXiv
- **BlindTrade** (Jeon & Lee; QuantPaper): anonymized multi-agent LLM scores + SemGAT + **PPO-DSR** portfolio weights with defensive/neutral/aggressive intent; 2025 YTD S&P500 Sharpe **1.40±0.22** vs SPY 0.64 / momentum 0.89; RL cuts turnover 139%/day → 1.7%/day; **extended OOS regime-dependent** (strong 2025 vol, weak 2024 bull: Sharpe 0.34 vs SPY 1.70) — [https://quantpaper.com/paper/ba5a7fbd-f5fe-464b-a9dd-4ff3fb316ce7](https://quantpaper.com/paper/ba5a7fbd-f5fe-464b-a9dd-4ff3fb316ce7).
- **AlphaCrafter** (QuantPaper): Miner/Screener/Trader agents with **regime-aware factor ensemble** selection; CSI300/S&P500 backtests and live trading claim positive risk-adjusted returns where baselines fail; ablation: removing Screener raises MDD; dynamic factor curation needed for IC stability — [https://www.quantpaper.com/paper/de915b3e-87fd-4c5b-99a8-177b20c2b88c](https://www.quantpaper.com/paper/de915b3e-87fd-4c5b-99a8-177b20c2b88c).
- **MM-DREX** (QuantPaper): VLM routes among trend/reversal/breakout/positioning experts; dynamic routing **25.75%** return vs uniform **15.94%** / best-expert **20.11%** on multimodal 2017–2025 set; crisis resilience claimed — [https://quantpaper.com/paper/88861867-1fab-4df0-bfa7-41b660806986](https://quantpaper.com/paper/88861867-1fab-4df0-bfa7-41b660806986).
- **LLM multi-agent strategy discovery** (QuantPaper): dynamic weight optimization adapting to market conditions; SSE50 Jan2023–Jan2024 cumulative return **53.17%** claimed — [https://www.quantpaper.com/paper/b6cfec3b-2dc3-4e4b-a174-dac02e719f8e](https://www.quantpaper.com/paper/b6cfec3b-2dc3-4e4b-a174-dac02e719f8e).
- **Continuous-time RL portfolio under stochastic vol** (QuantPaper): entropy-regularized constrained portfolio; theory/algorithm focus — [https://www.quantpaper.com/paper/fd79e576-d455-4426-81cb-397eee027888](https://www.quantpaper.com/paper/fd79e576-d455-4426-81cb-397eee027888).
- Related arXiv (not QuantPaper but same theme): **PPO-HRAP** blends PPO with **VIX-conditioned** regime prior on SPY; 2020–22 test return 27.6%, MDD 18.5% vs B&H 34.1%, but authors note **high turnover** and limited cross-asset robustness — [arXiv:2610.01325](https://arxiv.org/abs/2610.01325).
- **Adaptive regime-aware RL** (Transformer/LSTM PPO) claims stress robustness vs equal-weight / Sharpe-optimized baselines — [arXiv HTML 2509.14385](https://arxiv.org/html/2509.14385v1).
- **HMM + RL** allocation across SPY/TLT/GLD (2004–2025) claims RL beats rule-based HMM and passive SPY OOS — [arXiv:2605.27848](https://arxiv.org/abs/2605.27848).

### Inferences
- **SUPPORTS fork on trailing IC:** Theory + empirics on IC noise/ACF explain Kronos’s trailing-IC switch failure without needing a special Kronos pathology.
- **QuantPaper / RL papers REJECT “static always wins” in their own short samples**, often via regime routing or PPO allocation — **but** BlindTrade’s own extended OOS shows bull-market underperformance, and PPO-HRAP admits high turnover; these are closer to **market-timing / multi-expert routers** than to beating a two-signal static CS blend at weekly IC.
- Relative weight of evidence for Kronos architecture: **multi-decade factor-timing skepticism (AQR/JOIM/Wharton) + Asness 50/50 COMBO + DeMiguel 1/N + low IC ACF** outweigh recent QuantPaper RL wins for the specific decision “freeze static 50/50; no macro controller.”
- If revisiting a controller later, literature points more to **(i) Barroso/Moreira-style vol scaling of the momentum leg** or **(ii) cost-aware RL execution that *reduces* turnover**, than to VIX→which-factor weekly switching.

### Gaps
- QuantPaper entries are often preprint/workshop-style summaries without peer-reviewed venue confirmation; treat as **hypothesis-generating**, not as equal weight to *JFE*/*JoF*/*RFS*.
- Could not fully scrape QuantPaper search UX beyond individual paper URLs; additional regime/momentum papers may exist on-site beyond those linked.
- No QuantPaper result found that specifically replicates **Daniel–Moskowitz crash conditioning on weekly CS IC**.

---

## Architecture decision map (condensed SUPPORT / REJECT)

| Fork decision / finding | Literature SUPPORT | Literature REJECT / tension |
|---|---|---|
| (a) Macro/regime factor timing fails vs static blend | Asness/Ilmanen contrarian timing weak OOS; Ilmanen et al. JOIM timing IR 0.31, costs erase; Bender pitfalls; Asness VME modest macro links | Daniel/Barroso/Moreira succeed at **vol-managing momentum**; QuantPaper RL/regime routers claim wins (short samples) |
| (b) Momentum crash / VIX story | Monthly panic+vol+rebound → WML crashes (Daniel–Moskowitz); vol predicts mom risk (Barroso); vol-managed factors (Moreira–Muir) | Kronos weekly CS IC vs VIX FAIL is **not** the same test; crash duration is multi-month |
| (c) Static 50/50 vs dynamic IC blend | Asness VME 50/50 COMBO; corr ≈ −0.53 precedent; DeMiguel 1/N; equal > fitted IC weights OOS | Population-optimal \(w\propto\Sigma^{-1}\mathrm{IC}\) if moments known |
| (d) 4-week refresh; daily fails @ 5bps | Vanguard daily worst; Kirby–Ostdiek cost frontier; Dimensional/NBIM turnover evidence; Ilmanen break-even ~1.8bps | Fast-decay alphas could justify higher gross turnover if edge >> 5bps |
| (e) Trailing IC switching fails | Near-zero IC ACF; estimation error; time-varying predictors (Bender) | Slow sign-orientation / very long IC windows can still help orientation (not short-horizon timing) |
