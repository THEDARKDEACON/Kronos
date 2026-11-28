# FinBERT tone PEAD and vol forecasting vs Kronos fork findings

Fork context mapped throughout: H3 FAIL (5d FinBERT 8-K Item 2.02 rank IC −0.011); H4 FAIL (tone residual vs Kronos+mom+reversal); H8/H9 HOLD (tone → next open→close market-adj; adds beyond overnight gap); production blend disables FinBERT; tone retained for event/open research; FinSense ModernBERT + trailing IC-IR retargeting exploratory only; H5 HOLD (Kronos Pred_Std adds to HIST for 5d RV); H6 FAIL (calibrated Kronos alone loses to HIST on QLIKE).

## FinBERT / transformer NLP as cross-sectional equity alpha at weekly horizon

### Takeaway
Published FinBERT evidence is strongest for **contemporaneous / short event-window CAR association** and for **NLP classification accuracy**, not for a clean **weekly (≈5-day) post-filing cross-sectional rank IC**. That pattern **SUPPORTS** this fork’s H3 FAIL and the architecture choice to keep FinBERT out of the frozen production blend, while still treating transformer tone as a useful measurement technology for event studies.

### Cited Findings
- **SUPPORT (measurement, not weekly alpha):** Huang, Wang, and Yang (2023) FinBERT (CAR journal version) shows FinBERT outperforms Loughran–McDonald and classical ML on researcher-labeled analyst-report sentences; on 28,873 S&P 500 earnings-call transcripts (2003–2020), a 1 SD rise in FinBERT tone associates with **+0.91% three-day CAR** centered on the call, and other algorithms **underestimate** that economic magnitude by **18.1%–48.6%**. Horizon is the **[-1,+1] event window**, not a 5-day post-filing predictive IC. — [Contemporary Accounting Research / Wiley](https://onlinelibrary.wiley.com/doi/full/10.1111/1911-3846.12832)
- **SUPPORT (classifier paper; no equity alpha claim):** Araci (2019) Prosus-style FinBERT further-pretrains BERT on Reuters TRC2-financial (~46k docs) and beats prior SOTA on Financial PhraseBank / FiQA **sentiment classification**; it does **not** establish cross-sectional weekly return predictability. — [arXiv:1908.10063](https://arxiv.org/abs/1908.10063)
- **SUPPORT (short-horizon association / mixed trading evidence):** Kirtac and Germano (2024) score ~965k US news articles (2010–2023); FinBERT long–short value-weighted sentiment portfolios report Sharpe **2.07**, below OPT (**3.05**) and BERT (**2.11**), with **daily** rebalancing constructs rather than weekly post-filing IC. — [arXiv HTML](https://arxiv.org/html/2412.19245); [quantpaper.com entry](https://www.quantpaper.com/paper/b1350848-bcb5-4a7a-b3c0-0cbfedf4aa1f)
- **REJECT (some FinBERT trading backtests fail):** On Dow Jones 30 news (Jan 2020–Apr 2022), FinBERT-based sentiment trading produced **alpha −1.73%** vs buy-and-hold, while a continuous RoBERTa sentiment model produced large positive alpha; FinBERT’s three-class discretization is cited as a capacity limit. — [arXiv:2507.03350](https://arxiv.org/pdf/2507.03350v1.pdf)
- **REJECT / caution (classic dictionary ≠ tradeable weekly alpha):** Loughran and McDonald (2011) link Fin-Neg word proportions in 10-Ks to **filing-window [0,3] excess returns** (Fin-Neg t ≈ −2.6 in event regressions); their internet-appendix **trading strategy** based on negative-word quintiles is **not significant** under a four-factor model. — [Journal of Finance](https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.2010.01625.x); [Internet Appendix PDF](https://afajof.org/wp-content/uploads/files/supplements/Internet_Appendix_for_When_I.pdf)
- **REJECT for “positive tone → positive future weekly returns” at longer horizons:** Jiang, Lee, Martin, and Zhou (2019) manager-sentiment index (LM tone in 10-K/10-Q/calls) is **positively** related to **four-day [0,3] filing returns** but **negatively** predicts **1–12 month** firm and aggregate returns (in-sample monthly R² up to ~9.75%). — [JFE PDF via BYU](https://scholarsarchive.byu.edu/cgi/viewcontent.cgi?article=9398&context=facpub)
- **Mixed (post-call multi-week CAR, student thesis):** Titulaer finds FinBERT call sentiment helps explain CAR[-1,1] and CAR[2,60] vs LM, with FinBERT significant in joint models; this is **association / PEAD-window regression**, not a preregistered weekly rank-IC horse race against price factors. — [Tilburg thesis](http://arno.uvt.nl/show.cgi?fid=189544)
- **Mixed / weak recent contradictory evidence:** Ridewood-Thomas and Wang (SSRN) find **no significant linear** link between LM–FinBERT disagreement on CEO call language and **90-day** abnormal returns in a small S&P 500 financials sample. — [SSRN abstract](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7488680)

### Inferences
- Mapping to **H3 FAIL**: Literature that “supports FinBERT” mostly measures **event-window CAR correlation** (Huang et al.) or **daily news-sort Sharpe** (Kirtac–Germano), which is a different estimand from **next-5d cross-sectional rank IC after 8-K Item 2.02**. Zero/negative weekly IC does **not** contradict Huang’s 3-day CAR result.
- Mapping to **architecture (FinBERT DISABLED in frozen blend)**: Strong SUPPORT. Event-window informativeness ≠ production weekly alpha. Keeping transformer NLP for **event / open-strategy research** matches where the literature’s horizons actually work.
- FinSense ModernBERT + trailing IC-IR retargeting as **exploratory** (not frozen) is consistent with Kirtac–Germano’s finding that **model choice and scoring** matter a lot, and with Araci’s point that FinBERT is primarily a **domain LM**, not a validated weekly alpha factor.

### Gaps
- No high-quality published study was found that reports **exactly** FinBERT 8-K Item 2.02 **rank IC for next 5 trading days** in a large US cross-section comparable to this fork’s H3.
- Limited peer-reviewed evidence on whether **ModernBERT / FinSense-style** retargeting beats FinBERT at weekly equity horizons.

## Earnings tone predicting overnight vs next-day open-to-close

### Takeaway
Earnings and news tone primarily move **overnight / opening prices**; residual predictability into the **regular session (open→close)** is common when the open incompletely digests the text, which **SUPPORTS** H8/H9 HOLD. Classic call-tone papers often use **close-to-close multi-day CARs**, so they do not cleanly separate overnight vs intraday.

### Cited Findings
- **SUPPORT (overnight news → open; incomplete efficiency → daytime predictability):** Dangl and Salbrechter find overnight news sentiment moves opening prices directionally, but openings are **not fully efficient**; large prior daytime moves followed by strong overnight sentiment predict a **subsequent trading-day reversal**, independent of news polarity. — [SSRN abstract](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4307675); [IQAM summary](https://iqam-research.de/forschung/overnight-reversal-and-the-asymmetric-reaction-to-news/)
- **SUPPORT (overnight sentiment predicts open beyond prior-day activity):** Gan, Talavera, Tran, and Zhang (2024) show nontrading-period media sentiment significantly affects **next-day opening returns** after controlling prior-day return/volume/RV/VIX; most overnight-return variability is explained by sentiment in the **3 hours before the open**. — [Journal of Financial Research](https://onlinelibrary.wiley.com/doi/full/10.1111/jfir.12380)
- **SUPPORT (newspaper tone: + overnight, − intraday):** Saadon and Schreiber (2023) find newspaper tone has **positive** effects on **overnight** index returns and **negative** effects on **intraday** returns (and conditional volatility), helping explain the overnight–intraday anomaly. — [Journal of Financial Markets / RePEc](https://ideas.repec.org/a/eee/finmar/v65y2023ics1386418123000368.html)
- **SUPPORT (China overnight vs intraday disparity):** Liu, Hope, and Hu document a strong overnight reaction to earnings news and intraday trading **against** both the news and the overnight move; abnormal **overnight** announcement returns predict future returns, while abnormal **intraday** announcement returns do not. — [SSRN abstract](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4560482)
- **SUPPORT (attention / open premium then intraday reversal):** Berkman, Koch, Tuttle, and Zhang (2012) document positive overnight returns followed by **trading-day reversals**, concentrated in high-attention, hard-to-value stocks—consistent with an opening price that is “too high” relative to subsequent intraday prices. — [JFQA](https://www.cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/abs/paying-attention-overnight-returns-and-the-hidden-cost-of-buying-at-the-open/F9AAD159B512C651F09D5D52011D88E0)
- **PARTIAL REJECT / tension (after-hours price discovery efficient for large caps):** Jiang, Likitapiwat, and McInish (2012) find heightened after-hours trading on S&P 500 earnings days, with a **large share of price discovery immediately after the release** and after-hours prices showing a **high degree of informational efficiency**. — [JFQA](https://www.cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/abs/information-content-of-earnings-announcements-evidence-from-afterhours-trading/39171BF13B8D5EE4890B930F2FF4E19C)
- **Measurement warning (event day 0):** Berkman and Truong (2009) show >40% of earnings are after-hours; for those events, volume/price reaction appears on the **next trading day**, so mis-dated event windows contaminate day-0 vs drift splits. — [JAR abstract via DOI](https://doi.org/10.1111/j.1475-679x.2008.00312.x); [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=747004)
- **SUPPORT for open→close as a distinct object:** Grégoire and Martineau (2022) show after-hours earnings discovery is largely via **quote updates**, not trades; trade-price returns can **understate speed/magnitude** of reaction in illiquid overnight markets—motivating careful open/quote-based open→close designs. — [Journal of Accounting Research](https://onlinelibrary.wiley.com/doi/10.1111/1475-679X.12394)
- **Classic call-tone papers rarely split overnight vs OTC:** Huang et al. FinBERT uses **three-day CAR** around the call; Price, Doran, Peterson, and Bliss (2012) emphasize announcement and **60-day** post-call abnormal returns for linguistic tone. — [Huang FinBERT](https://onlinelibrary.wiley.com/doi/full/10.1111/1911-3846.12832); [JBF / SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1625863)

### Inferences
- **H8/H9 HOLD fits the overnight-incomplete-pricing strand** (Dangl–Salbrechter, Gan et al., Saadon–Schreiber): tone can still predict **open→close** even after conditioning on the overnight gap if the open over-/under-reacts.
- Jiang et al. (2012) **warns** that for liquid names much of the text/earnings content may already be in the **after-hours / open**, which can shrink open→close tone IC—useful as a size/liquidity heterogeneity check for H8/H9.
- Architecture decision to keep tone for **event-driven / open-strategy research** (not weekly blend) is directly supported by this overnight vs OTC split.

### Gaps
- Few peer-reviewed papers estimate **FinBERT 8-K Item 2.02 tone → market-adjusted open→close** with an overnight-gap control identical to H8/H9.
- US evidence is thinner than China on overnight–intraday **disparity specifically for earnings tone** (vs general news sentiment).

## PEAD and when textual alpha decays / is already in price by open

### Takeaway
Textual earnings alpha is strongest as an **announcement / few-day underreaction** phenomenon; PEAD-style drift can persist for weeks when tone is hard to process, but **soft news** and **manager optimism** often reverse over longer horizons. Recent news-event work finds much of the signed move is **already realized by publication-day close**, which helps explain **zero 5-day post-filing IC** alongside **non-zero next-session open→close**.

### Cited Findings
- **SUPPORT (call tone → PEAD-like drift, not immediate full pricing):** Price et al. (2012) find conference-call linguistic tone predicts abnormal returns/volume and **dominates earnings surprises over the 60 trading days** after the call; Q&A tone adds PEAD explanatory power, especially for non-dividend payers. — [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1625863); [JBF abstract](https://ideas.repec.org/a/eee/jbfina/v36y2012i4p992-1011.html)
- **SUPPORT (tone surprise → post-call drift, no reversal):** Mayew / related NBER tone-surprise work: residual managerial negativity (tone surprise after controls for recent performance and CEO FE) predicts future earnings and analyst uncertainty; portfolios show **post-conference-call drift (PCCD)** with **no general reversal**, and it can take **~three days** to incorporate high negativity vs a one-day jump for earnings surprise. — [NBER w20991 PDF](https://www.nber.org/system/files/working_papers/w20991/w20991.pdf)
- **SUPPORT (Tetlock: next-day effect then within-week reversal for media pessimism):** Tetlock (2007) WSJ “Abreast of the Market” pessimism: 1 SD ↑ pessimism → **−8.1 bp next-day Dow** returns, with **~6.8 bp reversal over lags 2–5**; sum of five lags ≈ 0—consistent with temporary sentiment pressure, **not** multi-week fundamental PEAD. — [JF PDF](https://www.columbia.edu/~pt2238/papers/Tetlock_Media_Sentiment_JF.pdf)
- **SUPPORT (firm news: negative words → earnings & returns, fundamentals channel for some stories):** Tetlock, Saar-Tsechansky, and Macskassy (2008) show fraction of negative words in firm-specific news forecasts firm earnings and stock returns; effects concentrate in **fundamentals-focused** stories. — [JF PDF](https://www.columbia.edu/~pt2238/papers/TSM_More_Than_Words_JF_05_07.pdf)
- **SUPPORT (much of news already priced by publication day):** “Buy the Rumor, Sell the News” (2026 preprint) on 4.57M articles / ~3k US stocks finds pooled signed news move by **publication-day close is ~2.8×** the day-+20 cumulative; **quantified fundamentals** (earnings, dividends, guidance, analyst actions) keep drifting, while **soft story news** gives back. — [arXiv:2608.14014](https://arxiv.org/abs/2608.14014)
- **SUPPORT (tonal inconsistency recovers a PEAD-like drift):** AEA 2026 program paper “Mixed Messages” finds tonally inconsistent earnings-call vs press-release messaging produces muted immediate reaction then **downward drift over ~40 days**, while consistent tone shows **reversal**—recovering narrative PEAD where SUE PEAD has weakened. — [AEA program paper](https://www.aeaweb.org/conference/2026/program/paper/Yn82Dh6i)
- **SUPPORT (LM concurrent positive, longer-horizon negative):** Jiang et al. (2019) again: positive concurrent [0,3] association of manager sentiment with returns, then **negative** 1–12 month predictability—mispricing / extrapolation rather than slow PEAD in the tone direction. — [JFE PDF](https://scholarsarchive.byu.edu/cgi/viewcontent.cgi?article=9398&context=facpub)
- **SUPPORT (why 5d IC can be ~0 while open→close works):** If after-hours/open absorbs most of the signed 8-K/call content (Jiang et al. 2012; rumor/news preprint), then **close-to-close days +1…+5** average near zero while **first regular session open→close** still reflects incomplete overnight adjustment (Dangl–Salbrechter; Saadon–Schreiber).

### Inferences
- **H3 FAIL vs H8/H9 HOLD is coherent in the literature:** weekly post-filing close-to-close IC is the wrong place to look once overnight discovery is strong; the residual alpha, if any, lives in **same-session / open strategies**.
- PEAD from **tone** (Price; Mayew tone surprise) is more about **multi-week underreaction to hard-to-digest language** than about a reliable **5-day rank IC** after EDGAR filing.
- Disabling FinBERT in the **weekly production blend** while keeping it for **event/open research** matches this decay timeline.

### Gaps
- Direct evidence on **8-K Item 2.02** (earnings results) tone decay vs **earnings-call** tone decay is thinner; most classic PEAD-tone papers use calls or press releases, not Item 2.02 alone.
- Unclear how much **EDGAR filing latency vs call webcast timing** changes the overnight vs OTC split in modern samples with extended-hours trading.

## Combining NLP with price-based factors (redundancy)

### Takeaway
Earnings-call / filing tone is **positively correlated with momentum, revisions, and surprises**, so raw tone often looks like a price-factor cousin; several practitioner and academic residualizations still find **incremental** return association—but **residualizing against a strong price model (Kronos+mom+reversal)** can erase the signal, which **SUPPORTS** H4 FAIL as a plausible outcome rather than a contradiction of “tone is informative.”

### Cited Findings
- **SUPPORT (tone correlated with momentum / revisions but still incremental in FM regressions):** S&P Global Quantamental (2018) finds earnings-call positivity long–short ~**4.14%** annualized; positivity tilts to **price momentum, analyst revision, and earnings surprise**; after Fama–MacBeth controls for eight common factors, excess returns remain **~1.65%–3.64%** annualized. — [S&P Global PDF](https://www.spglobal.com/content/dam/spglobal/mi/en/documents/general/MI-Research-QR-NLP-Part-II-180912-New.pdf)
- **SUPPORT (global tone factor correlated with momentum yet implementable):** Invesco research on global earnings-call tone reports long–short tone portfolios with favorable risk/return and notes the signal is **correlated with momentum** but still argued as additive in a global book. — [Invesco insight](https://www.invesco.com/au/en/insights/australian-equities/earnings-conference-call-tone-and-stock-returns.html)
- **SUPPORT (tone residualization is the right object):** Mayew-style **tone surprise** (residual after regressing negativity on recent economic performance + CEO FE) is what predicts future earnings and returns—raw tone without residualization confounds fundamentals already in prices. — [NBER w20991](https://www.nber.org/system/files/working_papers/w20991/w20991.pdf)
- **SUPPORT (context-rich answer residuals predict 1-day returns):** “When Answers Surprise” (2025 holdout) residualizes answer tone on progressively richer pre-answer context; 1 SD full-context LM answer residual associates with **+61.5 bp** one-day market-adjusted return; LLM scorers (Gemini/DeepSeek) also show positive coefficients across horizons. — [ACM / DOI](https://doi.org/10.1145/3858063.3858890)
- **SUPPORT (Price et al.: tone incremental to earnings surprise):** Call tone remains significant and can **dominate SUE** over 60 days—i.e., not fully redundant to the quantitative surprise alone. — [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1625863)
- **REJECT / caution for “always incremental to price factors”:** If tone’s edge is largely **momentum / short-horizon reversal / overnight gap** proxying, then residualizing against **Kronos + momentum + reversal** (this fork’s H4) can drive IC to zero even when event-window CAR associations exist (Huang et al.).
- **Mixed (classifier disagreement as ambiguity):** Ridewood-Thomas and Wang find LM–FinBERT disagreement is **not** a robust linear predictor of 90-day abnormal returns. — [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7488680)

### Inferences
- **H4 FAIL SUPPORTS** the interpretation that FinBERT 8-K tone’s apparent signal is **largely redundant** with price-path information already captured by Kronos, momentum, and reversal—consistent with S&P’s documented **positive tilts** to momentum/revisions.
- Literature that claims “incremental NLP alpha” usually residualizes against **accounting / SUE / static factor** sets, **not** against a modern generative **price predictor + short-horizon factors**. H4 is a stricter redundancy test than Price et al. or S&P Global.
- Keeping tone **out of the frozen blend** but available for **event research** is aligned with: tone may add in **event time** after residualizing vs hard info, yet fail as a **cross-sectional weekly residual** vs price models.

### Gaps
- No published paper was found that residualizes FinBERT 8-K tone specifically against a **transformer/path model of prices** comparable to Kronos.
- Open question whether **orthogonalizing tone to overnight gap + mom + reversal** would resurrect H8/H9-style OTC predictability inside a weekly book (likely not, given H3).

## Realized volatility forecasting: model-based vs historical; QLIKE; generative predictive std

### Takeaway
QLIKE is the right horse-race loss when the target is noisy RV; **simple historical / HAR-style realized-vol benchmarks are extremely hard to beat**, which **SUPPORTS H6 FAIL**. Predictive distribution / std from richer models can still add **incremental information in multivariate or auxiliary regressions**, which **SUPPORTS H5 HOLD** without requiring Kronos alone to win a univariate QLIKE race.

### Cited Findings
- **SUPPORT (QLIKE is a robust ranking loss):** Patton (2011) shows many popular vol-forecast losses give **incorrect rankings** when the proxy (squared return, range, RV) is noisy; **MSE and QLIKE** are in the robust class; QLIKE depends on the standardized forecast error and is less dominated by extreme high-vol days than MSE. — [Patton JoE PDF](https://public.econ.duke.edu/~ap172/Patton_vol_proxies_JoE_2011.pdf)
- **SUPPORT (Hansen–Lunde: sophisticated ARCH often fails to beat GARCH(1,1)):** Comparing 330 ARCH-type models OOS, **no evidence** more sophisticated models beat GARCH(1,1) on DM/$ FX under SPA; on IBM with realized variance, GARCH(1,1) **is beaten** by **leverage-capable** models—results are asset- and metric-dependent, using MSE/QLIKE and related losses. — [Hansen & Lunde 2005 PDF](https://www.bauer.uh.edu/rsusmel/phd/hansenlunde_garch.pdf); [JAE](https://onlinelibrary.wiley.com/doi/full/10.1002/jae.800)
- **SUPPORT (realized / HAR often beat GARCH; horizon matters):** Kourtis, Markellos, and Symeonidis (2016) across 13 equity indices: at the **daily** horizon, **HAR** (heterogeneous autoregressive RV) is most accurate; a risk-premium-corrected **implied-vol** model wins at **monthly**; widely used **GARCH models are inferior in almost all cases**. — [Journal of Futures Markets](https://onlinelibrary.wiley.com/doi/10.1002/fut.21792)
- **SUPPORT (multi-period: direct RV forecasts dominate iterated RV on QLIKE):** Ghysels / related Annual Review synthesis: using Patton-consistent **QLIKE**, among RV approaches **direct multiperiod RV (RV-D)** is most precise OOS (e.g., lowest QLIKE in ~77% of assets at 22-day horizon), while for GARCH **iterated** often beats direct. — [Annual Review DOI page](https://doi.org/10.1146/annurev-financial-110217-022808)
- **SUPPORT (H6: historical / HAR-like benchmarks winning QLIKE is normal):** The above horse races repeatedly find that **rich parametric or ML models lose to simple realized-history benchmarks** at short/medium horizons under QLIKE—directly analogous to calibrated Kronos alone losing to HIST.
- **SUPPORT (H5: predictive std / distributional forecasts can add information even when point models lose):** Deep estimation for rough path-dependent vol outputs conditional **mean and Std** of future vol and evaluates calibration of implied lognormal predictive distributions vs realized vol. — [HAL: Deep Estimation for Volatility Forecasting](https://hal.science/hal-04751392)
- **SUPPORT (generative / distributional models help RV distributions, not always point CRPS vs HAR):** A 2026 comparison of Gaussian, Student-t, normalizing flow, quantile regression, cGAN, and diffusion for HF returns/vol finds **cGAN best vol CRPS** among OFI-conditioned models (+4.1% vs Gaussian), but a **HAR-style benchmark with longer return histories achieves stronger volatility CRPS and point accuracy**—echoing H5 vs H6 tension. — [ACM abstract](https://doi.org/10.1145/3858063.3858895)
- **SUPPORT (neural transforms for skewed RV):** Co-training a normalizing-flow transform with an RV predictor significantly outperforms analytical or naïve NN transforms on 100 stocks. — [arXiv:2310.14536](https://arxiv.org/abs/2310.14536)
- **SUPPORT (global DeepAR-style distributional RV competitive with asset-specific HAR):** Bao and Morimoto (SSRN) quantile-DeepAR for asset-specific log RV distributions performs **comparably to or slightly better than** competitive HAR-type benchmarks on CRPS; volatility-state loss weighting does **not** necessarily improve overall CRPS. — [SSRN abstract](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7590090)
- **SUPPORT (combinations of RV estimators):** Patton and Sheppard emphasize MSE/QLIKE for combining and ranking realized measures; combining imperfect estimators can dominate any single proxy. — [Patton–Sheppard IJF PDF](https://public.econ.duke.edu/~ap172/Patton_Sheppard_IJF_2009.pdf)

### Inferences
- **H6 FAIL is literature-consistent:** Univariate QLIKE races favor **historical / HAR / realized** baselines; losing with a calibrated generative mean/variance forecast alone is the default outcome, not an indictment of the model class.
- **H5 HOLD is also literature-consistent:** Generative **Pred_Std** can still be **incrementally informative** when combined with HIST (auxiliary regression / encompassing), similar to distributional ML papers where generative uncertainty helps even when HAR wins pure point CRPS.
- Architecture implication: treat Kronos Pred_Std as a **satellite vol feature** blended with HIST, not as a standalone QLIKE champion—mirrors FinBERT’s “research satellite, not frozen blend” treatment.

### Gaps
- Sparse peer-reviewed work specifically evaluating **pathwise predictive std from generative equity price models** (Kronos-like) against HIST on **5-day RV** under QLIKE + encompassing tests.
- Limited evidence on whether Pred_Std’s incremental R² for 5d RV survives **transaction-cost / risk-management** utility tests beyond statistical QLIKE/MSE.

## Cross-cutting map: literature verdicts vs fork decisions

| Fork result / choice | Literature verdict | Dominant mechanism |
|---|---|---|
| H3 FAIL (5d rank IC ≤ 0) | **SUPPORT** | Event-window CAR ≠ weekly IC; news often priced by open/pub day; longer-horizon manager tone can flip sign |
| H4 FAIL (tone residual vs price factors) | **SUPPORT** | Tone tilts to mom/revisions; residualizing vs strong price model removes redundancy |
| H8/H9 HOLD (OTC; adds beyond gap) | **SUPPORT** (with liquidity caveats) | Incomplete overnight digestion; overnight–intraday disparity |
| FinBERT off in production blend | **SUPPORT** | Weekly alpha weak/unstable; FinBERT papers are measurement/event CAR papers |
| Tone kept for event/open research | **SUPPORT** | Overnight/OTC and call-tone PEAD literatures |
| FinSense/ModernBERT exploratory only | **SUPPORT** | Model choice matters; not yet a frozen weekly factor |
| H5 HOLD (Pred_Std ⊃ HIST) | **SUPPORT** | Distributional / std forecasts can encompass even when point models lose |
| H6 FAIL (Kronos alone < HIST QLIKE) | **SUPPORT** | Patton/Hansen/HAR horse races: historical RV benchmarks are tough to beat |
