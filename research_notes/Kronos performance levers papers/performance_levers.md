# Kronos performance levers papers

Dense notes on **concrete** performance levers for the Kronos trading fork, ranked by (a) fit to frozen architecture, (b) testability on ~2y post-2024-06 OOS, (c) evidence strength. Constrained to changes that do **not** casually rewrite `FROZEN_SPEC` (gates via pre-registration only).

**Locked production (do not casually change):** frozen 50/50 percentile ranks of Kronos-small Score + 12-1 momentum; long-only; vol target; beta band; turnover budget; ~4-week target refresh. **Already failed:** macro factor controller; FinBERT weekly blend; daily rebalance net costs; Barroso scale with 40% target inside the blend (H12). **Already held:** Pred_Std adds to HIST vol; tone at open (separate event track); Score1 next-day IC but not worth daily costs. **Calibrated WML vol-scale** helps momentum alone over 2010–2024; blend change not gated.

**Local paper cache:** `/home/gareth-joel/Downloads/Kronos/papers/quantpaper/` was empty at research time; citations use QuantPaper.com + arXiv/primary PDFs. Prior synthesis: [Kronos architecture finance literature](file:///home/gareth-joel/Downloads/Kronos/reports/Kronos%20architecture%20finance%20literature.md).

---

## Ranked lever board (executive)

| Rank | Lever | Fit (a) | 2y OOS testable (b) | Evidence (c) | Touch FROZEN_SPEC? |
|---|---|---|---|---|---|
| 1 | Calibrated WML vol-scale as **portfolio exposure / risk sleeve** (not blend reweight) | High | High (mom prices + existing vol overlays) | Strong (Barroso/Moreira; fork long-history) | No if sleeve is outside blend weights |
| 2 | Inference path ensembles (↑N samples → Score / Pred_Std) | High | High (same model, recompute Score) | Medium–strong (Kronos Fig.7) | No if Score definition unchanged |
| 3 | Pred_Std as risk input (already H5); optional soft risk overlay on holdings | High | High | Medium (H5 hold + Kronos vol task) | No |
| 4 | top_k / concentration / turnover-budget ablation at 4-week cadence | High | High | Medium (ACT TopK; Kirby/Vanguard; LLM-mom monthly) | Maybe only if gate clears |
| 5 | LLM-news tilt on **momentum candidates only**, monthly | Medium–high | Medium (needs news feed; short OOS power) | Medium (QuantPaper LLM-momentum) | No if mom sleeve only |
| 6 | Score1 as **rare overlay** (not daily rebalance) | Medium | High | Weak–medium (H11 hold, H10 fail) | No if overlay gated separately |
| 7 | Calibrated-input MVO / shrink cov **within** selected names | Medium | Medium (est. error on ~2y) | Mixed (Comparative DL vs DeMiguel 1/N) | Softens equal top-quintile; needs gate |
| 8 | ACT-style anti-crosstalk / listwise ranking **new model** | Low | Low (needs train hist; CSI ≠ US) | Medium on CSI; transfer unknown | New model track |
| 9 | DeltaLag lead–lag / SelfLag controls | Low | Low | Emerging; crypto/China panels | New model track |
| — | Macro IC switch; FinBERT weekly; daily rebalance; multi-agent RL | Reject | — | Contradicted by fork + journals / regime-fragile demos | Do not |

---

## Better use of Kronos outputs (Score, Pred_Std, Score1, path ensembles)

### Takeaway
Keep Kronos as a **cross-sectional Score engine** inside the frozen 50/50 blend; harvest more value from **path ensembles** and **Pred_Std risk**, treat Score1 as a **gated overlay**, and do not expect generic TSFM zero-shot tricks or RankIC leaderboards alone to clear costs on ~2y OOS.

### Cited Findings
- Kronos (finance-native K-line FM) reports RankIC gains of **93%** vs leading TSFM and **87%** vs best non-pre-trained baseline on price forecasting, **9%** lower MAE on volatility forecasting, and investment-simulation use of temperature/top-p/N sampling (Investment Simulation defaults **T=0.6, top_p=0.90, N=10**) — [Kronos arXiv:2508.02739](https://arxiv.org/abs/2508.02739); [HTML](https://arxiv.org/html/2508.02739).
- Kronos Figure 7: averaging more inference path samples **consistently improves IC and RankIC**; more samples reduce generation variance at inference cost — [Kronos HTML §Inference ensembles](https://arxiv.org/html/2508.02739).
- Independent post-cutoff US cross-section (182 names, 85 dates, 2024-07→2026-07): Kronos-small last-close path IC **+0.022** (NW t=1.39); mean-of-path IC **+0.018**; residual IC after mom/reversal/vol ranks **+0.013** (t=1.33); long–short nets poorly after **10 bp/side**; profit concentrated in best 5/85 dates — [GitHub Kronos issue #375](https://github.com/shiyu-coder/Kronos/issues/375).
- Re(Visiting) TSFMs: off-the-shelf Chronos/TimesFM generally poor vs CatBoost on global equities; finance-native pre-training helps long-window **gross** ranking; authors warn metrics are often **frictionless daily long–short**, not implementable net returns — [arXiv:2511.18578](https://arxiv.org/abs/2511.18578).
- ACT frames ranking as listwise / RankIC-first with temporal disentanglement (trend/fluctuation/shock) and structural purification; CSI300 RankICIR improvement up to **74.25%** vs second-best; CSI500 TopKDropout (K=50,N=5) portfolio Sharpe **~2.67** / IR **~2.59** (excess, **without cost** stated) — [QuantPaper ACT](https://www.quantpaper.com/paper/0e5555b2-b642-4b9b-8ab1-e20678ca94d9); [arXiv:2604.20204](https://arxiv.org/html/2604.20204).
- Fork pre-reg: H5 Pred_Std adds to HIST (coef +0.059, t +9.62); H6 Kronos-alone QLIKE fails; H11 Score1 next-session IC +0.0067 (t +2.11); H10 daily vs 4-week net fails — [research/PREREGISTRATION.md](file:///home/gareth-joel/Downloads/Kronos/research/PREREGISTRATION.md).

### Inferences
- **Lever A — Path ensembles (rank #2):** Change only inference `N` (and optionally temperature) used to form Score / Pred_Std; **do not** change 50/50 weights, cadence, or universe. Pre-reg sketch: *H_ens: mean weekly Rank IC of Score(N=30) − Score(N=10) > 0 on post-2024-06 weeks, one-sided; secondary gate: 4-week top-quintile net excess at 5 bps improves*. Overfit risk: low if N grid is tiny and frozen before OOS; medium if jointly tuned with temperature/top_p.
- **Lever B — Pred_Std risk (rank #3):** Keep Pred_Std as additive risk forecast (H5); optional test is **position/risk sleeve** (scale gross exposure or tighten vol target when cross-sectional Pred_Std is elevated), **not** replacing Score in the blend. Pre-reg: *H_risk: portfolio vol or drawdown improves without Rank IC loss when Pred_Std enters risk layer*. Overfit risk: medium if many Pred_Std transforms; low if one pre-specified HIST+Pred_Std rule.
- **Lever C — Score1 overlay (rank #6):** Use Score1 only for **event/sparse** tilts or staggered mini-refresh of a small sleeve, never full daily rebalance (H10). Pre-reg: *H_s1: Score1 overlay at ≤X% book, refresh ≤weekly, net excess ≥ baseline at 5–10 bps*. Overfit risk: high if overlay % and thresholds are free.
- **What NOT to change:** frozen Score definition as the Kronos leg; do not swap Score for Predicted_Return alone without a gate; do not chase generic Chronos/TimesFM replacements (ReVisiting).
- **Fit/testability:** A–C fit architecture well and are testable on ~2y OOS (same Kronos paths). Evidence strongest for ensembles + Pred_Std risk; Score1 economically weak after costs.

### Gaps
- No peer-reviewed paper evaluates **frozen 50/50 Kronos Score + 12-1** vs ACT/AlphaCrafter on matched US universe and costs.
- Issue #375 is a single underpowered external test (author notes ~166 dates needed for t=2); treat as caution, not proof Score is worthless.
- Exact Kronos-fork mapping of “Score” vs mean/last path return vs Rank of predicted close was not re-derived from source in this pass beyond PREREGISTRATION (`Score` / `Score1` / `Pred_Std` of path returns).

---

## Momentum leg improvements (no Kronos history required)

### Takeaway
The highest-evidence near-term change is **calibrated volatility scaling of the momentum risk sleeve / portfolio exposure**, not reopening the macro controller or putting FinBERT back in the weekly blend; a **monthly LLM-news tilt on momentum candidates only** is a secondary, separately gated research path.

### Cited Findings
- Barroso & Santa-Clara: momentum realized variance highly predictable (AR(1) OOS R² ≈ **57.8%**); scale WML by σ_target/σ̂_t → Sharpe **0.53 → 0.97**, crashes largely mitigated — [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2041429); [PDF](https://thetabruv.com/risorse/cta/32-barroso-momentum-has-its-moments.pdf).
- Moreira & Muir: inverse-variance scaling works across many factors including momentum — cited in prior Kronos architecture report via [Moreira–Muir JoF PDF](https://amoreira2.github.io/alan-moreira.github.io/VolPortfolios_published.pdf).
- Fork Stage 8 H12: Barroso **40% target inside blend** did not beat frozen Rank IC (ΔIC +0.0021, t +0.39); 75% of weeks hit scale cap 2.0 because WML vol ≈19% vs 40% target — [mom_vol_scale/report.md](file:///home/gareth-joel/Downloads/Kronos/state/experiments/mom_vol_scale/report.md).
- Fork calibrated long-history WML (target = pre-OOS median vol 0.142): Sharpe **0.01 → 0.27** (Barroso) / **0.37** (Moreira); OOS 612d Sharpe **0.61 → 0.85**; crash months dampened — [mom_vol_scale/long_history.md](file:///home/gareth-joel/Downloads/Kronos/state/experiments/mom_vol_scale/long_history.md).
- LLM-enhanced momentum (ChatGPT on firm news; S&P 500): OOS Sharpe **0.79 → 1.06**, vol down, MDD slightly better; robust at **2 bps**; **optimal monthly** rebalance (beats weekly); η=5 tilt; 50 names; value-weight; 1-day news lookback; true post-cutoff test Jan 2024–Mar 2025 — [QuantPaper](https://quantpaper.com/paper/6b3629ad-d011-463b-8444-aa1dd2f2cf53); [arXiv:2510.26228](https://arxiv.org/html/2510.26228).
- Classical timing skepticism (factor timing OOS weak; break-even costs ~**1.8 bps**) supports **not** returning VIX→IC controllers — summarized with Asness/Ilmanen/Bender in [architecture report](file:///home/gareth-joel/Downloads/Kronos/reports/Kronos%20architecture%20finance%20literature.md).

### Inferences
- **Lever D — Calibrated mom vol-scale as risk sleeve (rank #1):** Change **gross exposure / leverage / vol-target contribution of the momentum book** (or portfolio risk budget when WML σ̂ is high). **Do NOT** change 50/50 percentile blend weights unless a new pre-reg gate (post-calibration) clears—H12 already failed the *uncalibrated blend* version. Pre-reg sketch: *H_sleeve: calibrated Barroso/Moreira scale applied to momentum sleeve (or portfolio risk) improves Sharpe and max DD vs frozen book on post-2024-06 OOS, without requiring Rank IC of blended scores to rise; primary metric = net portfolio Sharpe / DD at existing 4-week cadence and costs*. Overfit risk: **low–medium** if target σ is fixed to pre-OOS median (as in long_history.md) and clip bounds frozen; **high** if retuning target/clip on OOS.
- **Lever E — LLM-news tilt on momentum only (rank #5):** Apply LLM scores **only to momentum candidate set** (top 1–2 deciles of 12-1), monthly, with weight tilt η; **do not** blend into Kronos Score or weekly FinBERT residual. Pre-reg: *H_llm_mom: mom+LLM sleeve Sharpe − mom sleeve Sharpe > 0 on post-2024-06 (or matched news availability window), net of stated bps; hyperparameters frozen from a pre-OOS validation or published defaults (monthly, k=1 day, η=5)*. Overfit risk: **high** if re-optimizing 512-style grids on the same ~2y OOS; medium if defaults locked from Anic et al.
- **What NOT to change:** freeze of Kronos vs momentum blend weights; weekly FinBERT production blend; VIX/macro IC switcher.
- **Fit/testability:** D fits perfectly (mom needs only prices) and is fully testable on 2y OOS + long mom history. E fits as a mom-only overlay; testable if news API exists, but statistical power on ~15 months of published OOS-style window is limited.

### Gaps
- No published result for **LLM tilt inside a Kronos+momentum hybrid**—only LLM on pure momentum.
- Whether calibrated scale should apply to **WML factor**, **long-only momentum leg**, or **whole portfolio vol target** is an implementation choice not settled by Barroso (who scale zero-investment WML).

---

## Portfolio construction (MVO vs equal top-quintile; turnover; top_k)

### Takeaway
Literature favors **keeping simple equal-ish holdings among selected names** unless means/cov are carefully calibrated; the testable levers on 2y OOS are **top_k, turnover budget, and refresh cadence**—not a jump to unconstrained MVO or DRL allocators.

### Cited Findings
- DeMiguel, Garlappi, Uppal: of 14 optimized rules across 7 datasets, **none consistently beats 1/N** OOS on Sharpe / CE / turnover; estimation error dominates; ~**3000 months** needed for sample MV to beat 1/N with 25 assets — [RFS](https://academic.oup.com/rfs/article-abstract/22/5/1915/1592901); [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1376199).
- Comparative DL portfolio study (equities/ETFs/bonds, 2015–2023): **MVO with well-calibrated inputs** delivered highest cumulative return and Sharpe; Transformer+GNN best for **lowest vol/drawdown**; **standalone DRL underperformed** — [QuantPaper](https://quantpaper.com/paper/9ddd6efc-16c1-4586-b79b-d6c6bb58641d); [arXiv PDF 2604.24486](https://arxiv.org/pdf/2604.24486).
- ACT portfolio protocol uses **TopKDropout (K=50, N=5)** long-only—performance sensitive to K/N, reported without transaction costs in Table 5.4 — [arXiv:2604.20204](https://arxiv.org/html/2604.20204).
- LLM-momentum: **monthly** beats weekly; concentration helps LLM edge but weight caps improve risk control — [arXiv:2510.26228](https://arxiv.org/html/2510.26228).
- Fork stage 5/7: at 5 bps, 4-week net excess beats weekly/daily; H10 daily fails — [PREREGISTRATION](file:///home/gareth-joel/Downloads/Kronos/research/PREREGISTRATION.md).
- Prior report cites Vanguard (daily least efficient calendar rule) and Kirby–Ostdiek cost frontiers pushing frequency down as unit costs rise — [architecture report](file:///home/gareth-joel/Downloads/Kronos/reports/Kronos%20architecture%20finance%20literature.md).

### Inferences
- **Lever F — top_k / turnover budget ablation (rank #4):** Sweep a **small pre-registered grid** of top_k (e.g. quintile vs decile vs TopKDropout-style) and turnover caps at **fixed 4-week** refresh and frozen scores. Pre-reg: *H_topk: one pre-specified alternative construction has higher net excess and Sharpe than current top-quintile equal-weight at 5 and 10 bps*. Overfit risk: **high** if large grid on 2y; keep ≤3 alternatives.
- **Lever G — Calibrated MVO within selected names (rank #7):** Use Kronos+mom ranks only for **eligibility**, then Ledoit–Wolf / shrink cov + bland means (or rank-implied means) for weights; compare to equal-weight selected set. Pre-reg: *H_mvo: calibrated long-only MVO on selected set beats equal-weight selected set on net Sharpe; if not, keep 1/N among selected*. Overfit risk: **high** on 2y with many assets (DeMiguel); mitigate with min-variance-only or strong shrink and no free mean estimation from OOS.
- **What NOT to change:** 4-week cadence as default; do not replace construction with PPO/DRL allocator based on Comparative DL / BlindTrade headlines.
- **Tension to report honestly:** Comparative DL “MVO wins” vs DeMiguel “1/N wins” — difference is **input calibration quality and universe**. For Kronos fork, default prior should remain **equal among selected** until H_mvo clears.

### Gaps
- Comparative DL PDF HTML was 404 at fetch time; QuantPaper abstract + PDF abstract used; exact numeric table (e.g. reported 461%/Sharpe 1.09 in search snippets) should be verified from PDF if used in a paper.
- No QuantPaper head-to-head of equal top-quintile vs MVO on **Kronos Score ranks**.

---

## Ranking / loss / lead-lag / anti-crosstalk (longer research track)

### Takeaway
ACT and DeltaLag motivate **new ranking architectures** (disentanglement, listwise losses, sparse lead–lag attention with SelfLag controls)—valuable research, but **not** near-term FROZEN_SPEC edits and poorly powered as sole experiments on ~2y OOS without long train windows.

### Cited Findings
- ACT: temporal-scale crosstalk (trend/fluctuation/shock entangled) + structural crosstalk (heterogeneous graphs fused); TCD + PSPE + FCI + SCI + adaptive fusion; CSI300/500 Alpha158; train 2010–2020 / val 2021–22 / test 2023–2025; large RankICIR gains; portfolio TopKDropout without costs — [QuantPaper](https://www.quantpaper.com/paper/0e5555b2-b642-4b9b-8ab1-e20678ca94d9); [arXiv:2604.20204](https://arxiv.org/html/2604.20204).
- DeltaLag: sparsified cross-attention discovers pair-specific lags; predicts lagger from leaders’ lag-aligned features; beats fixed-lag and many temporal/spatio-temporal baselines — [arXiv:2511.00390](https://arxiv.org/html/2511.00390).
- Lead–Lag or Reversal (SelfLagNet control): lag-bank attention can encode **own-history reversal**, not true cross-asset lead–lag; require paired Diebold–Mariano vs SelfLagNet before claiming lead–lag alpha — [ACM / DOI](https://doi.org/10.1145/3858063.3858886).
- Kronos itself is discrete AR + BSQ tokens; KiT-style continuous generators challenge discrete AR (noted in architecture report) — longer modeling track, not a 2y OOS patch.

### Inferences
- **Lever H — ACT-inspired (rank #8, long track):** New model replacing or sitting beside Kronos Score with listwise ranking loss + temporal disentanglement. **Do not** fold into production without multi-year walk-forward and costed TopK. Pre-reg (research): *H_act: ACT-like ranker Rank IC / net IR > Kronos Score on US OOS after costs; ablations w/o PSPE/FCI/SCI required*. Overfit risk: **very high** (many modules, CSI-trained priors).
- **Lever I — DeltaLag (rank #9, long track):** Research-only; mandate SelfLag / own-history controls. Pre-reg: *H_ll: DeltaLag skill − SelfLagNet skill > 0 (DM); portfolio net of costs*. Overfit risk: **very high** on short OOS; lead–lag often high-frequency.
- **What NOT to change now:** frozen Kronos Score computation path; do not claim “graph ranking” upgrades without US replication.

### Gaps
- No US large-cap replication of ACT or DeltaLag under Kronos fork constraints.
- Transfer of CSI Alpha158 relational graphs (industry/province) to US GICS is nontrivial.

---

## Things to avoid (negative levers)

### Takeaway
Avoid resurrecting **weekly FinBERT blend**, **daily rebalance**, **macro/VIX→factor IC controllers**, and **multi-agent / regime RL demos** whose OOS is short or regime-dependent—even when QuantPaper headlines look strong.

### Cited Findings
- Fork failures: H1/H2 macro controller; H3/H4 FinBERT weekly; H10 daily net costs; H12 uncalibrated Barroso-in-blend — [PREREGISTRATION](file:///home/gareth-joel/Downloads/Kronos/research/PREREGISTRATION.md).
- FinBERT / tone literature: event-window CAR and overnight/open effects ≠ validated **5-day residual weekly Rank IC**; news often priced by publication/open — summarized in [architecture report](file:///home/gareth-joel/Downloads/Kronos/reports/Kronos%20architecture%20finance%20literature.md) with Huang et al., Loughran–McDonald, Jiang et al.
- BlindTrade multi-agent LLM+PPO: headline 2025YTD Sharpe strong, but extended OOS **regime-dependent**—2024 bull Sharpe **0.34±0.18** vs SPY **1.70**; 2025 volatile **1.02±0.12** vs SPY **0.54**; full 2024–2025 underperforms several active benchmarks — [QuantPaper BlindTrade](https://quantpaper.com/paper/ba5a7fbd-f5fe-464b-a9dd-4ff3fb316ce7); [arXiv:2603.17692](https://arxiv.org/abs/2603.17692).
- Comparative DL: standalone DRL underperforms calibrated MVO / hybrids — [QuantPaper](https://quantpaper.com/paper/9ddd6efc-16c1-4586-b79b-d6c6bb58641d).
- Sood et al. PPO vs MVO (QuantPaper DRL comparison) reports PPO wins on sector indices in one setting — [QuantPaper](https://quantpaper.com/paper/7df661dd-8271-4c95-b51a-6d4bb1a15aa2); treat as **hypothesis-generating**, not a license to replace the frozen book given BlindTrade regime fragility and Comparative DL’s opposite ranking.
- ReVisiting TSFMs: frictionless daily L/S overstates implementable performance — [arXiv:2511.18578](https://arxiv.org/abs/2511.18578).
- Harvey–Liu–Zhu / Lopez de Prado multiple-testing culture applies to FM RankIC boards and blend sweeps — cited in architecture report ([Harvey et al. PDF](https://people.duke.edu/~charvey/Research/Published_Papers/P118_and_the_cross.PDF); [PBO SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2326253)).

### Inferences
- **Avoid list (explicit):**
  1. Multi-agent RL / regime routers promoted on short or single-regime OOS (BlindTrade pattern).
  2. FinBERT (or similar) **weekly** residual blend—wrong horizon vs event/open literature; already failed H3/H4.
  3. Daily full rebalance of the frozen blend—failed H10; costs dominate Score1 edge.
  4. Hard macro/VIX factor switching—failed H1/H2; classical papers support **vol-managing momentum**, not weekly IC timing.
  5. Uncalibrated Barroso **40%** target stuffed into blend weights—failed H12; use calibrated sleeve instead.
- Negative pre-reg discipline: any adaptive overlay must clear **Ilmanen-scale OOS skepticism** and stated cost break-evens on **this** universe before touching `FROZEN_SPEC`.

### Gaps
- AlphaCrafter / MM-DREX / SBCA QuantPaper agent papers were summarized in the architecture report but not re-fetched in this pass; treat their live Sharpes as **non-gates** for production until matched-universe costed replication exists.

---

## Pre-registration sketch pack (copy-ready)

1. **H_sleeve (priority):** Calibrated WML vol-scale (pre-OOS median target, clip frozen) applied as momentum/portfolio risk sleeve improves OOS Sharpe and max DD vs frozen production book; Rank IC of 50/50 scores need not improve. Touch production only if primary risk metrics clear and secondary net excess clears.
2. **H_ens:** Score from N∈{10,30} (or one pre-chosen ↑N); Rank IC and 4-week net excess; freeze temperature/top_p.
3. **H_llm_mom:** Monthly LLM tilt on momentum candidates only; hyperparameters locked to Anic et al. defaults or a pre-OOS validation set that does not include final OOS.
4. **H_topk:** ≤3 construction variants at 4-week cadence; Holm across variants.
5. **H_mvo:** Equal-weight selected vs one shrink-MVO rule; if fail, keep equal-weight.
6. **Long track only:** H_act / H_ll with SelfLag controls; no production path without multi-year WF.

---

## Source index (primary)

| Topic | Link |
|---|---|
| Kronos FM | https://arxiv.org/abs/2508.02739 |
| ReVisiting TSFMs | https://arxiv.org/abs/2511.18578 |
| ACT (QuantPaper) | https://www.quantpaper.com/paper/0e5555b2-b642-4b9b-8ab1-e20678ca94d9 |
| ACT (arXiv) | https://arxiv.org/html/2604.20204 |
| LLM-momentum (QuantPaper) | https://quantpaper.com/paper/6b3629ad-d011-463b-8444-aa1dd2f2cf53 |
| LLM-momentum (arXiv) | https://arxiv.org/html/2510.26228 |
| Comparative DL portfolios (QuantPaper) | https://quantpaper.com/paper/9ddd6efc-16c1-4586-b79b-d6c6bb58641d |
| Comparative DL (PDF) | https://arxiv.org/pdf/2604.24486 |
| Barroso–Santa-Clara | https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2041429 |
| DeMiguel 1/N | https://academic.oup.com/rfs/article-abstract/22/5/1915/1592901 |
| DeltaLag | https://arxiv.org/html/2511.00390 |
| SelfLag / lead-lag test | https://doi.org/10.1145/3858063.3858886 |
| BlindTrade (QuantPaper) | https://quantpaper.com/paper/ba5a7fbd-f5fe-464b-a9dd-4ff3fb316ce7 |
| BlindTrade (arXiv) | https://arxiv.org/abs/2603.17692 |
| External Kronos US IC | https://github.com/shiyu-coder/Kronos/issues/375 |
| Prior architecture lit report | `/home/gareth-joel/Downloads/Kronos/reports/Kronos architecture finance literature.md` |
| Fork gates / results | `/home/gareth-joel/Downloads/Kronos/research/PREREGISTRATION.md` |
