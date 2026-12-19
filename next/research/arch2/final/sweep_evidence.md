# Evidence: which architectures and losses win on noisy, streaming high-frequency financial prediction (2026-10-26)

**Answer:** Outside evidence argues against a Transformer, Informer or TCN as the time model for this task. It points the effort at depth through residual GRU-plus-FFN blocks, multi-horizon auxiliary targets, and learning more from the most test-like data.

- **Transformers:** where they won (Jane Street 2024 2nd place, Optiver 2023 1st place), they mixed information **across assets at the same timestamp**, with a GRU handling time. Connectome has no such cross-section: two instruments are packed into one row.
- **TCN:** it does not speed up row-by-row inference, and its accuracy evidence is neutral to negative.
- **The biggest lever in comparable competitions** is adapting to recent or test-like data (online learning, recency weighting). Connectome supplies no test labels, so only indirect versions of it are available.

All of this is desk research: I trained nothing and ran no benchmarks. Labels used below:
- **SOURCE:** fetched today, with URL.
- **SOURCE-snippet:** seen only in search-engine excerpts because the original page was blocked or rendered by JavaScript.
- **MEMORY:** from my own knowledge.
- **HYP:** my inference or arithmetic.

Raw downloads are in `C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\research3\evidence\dl\`:
- `js8_solution_master.md`: Jane Street 8th place write-up
- `py_patrick-yam-tracker.md_main`, `py_arch.md`: transcription of Patrick Yam's Jane Street 2nd place slides
- `msrishav.md`: Wunder RNN Challenge report
- `dozken_c2.md`: dozken's Predictorium README
- `yt.html`: Kaggle walkthrough video page

## Table: setting → winning architecture, loss, tricks, reported gain

| Setting | Winning architecture | Loss | Notable tricks | Reported gain (exact) | Label / URL |
|---|---|---|---|---|---|
| **Jane Street Real-Time Market Data Forecasting 2024–25, 2nd place (Patrick Yam)** | Input Linear 125→64, then 8 pre-norm residual blocks, each with three branches: (1) attention across assets at the same timestamp (8 heads, width 64); (2) one-layer GRU 64→256, then Linear back to 64; (3) gated GELU feed-forward 64→1024→512→64. RMSNorm, SiLU. Head 64→256→128→9. | Weighted R² over **all 9 responders**, target weights [1,1,1,6,2,2,12,5,5]. Each target's loss is scaled by its detached value. | Online learning: 3 Adam steps per newly labelled day, on the latest day only; reusing the offline optimiser or replaying older days hurt. Recency sample weight (200+d)/(200+d_max). 17 seeds stacked with einsum. AdamW 5e-4, betas (0.95, 0.9999), no scheduler. | Local validation, cumulative: 0.01320 → tuned 0.01695 → sample weighting 0.01811 → more seeds 0.01890 → removing the post-norm 0.01967 → GRU multiplier ×4 0.02059. Public: 0.00872 → 0.01303. A third-party reconstruction measured online learning at +0.00645 (frozen 0.01433 → online 0.02078). | SOURCE https://github.com/cweill/jane-street-causal-forecasting (docs/patrick-yam-tracker.md, patrick-yam-architecture.md); author's slides https://drive.google.com/file/d/1AdzXrOZN699SGHAyb32slLBkEMxBCYiJ/view |
| Jane Street 2024–25, 1st place | Not retrieved. Kaggle write-ups render in JavaScript, and the "Team Patrick Yam" walkthrough video description has no technical content. | – | – | – | https://www.youtube.com/watch?v=lfzzPZZyzjE |
| **Jane Street 2024–25, 8th place (Evgeniia Grigoreva)** | GRU with one day as the sequence. Two variants: a 3-layer GRU, and a 1-layer GRU plus 2 Linear/ReLU/dropout layers (+0.001 CV). "MLP, time-series transformers, cross-symbol attention and embeddings didn't work." | Sum of weighted zero-mean R² over responder_6 plus 4 auxiliary targets: responder_7, responder_8, and two derived **longer-horizon rolling sums**. | Online learning: one pass per day at LR 3e-4 on all rows, including unscored ones. "For an MLP model, the score without online learning was higher than for the GRU, but lower with online learning." | Online learning: CV average 0.0112 → 0.0190 ("+0.008"). Auxiliary targets: +0.001 on CV and leaderboard. 6-model ensemble LB 0.0112 vs best single 0.0105. Inference 0.06 s per time step; weight update 3.6 s per day. | SOURCE https://raw.githubusercontent.com/evgeniavolkova/kagglejanestreet/master/solution.md |
| **Optiver Trading at the Close 2023, 1st place (hyd)** | Blend: CatBoost 0.5 + GRU 0.3 (55-step input, 4 GRU layers) + Transformer 0.2 (**cross-sectional**: 200 stocks as tokens, 4 encoder layers). All three share the same 300 features. | MAE, the metric [MEMORY] | Online retraining every 12 days, 5 times. | Private MAE without → with retraining: CatBoost 5.4523 → 5.4165, GRU 5.4690 → 5.4259, Transformer 5.4678 → 5.4296. Blend private 5.4030 (CV 5.8117). Online learning worth "~0.003 public / 0.01+ private". | SOURCE-snippet from Chinese reposts https://zhuanlan.zhihu.com/p/689864294, https://zhuanlan.zhihu.com/p/699910063 (direct fetch returned 403) |
| Optiver Trading at the Close, 6th / 9th place | 6th: decoder-only GRU, 2 layers, updated online each day. 9th: retrained twice. | – | 9th: post-processing that makes the weighted predictions sum to zero across stocks. | – | SOURCE-snippet: https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/486040, https://www.kaggle.com/competitions/optiver-trading-at-the-close/writeups/adam-9th-place-solution |
| **G-Research Crypto 2022** (metric: **weighted Pearson**) | "all of our top three used a LightGBM model" | – | "feature engineering … had a far greater impact on their final scores than model development" | – | SOURCE https://www.gresearch.com/news/wrapping-up-the-g-research-crypto-forecasting-competition/ |
| Optiver Realized Volatility 2021; Ubiquant 2022 | Write-ups not retrieved. MEMORY, low confidence: the Optiver Realized Volatility winner used LightGBM + MLP + 1D-CNN with nearest-neighbour features over time IDs. Both are tabular snapshot tasks, so relevance to us is low. | – | – | – | MEMORY |
| **Wunder RNN Challenge 2025** (32 features, next-step R², 1000-step sequences) | No winner write-up; the finals winner scored 0.3964. Best public write-up: causal GRU 2×256. | Masked MSE | Full-sequence stateful training; ensemble width diversity. | Single GRU 0.389; 3 seeds 0.3915; +2× width-384 0.3922; +LSTMs +0.0003; GBDT stacking +0.0002. **Causal TCN: "≈0.37–0.39 … and far slower at inference … dropped".** 11th place (1-layer GRU 300 + MLP on the last step + 4 heads): "TCN and attention … not successful"; deeper GRU gave no gain. | SOURCE https://raw.githubusercontent.com/msrishav-28/wunder-fund-market-state-forecasting/main/reports/phase2_technical_report.md, https://github.com/KlishevDA/WunderFund-RNN-Challenge-11th-Place-Solution |
| **Wunder LOB Predictorium 2025–26** (same t0/t1 weighted Pearson, 1000-step sequences) | No winner write-up; 1st place scored 0.32397. dozken: 3×256 LSTM. | dozken: 0.85 weighted Pearson + 0.15 weighted MSE | One participant ensembled a provided GRU, a DeepLOB-style attention model and a causal TCN. | dozken validation 0.2574. That participant's holdout: retrained 3-seed TCN 0.2656 vs the provided, not retrained GRU baseline 0.2482. The DeepLOB-attention model scored 0.2254 and got **zero blend weight**. TCN 420–428 µs vs GRU 316 µs per step, single thread. Mamba-2 attempts never beat the organiser baseline. A LinkedIn post by the 5th-place finisher says the leader "emerged early … with a significant gap". | SOURCE https://github.com/Chan-Weng-Kin-Damien/LOB-prediction, https://github.com/pranay172/LOB-FAIRY-PRED; SOURCE-snippet (LinkedIn returned 999) |
| **Wunder Alfa Connectome, jy447 at public 0.6645** | 2-layer GRU plus a fusion GRU member. | Weighted MSE with weight \|clip(y)\| is "+0.017 over plain MSE"; then distillation-only labels. | Look-ahead teacher labels; scored-row fine-tune. | Ten network types: GRU and LSTM best; plain RNN −0.003; IndRNN −0.014; CfC −0.019; **linear recurrences and state-space models −0.007 (minGRU) to −0.052**; **TCN/WaveNet −0.006 to +0.0002**; attention over GRU states within ±0.0015; **Transformer 2×64 "ties the GRU … at 2.5× the inference cost"**; event-time −0.008 to −0.027; 4-layer DyT +0.0007 at 126 µs/row. | SOURCE https://jy447.github.io/2026/10/24/alfa-connectome-notes/ (no update since 2026-10-25 22:27 UTC) |
| **LOBCAST benchmark (2023/24), 15 models** | BiN-CTABL (about 11k parameters) ranks 1st on FI-2010 (F1 82.6) and LOB-2021 (61.2). DeepLOB ranks 1st on LOB-2022 (59.5). | Classification | – | **TransLOB 59.4 / 57.7 / 50.4 (14th of 15 on LOB-2022)**; MLP 48.0 / 55.5 / 53.1; LSTM 63.4 / 56.9 / 56.1. Ensembles did not beat the best single model. "all models exhibit a significant performance drop when exposed to new data." | SOURCE https://arxiv.org/html/2308.01915v2 |
| TLOB / MLPLOB (2025) | Dual-attention Transformer vs an MLP-mixer | Classification | – | MLPLOB is about equal to TLOB at short horizons (TSLA h=10: 60.72 vs 60.50). TLOB is better at long horizons. Removing attention costs 1–4 F1. Cost 2.24 ms (TLOB, 1e7 params) and 4.79 ms (MLPLOB, 6.3e7 params) per inference, roughly 40–100× our per-row budget. | SOURCE https://arxiv.org/html/2502.15757v3 |
| Kolm, Turiel & Westray; Lucchese et al.; DLinear | – | – | – | Order-flow inputs "significantly outperform" raw book states; accuracy peaks at about 2 price changes ahead. Order-book representation matters strongly. A one-layer linear model "outperforms existing sophisticated Transformer-based LTSF models in all cases" (the Informer family). | SOURCE https://quantpedia.com/how-to-use-deep-order-flow-imbalance/, https://arxiv.org/abs/2211.13777, https://arxiv.org/abs/2205.13504 |
| ParaRNN (ICLR 2026) | Parallel Newton solve for training nonlinear RNNs, up to 665× faster than sequential. | – | Requires adapted ParaGRU/ParaLSTM cells (diagonal recurrence). | – | SOURCE https://arxiv.org/abs/2510.21450. HYP: diagonal recurrence resembles IndRNN, which lost 0.014 for jy447. |

## Lessons that transfer, ranked by relevance

1. **No Transformer or Informer as the time model.** [SOURCE + HYP]
   - In every public finance write-up I found, the winning neural network models time with a nonlinear gated RNN.
   - Attention won only as a cross-sectional mixer over about 40–200 assets per timestamp. Connectome has only i0 and i1 in one row, and jy447's cross-attention to i1 was within noise.
   - As a single-stream time model, a Transformer ties the GRU at 2.5× the cost (jy447), failed for the Jane Street 8th-place author, and TransLOB generalises worst in LOBCAST.
   - Informer is built for long multi-step horizons with a non-causal window encoder. In streaming it would recompute the window every row, and a linear model already beats it on its own benchmarks.
   - Long context also buys nothing here (internal MEASURED, arch.md): our GRU uses about 300 rows, and jy447 about 500.

2. **A TCN will not speed up inference.** [HYP arithmetic + SOURCE]
   - Our 2×128 GRU costs about 250k multiply-accumulates per row (input projection 43k + 2×98k + head).
   - A gated WaveNet-style TCN with channels 128, kernel 2 and 8 dilations (receptive field 256 rows) costs about 650k per row even with ring buffers, about 2.6× the GRU.
   - Naive implementations are worse still, because they re-run the receptive field every row: the RNN Challenge report calls its TCN "far slower", and the Predictorium TCN ran 420–428 µs vs 316 µs for the GRU.
   - Accuracy: −0.006 to +0.0002 (jy447); 0.37–0.39 vs 0.389 for the GRU (RNN Challenge).
   - The one positive use of convolution is the look-ahead teacher's future-window reader (jy447). A TCN's real advantage is parallel training, so its best use is in teachers and screens. Even there, jy447 found only 1 of 5 smoke-test positives survived the full recipe.

3. **Depth through residual GRU + gated feed-forward blocks** gives small but consistent gains, and is the only architecture family with positive evidence in more than one setting.
   - Jane Street 2nd place: GRU width ×4 gave +0.0009 and removing the post-norm +0.0008 (local).
   - jy447: a 4-layer DyT residual stack gave +0.0007; 2 layers beat 1 by 0.003. Our own 4-layer test gave +0.0007.
   - Expected gain +0.0005 to +0.001. [HYP] A 3-block version (GRU 128 + gated feed-forward 64→256→128→64) costs about 340k multiply-accumulates per row, about 1.4× the current model. Use fp16 weights, since jy447 found the kernels limited by weight bandwidth.

4. **Recency and test-like data is the biggest lever in comparable competitions.**
   - Online learning: +0.0078 CV for Jane Street 8th place (+70% relative); +0.0064 in the 2nd-place reconstruction; about 0.03–0.04 MAE per model in Optiver 1st place.
   - Recency weighting: Jane Street 2nd place's sample-weighting step went 0.01695 → 0.01811 (+0.0012 local).
   - Connectome analogues:
     - Weight the valid sequences (the test-like regime) and their scored rows in **base** training. jy447 attributes about a quarter of the mask fine-tune's +0.0071 to new market data.
     - **New angle [HYP]:** Jane Street-style cross-sequence online updates of the output head on the test stream, using delayed self-labels.
       - The labels would come from a backward or look-ahead labeller. jy447 reports a backward model scores 0.99, and F settles about 8–16 quote changes later.
       - A head-only update over a 20k-row sequence is roughly 0.5 GMAC, tens of milliseconds. The labeller costs about 0.05–0.3 baseline units.
       - jy447's related tests (within-sequence delayed-label correction gained 0; test-time adaptation was negative) are not the same as this.
       - **It may conflict with the per-sequence independence rules. Check the rules before any work.** Expected gain 0 to +0.002.

5. **Multi-horizon auxiliary targets cost nothing at inference.**
   - Jane Street 8th place: +0.001 on CV and leaderboard from longer-horizon rolling sums of the target. 2nd place gives the auxiliary responders a combined weight above the main target's.
   - Connectome analogue: training-only heads that predict future means of y over the next k ∈ {10, 50, 200} rows. These line up with the 10–250-row coarse "episodes".
   - jy447's auxiliary losses (next-row, CPC, DINO) did not include future-target horizons. This is a weaker cousin of look-ahead distillation. Expected 0 to +0.002.

6. **Loss: align with the metric; don't look for exotic forms.**
   - Jane Street optimised weighted R² directly; Optiver optimised MAE; jy447 found |clip y|-weighted MSE +0.017 over plain MSE; Wunder entrants use about 0.85–0.9 weighted Pearson + 0.1–0.15 weighted MSE.
   - None of these sources shows a loss form beating the metric-aligned one. Public Connectome gains came from **labels** (jy447 +0.0125), not loss shape. Per-target loss normalisation (Jane Street 2nd place) applies to our two-target setup.

7. **Ensembles: only structurally different members help.**
   - Same-family seeds give +0.0007 to +0.003 (Jane Street 8th place; RNN Challenge).
   - Heterogeneous mixes give more (Optiver 1st place: best single 5.4165 → blend 5.4030).
   - In Connectome, LightGBM is 0.033 below the GRU (jy447) and DeepLOB-attention got zero blend weight in Predictorium, so a GBDT third member is only worth considering if inference budget is left over.

8. **The order-book literature mainly calibrates expectations.**
   - Benchmark wins do not carry over to new periods (LOBCAST).
   - Small models (BiN-CTABL, MLP) are competitive.
   - Differenced order-flow inputs beat raw book states; we already feed dx.
   - Predictability peaks about 2 price changes ahead, consistent with our 30–40-quote target autocorrelation and the GRU's short effective memory.

## How the 0.675 leader might differ [HYP]

- **A data insight rather than an architecture.** In Predictorium an early leader held a large gap throughout [SOURCE-snippet], which suggests structural insight. In Connectome the large pots are the large-tick class (+0.18 if perfect), the spread (+0.06, which jy447 says is unreadable on scored rows) and the per-sequence level (oracle +0.029). Better decoding of the price encoding into tick moves and F would be worth more than any network change.
- **Label engineering beyond jy447.** This family produced their +0.0125.
- **Adapting across test sequences**, Jane Street style, if the rules allow it.
- **More diverse members** through faster fp16/SIMD kernels: worth +0.002 to +0.004 at most.
- **Public-leaderboard selection noise:** jy447 made 36 uploads. It is unknown how much of the gap this explains.

None of the public evidence suggests a Transformer, Informer, TCN, state-space or Mamba model closes the gap.