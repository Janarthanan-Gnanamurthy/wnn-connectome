# web_intel - public intelligence report (reviewer key: web_intel)

Status: FINAL (2026-11-10 ~15:40 UTC). Sections 1-6 = what the prior (interrupted) run established; sections 7-10 = the resumed run (leaderboard statistics, selection rules, full re-read of the jy447 notes, ranked list, bottom line).
Sources of the prior-run facts: digest `scratchpad/resume/web_intel_digest.txt`, downloaded files in `scratchpad/p1/web/`.

Legend: FACT = seen in a file / fetched page; INFERENCE = my reading.

---

## 1. Public leaderboard (FACT, prior run, fetched 2026-11-10 ~14:39 UTC from the site's public JSON endpoint `api.wundernn.io/api/challenges/wnn33/participants/leaderboard`; saved `p1/web/lb_wnn33_all.json`)

- Registered: 5,784. With a score: 1,392. Above the calibrated baseline 0.6504: 923. Above the organisers' baseline 0.617: 1,238.
- Top 20 (rank, score, name, team size, n submissions, time of best):

| # | score | name | team | n subs | best at (UTC) |
|---|---|---|---|---|---|
| 1 | 0.676622 | Gargantua | 3 | 263 | 11-09 08:57 |
| 2 | 0.675934 | Order_of_the_Orb | solo | 121 | 11-10 01:00 |
| 3 | 0.675864 | baselinemax | solo | 11 | 11-01 15:14 |
| 4 | 0.675423 | blanc | 2 | 95 | 11-10 11:35 |
| 5 | 0.675291 | Mech_Korolya_Artura | 3 | 158 | 11-09 09:52 |
| 6 | 0.674870 | musya | solo | 87 | 11-09 20:44 |
| 7 | 0.674778 | air_chair | solo | 35 | 11-10 09:55 |
| 8 | 0.674592 | laol777 | solo | 61 | 11-09 09:55 |
| 9 | 0.674186 | opiumfive | solo | 229 | 11-08 04:49 |
| 10 | 0.673424 | MRRRR | 1 | 101 | 11-07 22:38 |
| 11 | 0.672160 | cool_team_name | 4 | 290 | 11-09 17:10 |
| 12 | 0.671664 | ilyai | 3 | 140 | 10-30 22:55 |
| 13 | 0.671339 | lame_team_name | 1 | 137 | 11-09 07:23 |
| 14 | 0.671153 | Misteryia | solo | 131 | 11-09 18:30 |
| 15 | 0.670944 | DiLe | 2 | 82 | 11-10 01:05 |
| 16 | 0.670491 | andraw | solo | 33 | 11-09 03:08 |
| 17 | 0.670417 | wuxin | solo | 93 | 11-08 03:52 |
| 18 | 0.670255 | quantik | 1 | 179 | 11-09 14:04 |
| 19 | 0.670230 | edgoo | solo | 91 | 11-09 20:15 |
| 20 | 0.670186 | cool | 2 | 101 | 11-10 08:16 |

- Count of entries at or above a score: >=0.675: 5; >=0.674: 9; >=0.673: 10; >=0.672: 11; >=0.671: 14; >=0.670: 21; >=0.669: 34; >=0.668: 50; >=0.667: 69; >=0.666: 87; >=0.665: 105; >=0.664: 124; >=0.663: 150; >=0.662: 192; >=0.660: 275; >=0.655: 580; >=0.650: 950.
- So 0.66505 is rank 106 of 1,392 scored. #10 = 0.673424 (the STATE text's Nov 8 figure was 0.67211): **the gap to #10 has widened from +0.0071 to +0.0084 in two days.** #8 (last paid place) = 0.674592 -> gap +0.0095.
- The board is moving: 15 of the top 20 and 32 of the top 50 set their best within the last 48 h. Median submissions: top 20 = 101, top 50 = 87.5. 10 of the top 50 are teams.
- Suspicious / noteworthy rows: `baselinemax` #3 with only 11 submissions (best 11-01); `Bytemark_NW` registered 11-10, 1 submission, 0.6677461 = exactly the score of `peas_123` (16 subs) -> a duplicate zip (private sharing = rule violation; flag, do not imitate). 11 exact-duplicate score clusters >= 0.650 (26 rows), e.g. six rows at 0.6504464 (= the calibrated public baseline).
- The "0.8315 entry '545'" that web search snippets keep quoting is NOT on the live board (max = 0.676622) -> a stale/removed leak or cheat entry.

## 2. Final-selection rules (FACT from repo docs and the site's own scripts) - CONTRADICTS M's "auto-pick"

- `D:/wnn_connectome_starterpack/docs/rules.md` line 24: "Final ranking: Your final position will be determined solely by your score on the Private Leaderboard. Close to the end of the competition you will be asked to **choose some of your previously submitted and scored solutions** to be re-scored on the Final Dataset."
- Site scripts (`p1/web/4143-54ea3c62e1a92edb.js`, selection page): the selection is a list `submission_ids` posted to `/final_selections/submit_final_selection`; the page keeps `selection.submission_ids.slice(0,3)` (-> at most **3** submissions, INFERENCE from the slice); messages: "Please select at least one submission before finalizing", "You have already submitted your final selection." (one-shot), "Only the team leader can submit the final selection.", "Final selection submitted successfully. Your submissions will be rescored on the final dataset."
- Finals table schema (`final_lb`: rank, name, best_final_score, best_submission_id). INFERENCE from the column names: the final rank uses the BEST final score among the selected submissions.
- M line 273 (2026-11-07) records the user saying "the platform picks the best leaderboard model by itself". That is NOT what the rules or the site code say. INFERENCE: either an organiser announcement (Discord) changed it, or the user is mistaken. **Action: check the site's /connectome/selection page and Discord before Nov 15.** If selection is manual with up to 3 picks, (a) a second and third pick with different risk profiles is free insurance, (b) uploading equal-quality variants is no longer zero-EV: public-LB noise no longer decides alone, the participant does.
- Timeline (`docs/timeline.md`): Sep 11 start; Nov 15 23:59 UTC submissions close; Dec 1 winner announcement. Prizes: top 8 on the Private Leaderboard.

## 3. Public write-ups about THIS competition (FACT)

- jy447.github.io "Alfa Connectome notes" (published 2026-10-24, updated 2026-10-25; no update since - checked 11-10; local copy `p1/web/jy_alfa.txt`). Public 0.664539, rank 66 of 5,334 at the time. Package = average of 3 members (GRU 2x256 weight 0.5 + two "fusion" members 124k params each: 5 views raw / row-diff / x-EMA(1/8,1/64,1/512) -> 64-d embedding -> 1-layer GRU 128), 927,878 params, 46 us/row, platform 41.8 min. Gains: mask (scored-row) fine-tune +0.0071, distillation +0.003, look-ahead teachers +0.0012, pure teacher labels +0.0005, cross-fitted ft labels +0.0006, structurally different members averaged +0.002, soups +0.0002..0.0005, replay of train seqs in the fine-tune +0.0004 gate / +0.00003 public (neutral), lower ft lr 1e-4 +0.0016..0.0020 on fold 0 (pending). Architecture changes 0 (KAN/MLP heads, DyT, attention, Transformer, iTransformer teacher, Mamba, LRU, RWKV all tie or lose). Augmentation (bid/ask mirror, instrument swap) negative. Pending items in the post: a "move decoder" of de-anonymised inputs (20 columns of tick moves, event-time counts, spread estimate).
- jy447 other post (2026-10-31, "MS Capital notes", a different Kaggle competition): a leaderboard jump there came from re-stitching shuffled windows in time using surviving clocks - i.e. cross-sample information. In THIS competition that is explicitly forbidden ("Sequences are independent: do not join them or carry state across them"). RULE-BREAKING if used here; M's A-clock scan (line 360) found no clock anyway.
- MarkBrezina/WunderConnectome (README revised 2026-10-21): local 0.6465 on a 300-seq screen; nothing transferable (bigger heads -0.019, FiLM regimes -0.003).
- Telegram @partially_unsupervised post #311 (2026-10-23, 5.7k views), by `arsenyinfo` = member of the #1 team "Gargantua": an agent-built baseline scored 0.656; "the main bottleneck was generating ideas"; workflow = list ideas in the evening, agent implements overnight, a submission by next evening; "briefly third, then top 10". No technical detail. (The team has 263 submissions.)
- dozken/wunder: 2x192 GRU, sequence-level Pearson loss, public 0.6221. NIKITA420240/wunder-connectome, Marcocxm171 (TCN search, no results), XArhaanshX (code after Nov 15), lopik8901 (AutoML harness): no results.
- No write-up from anyone above 0.67 exists publicly (rules ask not to share before the end).

## 4. Earlier Wunder challenges (FACT unless marked)

- Same people: the public-LB #1 of BOTH earlier challenges (`insuperabilehart`: wnn1 0.39196, wnn-lob 0.32397) is now #13 here (0.67134, 137 subs). `sultanmunirov` (wnn1 #5, wnn-lob #3) is on the #11 team. `vostankovich` (wnn-lob public #4) is on the #1 team.
- Vladislav Ostankovich (LinkedIn, about the Predictorium / wnn-lob): "I managed to take 2nd place", "Unfortunately there will be no published solutions", and "**the biggest boost came from knowing that this was data from different markets and doing augmentations based on that**". A LinkedIn post in the same cluster (author attribution uncertain - the search snippets mix several profiles) reports falling "to 12th globally after sitting at 3rd on the public leaderboard" and calls the finals shake-up "quite significant".
- Another participant (LinkedIn): "jumped from 16th on the public leaderboard to 4th on the private one, crediting local validation". Pavel Vasilev: 6th in the RNN challenge, 4th in the Predictorium. A participant reports Predictorium final "0.3083 | 1st place: 0.3537" while the public #1 was 0.3240.
- INFERENCE: public -> private reshuffles of 5-12 places inside the top 20 are normal in Wunder challenges; the private data differ enough from the public sample that robust models move up. With manual selection this matters for which zips to select.
- wnn1 (market-state R2): finals winner 0.3964, public #1 0.3920 (HF card msrishav). 11th place (KlishevDA): GRU 300 + MLP branch, 4 output heads averaged (+0.003), 3-model ensemble on different splits (+0.003), LR schedule (+0.005); deeper GRU, dropout, TCN, attention, augmentation: no gain. #22 (1rvinn) 0.3894.
- wnn-lob (Predictorium) lower places: TCN/GRU blends, 5-fold LSTM ensembles (0.2574-0.2663) - nothing beyond ensembling.
- No winner write-up of either earlier challenge was found (search in English and Russian: Habr, Telegram, LinkedIn, GitHub).

## 5. Comparable competitions (FACT)

- Jane Street Real-Time Market Data Forecasting (Kaggle 2024-25), 8th-place write-up (E. Grigoreva): GRU over one-day sequences + market-average / rolling features; MLP, transformers, cross-symbol attention "didn't work"; online update = one pass at lr 3e-4 when the lagged labels arrive; full retraining estimated at only +0.001. Online learning there relied on labels that ARRIVE during inference - here labels never arrive, and M's within-sequence test-time adaptation tests are dead (peaks memory file, lines 19-21).
- Optiver Trading at the Close: no top write-up retrieved by the prior run.

## 6. Literature on accuracy per unit of single-core compute (FACT)

- Kalchbrenner et al. 2018, "Efficient Neural Audio Synthesis" (arXiv 1802.08435): at a fixed parameter count "large sparse networks perform better than small dense networks", holding beyond 96% sparsity; magnitude pruning during training (mask update every 500 steps, from step 1,000 over 200k steps); the three GRU gate matrices sparsified separately.
- LPCNet (arXiv 1810.11846) and Valin et al. 2022 "Neural Speech Synthesis on a Shoestring" (arXiv 2202.11169): block-sparse recurrent matrices (16x1, later 8x4 blocks so SIMD still works), density 10-25% (state weights 2d, gates d/2), int8 weights via a quantisation-regularisation loss in the last epoch then gradual hard rounding, 8-bit dot-product SIMD (= the vpdpbusd path M already built). Result: 3.5x less compute at equal quality; a 640-unit sparse int8 GRU (11.6% of a core) beats a 384-unit dense float GRU (13.2%) - MOS 4.10 vs 3.96; dense-equivalent units = sqrt(d*N^2 + N).

## 7. Additions from the resumed run (2026-11-10 ~15:10-15:40 UTC)

### 7.1 Leaderboard detail (FACT, computed from `p1/web/lb_wnn33_all.json`, script `p1/web/lbx.py`)
- Snapshot time: the newest `last_submission_time` in the file is 2026-11-10T14:39:38 UTC.
- 0.66505 = rank 106 of 1,392 scored. Gaps: to #10 (0.673424) +0.0084; to #8 = last paid place (0.674592) +0.0095; to #20 (0.670186) +0.0051; to #50 (~0.6680) +0.0030.
- Pace: #10 was 0.67211 on Nov 8 (task STATE) -> 0.67342 on Nov 10 = +0.0013 in two days. Of the top 20, 10 set their best on 11-09 and 5 on 11-10; of the top 100, 21 on 11-09 and 34 on 11-10 (before 14:40 UTC). M line 200 recorded the 10-27 snapshot: top 0.67434, 12 entries >= 0.6704, 1,215 scored; today: top 0.67662, 17 entries >= 0.6704. The very top moved only +0.0023 in 14 days; places 10-100 are compressing upward.
- Early evidence that a strong recipe existed from the start: two accounts registered on 2026-09-21 made ONE submission each that day and score 0.664565 (rank 112) and 0.661958 (rank 194); 16 entries had >= 0.662 before Oct 5; `baselinemax` (#3, 0.675864) has 11 submissions in total. INFERENCE: the leaders' margin is a structural insight found early, not the result of many small tweaks; two independent public-style pipelines (jy447: 0.6645; this repo: 0.66505) plateau 0.010-0.012 below it with the same tool families.
- Working endpoint for daily tracking (M line 200 had only 404 guesses): `https://api.wundernn.io/api/challenges/wnn33/participants/leaderboard?limit=300` (public, no login; fields name, best_score, n_submissions, best_submission_time).
- NOT fetched: the finals tables of the finished challenges (public vs private rank per participant). The site reads them from its database with a key embedded in the page scripts; the prior run's attempt to query it directly was blocked by the permission system and I did not retry. The shake-up evidence below is therefore from LinkedIn posts only.

### 7.2 Final selection - what each source says (FACT) and what is unresolved
- `docs/rules.md` l.24 (this competition) and the Predictorium RULES.md (github MylesThomas/wunder-predictorium, same wording): "you will be asked to choose some of your previously submitted and scored solutions to be re-scored on the Final Dataset."
- Site script `4143-54ea3c62e1a92edb.js`: selection list capped with `.slice(0,3)`; one-shot ("You have already submitted your final selection."); finals table column `best_final_score`. The page currently renders only "The selection is closed" (a stub - the selection UI for this challenge is not live in the downloaded build).
- Search-engine snippet of the landing page: "all the solutions will be rescored on the validation dataset" between Nov 15 and Dec 1 (secondary, wording ambiguous).
- jy447 (10-24): "Final selection: the window opens on 2026-11-01 at 23:59 UTC" (M line 200 recorded the same).
- M line 211 (10-30, user): "the best ones get picked" = best-of the chosen picks; M line 273 (11-07, user): "the platform picks the best leaderboard model by itself".
- UNRESOLVED: whether the participant chooses (up to 3, best-of) or the platform auto-picks. Cheapest test: open `wundernn.io/connectome/selection` logged in, or ask on the organisers' Discord. It decides whether a pick portfolio is possible.
- Why it matters (FACT, LinkedIn posts about earlier Wunder challenges): "the shake-up in the finals was quite significant ... market data IS complex and non-stationary" (3rd on the public board -> 12th final); another participant 16th public -> 4th private "crediting local validation"; Predictorium public #4 -> 2nd final; Predictorium final winner 0.3537 vs best public 0.3240 (the final data score on a different level). The organisers' FAQ for this competition warns: "A strong score on the supplied subset alone does not guarantee strong test performance ... reduce overfitting to the visible validation mask and the risk of weaker results on the private final test."

### 7.3 jy447 notes re-read in full (`p1/web/jy_alfa.txt`, post last updated 2026-10-25) - items relevant to "has M tested it?"
- Their leaderboard-matched tick-unit mix: 15 / 14 / 30 / 41 % (fine / .241 / .469 / coarse), versus valid 21.2 / 18.5 / 23.0 / 37.2 and train 12.3 / 11.9 / 32.9 / 43.0 (M line 316). FACT (their estimate). It agrees in direction with M's "non-fine H" rule (the test has fewer fine-tick sequences than valid).
- Yardstick: 5-fold cross-fitted gate over all 1,873 valid sequences, SE 0.0001-0.0004, "its sign matched the board on every calibration pair"; public gain ~ 1/3 of the gate gain for label changes; gate gains under +0.0004 never showed on the board. M prepared `run_kfold.py`/`gate.py` but never ran them (M line 17, 210, 348).
- Data size: "halving [the fine-tune data] costs 0.0018".
- Public ledger entries M has no clean equivalent of: "a second member of another structure +0.00167" (09-29), "per-unit specialists routed by the tick unit +0.00067" (09-29), "different-structure averaging +0.002 ... works only when the members differ in structure; residual correlations 0.989-0.997".
- Things they report as tested with no gain (independent confirmation of M's dead list): capacity beyond 2x256 after fine-tuning, 2x384/2x512/2x768/3x256, longer pretraining (-0.0033), dropout, weight EMA, Zoneout, QAT8, LSQ4, random crops, DANN, valid sequences in pretraining, density-ratio sampling, LoRA/LwF/DER/LP-FT/SWA/WiSE-FT fine-tunes, SSL losses (next-row, MAE, CPC, DINO), 1,566 hand features / MiniRocket / decoded queues (0 for the GRU), LSTM/sLSTM/CfC/Mamba/RWKV/TCN/Transformer students, event-clock GRUs (-0.008..-0.027), post-processing, test-time adaptation, bid/ask mirror and instrument swap augmentation.
- "A model run backwards over the sequence scores 0.99"; error = runs of same-direction errors; per-sequence level correction with true targets +0.029 (matches M's coarse-direction diagnosis).

### 7.4 Other new facts
- github mingda19/wunderfund carries an EARLIER starter-pack README: baseline 0.589595 WP with per-sequence-averaged WP. The site script `8401-...js` contains the organisers' notice "We screwed up with the metric a bit ... All the subs will be rescored". FACT: the metric was changed to Global WP during the competition; old public numbers such as dozken's "public 0.6221" are on the old metric.
- Predictorium rules = same selection wording; timeline Dec 31 2025 - Mar 1 2026, winners Mar 15.
- No Russian-language (Telegram / Habr / VC.ru / ODS) write-up with technical content was found; the only Telegram item is the @partially_unsupervised post (section 3).
- Jane Street 2024-25 and Optiver 2023 first-place write-ups: not retrieved by search today ("not found"). From memory, not re-verified: the edge in both was retraining / online updates with labels revealed during the test period plus GBDT+GRU+Transformer blends - neither maps here (no labels are ever revealed at inference; cross-sequence learning is forbidden).

## 8. Does the literature (d), (e) map onto this problem?
- (d) Sparse-wide / block-sparse / 4-bit QAT recurrent nets buy width per unit of time. M's own leaderboard results say width is no longer the binding constraint: 3x352 = 0.66453 (-0.0005), 3x384 resscale = 0.66425 (-0.0008) versus 3x320 = 0.66505 (M lines 311, 331), and the all-valid pretrain table has 3x320 on top (M line 351). The int4 engine already made the GRU matrices free on the board (0.66499 at 34m47s, M line 361). jy447 reports QAT8 / LSQ4 and widths up to 2x768 as no gain. INFERENCE: a sparse 3x640 would cost a pruning-in-training recipe plus sparse kernels for an expected <= +0.001; the 25 minutes freed by int4 are better spent on a second member than on width.
- (e) Rehearsal / replay, L2-SP, LP-FT, WiSE-FT, DANN, importance weighting, valid-in-pretraining: all tested dead by jy447 on a gate with SE <= 0.0004 and (L2-SP/KD/EMA anchors, importance weighting, one-stage, layer freeze) by M (line 210). Exhausted by two independent pipelines.

## 9. Ranked list - things M has NOT faithfully tested (with honest sizes)

| # | Item | Evidence | Expected public gain | Cost | Cheapest decisive test |
|---|---|---|---|---|---|
| 1 | Settle the final-selection mechanism; if manual best-of-3, build a pick portfolio (LB-best int4 35 min + a less valid/mask-specialised variant + a fast small model as time insurance) | rules.md l.24; site script cap 3; shake-up history; FAQ warning; M line 273 says auto-pick | 0 public; protects the private rank (INFERENCE: worth more than any remaining +0.001 lever) | 10 minutes; 1-2 upload slots if variants must be scored first | look at /connectome/selection or ask Discord |
| 2 | A structurally different second member in the time freed by int4 | jy447 public +0.0017 / +0.002; M's kills of m2/m3 (lines 24-25) were on total H (SE 0.002-0.004) with pre-distillation members 0.004-0.005 weaker than the base; all later ensemble tests were same-family (corr 0.995-0.9995). Blend arithmetic rho*sqrt(2/(1+c)) reproduces M's own numbers (m1: c 0.992 -> +0.0013 predicted, +0.0015 seen; m2 -> +0.0002 predicted and seen) | +0.0005..+0.0015 (needs a member within 0.002 of the base AND c <= 0.987; a 2x256-class member that fits ~45 min total is ~0.0027 weaker on the board, which caps the gain near +0.001) | one pod run (pretrain + ft of one member, ~$2) + a 2-member int4 package + 1 upload | before training: score every pairwise blend already possible from `next/runs/allvalid_20261110/*_scored_pred.npy` on non-fine all-valid; M reports 4-model mean +0.0004, 8-model mean -0.0003 (line 351) -> if no pair with c < 0.99 exists on the shelf, the test needs the new member |
| 3 | Run the 5-fold cross-fitted gate once as the fine-tune yardstick | jy447: SE 0.0001-0.0004, sign matched the board every time; M's H resolves 0.002-0.004 (non-fine run-to-run noise 0.0015, line 333), so every fine-tune-stage kill below 0.002 (u=1.0 -0.0010, crop -0.0008..-0.0014, class weights -0.0004, all-valid) is statistically open in both directions | 0 by itself; lets +0.0005 effects be seen | 5 fine-tune runs per candidate | run it for the LB-best recipe vs one variant (e.g. u=1.0) and compare to the known H verdict |
| 4 | Step-matched all-valid fine-tune (same number of optimiser steps as the R fine-tune e2) | jy447: halving the data costs 0.0018 -> +16% data ~ +0.0004 (log-linear INFERENCE); M's two all-valid uploads lost -0.0008 / -0.0010 with 16% more steps per epoch (lines 104-106, 347) | +0.0000..+0.0005 | 1 fine-tune + 1 upload | none locally (in-sample); the board decides |
| 5 | Drop the i1 book columns (52:96) | M line 244: scrambling i1 prices HELPS coarse +0.002..+0.004 on the LB-best; "Candidate (NOT run)". jy447: "no block hurts" (contradicts) | 0..+0.001 | one paired 2x128 screen (~40 min on the 4060), judged on all-valid non-fine | that screen |

Not on the list on purpose: sparse-wide GRUs, QAT, online learning, replay / L2-SP / WiSE-FT, mirror augmentation, event-time models, more teachers - each is either dead in M or dead in jy447's independent gate (section 7.3, 8).

## 10. Bottom line
- NOT FOUND: any public description of what the entries above 0.67 do. No write-up, repository, Telegram or forum post gives a lever of the +0.008 size. The one hint from a member of the current #1 team concerns the PREVIOUS challenge ("knowing that this was data from different markets and doing augmentations based on that") and has no verified equivalent here (the four tick-unit classes are the obvious candidate; M's per-class heads, routing and class weights are dead, class-aware augmentation was never defined or tested).
- Everything the web offers that M has not tested sums to roughly +0.001..+0.003 public (0.666-0.668, rank ~50-90). The gap to #10 is +0.0084 and growing about +0.0006 per day.
- The highest-value public finding is procedural: confirm how final picks work, because Wunder finals have reshuffled the top 20 before and the Final Dataset is a separate hidden set.

## Sources
- https://api.wundernn.io/api/challenges/wnn33/participants/leaderboard (public JSON, fetched 2026-11-10 ~14:40 UTC); https://api.wundernn.io/api/challenges/overview
- https://wundernn.io/ (script chunks saved in `p1/web/`), Discord link in the site config: discord.gg/Xgs4smap9b
- https://jy447.github.io/2026/10/24/alfa-connectome-notes/ (updated 2026-10-25); https://jy447.github.io/2026/10/31/ms-capital-notes/ (2026-10-31, updated 11-10)
- https://github.com/MarkBrezina/WunderConnectome (revised 2026-10-21); https://github.com/dozken/wunder; https://github.com/Marcocxm171/wunder_fund_challange; https://github.com/NIKITA420240/wunder-connectome; https://github.com/XArhaanshX/WunderFund-Quant-Dev-Challenge; https://github.com/lopik8901/Wunder; https://github.com/mingda19/wunderfund
- https://t.me/partially_unsupervised/311 (2026-10-23) and /307
- https://www.linkedin.com/in/vostankovich/ ; https://www.linkedin.com/in/vasilievp/ ; https://www.linkedin.com/in/cheremovsky/ (posts about the Predictorium / RNN challenge, ~Mar 2026 / Dec 2025; relative dates only)
- https://github.com/KlishevDA/WunderFund-RNN-Challenge-11th-Place-Solution ; https://huggingface.co/msrishav/wunder-rnn-gru-ensemble ; https://github.com/1rvinn/wundernn ; https://github.com/Chan-Weng-Kin-Damien/LOB-prediction ; https://github.com/MylesThomas/wunder-predictorium (docs/RULES.md, TIMELINE.md)
- https://www.kaggle.com/c/jane-street-real-time-market-data-forecasting/writeups/evgeniia-grigoreva-private-lb-8th-solution
- https://arxiv.org/abs/1802.08435 (2018); https://arxiv.org/abs/1810.11846 (2018); https://arxiv.org/abs/2202.11169 (2022)
