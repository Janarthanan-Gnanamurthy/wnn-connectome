# Architecture and loss recommendation: Wunder "Alfa Connectome"

## 0. Bottom line

- **Keep the GRU as the model we deploy.** The evidence puts Transformer, Informer, TCN and SSM models at a tie with the GRU at best, and usually below it.
  - Speed no longer limits us. One C GRU-128 ran in 16m51s on the platform, against a budget of about 45 min.
- **The architecture change worth making is a training-time one.** Train the GRU together with a convolutional teacher that reads the next 25 rows (CoLA, for co-trained look-ahead), and have the GRU learn from that teacher's soft labels.
  - This is where TCN actually helps on this task.
  - The deployed model stays the same, so engine2 needs no C work.
- **Realistic gain:** +0.0005 to +0.001 on H from CoLA alone (judge panel). Folding causal-ensemble distillation into the same loss could take it to +0.001 to +0.003 on H.
  - On the LB that is about +0.0005 to +0.0015.
  - The chance of reaching LB 0.675 is under 3% (HYPOTHESIS).
- **Every GPU run below needs your go-ahead,** as your standing rule requires. I trained nothing. I only read the existing reports and code and fetched three paper abstracts.

## 1. Transformers, Informer, TCN and SSMs on this task

| Family | Accuracy evidence | Training speed, model-only forward + backward per 32×20k batch [MEASURED, feas_train] | Inference on 1 vCPU [MEASURED, feas_infer; fp16 ratio, then projected platform minutes alone] | Verdict |
|---|---|---|---|---|
| **Highway GRU 2×128 (reference)** | LB 0.65662 | 0.407 s | engine2 0.341, 17.6 min (platform: 16m51s) | Keep |
| **Transformer** (causal, local, MQA, banded) | [SOURCE jy447] "Transformer 2×64 student ties the GRU as a student at 2.5× the inference cost". Attention over GRU states (sliding window, MQA, GQA, NSA, Swin, Linformer, PatchTST, DETR memory) "within ±0.0015". [MEASURED, design_attention probes on frozen ckbest, H] local-window and event-slot readouts −0.0006 to −0.0030; the best content-retrieval block +0.00047 [−0.00069, +0.00193] | 2-layer causal: 0.456 s | d128 W256 L1: 0.330, 16.6 min | No |
| **Informer** | [SOURCE arXiv 2012.07436] It is built for long-sequence forecasting: "extreme long input sequences", ProbSparse attention, self-attention distilling "halving cascading layer input", and a generative decoder that "predicts the long time-series sequences at one forward operation". [SOURCE arXiv 2205.13504] "LTSF-Linear surprisingly outperforms existing sophisticated Transformer-based LTSF models in all cases" (nine datasets). [SOURCE jy447] iTransformer teacher, PatchTST and Linformer: within noise or worse | — | — | No |
| **TCN / WaveNet** | [SOURCE jy447] "−0.006 to +0.0002 as a student; the one place convolution helped is the teacher's future-window reader" | TCN-64, receptive field 1024: 0.389 s. No real saving, because real epochs (6.2–7.6 min) carry about 0.6–0.8 s/batch of fixed overhead | plain c64, receptive field 256: 0.158, 12.9 min. Saves about 5 min per member | **Yes as the teacher's future reader during training; no as the deployed model** |
| **SSMs and linear recurrences** (Mamba, Mamba-2, LRU, S4/S5, minGRU, RWKV, RetNet, Griffin, Gated DeltaNet) | [SOURCE jy447] "all worse, from −0.007 (minGRU) to −0.052 (linear Transformer); the update has no nonlinearity on the previous state, so it cannot switch regimes" | Pure-PyTorch Mamba-2, 2 layers: 1.85 s; minGRU, 2 layers: 1.23 s; S6: 35.2 s | Mamba-2 ×2: 0.311, 16.9 min | No |

**Why Informer does not fit.** Our task needs one prediction per row, streamed, and the model only uses about 300 rows of context.
- [MEASURED] Restarting the GRU 300 rows back scores 0.6894, against 0.6896 with full history.
- ProbSparse attention saves compute at long input lengths, which we never use. Dense attention over 256 rows already runs in 16.6 min.
- The distilling layers (convolution plus max-pool halving) cannot be streamed row by row without recomputing.
- The generative decoder emits a multi-step horizon of the series itself, not our target.

**Why no backbone wins.**
- [MEASURED] Coarse-class direction AUC is 0.796–0.805 in all 9 of our models, including the vanilla baseline.
- [SOURCE Gould & Bonart, arXiv 1512.03492] The published ceiling for large-tick queue-imbalance prediction is AUC 0.752–0.805.
- [SOURCE jy447] The architectures "solve problems this task does not have: very long context, parallel training, exact recall, irregular sampling…".
- [SOURCE LOBCAST, arXiv 2308.01915] "all models exhibit a significant performance drop when exposed to new data". Our train and valid sets are separable at AUC 0.993.

**The real training-speed levers.**
- **Batch 64** [MEASURED]:
  - highway GRU-192: 1.10 s/batch at batch 64, against 1.65–1.83 s at batch 32 (50–55% GPU utilisation);
  - GRU-128: 0.336 s against 0.407 s.
  - Only compare runs that use the same batch size.
- **The 0.6–0.8 s/batch of overhead outside the model.** [HYPOTHESIS] It is likely the loader or host-to-GPU copies. Profile it before changing anything.

## 2. Recommended architecture and loss: CoLA

**Deployed student (unchanged from `nextlib.ResConnectomeAuxiliaryGRU`).**
- Inputs [x, dx, x−EMA0.1(x)] (336) → LayerNorm → Linear 336→128 → 2× HighwayGRUBlock(128) → LayerNorm, giving z_t.
- Head: 128→64 GELU→2. The jump and delta heads are used only in training.
- The state_dict keys are identical, so export, engine2 and parity checks work as they do now.

**Co-teacher (training only, dropped at export).** About 155k parameters. Code: `D:\wnn_connectome_starterpack\next\research\arch2\design_conv\cola_tcn.py`; its self-test passes.
- **Teacher output:** m_t = head_T( sg(z_t) + Up(R_t) ).
- **Reader input:** R_t reads [x, dx, valid] (225 columns) of rows t+1..t+25 only.
- **Reader stack:**
  - Conv1×1 225→64;
  - 5 gated residual anti-causal convolutions (tanh·σ, WaveNet res/skip), kernel 2, dilations 1/2/4/8/9, which is exactly 25 rows;
  - GELU(sum of skips);
  - Up: Linear 64→128, zero-initialised.
- **Teacher head:** 128→64 GELU→2.
- **Gradient into the trunk:**
  - A1: stop-gradient on z_t.
  - A2: gradient scaled by γ = 0.5 instead.

**Loss** (per chunk, per target j; yc = clip(y, ±2); s = 0 for rows <99, else 1).
- **Student target:** ỹ = α·yc + (1−α)·clip(sg(m), ±2).
  - α = 1 → 0.5, a linear ramp over epoch 1, then held at 0.5.
- **Student loss:** L_S = ½Σ_j Σw(p−ỹ)²/Σw + 0.15·(1 − WPearson(p, ỹ; weights |yc|·s)) + 0.05·BCE_jump(y) + 0.05·Huber_delta(y).
  - w = (|yc| + 0.1)·s, from the hard label only.
  - Never weight by |m|: that costs −0.001 to −0.0015.
  - Normalisation is per chunk only.
- **Teacher loss:** L_T = trainy level term + 0.15·correlation term on the hard y, with no auxiliary heads.
- **Total:** L = L_S + L_T, in one backward pass.
- **Optimiser:** AdamW, student 4e-4 and teacher 1e-3, separate gradient-clip groups, cosine schedule, weight EMA 0.999 on the student only.
- **Training setup:** TBPTT 20×1000, batch 32, AMP, 5 epochs.

**Second-stage variant (A3; adopt only if it beats A1).**
- ỹ = α·yc + (1−α)·clip(½·sg(m) + ½·m̄_causal).
- m̄_causal is the mean of the T0 and T0′ predictions on train. Both are train-only models, so all of valid stays clean for scoring.
- This puts jy447's larger lever into the same loss [SOURCE: distillation +0.00236 public; dozken +0.0025]. Inference cost is zero.

**Runner-up: separate-teacher distillation (plan E4.1 + E4.2, jy447's actual pipeline).**
- An independently trained GRU 2×128 plus the same conv reader, trained with the trainy loss, writes fp16 label files.
- The student then trains on ỹ = 0.5·yc + 0.5·[½·m_LA + ½·m̄_causal].
- Cross-fit the R labels across two chain-fold halves.
- It ranks second only because it costs more: about 2.5 GPU-h plus 3–4 h of development, and label plumbing.
- Its advantage is that its causal half is a different network from the student. CoLA's causal half is the student itself, so CoLA's only new signal is the future innovation.
- It becomes the plan if A1 is stopped.

**What I dropped (judge panel).**
- Attention blocks: GRU-LA-E (3/10) and the dual-mode attention teacher.
- The TCN-skip member (2.5/10) and every deployed TCN, Transformer, Informer or SSM model.
- Per-class heads inside the pilot. They become a later E5 item worth at most +0.0007.
- The stage-B soft-label fine-tune, which waits for the E2 decision.
- The "×3.5 effective sample size" rationale, which the judges refuted as a measuring artefact.
- If you want one deployed-architecture test anyway, the only defensible one is GRU-LA-E arm A (`...\arch2\design_attention\gru_la.py`).
  - Its initial weights are bit-identical to the GRU control.
  - Cost: about 0.7 GPU-h.
  - Chance of reaching +0.0015: about 10% (HYPOTHESIS).

## 3. Staged pilot plan

### Code to write (new files only)

| File | Contents | Dev time |
|---|---|---|
| `next\cola.py` | <ul><li>Lift FutureReader, CoTeacher, compute_loss_soft and cola_chunk_loss from `cola_tcn.py`.</li><li>Add GradScale(γ) as an autograd function: identity forward, γ·grad backward.</li><li>Add a `--reader-off` path that forces Up to 0.</li><li>Add the optional m̄_causal blend.</li><li>Add `predict_teacher_groups`: stream the student backbone in 1000-row chunks, compute the teacher on each window, and return the teacher's valid-set WP.</li><li>compute_loss_soft supports only `norm="chunk"`; add an assert.</li></ul> | about 2 h |
| `next\train_cola.py` | <ul><li>Fork train_member plus trainloop.fit and replace lines 281–283 with cola_chunk_loss.</li><li>Use two parameter groups with separate gradient clipping (1.0 each); EMA covers the student only.</li><li>**Build the teacher inside `torch.random.fork_rng(devices=[])` with its own seed**, so the student's initial weights, dropout masks and data order match T0 exactly.</li><li>Save the student state_dict, loadable with strict=True, and the teacher separately.</li><li>Log teacher and student WP every epoch.</li><li>Flags: `--coteach --alpha-final 0.5 --alpha-ramp-epochs 1 --gamma 0 --reader-off --teacher-lr 1e-3 --soft-causal PATH --beta 0.5`.</li></ul> | 2–3 h |
| `next\softlabels.py` (stage 3) | fp16 memmap of the T0/T0′ predictions on train, about 0.85 GB (plan E4.0) | about 1 h |
| C engine | None. The student is unchanged. Use the existing export plus 20k-row parity (`export_ckpt.py --parity-groups H:2`). | 0 |

**Chunked state.**
- The student's h1/h2 are carried and detached between chunks, as now.
- The reader has no state. `feats` is already the full (B, 20000, 336) sequence on the GPU (trainloop.py, line 258), so chunk c reads `feats[:, c0+1 : c1+25, :224]` plus a valid channel.
- The last chunk zero-pads 24 rows with valid = 0.

**P0 checks (CPU, no optimiser step).**
1. With α = 1, the loss equals `NL.compute_loss` to within 1e-6.
2. The student output is bit-identical with and without the teacher, and ∂p_t/∂x_{t+k} = 0 for every k ≥ 1.
3. The teacher responds to rows t+1..t+25 and not to rows t or t+26.
4. Padding is correct at the last chunk and at chunk edges.
5. The exported state_dict loads with strict=True.
6. `--dry-run`: the first-batch loss equals T0's when α = 1. This checks the pairing.

### Stages

| Stage | Runs (H128, train-only, batch 32, 5 epochs, scored on all 1,873 valid sequences with `research\synth\cmp_full.py`) | GPU-h | Decision |
|---|---|---|---|
| S1 controls (plan E2; needed anyway) | T0 at seed 42, T0′ at seed 43, base caches | 1.3 + 0.2 | σ_seed = \|T0 − T0′\| |
| S2 core | A1 at seeds 42 and 43 (stop-gradient); A2 at seed 42 (γ = 0.5). Two jobs at a time at most; host RAM caps it | 2.3–2.6 | See the rules below |
| S2b mechanism (if A1 or A2 continues) | A0 at seed 42 (reader off: pure self-distillation) | 0.8 | If A0 ≥ A1 − 0.0005, the gain comes from learning rate or regularisation, not future information. Retune LR or EMA instead. |
| S3 causal labels (if S2 continues) | Soft labels for T0/T0′ on train; A3 at seeds 42 and 43 | 0.4 + 1.6 | Keep the m̄_causal blend if the pooled A3 − A1 ≥ +0.001 and both seeds are positive |
| S4 production | Co-taught H128 on the production data (train + R, or whatever E2 picks) at seed 42, paired with C0. A co-taught H192 for 7 epochs, paired with m4, at the same batch as m4. | 2.5–4.5 | Win rule on H |
| Fallback (if S2 is stopped) | Runner-up: LA25 teacher, labels, students at seeds 42 and 43 | about 2.5 (+ 3–4 h dev) | Same rules |

**Rules.** All comparisons use a paired sequence bootstrap with 4,000 draws against the same-seed control. Always report all valid, H, without 1652, without the top 5, and the coarse class.
- **Epoch-2 kill:**
  - teacher valid WP below max(control + 0.08, 0.74) means a bug;
  - student Δ below −0.002 means stop.
- **Continue (the pilot passes; adopt for production, since inference cost is zero):** all of the following:
  - mean all-valid Δ ≥ max(+0.0015, 1.5·σ_seed);
  - both seeds positive;
  - at least 0 without 1652 and without the top 5;
  - coarse Δ > 0;
  - H Δ > 0.
- **Ambiguous** (+0.0005 to +0.0015): run one more seed pair, about 1.6 h. Continue if the pooled Δ ≥ +0.001.
- **Stop:** all-valid Δ ≤ +0.0005, or H Δ ≤ 0. This kills in-place co-teaching and moves the work to the runner-up.
- **Win (claim it):** H Δ ≥ +0.004, with the 95% bootstrap lower bound above 0 and still positive without 1652.
  - H's paired SE is 0.0016–0.0037 [MEASURED], so +0.004 is the smallest effect H can confirm.
  - The expected effect sits below that bar. The likely honest result is "continue", not "win".
- **A2 against A1:** adopt γ = 0.5 only if A2 − A1 (seed 42) ≥ +0.001 and coarse WP rises. Otherwise keep the stop-gradient.

**GPU use.** About 8–10 GPU-h for the pilots and 3–5 for production, against roughly 150–250 GPU-h available. Measurement noise is the binding constraint, not GPU time. Spend spare GPU on extra seed pairs for ambiguous comparisons, not on new backbones.

## 4. Realistic expectations

| Item | H | LB |
|---|---|---|
| CoLA A1, panel central estimate | +0.0005 to +0.001 (range −0.0005 to +0.003) | +0.0003 to +0.001 |
| + m̄_causal (A3) | +0.0008 central [+0.0003, +0.0015] (plan.md) | label gains reach public at about one third of the gate gain [SOURCE jy447] |
| Label track total | +0.001 to +0.003 | +0.0005 to +0.0015 |
| With the plan's E1 ensembles and E5 heads | +0.003 to +0.006 | **LB about 0.658–0.661**; at the top of every range, about 0.664 (jy447's level) |

**What would have to be true to reach LB 0.675.** We need about +0.018 on the LB, which means H ≈ 0.69 (LB ≈ H − 0.0166).
- [MEASURED] The global gain is about 0.29 × the coarse-class gain. Done through the coarse class alone, coarse WP would have to rise from 0.43 to about 0.50.
  - A K=25 proxy teacher that sees the future reaches 0.536.
  - So a causal model would need to recover about 60% of what 25 future rows reveal.
  - Equivalently, direction at the onset of big episodes would have to rise from AUC 0.757 toward the teacher's 0.846, and coarse direction AUC would have to leave 0.80.
  - No model, ours or jy447's, has done that.
- The per-sequence level route is also closed. [SOURCE jy447] The oracle per-sequence level is worth +0.029, but nothing visible predicts the next stretch's error (|r| ≤ 0.03).
- So 0.675 needs an information source nobody has published, or a leader whose score benefits from the public split. jy447's full pipeline stopped at 0.6645.

## 5. 19-day schedule (each run needs your approval)

| Date | GPU (at most 2 jobs at a time) | Development and decisions | LB |
|---|---|---|---|
| Mon 26 Oct, night | T0 and T0′ together; then C0 and m4 (plan E2/E3) | Start `cola.py` | probe1 (timing) |
| Tue 27 | Caches, σ_seed. Night: A1 seeds 42 and 43 together, then A2 at seed 42 plus T0/T0′ train labels | `train_cola.py`, P0 checks 1–6 | Plan E1 packages |
| Wed 28 | Night: if continue, A0, then A3 seeds 42 and 43; if stopped, the LA25 teacher and labels | **D1: score S2** | — |
| Thu 29 | Fallback: S_la students at seeds 42 and 43 | **D2: mechanism (A0), m̄_causal (A3)** | — |
| Fri 30 | Night: production co-taught H128 against C0; co-taught H192 for 7 epochs against m4 | Freeze the label recipe (stop-gradient or γ, α, β) | — |
| Sat 31 – Mon 2 Nov | Second-structure co-taught member (raw_std plain, like m3) | H win-rule checks | 1 paired probe: co-taught vs hard twin |
| Tue 3 – Fri 6 | Extra seeds overnight | E5: per-class head in an engine3 copy (60–100 lines of C), parity | 1–2 a day |
| Sat 7 – Tue 10 | Last diversity seeds | Final packages ≤1.3 units, projected ≤45 min, 20k-row parity | 2–3 a day |
| Wed 11 | Re-seed the best recipe | — | — |
| Thu 12 | **Freeze** | — | — |
| Fri 13 – Sat 14 | — | Pick finals: best LB that is also non-negative on H | Finals |
| Sun 15 | Buffer | — | — |

**Files referenced.**
- Reader code and self-test: `D:\wnn_connectome_starterpack\next\research\arch2\design_conv\cola_tcn.py`
- Optional attention arm: `D:\wnn_connectome_starterpack\next\research\arch2\design_attention\gru_la.py`
- Paired scoring: `D:\wnn_connectome_starterpack\next\research\synth\cmp_full.py`
- Training loop to fork: `D:\wnn_connectome_starterpack\next\trainloop.py` (lines 268–290)
- Inference timings: `C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\research3\feas_infer\summary_table.md`
- Training timings: `C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\research3\feas_train\results.jsonl`
- jy447 source text: `C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\research2\external\jy447_notes.txt`

**Sources fetched today:**
- Informer: https://arxiv.org/abs/2012.07436
- DLinear: https://arxiv.org/abs/2205.13504
- LOBCAST: https://arxiv.org/abs/2308.01915
- jy447: https://jy447.github.io/2026/10/24/alfa-connectome-notes/ (local copy above)