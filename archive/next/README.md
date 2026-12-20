# next/ — valid-only fine-tuning, member training and OOF gating toolkit

> **Moved into the repo (2026-10-26).** The toolkit now lives in `D:\wnn_connectome_starterpack\next\`.
> - Gate caches (`ckbest.npy`, `epoch5.npy`, `y.npy`, `mask.npy`) are in `next/cache/`.
> - The chain-grouped fold file is `next/folds/folds_K5_chain2026.json`; use it with `--fold-file folds/folds_K5_chain2026.json`.
> - Backups of the leaderboard models are in `next/backup_lb_models/`.
> - Ready-to-upload zips are in `next/ready_zips/` (`solc_epoch5_SCORED_0.65662.zip` is the verified C-engine submission).
> - Dry-run evidence folders stayed in the session scratchpad, which is temporary.


Nothing in here has trained anything. Every check below ran **forward-only**: no `backward()`, no `optimizer.step()`.
The commands in section 4 are training runs and need your approval before you launch them.

Run all commands from this folder with the repo venv:

```
D:\wnn_connectome_starterpack\venv\Scripts\python.exe <script> ...
```

The repo is found through the `WNN_REPO` environment variable, then the parent folder, then `D:\wnn_connectome_starterpack`.

## 1. Files

| File | Purpose |
|---|---|
| `nextlib.py` | Shared library. Contains: <br>• the model, identical to `src/trainy.py:83-206` and loadable from the `epoch5.pt`, `checkpoint_best.pt` and toolkit state_dicts, including `head_delta`; <br>• stream features, exact (`solution.py` op order) and a fast blocked scan; <br>• the parquet row-group reader with prefetch thread and optional RAM cache; <br>• tick-class detection and stratified K-fold; <br>• the trainy loss, generalised to per-row weights; <br>• the LR schedule and EMA; <br>• the official WP (`utils.GlobalAccumulator`), moment-based WP and paired bootstrap; <br>• fp32 GPU inference; <br>• ONNX step export (opset 14, no `lerp`), ORT package, C-engine package and row-by-row package runner; <br>• the safe `RunDir`. |
| `trainloop.py` | TBPTT loop shared by both trainers: one optimizer step per 1000-row chunk, AMP and GradScaler, clip, EMA, per-epoch EMA evaluation and OOF saving, per-epoch checkpoints, final export with parity checks. `--dry-run` sets a `FORWARD_ONLY` guard and runs every chunk under `no_grad`. |
| `ft_valid.py` | Fine-tunes ckbest, epoch5 or any checkpoint on **valid only**. Row weight is `(abs(clip(y)) + floor) * (1[scored] + u*1[unscored])` on steps ≥ 99. Supports `--head-only`, `--folds K --fold i`, `--fold H` and `--final`. |
| `run_kfold.py` | Launches the K fold runs one after another, then runs `gate.py`. |
| `gate.py` | Pools out-of-fold (OOF) predictions and compares them with a base cache on identical rows. Reports Δ with a paired bootstrap over sequences, split into all / H / R / tick class. `--runs2` compares variant A against variant B instead. |
| `train_member.py` | From-scratch members. Defaults reproduce the trainy `--epochs 5` recipe, with line citations in its docstring. Options: hidden 128/192/256, layers, `--input raw_std`, loss presets, `--valid-scored-u`, `--no-include-valid`, seeds. |
| `export_ckpt.py` | Exports any checkpoint to ONNX plus the ORT and C packages, with full-sequence parity against torch, the caches and an optional reference solution. |
| `package_ensemble.py` | Packs K checkpoints into one C-engine solution (`--fp16` for K ≥ 2) and checks it against the torch mean. |
| `make_base_cache.py` | Inference only. Writes full-valid predictions of a checkpoint to `cache/<name>.npy`, used as a gate base. |
| `dryrun_checks.py`, `bench_forward.py`, `noise_check.py` | Validation scripts, described in section 3. |
| `engine_pkg/` | Vendored copy of the speed agent's C engine, packed-ORT builder and solution template; critic-verified on epoch5. Set `NEXT_PACKAGER` to use another packager with the same CLI. |
| `engine2/` | Generalised C engine (API 4) and packager for structurally different members (stream / raw_std / multiscale input; highway / plain blocks; mixed hidden sizes, per-member weights, fp16). It is bit-identical to the verified package on epoch5. Used by `package_ensemble.py` (default) and written as `export/candidate_c2` by every export. See section 7. |
| `folds/folds_K5_seed2026.json` | The fold assignment: stratified by (tick class, in-H), deterministic. |
| `cache/epoch5.npy` | Epoch5 raw-head predictions for all 1873×20000 valid rows. Built here, 157 s. |

**What a run writes.** Each run creates `runs/<name>_<YYYYmmdd_HHMMSS>/` (created with `exist_ok=False`) containing:
- `config.json`, `split.json`, `optimizer_info.json`
- `log.txt` and `metrics.jsonl`, one record per epoch with WP and Δ against the base plus its bootstrap
- `checkpoints/epochNNN.pt`, holding the raw weights, the EMA shadow, optimizer, scheduler and scaler state, and arch/config/split. Keys are compatible with `trainer_resume.py`.
- `oof/groups.npy` and `oof/ema_epochNN_pred.npy` (float32, n×20000×2)
- `export/model.onnx`, `export/candidate_ort(.zip)`, `export/candidate_c(.zip)` and `export/export_info.json`

**Safety rules, enforced in code:**
- The scripts refuse any output path with an `artifacts_*` or `submission*` component, anything under `datasets/`, and anything inside the repo outside this folder.
- They refuse to overwrite an existing file.
- `sys.dont_write_bytecode` is set before any repo module is imported.
- Nothing uploads or submits anything.

## 2. Defaults and where they come from

| | ft_valid default | Source |
|---|---|---|
| init | `--init ckbest` (EMA shadow) or `epoch5` | `ckbest` keeps optimizer moments (`--optimizer-state load`) |
| data | valid only; one of `--folds 5 --fold i`, `--fold H` or `--final` | jy447 notes |
| loss | weighted MSE with w = abs(clip(y))·(1[scored] + 0.1·1[unscored]); + 0.15·(1 − wPearson); normalised per batch | metric (w = abs(y)), jy447 (u = 0.1) |
| optimizer | AdamW lr 2e-4, wd 1e-4, betas (0.9, 0.98), clip 1, batch 32, chunk 1000, 6 epochs, 5% warm-up, cosine to a 3% floor, EMA 0.999 | jy447; trainy |
| aux heads | off (`--aux` turns on the trainy jump/delta terms at 0.05 each) | — |

`train_member.py` defaults are exactly `trainy.py --epochs 5`, with two documented differences: the shuffle seeding, and a blocked EMA-feature scan that is within 2.9e-6 of trainy's loop. It skips the α/β grid on H, which was worth +2.4e-5.

## 3. Validation evidence (measured; nothing was trained)

| Check | Result | Where |
|---|---|---|
| `py_compile` of all 16 `.py` files | OK | `runs/dryrun_checks_*/dryrun_checks.json` |
| state_dict keys and parameter order vs `trainy.ResConnectomeAuxiliaryGRU` | identical (34 tensors) | same |
| forward vs trainy, eval mode and train mode (same dropout seed) | max abs diff **0.0** | same |
| loss vs `trainy.auxiliary_jump_delta_loss` | max abs diff on any part ≤ 6e-8, including a chunk with warm-up rows | same |
| LR schedule vs trainy formula | identical; final LR 1.2e-5 | same |
| EMA shadow and AdamW state of `checkpoint_best.pt` load; no step taken | OK (Adam step 7636). Head-only trains 8,386 params. | same |
| official evaluator on H: ckbest cache | **0.6740255**, matching the stored 0.6740249 | same |
| official evaluator on H: new epoch5 cache | **0.6719474**, matching the logged 0.671948. Moments-based WP agrees to 1e-15. | same |
| my GPU predictions vs `errors/cache/ckbest.npy` | max abs diff 8.3e-7 on 4 H sequences | (interactive) |
| `cache/epoch5.npy` vs `recipe/holdout_preds.npz` | mean abs diff 2.7e-5, max 3.8e-4. The recipe agent ran cuDNN with TF32 on: its ckbest predictions differ from the TF32-off errors cache by the same 2.9e-5 / 4.8e-4. | same |
| **epoch5 export** (α 1.15/1.05, β 0.13/−0.01): 104 nodes, no Where/Less | on 2 full H sequences: ONNX vs torch ≤ 4.1e-6; ONNX vs cache ≤ 4.2e-6; C package vs ONNX 2.4e-6 with the C engine selected; ORT package and rebuilt LB solution (`recipe/rebuilt_epoch5`) vs ONNX exactly **0**. `weights.npz` is byte-identical (md5 f39d2a13…) to the critic-verified `critic/solc_epoch5`. | `runs/export_epoch5_*/parity.json` |
| **ckbest export** | ONNX vs torch ≤ 2.6e-6; vs cache ≤ 2.5e-6; C vs ONNX ≤ 2.3e-6; WP identical to 7 decimals. Direct state_dict→engine weights equal the ONNX-name route (`make_solution.py`) exactly (0.0). | `runs/export_ckbest_*/parity.json` |
| `ft_valid --dry-run`: fold H, K5 folds 0–4, head-only from epoch5, `--final --aux` | All of these passed: <br>• run dirs created; <br>• folds 375/375/375/374/374 with balanced classes and H share; <br>• numpy re-computation of the weights agrees to 9e-9; warm-up weight 0; with u = 0.1, scored rows (8–11% of rows) carry 45–61% of the weight; <br>• losses finite; <br>• weights unchanged (digest); <br>• OOF saved; checkpoint saved with optimizer and EMA; <br>• export parity 1.2e-6. | `runs/ft_*_DRY_*` |
| `run_kfold.py --dry-run` → `gate.py` | 5 folds → 20 sequences; Δ vs ckbest cache = 0.00000 (unchanged weights reproduce the cache); a partial fold set is refused; `--runs2` self-compare gives Δ = 0 | `runs/gate_DRYREHEARSAL_*` |
| `train_member --dry-run`: default, h192, h256 `raw_std` without in-norm with `wmse_pearson` and `valid-scored-u` | passes; ONNX vs torch ≤ 5e-7; C package ≤ 8e-7. Untrained models are packaged correctly now that weights come from the state_dict and not from ONNX names, which the exporter de-duplicates. | `runs/member_*_DRY_*` |
| `package_ensemble --fp16` (ckbest + epoch5) | C engine selected; ensemble vs torch member mean 2.2e-4, as expected from fp16 weights | `runs/ensemble_*` |
| resume from a toolkit checkpoint; re-export a toolkit checkpoint | loads; parity 2.6e-6 | `runs/resume_test_DRY_*`, `runs/reexport_*` |

**Gate noise, measured on cached models** (`noise_check.py`). SE of a Δ between two models is 0.0017–0.0018 on H (256 sequences) and **0.0006–0.0008** on all 1873, about 2.5× tighter.

**Contamination warning, measured.** cklatest − ckbest is −0.0024 on H but **+0.0037 on R**, because more epochs means more memorisation of R. Every existing base trained on R, so Δ_R in the gate is biased toward the base. Since the fine-tuned fold model never trains on its eval fold, this makes Δ_R conservative for detecting a fine-tune gain (hypothesis). Use Δ_H as the clean check. Do not decide on Δ_all: the bias is about as large as the thresholds (mdn − ckbest: −0.0014 on H vs −0.0046 on R). Use the revised rule in §4 step 2, and the opposite-sign temporal-neighbour bias in §6. A fully clean full-valid gate needs a train-only base (section 4, step 5).

**Timing.** `bench_forward.py` and two re-measurements; the GPU was shared with other agents, so the spread is large.
- trainy's 42 min/epoch (3.30 s/batch) breaks down into:

  | Component | Time per batch |
  |---|---|
  | GPU Python EMA-feature loop | **2.0 s** |
  | reading 16 sequences | 0.45–0.93 s |
  | forward | 0.11–0.12 s |
  | backward + optimizer (remainder) | → k = (fwd + bwd + step)/fwd ≈ 3–8 |
- Toolkit pipeline: the blocked EMA takes 0.08–0.09 s/batch and reads are prefetched at 0.01–0.05 s/sequence (NVMe).
- Forward time per batch:

  | Hidden | B = 16 | B = 32 |
  |---|---|---|
  | 128 | 0.11–0.30 s | 0.15–0.34 s |
  | 192 | 0.29–0.39 s | 0.38–0.49 s |
  | 256 | 1.1–1.2 s (AMP) | **4.3–5.4 s with AMP** (cuDNN slow path), 1.24 s fp32 |

  For H = 256, use B = 16 with AMP or B = 32 with `--no-amp`.
- Activation memory per chunk at B = 32, H = 256: 0.66 GB.
- Each process sits at about 2.2 GB RSS, mostly the CUDA context; budget about 3–3.5 GB at B = 32.

## 4. Recommended sequence (needs your approval: these commands train)

Before anything else, copy `artifacts_resgru_auxiliary\resgru_auxiliary_epoch5.pt` and `checkpoint_best.pt` outside the repo. The toolkit never writes there, but other scripts in `src/` do.

| # | Command | Estimated GPU time | Go / no-go |
|---|---|---|---|
| 1 | `python ft_valid.py --init ckbest --fold H` (fine-tune on R, judge on H; logs Δ vs the ckbest cache with a bootstrap every epoch) | 6 × (0.4–2.4 + 0.3) min ≈ **5–17 min** | Informative only: H's SE is 0.0017. Continue to step 2 unless Δ_H < −0.004 (clearly harmful). |
| 2 | `python run_kfold.py --tag ftA -- --init ckbest` (5 folds with the defaults above, then the gate vs ckbest and epoch5) | 5 × 5–17 min ≈ **0.4–1.5 h** | *(Rule revised by review, see the note below the table.)* **Go** if Δ_R ≥ +0.0015 (Δ_R is biased against the fine-tune, so a positive value is conservative) **or** Δ_H ≥ +0.0035 (≈ 2 SE, clean). **Stop** only if Δ_H ≤ 0 **and** Δ_R ≤ −0.003. Anything in between is **ambiguous**: the R-contamination bias (≈ 0 to −0.003, measured scale below) is as large as the old +0.001/+0.002 thresholds on Δ_all, so Δ_all alone must not decide. Resolve with step 5 (train-only base) or one LB probe. |
| 3 | Variants, each a full K-fold run; compare paired with `python gate.py --runs "runs/kfold_ftB_f*" --runs2 "runs/kfold_ftA_f*"`: <br>`-- --init ckbest --lr 1e-4` <br>`-- --init ckbest --head-only --lr 1e-3` <br>`-- --init ckbest --u 0.3` <br>`-- --init epoch5` <br>Pick the epoch count with `gate.py --epoch 3` (per-epoch OOF is saved, so no extra run is needed). | 0.4–1.5 h each | Keep a variant only if it beats A by ≥ +0.0015 paired, which is about 2 SE on 1873 sequences. |
| 4 | Final model: `python ft_valid.py --init ckbest --final --epochs <E*> <best flags>` → `export/candidate_c.zip` (C engine, parity-checked) and `candidate_ort.zip`. Its H score is **in-sample** (flagged). The estimate is the step-2/3 gate. | 5–17 min | Submit only on your decision. Expected LB ≈ LB(ckbest/epoch5) + Δ_all·(about 1; hypothesis). |
| 5 | Optional clean gate: `python train_member.py --name base_trainonly --no-include-valid`, then `make_base_cache.py --ckpt runs/base_trainonly_*/checkpoints/epoch005.pt --name base_trainonly`, then K-fold from that checkpoint with `--base-cache` and `gate --base cache\base_trainonly.npy`. Every row of all 1873 is then clean on both sides. | 0.5–2.7 h + 0.4–1.5 h | Use it if step 2 is borderline (+0.001 to +0.003) and Δ_R looks contaminated. |
| 6 | Members: `python train_member.py --name repro128 --seed 1`. A sanity check comes first: its H WP should land within about ±0.004 of epoch5's 0.6719 (seed variance unknown). <br>Then diverse members: <br>`--hidden 192 --seed 2` <br>`--hidden 256 --batch 16 --input raw_std --no-in-norm --loss wmse_pearson --seed 3` <br>Fine-tune each with step 4, then `package_ensemble.py --ckpts a b c --fp16`. | H128: 5–32 min/epoch → **0.5–2.7 h** for 5 epochs; H192: 12–41 min/epoch; H256 B16: 43–122 min/epoch | Ensemble a member only if the averaged prediction beats the best single member on H by ≥ +0.002 paired. Existing models correlate at 0.977–0.989 and gave ≤ +0.0012. Probe the platform's C-engine time first (`critic/solc_epoch5.zip`) before relying on K = 3–4 fp16 members. |

The time ranges come from forward-only measurements times k = 3–8. Each run prints s/batch every 20 batches, so extrapolate from the first minute of a real run.

## 5. Caveats

- **Optimizer state.** Loading ckbest's AdamW state starts from the moments of the raw-weight trajectory, while the fine-tune starts from the EMA weights, which are the evaluated weights (0.674). `--init-weights raw` starts from the raw weights; the base cache then no longer matches (`--base-cache none`). `epoch5.pt` has no optimizer state and an untrained `head_delta`, which only matters with `--aux`.
- **Determinism.** Seeds and cuDNN flags are set, with `use_deterministic_algorithms(warn_only=True)`. The cuDNN GRU backward may still be non-deterministic, so bitwise repeatability of training is not guaranteed.
- **Raw-input variant.** `raw_std` members keep the `stream_features[1,1,336]` ONNX interface: the model uses the first 112 columns. The legacy C engine (`engine_pkg/`) only takes `stream`, 2-layer, H % 64 == 0 models. Since 2026-10-26, **engine2** (section 7) runs every variant in C, and `package_ensemble.py` uses it by default.
- **`--final` runs** cannot be gated (`gate.py` refuses them).
- **K-fold estimates the procedure, not the final model.** The fold models are trained on 4/5 of valid, while the final model trains on all of it.

## 6. Review notes (adversarial review, `scratchpad/review_ftprep/`)

- **Valid sequences are contiguous time windows (measured).** 377 mutual last-row→first-row links pass a strict rule (distance below the 0.1 % point of the null, identical targets at the junction, same tick class; the same rule on a last→last null finds 2). 661 of 1,873 sequences (35 %) sit in chains of up to 6 windows. Without the target rule: 319 pairs are closer than any null pair ever is (null minimum 1.7), and at such junctions targets are identical in 97–100 % of cases vs 5 % for random pairs. Successors are unique and not in row-group order. Detection is conservative: among undetected nearest neighbours 44 % still have identical junction targets, so the true share of linked sequences is higher. Scripts: `review_ftprep/adjacency_check.py`, `review_ftprep/chain_folds.py`.
  - The K5 folds above split 77.5 % of these links, so a fold model is fine-tuned on the immediate temporal neighbour of many eval sequences. That biases Δ **upward** (regime/level leakage), opposite to the R-contamination bias. Whether it is also "real" on the test set depends on whether test windows interleave with valid windows (unknown).
  - Chain-grouped folds that keep linked sequences together: `review_ftprep/folds_K5_chain2026.json`. Use with `run_kfold.py --tag ftA_chain -- --init ckbest --fold-file <that path>` and compare with the standard folds: the difference estimates the neighbour-leak share of the gain.
  - The H/R split itself is affected: 78 detected links join an H sequence (71 of 256) to an R sequence that every base model trained on. Measured effect on the base models: none detectable. The gain over the train-only starter baseline is not larger on linked H sequences (diff-in-diff ckbest −0.004, epoch5 −0.001, SE ≈ 0.010; `review_ftprep/neighbor_leak_check.py`). A valid-only fine-tune concentrates on these windows, so its leak can still be larger. That is what the chain-fold comparison measures.
- `run_kfold.py` now gates against the `--init` model (it used ckbest even for `-- --init epoch5`) and refuses to start when the init has no base cache; `gate.py` refuses to pool fold runs whose training settings differ and warns on dry-run OOF.
- `train_member.py --valid-scored-u u` with the default per-chunk normalisation scales every valid row by 1 (scored) or u (unscored) while train rows keep weight 1. At u = 0.1 a valid sequence carries about 0.19× the weight of a train sequence, so valid's share of the loss drops about 5×. That is probably the opposite of the intended emphasis on the valid regime. Pair it with up-weighting, or use `ft_valid.py` after training.
- Before submitting a `--final` candidate, run `export_ckpt.py --ckpt <final checkpoint> --parity-groups H:2` (full 20k-row parity). The in-run export checks only 2,000 rows of one sequence.

## 7. Variants & engine2 (structurally different ensemble members)

Added 2026-10-26. Nothing was trained: every check below is forward-only. **Caution (review):** on Windows `CUDA_VISIBLE_DEVICES=""` is dropped from the process environment, so the GPU stays visible; the `train_member --dry-run` checks in 7.4 (d) logged `device cuda` (forward only, small). Use `CUDA_VISIBLE_DEVICES=-1` to force the CPU.
The originals of every changed file are in `_orig_backup/`.

### 7.1 What exists

| Variant | Flag (`train_member.py`) | Model input | Notes |
|---|---|---|---|
| stream (default) | `--input stream` | `[x, dx, x-ema(0.1)]`, 336 columns | unchanged: same state_dict, ONNX bytes, predictions (tested) |
| V1 raw_std | `--input raw_std` | `clamp((x-mean)/std, ±8)`, 112 columns | mean/std from 64 train sequences (`--std-seqs`), stored as buffers; `--no-in-norm` optional |
| V2 multiscale | `--input multiscale --ema-alphas 0.1,0.01,0.002` | `[x, dx, x-ema(a1), …, x-ema(ak)]`, 112·(2+k) columns | 1–8 rates; rates are kept in `arch` and in a float64 `feat_alphas` buffer |
| V3 plain blocks | `--block plain` | any input | GRU stack without the per-block LayerNorm and the highway gate; `--no-out-norm` also drops the final LayerNorm (with `--no-in-norm` the model has no normalisation layers) |

The flags combine freely with each other and with `--hidden`, `--layers` (1–4) and `--head-dim` (multiple of 64).

**How the EMA features are computed.** Both trainer and engines start with `ema_0 = x_0` and update `ema_t = ema_{t-1} + a·(x_t − ema_{t-1})`.
- **stream:** the float32 recurrence, exactly as before.
- **multiscale:** the recurrence runs in float64 and `dev = float32(x − ema)`. In float32, a slow EMA drifts from the true value: the float32 recurrence differs from float64 by 5.9e-6 at a = 0.01 and 2.7e-5 at a = 0.0005, measured on 4 valid sequences.
- **Training** uses the blocked fp32 scan (`multiscale_fast_torch`). It stays within 1.2e-6 of the deployed features for the default rates, and within 1.4e-6 for rates down to 0.001.
- **Evaluation and export** (`predict_groups`, `exact_features_np`) use the deployed arithmetic bit for bit, computed chunk by chunk to save memory.

**Checkpoints are self-describing.** The checkpoint's `arch` gains `ema_alphas`, `block` and `use_out_norm`, but only for non-legacy models, so legacy `arch` dicts are unchanged.
`load_checkpoint` and `engine2/make_solution.py` read the architecture from the first source that exists:
1. `ckpt['arch']`;
2. the run's `config.json`;
3. inference from the state_dict.

### 7.2 Commands

Train (each command is a real training run, so it needs your go). `fastrun.py --workers 6` can wrap any of them.
```
python train_member.py --name ms128_s11   --input multiscale --ema-alphas 0.1,0.01,0.002 --seed 11 --fp16-pkg
python train_member.py --name rawpl128_s12 --input raw_std --block plain --seed 12 --fp16-pkg
python train_member.py --name rawnn128_s13 --input raw_std --block plain --no-in-norm --no-out-norm --seed 13 --fp16-pkg
python train_member.py --name mspl128_s14  --input multiscale --block plain --seed 14 --fp16-pkg
```
Add `--dry-run` for a forward-only rehearsal (about 12 s on the CPU).

At the end of each run, `export/` contains:
- `model.onnx`: opset 14, no `lerp`/`Where`;
- `candidate_ort(.zip)`;
- `candidate_c2(.zip)`: the **engine2** package, for every variant;
- `candidate_c(.zip)`: the legacy engine_pkg package, only for stream/highway models.

Re-export or verify any checkpoint on full sequences:
```
python export_ckpt.py --ckpt runs/<run>/checkpoints/epoch005.pt --fp16-pkg      # --engine both|engine2|legacy
```
Package a mixed ensemble. Member 0 is also the ORT fallback, so put epoch5 first:
```
python package_ensemble.py --ckpts epoch5 runs/m1_h192_s2_20261026_135613/checkpoints/epoch005.pt runs/<ms128 run>/checkpoints/epoch005.pt --fp16 --name e5_m1_ms --check-groups 2
    # options: --member-weights 0.5,0.25,0.25  --fallback-members 1  --probe N  --engine legacy  --calib auto|ckpt|none
python engine2/make_solution.py OUT_DIR <ckpt.pt|model.onnx|random:H:seed:input=multiscale,block=plain> ... --fp16 --weights w0,w1,... --check-rows 600
```

**Calibration.** `package_ensemble --engine engine2` applies each checkpoint's `cal_alpha`/`cal_beta`, for example epoch5's 1.15/1.05 and 0.13/−0.01.
The legacy path keeps its old behaviour and applies none.

### 7.3 engine2 (`engine2/`)

| File | Purpose |
|---|---|
| `gru_engine.c` | Generalisation of the hardened engine, API 4. See below. |
| `solution_template.py` | Same start-up ladder as the hardened engine (child-process self-test, then a float64 reference check of every member and of the weighted mean); see below for what changed. |
| `e2_extract.py` | Configs, weight extraction from state_dicts (all variants) and legacy ONNX (stream/highway only), an independent float64 torch module for verification, and random members. |
| `e2_graph.py` | The ORT fallback graph. Features are computed in-graph. The float64 EMA is carried in the float32 state as a hi/lo pair. |
| `e2_package.py`, `make_solution.py` | The packager and its CLI. Output is deterministic, and it refuses to overwrite. |

**`gru_engine.c`** computes the feature bank once per row:
- x and dx;
- one EMA per distinct (rate, precision);
- per-member raw standardisation.

Members read their input segments in place (no copy). Each member can have its own variant, block type, norms, 1–4 layers, H (a multiple of 64, up to 512), Hd and output weight. Matrices can be stored in fp16 (`-DWF16`).

**`solution_template.py`** changes from the hardened engine:
- non-finite inputs are replaced by the previous row on both paths;
- NaN guards;
- the `ctypes` import is inside the guarded path.

**Fallback.** The ORT fallback holds `FALLBACK_MEMBERS` members, member 0 by default. If the C engine is unavailable, an ensemble silently becomes member 0. A fallback with 2 or more members does not fit in 60 min.

### 7.4 Evidence (CPU, forward only; scripts and logs in the session scratchpad `variants/`)

| Test | Result |
|---|---|
| (a) Backward compatibility, old vs new `nextlib` on epoch5.pt, checkpoint_best.pt, m1 `epoch002.pt` and the pilot ft checkpoint | Identical: state_dict, arch, meta, step-ONNX md5 (byte-identical), legacy engine weights, `predict_groups` (max \|Δ\| 0.0) and training features. |
| (a) engine2 vs the verified `solc_epoch5_SCORED_0.65662.zip`, 2 full H sequences, official-style loop | max \|Δ\| **0.0** (bit-identical), same WP. |
| (a) engine2 vs the legacy engine_pkg package (ckbest, m1, pilot; fp32 and fp16) | max \|Δ\| **0.0** in every case. |
| (b) 8 variants, random init, raw_std with real input stats, 2 full H sequences: torch fp32 vs float64 reference vs step ONNX vs C package vs ORT fallback | Every pairwise max \|Δ\| ≤ **7.7e-7**. fp16 C package vs the fp32-weight reference ≤ 4.0e-4. Multiscale ORT step package ≤ 5.5e-7. |
| (c) Mixed fp16 ensemble (epoch5 + random multiscale H192 + random raw_std-plain H128, weights 0.5/0.25/0.25) | **C engine selected.** Output vs the weighted mean of the float64 member references ≤ 1.2e-6; vs the fp32 torch members ≤ 2.4e-4. Each member ≤ 2.3e-6. `make_solution.py` CLI = `package_ensemble.py` (0.0). Forced fallback = member 0 (1.9e-6). The EMA shadow was applied, and `arch` was read from config.json (clamp 5.0). |
| (d) `train_member --dry-run` for 7 variant combinations, plus `ft_valid --dry-run` from a multiscale checkpoint | All exit 0 with weights unchanged. ONNX vs torch ≤ 5.1e-7. engine2 package selected C, ≤ 8.0e-7 (fp16 run 1.6e-4). |

### 7.5 Timing

Method: per-row ratio to the vanilla baseline, interleaved, pinned to one P-core at high priority, official DataPoint loop, 6,000 rows, 12 repetitions per run.
- Median of 2 pooled runs. m1 was training on the GPU at the same time, so the absolute µs are noisy and only the ratios mean anything.
- Platform minutes are estimated as 9.4 + 24 × ratio.
- Random weights stand in for untrained members; time depends only on shape. m1 is its real H192 checkpoint.

| Config (C engine, official DataPoint loop) | run 2 median | run 3 median | **pooled median** (24 reps) | IQR (pooled) | platform min = 9.4 + 24 r |
|---|---|---|---|---|---|
| baseline (vanilla ORT GRU) | 1.000 | 1.000 | **1.000** | 1.000-1.000 | 33.4 |
| legacy verified epoch5 C fp32 (solc zip) | 0.334 | 0.325 | **0.328** | 0.325-0.333 | 17.3 |
| e2 epoch5 fp32 K=1 | 0.314 | 0.316 | **0.314** | 0.312-0.317 | 16.9 |
| e2 epoch5 fp16 K=1 | 0.346 | 0.349 | **0.347** | 0.345-0.350 | 17.7 |
| single stream/highway H128 fp16 | 0.351 | 0.351 | **0.351** | 0.347-0.356 | 17.8 |
| single stream/plain V3 H128 fp16 | 0.296 | 0.305 | **0.299** | 0.296-0.305 | 16.6 |
| single raw_std/highway V1 H128 fp16 | 0.331 | 0.327 | **0.329** | 0.325-0.332 | 17.3 |
| single raw_std/plain V1+V3 H128 fp16 | 0.270 | 0.270 | **0.270** | 0.269-0.273 | 15.9 |
| single multiscale/highway V2 H128 fp16 | 0.378 | 0.375 | **0.377** | 0.372-0.381 | 18.4 |
| single multiscale/plain V2+V3 H128 fp16 | 0.322 | 0.322 | **0.322** | 0.317-0.326 | 17.1 |
| single stream/highway H192 fp16 | 0.612 | 0.609 | **0.612** | 0.605-0.623 | 24.1 |
| single stream/plain V3 H192 fp16 | 0.493 | 0.494 | **0.493** | 0.486-0.500 | 21.2 |
| single raw_std/highway V1 H192 fp16 | 0.577 | 0.578 | **0.578** | 0.574-0.584 | 23.3 |
| single raw_std/plain V1+V3 H192 fp16 | 0.458 | 0.458 | **0.458** | 0.454-0.464 | 20.4 |
| single multiscale/highway V2 H192 fp16 | 0.648 | 0.650 | **0.649** | 0.645-0.658 | 25.0 |
| single multiscale/plain V2+V3 H192 fp16 | 0.531 | 0.532 | **0.531** | 0.526-0.538 | 22.1 |
| ens epoch5+m1(H192) fp16 | 0.998 | 0.920 | **0.952** | 0.920-0.997 | 32.3 |
| ens epoch5+m1+V2 H128 fp16 | 1.396 | 1.397 | **1.397** | 1.377-1.415 | 42.9 |
| ens epoch5+m1+V1/V3 H128 fp16 | 1.182 | 1.181 | **1.182** | 1.172-1.215 | 37.8 |
| ens epoch5+m1+V2 H192 fp16 | 1.815 | 1.845 | **1.825** | 1.784-1.871 | 53.2 |
| ens epoch5+m1+V1 H128 fp16 | 1.281 | 1.300 | **1.288** | 1.274-1.314 | 40.3 |
| ens epoch5+m1+V2/V3 H128 fp16 | 1.279 | 1.285 | **1.281** | 1.261-1.317 | 40.1 |

ORT fallback (forced `SOLUTION_ENGINE=ort`; separate run, 7 reps x 4,000 rows):

| Fallback config | ratio median | platform min |
|---|---|---|
| legacy verified zip, forced ORT fallback (epoch5) | 1.349 | 41.8 |
| engine2 epoch5 fp32, forced ORT fallback | 1.424 | 43.6 |
| engine2 epoch5 fp16, forced ORT fallback | 1.497 | 45.3 |
| engine2 ens e5+m1+V2 H128 (fallback = e5) | 1.463 | 44.5 |
| engine2 multiscale/highway H128 fp16, fallback | 1.892 | 54.8 |
| engine2 raw_std/plain H128 fp16, fallback | 1.068 | 35.0 |

**Reading the table:**
- **Block type.** Plain blocks cost 15 % less than highway at H128 (0.299 vs 0.351) and 19 % less at H192 (0.493 vs 0.612).
- **Input.** raw_std is the cheapest (raw_std-plain H128: 0.270). multiscale adds about +0.026 at H128 and +0.037 at H192, from its 560-wide input projection.
- **engine2 vs legacy.** engine2 runs epoch5 as fast as the platform-verified legacy package (0.314 vs 0.328).
- **Ensembles within the ≤ 1.3–1.4 unit budget:**

  | Ensemble | Ratio | Platform min |
  |---|---|---|
  | epoch5 + m1 + raw_std-plain H128 | 1.18 | 37.8 |
  | epoch5 + m1 + raw_std H128 | 1.29 | 40.3 |
  | epoch5 + m1 + multiscale-plain H128 | 1.28 | 40.1 |
  | epoch5 + m1 + multiscale-highway H128 | 1.40 | 42.9 (budget edge) |
  | epoch5 + m1 + multiscale H192 | 1.83 | 53.2 (**over budget**) |
- **Fallback.** Keep epoch5 as member 0. Its fallback is 1.42–1.50, 43.6–45.3 min; the legacy package's is 1.35. A multiscale member 0 would fall back at 1.89 (≈ 55 min).

### 7.6 Open risks

- **engine2 has not run on the platform or on Linux.** It reproduces the platform-verified package bit for bit for epoch5 on Windows/gcc 16. The new code paths (float64 bank, raw_std, plain blocks, mixed H) are covered by the start-up self-test, which runs in a child process and falls back to ORT on any mismatch.
- **3-member fp16 ensembles hold 2.4–2.7 MB of weights** (epoch5 0.63, m1 1.33, raw_std-plain H128 0.44, multiscale H128 0.68), more than this P-core's 2 MB L2. The platform's cache may differ, so check the duration of the first ensemble submission against the table.
- **GPU memory for multiscale training.** The input tensor is B × 20,000 × 560 floats: 1.43 GB at B = 32, compared with 0.86 GB for stream, plus about 0.9 GB transient per rate during the blocked scan. This is estimated, not measured on the GPU (the GPU was busy). Use B = 16 if the GPU is short on memory. (Review: measured during the real m2 run, multiscale H128, B = 32: 2.76 GB.)
- **Slow rates (a < 5e-4).** The training-feature error grows: the blocked scan is 2.0e-6 from float64 at a = 5e-4, measured. Stay at ≥ 1e-3 unless you re-measure.
- **raw_std `clamp_value` cannot be inferred** from a bare state_dict. It comes from `arch` or `config.json`; the default is 8.

### 7.7 Review notes (adversarial review, `scratchpad/review_variants/`)

Everything below is forward-only. The tests ran on explicit CPU devices (`CUDA_VISIBLE_DEVICES=-1` once the caveat
above was found). One exception: a `train_member --dry-run` saw the GPU (forward only, 80 MB, while m2 trained).

- **Backward compatibility holds.** epoch5 packaged by engine2, both by the `package_ensemble` toolkit path and by the
  `make_solution.py` CLI, is bit-identical to `solc_epoch5_SCORED_0.65662.zip` on 2 more H sequences (H[77], H[211]),
  with the same WP. m1 `epoch001`–`epoch005`: old and new `nextlib` load identical state_dicts and meta; engine2 vs
  torch is ≤ 1.4e-6 at fp32 and ≤ 3.0e-4 at fp16. The engine2 fp16 package of m1 `epoch005` is bit-identical to m1's
  own `export/candidate_c` (built by the running process through `engine_pkg/`) on 2 H sequences.
- **Independent reference.** A float64 numpy reference written from the spec and the torch state_dict (torch gate
  order). It was run on a 7-member mixed package: epoch5 plus 6 perturbed random members covering every variant,
  H 64–256, 1–3 layers, head 64/128, custom rates, clamp 5, calibration and unequal weights. Over 2 full H sequences
  back to back:
  - every member ≤ 3.5e-6, at fp32 and at fp16 (against fp16-rounded weights); the weighted output ≤ 1.1e-6;
  - the ORT fallback holding all 7 members ≤ 1.5e-6;
  - rows with NaN/inf are handled identically by the C engine and the fallback;
  - boundary sizes work (H 512, 4 layers, head 256, 8 EMA rates).
- **Features.** The deployed multiscale features equal the reference bit for bit. The training scan is ≤ 1.43e-6 from
  them at the default rates (7.1 says 1.2e-6), 0.95e-6 at a = 0.001 and 1.9e-6 at a = 5e-4. Perturbing future rows
  changes no earlier feature in either path (0.0).
- **Self-test mutation test.** Four injected engine bugs were all rejected and ORT was used: reversed bank order, no raw
  clamp, and dev taken before the EMA update (float32 and float64).
- **Timing re-measured.** 4 runs × 12 reps, interleaved with the baseline, pinned P-core; m2 was training, so the
  numbers are noisy.

  | Ensemble (fp16) | Pooled ratio | 9.4 + 24 r | Anchored to legacy |
  |---|---|---|---|
  | E0: epoch5 + m1 | 0.88 | 30.5 min | 33.5 min |
  | E1: + raw_std-plain H128 | 1.14 | 36.7 min | 40.5 min |
  | E2: + multiscale-highway H128 | 1.34 | 41.6 min | 45.9 min |

  The ratio scale depends on machine load. In these runs the verified legacy epoch5 package measured 0.274, against
  0.328 in 7.5 and about 0.31 platform-equivalent. The last column anchors to the platform-verified legacy package
  instead (16.85 min, of which 7.45 min is compute); there the ensembles cost 4.18× (E1) and 4.90× (E2) the legacy
  compute.
  - E1 fits under both estimates.
  - Treat E2 as over budget until a probe shows otherwise.
- **Calibration mismatch.** `package_ensemble --engine engine2` applies epoch5's calibration by default (×1.15/×1.05,
  +0.13/−0.01). `ens_eval.py` and the prediction caches use raw outputs, so the shipped ensemble weights epoch5 more
  heavily than the ensemble that was evaluated. If you chose the weights on raw outputs, use `--calib none`, or
  evaluate with the calibration applied.
- **Child self-test.** If the platform cannot run `python solution.py --selftest` for a reason unrelated to the engine
  (environment, imports), every build is rejected and the ensemble silently becomes member 0 through ORT (about 44 min).
  The platform-verified legacy engine never used a child process. Check the first engine2 submission's duration, or
  make it a `--signature` probe.
