# Lab run: new causal soft labels → 3×320 (Wunder "connectome" challenge)

**Goal:** remake the causal half of the pretraining labels from the two best causal teachers we have, then train
the current best model's exact recipe on them. That model scored LB 0.66505 (3×320 highway GRU). This is a
**training-only** job: nothing is uploaded or submitted. The results zip goes back to the laptop, which gates,
packages and decides.

- **Teachers:**
  - `S416`: a 3×416 pretrain, out-of-sample non-fine WP 0.6050.
  - The LB-best 3×320 pretrain: 0.6043.
- **Their mean:** 0.6051, against 0.6027 for the teachers behind today's labels.
- **Look-ahead half:** unchanged (`trainLA_LAe2e_la.npy`, weight 0.5).

## What is in this bundle

- `next/*.py`: the training toolkit, current versions. Overwriting older copies is fine.
- `next/lab_newlab.py`: the runner (everything below).
- `next/runs/ISW_S416_s42_20261111_203131/` and `next/runs/DBT_L3H320_s42_20261108_004503/`: the two teacher
  checkpoints (`checkpoints/epoch007.pt`), with their run configs.
- `next/labels/LABNEW_MD5.json`: checksums of the teachers and the label files.
- `next/folds/`: tick-class and fold files.

**Not in the bundle (850 MB each):** `next/labels/trainLA_LAe2e_la.npy` (required) and
`next/labels/trainBig2_causal_mean.npy` (only for `--control`).
- Both came with the earlier `lab_bundle_352.zip`. If that bundle is already unpacked on this machine, they are already in place.
- Otherwise, copy them from the laptop: `D:\wnn_connectome_starterpack\next\labels\`.

## Setup (same as the 3×352 lab run)

1. **Starter pack (dataset).** `wnn_connectome_starterpack/` must contain `datasets/train.parquet` (29.24 GB),
   `datasets/valid.parquet` (5.62 GB) and `utils.py`. Reuse the copy from the earlier lab run. Otherwise:
   - Linux / Git Bash: `curl -L https://files.wundernn.io/wnn_connectome_starterpack.tar.gz | tar -xz`
   - Windows: download that URL in a browser, then run `tar -xzf wnn_connectome_starterpack.tar.gz`.
2. **Unzip this bundle** into `wnn_connectome_starterpack/`, so that `next/` sits next to `datasets/` and `utils.py`.
   Overwrite when asked.
3. **Python environment.** Reuse the earlier venv, or make a new one with Python 3.10–3.12:
   - The RTX 50xx series needs the CUDA 12.8 build: `pip install torch --index-url https://download.pytorch.org/whl/cu128`
   - Then: `pip install numpy pandas pyarrow psutil scipy`
4. **Check.** From `next/`, run `python lab_newlab.py --check` (add `--control` if you plan to run the control).
   It must end with `CHECK_OK`: GPU visible, teacher and label checksums match, dataset present, ≥3 GB free disk.

## Run

From `next/`, run **`python lab_newlab.py --control --sat`** (the agreed run). It runs four steps:

1. **New labels.** `write_labels.py` passes once over all 10,607 train sequences and averages the two teachers, writing
   `labels/trainS4B_causal_mean.npy` (0.85 GB). It's resumable: rerunning continues where it stopped. Expect roughly
   15–30 min on an RTX 5080.
2. **Smoke test:** 2 training sequences and 2 fine-tune batches.
3. **Lane NEW:**
   - Pretrain: 7 epochs, batch 64, lr 6e-4, seed 42, with the held-out "H WP" printed after each epoch.
   - Then the fine-tune: lr 1e-4 on the 6-epoch schedule, stopped after epoch 3.
4. **Results:** `runs/labnew_results.zip`, a few hundred MB. **Bring this file back to the laptop.**

**Options:**
- `--sat`: after each lane's regular fine-tune, a second fine-tune from the same pretrain with the self-adaptive target
  (`--self-beta 0.8 --self-warm 1 --self-ramp 1`, otherwise identical, stopped after epoch 4) → `ftDNLsat_<lane>_H`.
  Adds about 30–40 min per lane. Reference (today's labels, laptop): epochs 1–4 0.67730 / 0.68009 / 0.68098 / 0.68010.
- `--control`: also train today's-labels control lane (the exact LB-best). With 2+ GPUs the lanes run on separate
  GPUs; with one GPU they share it. Use `--sequential` if memory runs out.
- `--collect`: rebuild the results zip from finished runs.
- `--skip-smoke`: skip the smoke test.

**Progress:** `runs/labnew_chain.log` (markers `LABELS_DONE`, `SMOKE_OK`, `LANE_NEW_DONE`, `LABNEW_DONE`).
- Each step's log is `runs/labnew_<step>_try<n>.log`; training prints `s/batch` and `gpu …GB` every 20 batches.
- **Expected total time:** about 2.5–3.5 h on one RTX 5080: labels plus about 2 h pretrain plus about 30 min fine-tune.
  On a 5090 the pretrain took about 6 min per epoch.
- **Reference numbers** (today's labels, same recipe, 5090): pretrain H at epoch 7 0.67662; fine-tune epochs 1–3:
  0.67735 / 0.68034 / 0.67969.

## Rules

- **Do not change any training hyperparameter or flag.** The point is an exact comparison: only the causal label
  file differs. Batch 64 must stay.
  - If memory runs out, use `--sequential` rather than a smaller batch.
  - If a step fails twice, stop and report the error from its log.
- **Do not upload, submit or share anything.** The only output is `runs/labnew_results.zip`.
- **Keep the machine awake and plugged in** for the whole run.
- **One GPU job per GPU.** Don't start other GPU work on the same card while this runs.
