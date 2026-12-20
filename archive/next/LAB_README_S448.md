# Lab run: S448, the S416 recipe at 3×448 (Wunder "connectome" challenge)

**Goal:** train one bigger model on the recipe of S416 (3×416, instrument-swap augmentation 0.5, dropout 0.2), our best
single pretrain. Capacity has been the lever that keeps transferring to the leaderboard, and the new int4 engine now runs a 3×448
inside the time limit on every platform host. **Training only:** nothing is uploaded or submitted. The results zip goes back to
the laptop, which packages, times and gates it.

## Two zips

- `lab_bundle_s448.zip` (small): `next/*.py` (current toolkit; overwrite older copies), `next/lab_s448.py` (the runner),
  `next/folds/`, checksums `next/labels/LABS448_MD5.json`, and the swap-label sidecars (`next/labels/trainSWAP_*.json`,
  `_done.npy`, `_manifest.json`).
- `lab_data_s448.zip` (2.5 GB):
  - `next/labels/trainSWAP_causal_mean.npy` and `next/labels/trainSWAP_la.npy`: the soft labels for the swapped sequences.
  - `next/cache/iswap_a6_train.npy`: the rebuilt a6 marker column for the swapped sequences.

**Also needed (already on the lab PC from the earlier runs):** `next/labels/trainBig2_causal_mean.npy` and
`next/labels/trainLA_LAe2e_la.npy`. The check step verifies all five big files by md5.

## Setup

1. **Unzip both zips** into the `wnn_connectome_starterpack/` folder, so that `next/` sits next to `datasets/` and `utils.py`.
   Overwrite when asked.
2. **Python environment:** use the same venv as the earlier lab runs (CUDA 12.8 PyTorch for RTX 50xx, plus numpy, pandas,
   pyarrow, psutil, scipy).
3. **Check.** From `next/`, run `python lab_s448.py --check`. It must end with `CHECK_OK`.

## Run

From `next/`, run **`python lab_s448.py --sat`** detached, so it survives the session. It runs four steps:

1. **Smoke test:** 2 training sequences and 2 fine-tune batches.
2. **Pretrain `ISW_S448_s42`:** 7 epochs, batch 64, lr 6e-4, seed 42, 249 batches per epoch (the swap adds 5,304
   sequences). The held-out "H WP" is printed after every epoch.
3. **Fine-tune `ftISW_S448_H`:** lr 1e-4, the 6-epoch schedule stopped after epoch 3. With `--sat`, then the self-target
   fine-tune `ftISWsat_S448_H` (β 0.8, stopped after epoch 4).
4. **Results:** `runs/labs448_results.zip`. **Bring this file back to the laptop.**

**Progress:** `runs/labs448_chain.log`; each step logs to `runs/labs448_<step>_try<n>.log`, with `s/batch` and `gpu …GB`
every 20 batches. GPU memory is about 6 GB.

**Expected time:** about 1.5–2.5 h for the pretrain on an RTX 5080, plus about 40 min per fine-tune. On a 5090 sharing
the GPU with another lane, S416 took 1.7 s/batch.

**Reference H WP:**
- S416 pretrain: e1 0.67286, e2 0.67502, e7 0.67716.
- LB-best 3×320: pretrain e7 0.67662; fine-tune e1–e3 0.67735 / 0.68034 / 0.67969.

## Rules

- **Don't change training flags.** Batch size may differ only if memory forces it; if it does, say so.
- **Do not upload, submit or share anything.**
- **Keep the machine awake and plugged in.**
- **One GPU job per GPU.**
