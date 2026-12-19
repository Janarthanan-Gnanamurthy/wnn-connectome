# Lab run: 3×352 highway GRU (Wunder "connectome" challenge)

**Goal:** train one candidate model on the exact recipe of the current best submission (LB 0.66505, a 3×320 highway GRU), only wider (3×352). Train a 3×320 control on the same machine as well, so the two can be compared without GPU differences. Training only: **nothing is uploaded or submitted anywhere.** The results zip goes back to the main laptop, which packages and evaluates it.

## What is in this bundle

- `next/`: the training toolkit.
  - `train_distill.py`: pretraining.
  - `ft_valid.py`: fine-tuning.
  - `nextlib.py`, `trainloop.py`, `softlabels.py`, …
  - `lab_352.py`: the runner.
- `next/labels/`: the two soft-label files, 850 MB each, with `LABELS_MD5.json`.
- `next/folds/`: tick-class and fold files.

## Setup

1. **Starter pack (dataset).** Download and extract it. It is 33.7 GB and creates a `wnn_connectome_starterpack/` folder containing `datasets/train.parquet` (29.24 GB), `datasets/valid.parquet` (5.62 GB), `utils.py`, …
   - Linux / Git Bash: `curl -L https://files.wundernn.io/wnn_connectome_starterpack.tar.gz | tar -xz`
   - Windows without bash: download the same URL in a browser, then run `tar -xzf wnn_connectome_starterpack.tar.gz` (tar ships with Windows 10+).
   - If the starter pack is already on this machine, reuse it.
2. **Unzip this bundle** so that `next/` sits directly inside `wnn_connectome_starterpack/`, next to `datasets/` and `utils.py`. The code finds the data as `../datasets` from `next/`. Otherwise, set the environment variable `WNN_REPO` to the starter-pack folder.
3. **Python environment.** Use Python 3.10–3.12 and a fresh virtual environment.
   - The RTX 50xx series (Blackwell) needs a CUDA 12.8 build of PyTorch:
     `pip install torch --index-url https://download.pytorch.org/whl/cu128`
   - Then: `pip install numpy pandas pyarrow psutil scipy`
4. **Check.** From `next/`, run `python lab_352.py --check`. It must end with `CHECK_OK`: torch sees the GPU, both label checksums match, and the dataset is in place.

## Run

From `next/`, run `python lab_352.py`. It does three things:

1. **Smoke tests** for both models: 2 training sequences and 2 fine-tune batches each.
2. **Both lanes in parallel on GPU 0:**
   - `L3H352`, the candidate.
   - `L3H320`, the control, which is the current best model's exact recipe.
   - Each lane is a pretrain (7 epochs, batch 64, lr 6e-4, 166 batches per epoch, held-out score "H WP" printed after every epoch) followed by a fine-tune (lr 1e-4 on the 6-epoch schedule, stopped after epoch 3).
3. **The results zip:** `runs/lab352_results.zip`, a few hundred MB. Bring this file back.

- **Progress:** `runs/lab352_chain.log`. Each training step's own log is in `runs/lab352_<step>_try1.log`; it prints `s/batch` and `gpu …GB` every 20 batches.
- **Expected time:** roughly 2–4 hours for both lanes on an RTX 5080, depending on the CPU and disk, since data loading reads the 29 GB parquet every epoch. On a 5090, the 3×320 alone took about 6 minutes per epoch.
- **Options:**
  - `--no-control`: run 3×352 only, about half the time.
  - `--sequential`: run the lanes one after the other instead of in parallel, for example if the 16 GB GPU runs out of memory.
  - `--collect`: rebuild the results zip from finished runs.

## Rules

- **Do not change any training hyperparameter or flag.** The point is an exact comparison with the current best model. Batch 64 must stay.
  - If memory runs out, use `--sequential` rather than a smaller batch.
  - If a step fails twice, stop and report the error from its log.
- **Do not upload, submit or share anything.** The only output is `runs/lab352_results.zip`.
- **Keep the machine awake and plugged in** for the whole run.
