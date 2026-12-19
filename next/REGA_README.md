# Regularisation round A — morning runbook (prepared overnight 2026-11-10)

Goal: test the two untested regularisers against sequence memorisation on the LB-best 3x320 recipe, judged on the new
all-valid non-fine yardstick (pretrain) and the standard ft e2 (non-fine H). Nothing here is launched without the user's go.

| lane | pretrain | why |
|---|---|---|
| **W384** | 3×384 highway, LB-best recipe (7 ep, batch 64, dropout 0.1) | width is the one lever that paid on every LB upload; the int4 engine path (GRU Wx/Rh at int4, −0.0004 non-fine H, ×0.58 time) makes it fit: ~2.4 MB of weights ≈ 44 min L3-bound, ~27 min if the platform L2 holds it |
| **W416** | 3×416 highway, same recipe | ~2.2 MB with Wx/Rh/gate at int4 (the gate costs nothing extra: full-H −0.00025 either way) → ~41 min L3-bound |
| **W448** | 3×448 highway, same recipe | ~2.6 MB with Wx/Rh/gate at int4 → ~44–45 min L3-bound (tight; only if the calibration upload confirms the bytes→time model) |
| A1_crop | 3×320, 7 epochs, random crop starts U{0..8000} (`--crop-max 8000`) | augmentation against memorising sequence openings; NOTE the same augmentation in the FINE-TUNE did not raise the peak (−0.0008), so the prior is low |

**2026-11-10 22:00 — W416 / W448 / A1_crop dropped; lanes are W384 + W352 (`pod_regA.sh` default, launcher `runs/pod_regA_20261110/go.sh`).** Random-weight timing in `runs/timing448_20261110/`: on the platform, extra compute costs ~0.8–1.0 of its local cost (3×256 → 4×256 fp16: local ×1.30, platform ×1.40) while byte savings carry over at ~0.3 (int8 → int4: local ×0.57, platform ×0.82). Projected platform minutes with Wx/Rh/gate at int4: 3×352 39–41, **3×384 47–50 (51–55 on a slow run)**, 3×416 58–63, 3×448 66–73. The 3×448 fp16 zip is 21.0 MB (over the 20 MB limit).

(Dropped from the default list: 10-epoch dropout-0.25 lanes; the 12-epoch 3x256 tied the 7-epoch on all-valid. Add back with `LANES=... A3_cropdo10:10:0.25:8000:320` if wanted.)
Expected by the LB width scaling (+0.002 per doubling of parameters) net of the int4 cost (−0.0004): W384 +0.0004, W416 +0.0009, W448 +0.0014.
Local pinned timing of random-weight zips with Wx/Rh/gate at int4, vs the LB-best int8 zip (42.5 min): 3×320 ×0.55 (~23 min), 3×384 ×0.81 (~35), 3×416 ×1.01 (~43), 3×448 ×1.18 (~50), 4×384 ×1.20 (~51); 3×384 at int8 ×1.37 (~58, not viable). Local ratios have flattered the platform before (int8/fp16: 0.62 local vs 0.77 platform), so upload the calibration zip before choosing between 416 and 448.

Lane spec in `pod_regA.sh`: `tag:epochs:dropout:cropmax:hidden` via `LANES=...`. Four lanes on one 5090 ≈ 3 h (3×416 ≈ 1.7× the 3×320 compute).
Packaging of the winners: `post_regA.sh` (after the finisher): engine2 fp16 export → `make_e3_zip --q4=WX,RH` (int4 GRU matrices) → valzip + full-H engine WP + timing vs the LB-best zips. The int4 zip of the current LB-best (`ready_zips/solc_BT_L3H320_ft2_e3q4wr.zip`) is the platform-time calibration: upload it first thing (same model, −0.0003 expected).

Reference: `DBT_L3H320_s42` e7 (fit 0.5038; all-valid numbers in `runs/allvalid_20261110/REPORT.md`), ft `ftDBT_L3H320_H` e2 = LB 0.66505.
Decision rule: a lane goes to packaging only if its pretrain beats the reference on ALL-VALID non-fine by >= +0.0010 (SE ~0.001)
AND its ft e2 is not worse than the LB-best ft e2 on non-fine H (drop-best-3 not negative). Expected size of a real effect: +0.001..+0.003.

## Steps
1. User creates a pod: 1x RTX 5090 (32 GB), >= 30 GB RAM, >= 100 GB disk, PyTorch template; gives host + ssh port. Three lanes
   run in parallel on one GPU (3x320 at batch 64 is ~4-5 GB each); expect ~2.5-3 h wall, ~$2.
2. Bootstrap (laptop, Git bash; downloads the dataset on the pod with the resumable IPv4 form, uploads code + the two label files):
   ```
   LABELS="trainBig2_causal_mean:trainBig2 trainLA_LAe2e_la:trainLA_LAe2e" CHAIN=pod_regA.sh RUN=pod_regA_$(date +%Y%m%d) \
     bash next/boot_lvy.sh <port> <host> "0"
   ```
   (label upload: if one `tar | ssh` stream is slow, use `next/upload_chunks.sh <host> <port> <known_hosts> /root/wnn_connectome_starterpack/next/labels 16 labels/trainBig2_causal_mean.npy labels/trainLA_LAe2e_la.npy`.)
3. Safety net on the server side: `lium rm <pod> --in 300m -y --name-only` (replace the interval if the chain runs long).
4. Finisher (laptop, detached; pulls each lane when LANE_<tag>_DONE appears, md5-verifies, removes the pod after REGA_DONE if
   everything was pulled, then regA_report.py and eval_all_valid.py on the pulled pretrain checkpoints):
   write `runs/pod_regA_<date>/launch_local.sh` with the args baked in (PowerShell splits quoted args):
   ```
   #!/usr/bin/env bash
   cd /d/wnn_connectome_starterpack/next || exit 1
   bash finish_regA.sh <pod> <host> <port> "A1_crop:7 A2_do25e10:10 A3_cropdo10:10"
   ```
   then `Start-Process -WindowStyle Hidden "C:\Program Files\Git\bin\bash.exe" -ArgumentList "D:/wnn_connectome_starterpack/next/runs/pod_regA_<date>/launch_local.sh"`
   and a keep-awake (copy `runs/night_20261110/keepawake_night.ps1`, point it at `runs/pod_regA_<date>/finish.log` / `FINISH_DONE`).
5. Results: `runs/pod_regA_<date>/REPORT.txt` (ft vs LB-best), `runs/pod_regA_<date>/allvalid/REPORT.md` (pretrain all-valid).
   Packaging of a winner: `post_bigt.sh`-style (export ft e2 -> engine3 int8 zip, now with the u8x kernel), `engine_eval.py` full H, `time_zips.py`.

## Notes
- `pod_regA.sh` smoke-tests the crop path and the dropout flag on 2 sequences before the lanes start.
- The crop augmentation lives in `trainloop.fit` and `softlabels.fit_soft` (per-batch offset; `row_multiplier` zeroes the first 99
  rows of the cropped batch; the LR schedule is sized for the expected number of chunks).
- If the user prefers the lab PC (RTX 5080): the same three `train_distill.py` commands as in `pod_regA.sh` with `--batch 64`
  (not 128: the batch-128 3x352 fit train worse and lost on the LB); labels are in `lab_bundle_352.zip`.
