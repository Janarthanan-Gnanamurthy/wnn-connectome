# execution — red-team review of the draft plan (lens: can it be executed by Nov 15, exact commands)

STATUS: IN PROGRESS — second save 2026-11-10 ~20:40 UTC (resumed run; the first run was interrupted at ~16:10 UTC and left
work products in `p2/vp/`, `p2/tools/`, `p2/dry_runs/`, which this run re-verified). Final sections follow below as they are completed.
FACT = read in a file / computed here. INFERENCE = my reasoning. Nothing in the repo was modified; no training, no GPU.

## 0. Verified facts so far (all FACT, re-checked in this run against the code / logs)

1. S2 is already done in scratch. `p2/vp/next_copy/engine3/gru_engine.c` (md5 a36abbb4...) = `p1/bench/gru_engine_prof.c`
   with one line `#define VEC_PRELUDE 1` prepended. The three engine tests ran on that copy: ALL PASS
   (`p2/vp/test_blocks_patched.out`, `test_tile32_patched.out`, `test_twospeed_patched.out`). Bit-identity re-run now with
   `p2/vp_scripts/cmp_engines.py` on real H sequences with the LB-best weights: q4=WX,RH 6 seqs / 120,000 rows, q4=WX,RH,GATE
   3 seqs, plain int8 (layout 1) 3 seqs: 0 sequences differ, max|d| 0.0 in all three kernels.
   `p2/vp/solc_BT_L3H320_ft2_e3q4wr_vp.zip` (10,992,306 bytes, md5 d7f63a0a...) differs from the uploaded 0.66499 zip only in
   `gru_engine.c`; valzip (DataPoint path, 16 H seqs): 0 warm-up rows returned, 0 non-finite, WP diff vs torch -0.001464 =
   the figure MANIFEST.md records for the uploaded zip (-0.0015). ("VALZIP FAIL" is printed for every int8/int4 zip: its
   thresholds are fp16-tuned.)
2. `soup_eval.py` cannot average across runs and its `--save` leaves the first epoch's `ema_state_dict` in the file
   (`package_engine2.sh` hard-codes `--weights ema`) -> a soup saved that way is packaged as the FIRST epoch, silently.
   Replacement exists: `p2/tools/soup_runs.py` (121 lines, tested on two 2x256 seed twins: reload-as-EMA max|d| 0.0).
3. `ft_valid.py --seed N` changes the batch order (`BatchLoader(shuffle_seed=seed*1000+epoch)`) and the dropout masks
   (`seed_everything`). `--stop-after`, `--dropout`, `--u`, `--class-weights`, `--fold-file` exist.
4. `run_kfold.py` passes ft_valid's DEFAULT lr 2e-4 unless `--lr 1e-4` is given after `--`; a path `--init` needs `--no-gate`
   (or `--base <cache.npy>`); the automatic gate takes the LAST common epoch (3 with --stop-after 3), not epoch 2.
   `folds_K5_chain2026.json`: fold sizes 375/374/374/375/375, H spread 52/51/51/51/51 (no fold "contains H").
   No `kfold_*` / `gate_*` run dirs exist (no name collision).
5. `ft_distill.py` has no `--stop-after` and `softlabels.fit_soft` ignores `cfg.stop_after` -> every soft-label fine-tune runs
   6 epochs (26 min on the laptop). Valid label files exist and pass the strict check for any split
   (`validC_causal_mean.npy` = mean of four 2x128 train-only teachers, NOT Big2; `validLA_LAe2e_la.npy` = LAe2e_s44 e5).
6. `train_distill.py`: `--batch --epochs --dropout --wd --lr` exist; one wd for all parameters (one param group).
7. `pod_regA.sh`: lane spec tag:epochs:dropout:crop:hidden; `--batch 64`, `--lr 6e-4` hard-coded; fine-tune call without
   `--dropout`. `boot_lvy.sh` forwards only GPUS to the pod (NOT `LANES`) and writes `known_hosts_lium_lvy_<port>`;
   `finish_regA.sh` reads `known_hosts_lium_regA_<port>` in BatchMode -> cannot connect. `lane_list.sh` pulls ft e2 + e3 only.
8. Timings from logs: laptop 4060 fine-tune 3x320 = 229-239 s train + 25 s eval per epoch (4 min 20 s); RSS up to 3.5 GB.
   5090 pod: pretrain 3x320 b64 = 365 s/epoch (43 min for 7), fine-tune 82 s/epoch.
9. Laptop now: 2.4 GB free RAM of 16; GPU idle; CPU i7-14700HX (AVX-VNNI -> layout-1 kernel locally).
