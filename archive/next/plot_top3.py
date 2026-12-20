"""Plot sets of leaderboard models' predictions against the targets on the held-out H sequences.

Reads saved EMA eval predictions (runs/*/oof, cache/*.npy); no inference, no GPU.

  ../venv/Scripts/python.exe plot_top3.py [--set top3|teacher] [--out DIR]

--set top3 (public LB order):
  LB 0.66235  ftD256_H e3                         = ready_zips/solc_W256distill_ft3_fp16.zip
  LB 0.66220  0.5*(ftCTRL_H e3 + ftRSEM_T6_H e5)   = ready_zips/solc_W256_rsemT6_blend_fp16.zip
  LB 0.66156  ftD256LA25_final6 e3 (all-valid ft)  = ready_zips/solc_W256distill_final6e3_fp16.zip
              -> trained on every valid sequence, so its H numbers are IN-SAMPLE.
--set teacher (teacher-distilled students vs the best models from before distillation):
  LB 0.65662  epoch5 (2x128, trainy joint train)         = ready_zips/solc_epoch5_SCORED_0.65662.zip
  LB 0.65765  T0 train-only base + scored ft on R, e6    = ready_zips/solc_ftT0_lr1e4_fp32.zip
  LB 0.65980  D1 distilled (2x128) + same ft, e6         = ready_zips/solc_D1distill_ftH_fp32.zip
  LB 0.66235  D256 distilled (2x256) + ft, e3            = ready_zips/solc_W256distill_ft3_fp16.zip
  ftT0 vs D1 is the clean test: same width and fine-tune, only the pretraining labels differ.
--set lv: level head trained into the model (level.py / level_eval.py) vs the raw-prediction decoder.
--set look: level decoder (level_decoder.py) vs raw and the weighted map.
--set stair: tick staircases from the LB-best model (staircase.py outputs) vs raw.
--set td: D1 control vs the TD(0.99) / TD(0.97) label students (flat-holds round).
--set qt03: K25 control student, QT03 student raw and quantile-mapped (round 5, pod_teach_20261104_merged), LB-best.
--set teachers: causal-teacher mean (labels/validC_causal_mean.npy), the LB-best student, and the look-ahead
  teachers LA25 / LA50 (runs/LA*e2e_*/oof/teacher_epoch05_pred_fp16.npy; non-causal, train-only, H out-of-sample).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nextlib as NL  # noqa: E402

RUNS = HERE / "runs"
RSEM2 = RUNS / "pod_rsem2_20261028"

# palette: reference categorical slots in fixed order; LB-best keeps slot 1 (blue) in every set; target in ink
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8984"
GRID, SURFACE, SCORED = "#e6e5e1", "#fcfcfb", "#ecebe6"
C_TARGET = "#2b2b2a"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
LBBEST = dict(key="lbbest", label="LB 0.66235 · 2×256 distill, ft e3", color=BLUE,
              src=[(RUNS / "ftD256_H_20261027_040359", 3)])
def _latest(prefix: str) -> Path:
    c = sorted(RUNS.glob(prefix + "_2*"))
    return c[-1] if c else RUNS / f"{prefix}_MISSING"


STAIR = RUNS / "stair_20261104"
SSM_FT = RUNS / "ftSSM_d192L4N64_b32_s42_H_20261105_194318"
SETS = {
    "latch": dict(
        title="Lattice Latch: the model's own staircase output vs LVpre + settling window, held-out H",
        note="Latch: 2x256 GRU + level head + marker jump kernel + learned revision gate. Detached pretrain + fine-tune "
             "on R, epoch 3. gamma = decision weight |v|^gamma.",
        ref="lbbest", gain_legend="lower right",
        models=[
            dict(LBBEST, label="raw output · LB 0.66235"),
            dict(key="settle", label="LVpre + settling window (Nov 4)", color=AQUA, ls=(0, (5, 2.5)),
                 src=[(RUNS / "stair_20261104" / "settle_LVpre_H.npy", None)]),
            dict(key="latch", label="latch · ft e3, gamma 1", color="#f4a06a",
                 src=[(_latest("ftLATCHdet_H"), "stair_epoch03_pred.npy")]),
            dict(key="latch2", label="latch · ft e3, gamma 2", color=ORANGE,
                 src=[(_latest("ftLATCHdet_H"), "stair_g2_epoch03_pred.npy")]),
        ]),
    "gatetrain": dict(
        title="Trained confidence gate vs the gate applied at decoding only, held-out H",
        note="Old model: latch trained without the gate, gamma 2 + gate tau 0.2 at decoding. Trained: fine-tune with learned per-class "
             "thresholds and the exact-level hit term (beta 1, trained at gamma 1), decoded at gamma 2 with its learned thresholds. Epoch 3.",
        ref="lbbest", gain_legend="lower right",
        models=[
            dict(LBBEST, label="raw output · LB 0.66235"),
            dict(key="old", label="old model · gate at decoding (tau 0.2)", color="#9b2c8a",
                 src=[(_latest("ftLATCHdet_H"), "stair_conf_g2_t0.2_k0.1_epoch03_pred.npy")]),
            dict(key="trained", label="trained gate · beta 1, learned thresholds", color=ORANGE,
                 src=[(_latest("ftLATCHobj3_b10_g1_H"), "stair_conf_g2_learned_epoch03_pred.npy")]),
        ]),
    "latchc": dict(
        title="Lattice Latch with a confidence gate: commit to a big level when the level head backs it, held-out H",
        note="Gate: a row whose most likely level has >= 0.2 of the head's probability, |value| >= 1 and lies beyond the "
             "weighted-mean level commits to it; held while the head keeps >= 0.1 on it. Decoding only, same model.",
        ref="lbbest", gain_legend="lower right",
        models=[
            dict(LBBEST, label="raw output · LB 0.66235"),
            dict(key="settle", label="LVpre + settling window (Nov 4)", color=AQUA, ls=(0, (5, 2.5)),
                 src=[(RUNS / "stair_20261104" / "settle_LVpre_H.npy", None)]),
            dict(key="g2", label="latch · gamma 2", color=ORANGE, src=[(_latest("ftLATCHdet_H"), "stair_g2_epoch03_pred.npy")]),
            dict(key="gate", label="latch · gamma 2 + confidence gate", color="#9b2c8a",
                 src=[(_latest("ftLATCHdet_H"), "stair_conf_g2_t0.2_k0.1_epoch03_pred.npy")]),
        ]),
    "latchg": dict(
        title="Lattice Latch: decision weight gamma 1 / 2 / 3 on the same trained model (no retraining), held-out H",
        note="gamma sets how far toward big levels the latch commits: weights |v|^gamma + 0.1 in its weighted mean and "
             "revision risk. Detached pretrain + fine-tune on R, epoch 3.",
        ref="lbbest", gain_legend="lower right",
        models=[
            dict(LBBEST, label="raw output · LB 0.66235"),
            dict(key="g1", label="latch, gamma 1", color="#f4a06a", src=[(_latest("ftLATCHdet_H"), "stair_epoch03_pred.npy")]),
            dict(key="g2", label="latch, gamma 2", color=ORANGE, src=[(_latest("ftLATCHdet_H"), "stair_g2_epoch03_pred.npy")]),
            dict(key="g3", label="latch, gamma 3", color="#b03e15", src=[(_latest("ftLATCHdet_H"), "stair_g3_epoch03_pred.npy")]),
        ]),
    "ssm": dict(
        title="Mamba-2 state space model (same loss, labels and fine-tune as the LB-best) vs the LB-best GRU, held-out H",
        note="SSM = SSDStack, 4 Mamba-2 (SSD) layers, width 192, 1.11M params: pretrain 7 epochs on 0.5 causal + 0.5 LA25 labels, "
             "then the LB-best's scored-row fine-tune on R (lr 1e-4, 3 epochs); best fine-tune epoch 2 shown.",
        ref="lbbest", gain_legend="lower right",
        models=[
            dict(LBBEST, label="LB-best · LB 0.66235 (2x256 GRU)"),
            dict(key="ssm", label="SSM · Mamba-2, fine-tune e2", color=ORANGE, src=[(SSM_FT, 2)]),
        ]),
    "proto13": dict(
        title="Packaged candidate: 2x128 + hypersphere level head, 13 epochs (10 + warm restart 3), vs the LB-best model, held-out H",
        note="Candidate = D1 epoch 5 fine-tuned with the hypersphere level head: 10 ep (lr 1e-4, seed 43) + warm restart (lr 3e-5) epoch 3. "
             "The head is dropped at export; only the regular output ships (ready_zips/solc_H128proto_e13_fp16.zip).",
        ref="lbbest", gain_legend="lower right",
        models=[
            dict(LBBEST, label="LB-best · LB 0.66235 (2x256)"),
            dict(key="p13", label="candidate · 2x128 + hypersphere head, e13", color=ORANGE, src=[(RUNS / "ftLVproto10r_H_20261105_003510", 3)]),
        ]),
    "proto": dict(
        title="Targets projected onto a hypersphere (prototype level head) vs the softmax level head, both with the settling window, held-out H",
        note="LVproto = every level a learnable prototype on the unit sphere in R^16 (Mettes et al. 2019), head maps the GRU state onto it, "
             "logits = kappa x cosine. LV1 = the softmax level head. Same init (D1 epoch 5), same fine-tune (6 ep), same decoder.",
        ref="lbbest", gain_legend="lower right",
        models=[
            dict(LBBEST, label="raw output · LB 0.66235"),
            dict(key="lv1", label="softmax level head (LV1) + settling window", color=AQUA, ls=(0, (5, 2.5)), src=[(STAIR / "settle_LV1_H.npy", None)]),
            dict(key="proto", label="hypersphere prototypes (LVproto) + settling window", color=ORANGE, src=[(STAIR / "settle_LVproto_H.npy", None)]),
        ]),
    "lv256": dict(
        title="Level head at the LB-best width (2x256) vs 2x128 (LVpre), both with the settling window, held-out H",
        note="LV256 = the LB-best recipe (2x256, 7-epoch pretrain, scored-row fine-tune) + LVpre's level loss; fine-tune epoch 3 (the LB-best "
             "epoch). Both decoded with LVpre's filter + settling window. Pod run 2026-11-04.",
        ref="lbbest", gain_legend="lower right",
        models=[
            dict(LBBEST, label="raw output · LB 0.66235"),
            dict(key="pre", label="LVpre (2x128) + settling window", color=AQUA, ls=(0, (5, 2.5)), src=[(STAIR / "settle_LVpre_H.npy", None)]),
            dict(key="l256", label="LV256 (2x256) + settling window", color=ORANGE, src=[(STAIR / "settle_LV256e3_H.npy", None)]),
        ]),
    "tilt": dict(
        title="More weight on peaks in the squared-error loss: what the output would become (preview from the LVpre level head), held-out H",
        note="A model trained with row weights |y|^p predicts the |y|^p-weighted mean of the target given what it knows; computed here from the "
             "LVpre level head's per-row level probabilities, no training. p=1 is today's loss.",
        ref="lbbest", gain_legend="lower right",
        models=[
            dict(LBBEST, label="raw output · LB 0.66235"),
            dict(key="t1", label="weights |y| (today's loss)", color=AQUA, ls=(0, (5, 2.5)), src=[(STAIR / "tilt1_LVpre_H.npy", None)]),
            dict(key="t2", label="weights |y|^2", color=ORANGE, src=[(STAIR / "tilt2_LVpre_H.npy", None)]),
            dict(key="t3", label="weights |y|^3", color=YELLOW, src=[(STAIR / "tilt3_LVpre_H.npy", None)]),
        ]),
    "lvy": dict(
        title="Level head trained with |target| row weights (LVy), raw and with the weights undone at decoding, vs LVpre, held-out H",
        note="Same recipe as LVpre except the level loss weights each row by |target|+0.1 (LVy) or sqrt|target|+0.1 (LVs). All three: "
             "LVpre's filter + settling window (20 rows after a change marker, then hold). Pod run 2026-11-04.",
        ref="lbbest", gain_legend="lower right",
        models=[
            dict(LBBEST, label="raw output · LB 0.66235"),
            dict(key="pre", label="LVpre + settling window", color=AQUA, ls=(0, (5, 2.5)), src=[(STAIR / "settle_LVpre_H.npy", None)]),
            dict(key="lvy", label="LVy (|y| weights) + settling window", color=ORANGE, src=[(STAIR / "settle_LVy_H.npy", None)]),
            dict(key="lvyc", label="LVy, weights undone at decoding + settling window", color=YELLOW,
                 src=[(STAIR / "settle_LVyc_H.npy", None)]),
        ]),
    "settle": dict(
        title="Settling window on LVpre (follow it for 20 rows after each change marker, then hold) vs LVpre, held-out H",
        note="The target only changes on rows with a change marker. Settling window: after a marker the output follows LVpre for 20 rows, "
             "then holds until the next marker (unless LVpre keeps another level for 60 rows).",
        ref="lbbest", gain_legend="lower right",
        models=[
            dict(LBBEST, label="raw output · LB 0.66235"),
            dict(key="hpre", label="LVpre (level head + filter)", color=AQUA, ls=(0, (5, 2.5)),
                 src=[(STAIR / "headdec_LVpre_H.npy", None)]),
            dict(key="st", label="LVpre + settling window", color=ORANGE, src=[(STAIR / "settle_W20_R60_H.npy", None)]),
        ]),
    "holdmean": dict(
        title="Hold-mean decoder (judges each hold as a whole) vs LVpre, held-out H",
        note="Hold-mean: output = level with the best AVERAGE support since the hold began (change markers partly reset it); "
             "same level-head probabilities as LVpre; tuned to the target's jump rate and level histogram on half of H.",
        ref="lbbest", gain_legend="lower right",
        models=[
            dict(LBBEST, label="raw output · LB 0.66235"),
            dict(key="hpre", label="LVpre (level head + filter)", color=AQUA, ls=(0, (5, 2.5)),
                 src=[(STAIR / "headdec_LVpre_H.npy", None)]),
            dict(key="hm", label="LVpre + hold-mean decoder", color=ORANGE, src=[(STAIR / "holdmean_LVpre_H.npy", None)]),
        ]),
    "gated": dict(
        title="Marker-gated decoder on the pretrained level head vs LVpre, held-out H",
        note="Marker-gated: the level may only change on rows with a change marker (the target never changes elsewhere); evidence "
             "builds up over the hold, with hysteresis. Same level-head probabilities as LVpre. Fitted on half of H, shown on the other.",
        ref="lbbest", gain_legend="lower right",
        models=[
            dict(LBBEST, label="raw output · LB 0.66235"),
            dict(key="hpre", label="LVpre (level head + filter)", color=AQUA, ls=(0, (5, 2.5)),
                 src=[(STAIR / "headdec_LVpre_H.npy", None)]),
            dict(key="gate", label="LVpre + marker-gated decoder", color=ORANGE, src=[(STAIR / "gated_LVpre_H.npy", None)]),
        ]),
    "lvseq": dict(
        title="Sequence model (head + filter trained together) vs the pretrained level head, held-out H",
        note="Sequence model: head logits = evidence of a causal level filter with learned per-class transitions, trained on the "
             "filter's own -log P(true level), decoded with its own filter (nothing fitted on H). LVpre: per-row level loss + fitted filter.",
        ref="lbbest", gain_legend="lower right",
        models=[
            dict(LBBEST, label="raw output · LB 0.66235"),
            dict(key="hpre", label="level head + filter, pretrained (LVpre)", color=AQUA,
                 src=[(STAIR / "headdec_LVpre_H.npy", None)]),
            dict(key="hseq", label="sequence model 1 (transitions frozen by low lr)", color=YELLOW, ls=(0, (5, 2.5)),
                 src=[(STAIR / "headseq_LVseq_H.npy", None)]),
            dict(key="hseq2", label="sequence model 2 (fast transitions, evidence strength)", color=ORANGE,
                 src=[(STAIR / "headseq_LVseq2_H.npy", None)]),
        ]),
    "lvpre": dict(
        title="Level head pretrained on the train set (LVpre) vs fine-tune-only (LV1), held-out H",
        note="LVpre: level loss in pretraining on the 10,607 train sequences (0.1) and in the R fine-tune (1.0). LV1: level loss only "
             "in the R fine-tune. Both: head probabilities through the causal level filter; fitted on half of H, shown on the other.",
        ref="lbbest", gain_legend="lower right",
        models=[
            dict(LBBEST, label="raw output · LB 0.66235"),
            dict(key="dec", label="decoder on the raw prediction", color=ORANGE, src=[(STAIR / "decoder_H.npy", None)]),
            dict(key="hdec", label="level head + filter, fine-tune only (LV1)", color="#6250d6", ls=(0, (5, 2.5)),
                 src=[(STAIR / "headdec_LV1_H.npy", None)]),
            dict(key="hpre", label="level head + filter, pretrained (LVpre)", color=AQUA,
                 src=[(STAIR / "headdec_LVpre_H.npy", None)]),
        ]),
    "lv": dict(
        title="Level head trained into the model (LV1) vs the decoder on the raw prediction, held-out H",
        note="Level head: per-row probabilities over tick levels learned with cross-entropy on the true level (2x128 D1 student, "
             "fine-tuned on R). Head + filter: those probabilities through the causal level filter; raw pick: most likely level per row.",
        ref="lbbest", gain_legend="lower right",
        models=[
            dict(LBBEST, label="raw output · LB 0.66235"),
            dict(key="dec", label="decoder on the raw prediction", color=ORANGE, src=[(STAIR / "decoder_H.npy", None)]),
            dict(key="hdec", label="level head + filter (LV1)", color="#6250d6", src=[(STAIR / "headdec_LV1_H.npy", None)]),
            dict(key="hmax", label="level head, raw pick per row (LV1)", color=YELLOW,
                 src=[(STAIR / "headargmax_LV1_H.npy", None)]),
        ]),
    "look": dict(
        title="Level decoder (moves like the target) vs raw output and the weighted map on held-out H",
        note="Decoder: belief over tick levels driven by the model, moving with the target's own transitions. Quantile map + hold: "
             "target's level distribution, moves only past h ticks. Fitted on half of H, shown on the other half.",
        ref="lbbest", gain_legend="lower right",
        models=[
            dict(LBBEST, label="raw output · LB 0.66235"),
            dict(key="dec", label="level decoder", color=ORANGE, src=[(STAIR / "decoder_H.npy", None)]),
            dict(key="qmh", label="quantile map + hold rule", color=AQUA, src=[(STAIR / "qmhold_H.npy", None)]),
            dict(key="wqm", label="weighted map (pink line)", color=MAGENTA, ls=(0, (5, 2.5)), post="wqm",
                 src=list(LBBEST["src"])),
        ]),
    "stair": dict(
        title="Tick staircases built from the LB-best model vs its raw output on held-out H",
        note="Snap = round the raw prediction to the sequence's tick size. Full-range = stretched so its spread matches the "
             "target's, with a hold rule. Fitted on one half of H, scored on the other (staircase.py).",
        ref="lbbest", gain_legend="lower right",
        models=[
            dict(LBBEST, label="raw output · LB 0.66235"),
            dict(key="snap", label="snap to ticks (flat, discrete)", color=ORANGE, src=[(STAIR / "snap1_H.npy", None)]),
            dict(key="full", label="full-range flat staircase", color=AQUA, src=[(STAIR / "full_H.npy", None)]),
            dict(key="wqm", label="weighted map (pink line)", color=MAGENTA, ls=(0, (5, 2.5)), post="wqm",
                 src=list(LBBEST["src"])),
        ]),
    "td": dict(
        title="Hold-restricted TD(λ) labels vs the D1 control on held-out H",
        note="Same recipe as D1 (2×128, seed 42, pretrain 0.5 causal + 0.5 <label>, scored-row fine-tune e6); only the "
             "second label changes: look-ahead LA25 (D1) or TD(λ) = where the causal view of the hold settles.",
        ref="d1",
        models=[
            dict(LBBEST, label="LB 0.66235 · 2×256 distilled + ft (reference)"),
            dict(key="d1", label="D1 control · LA25 labels, ft e6", color=AQUA, ls=(0, (5, 2.5)),
                 src=[(RUNS / "ftD1_H_hard_20261027_015623", 6)]),
            dict(key="td99", label="TD99 · TD(0.99) labels, ft e6", color=ORANGE, src=[(_latest("ftD_TD99_H"), 6)]),
            dict(key="td97", label="TD97 · TD(0.97) labels, ft e6", color=YELLOW, src=[(_latest("ftD_TD97_H"), 6)]),
        ]),
    "top3": dict(
        title="Top-3 LB models vs target on held-out H",
        note="The all-valid model trained on these sequences (in-sample).",
        ref="lbbest",
        models=[
            LBBEST,
            dict(key="blend", label="LB 0.66220 · CTRL + RSEM-T6 blend", color=ORANGE,
                 src=[(RSEM2 / "ftCTRL_H_20261028_132551", 3), (RSEM2 / "ftRSEM_T6_H_20261028_132929", 5)]),
            dict(key="allv", label="LB 0.66156 · all-valid ft e3 (H in-sample)", color=AQUA,
                 src=[(RUNS / "ftD256LA25_final6_20261027_104909", 3)]),
        ]),
    "best9": dict(                     # 2026-11-09: the current top of the public LB (all int8 zips; torch EMA preds)
        title="Best LB models (Nov 9) vs target on held-out H",
        note="All fine-tuned on R (H out-of-sample), fine-tune epoch 2 as packaged. LB: 0.66505 · 0.66453 · 0.66439 · 0.66419.",
        ref="lbbest", nonfine=True,
        models=[
            dict(key="lbbest", label="LB 0.66505 · 3×320 highway + stronger labels", color=BLUE,
                 src=[(_latest("ftDBT_L3H320_H"), 2)]),
            dict(key="td97", label="LB 0.66453 · 3×320 + TD(0.97) look-ahead labels", color=ORANGE,
                 src=[(_latest("ftDTD_TD97_H"), 2)]),
            dict(key="l4new", label="LB 0.66439 · 4×256 + stronger labels", color=AQUA,
                 src=[(_latest("ftDBT_L4H256_H"), 2)]),
            dict(key="hs2", label="LB 0.66419 · Hold & Strike two-speed (fast 3×256 + slow 3×384)", color=YELLOW,
                 ls=(0, (5, 2.5)), src=[(_latest("ftDHS_HS2_H"), 2)]),
        ]),
    "teacher": dict(
        title="Teacher-distilled models (solid) vs the previous best (dashed) on held-out H",
        note="Dashed = trained on hard targets only. Solid = pretrained on teacher soft labels "
             "(0.5 causal-teacher mean + 0.5 look-ahead LA25), then the same scored-row fine-tune.",
        ref="ftT0",
        models=[
            dict(key="epoch5", label="LB 0.65662 · epoch5 2×128 (no teacher)", color=YELLOW, ls=(0, (5, 2.5)),
                 src=[(HERE / "cache" / "epoch5.npy", None)]),
            dict(key="ftT0", label="LB 0.65765 · T0 2×128 + scored ft (no teacher)", color=AQUA, ls=(0, (5, 2.5)),
                 src=[(RUNS / "ftT0_H_lr1e4_20261026_201405", 6)]),
            dict(key="D1", label="LB 0.65980 · D1 2×128 distilled + scored ft", color=ORANGE,
                 src=[(RUNS / "ftD1_H_hard_20261027_015623", 6)]),
            dict(LBBEST, label="LB 0.66235 · D256 2×256 distilled + scored ft"),
        ]),
    "teachers": dict(
        title="Teachers vs the student they trained (LB 0.66235) on held-out H",
        note="Look-ahead teachers read rows t+1..t+K (non-causal, cannot be deployed). The LB-best student was "
             "pretrained on 0.5 × causal-teacher mean + 0.5 × LA25. All teachers trained on train only (H out-of-sample).",
        ref="lbbest",
        models=[
            dict(key="causal", label="causal teachers · mean of 4 train-only 2×128", color=AQUA, ls=(0, (5, 2.5)),
                 src=[(HERE / "labels" / "validC_causal_mean.npy", None)]),
            dict(LBBEST, label="student · LB 0.66235 · 2×256 distilled + ft"),
            dict(key="la25", label="look-ahead teacher LA25 (sees 25 future rows)", color=ORANGE,
                 src=[(RUNS / "LAe2e_s44_20261027_000640", "teacher_epoch05_pred_fp16.npy")]),
            dict(key="la50", label="look-ahead teacher LA50 (sees 50 future rows)", color=YELLOW,
                 src=[(RUNS / "LA50e2e_s45_20261027_023725", "teacher_epoch05_pred_fp16.npy")]),
        ]),
    "qt03": dict(
        title="QT03 quantile-map student vs its K25 control on held-out H",
        note="QT03 = ranking-loss K25 teacher + ranking-loss student. Maps per tick class, 2-fold cross-fit over H seqs; "
             "weighted map = matched to the |target|-weighted target distribution.",
        ref="k25",
        models=[
            dict(LBBEST, label="LB 0.66235 · 2×256 distilled + ft (reference)"),
            dict(key="k25", label="K25 control · 2×128 student + ft e6", color=AQUA, ls=(0, (5, 2.5)),
                 src=[(RUNS / "pod_teach_20261104_merged" / "ft_K25_s42_20261104_014608", 6)]),
            dict(key="qt03", label="QT03 raw · ranking teacher + student, ft e6", color=ORANGE,
                 src=[(RUNS / "pod_teach_20261104_merged" / "ft_QT03_s42_20261104_021048", 6)]),
            dict(key="qt03qm", label="QT03 quantile-mapped · per tick class", color=YELLOW, post="qm",
                 src=[(RUNS / "pod_teach_20261104_merged" / "ft_QT03_s42_20261104_021048", 6)]),
            dict(key="qt03wqm", label="QT03 weighted map · no dead zone at 0", color=MAGENTA, post="wqm",
                 src=[(RUNS / "pod_teach_20261104_merged" / "ft_QT03_s42_20261104_021048", 6)]),
        ]),
}
CLASS_NAME = {0: "fine tick (u 0.125)", 1: "u 0.241", 2: "u 0.469", 3: "coarse tick (u 0.657)"}
CLASS_SHORT = {0: "u 0.125 (fine)", 1: "u 0.241 (class 1)", 2: "u 0.469 (class 2)", 3: "u 0.657 (coarse)"}


def load_src(path: Path, ep, H: list) -> np.ndarray:
    if path.suffix == ".npy" and path.stem.endswith("_H"):   # already in H order (staircase.py outputs)
        return np.asarray(np.load(path), dtype=np.float32)
    if path.suffix == ".npy":                 # full-valid prediction cache (1873, 20000, 2)
        return np.asarray(np.load(path, mmap_mode="r")[H], dtype=np.float32)
    fname = ep if isinstance(ep, str) else f"ema_epoch{ep:02d}_pred.npy"   # str = a named oof file (teachers)
    P = np.load(path / "oof" / fname, mmap_mode="r")
    gf = path / "oof" / "groups.npy"
    if gf.exists():
        groups = list(np.load(gf))
    else:                                     # groups.npy not pulled from the pod: --fold H evals in H order
        cfg = json.loads((path / "config.json").read_text())
        groups = cfg.get("eval_groups") or (list(H) if cfg["args"].get("fold") == "H" else None)
    assert len(groups) == P.shape[0], (path, len(groups), P.shape)
    return np.asarray(P[[groups.index(g) for g in H]], dtype=np.float32)


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=8.5)


def shade_scored(ax, m: np.ndarray, x0: int):
    """Light bands where is_scored (and need_prediction) is true."""
    d = np.diff(np.r_[0, m.astype(np.int8), 0])
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        ax.axvspan(x0 + a - 0.5, x0 + b - 0.5, color=SCORED, lw=0, zorder=0)


def best_window(y: np.ndarray, m: np.ndarray, L: int) -> int:
    """Window start maximising metric weight (scored |y|) - where the score is decided."""
    w = (np.abs(np.clip(y, -2, 2)).sum(1) * m).astype(np.float64)
    w[: NL.WARMUP] = 0
    c = np.r_[0, np.cumsum(w)]
    return int(np.argmax(c[L:] - c[:-L]))


def line_handle(md, **kw):
    return Line2D([], [], color=md["color"], lw=2.0, ls=md.get("ls", "-"), **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="top3", choices=sorted(SETS))
    ap.add_argument("--out", default=None, help="default: <repo>/prediction_plots/<set>")
    ap.add_argument("--window", type=int, default=400)
    a = ap.parse_args()
    S = SETS[a.set]
    MODELS = S["models"]
    out = Path(a.out or NL.REPO / "prediction_plots" / a.set)
    out.mkdir(parents=True, exist_ok=True)
    order = "WP order: " + " · ".join(md["label"].split(" · ")[0] for md in MODELS)

    H = NL.heldout_groups()
    Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], dtype=np.float32)
    M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
    cls = NL.valid_classes()[H]

    P = {}
    for md in MODELS:
        P[md["key"]] = np.mean([load_src(r, e, H) for r, e in md["src"]], axis=0)
        if md.get("post"):                    # per-tick-class quantile map, 2-fold cross-fit (as in teach_report.py)
            import plot_postproc as PP        # qm: plain; wqm: matched to the |y|-weighted target distribution
            kind = {"qm": "qmap", "wqm": "wqmap"}[md["post"]]
            P[md["key"]] = PP.apply_maps(P[md["key"]], Y, M, cls, np.arange(len(H)) % 2, kind, per_class=True)
        mo = NL.seq_moments(Y, P[md["key"]], M)
        wp, r = NL.wp_from_moments(mo.sum(0))
        md["wp"], md["r"], md["mo"] = float(wp), r, mo
        print(f"{md['label']:<52s} H WP {wp:.5f}  (t0 {r[0]:.4f}, t1 {r[1]:.4f})")
    by_key = {md["key"]: md for md in MODELS}

    # ------------------------------------------------------------------ figure 1: time series, one seq per class
    # sequences: the LB-best model's median sequence of each class, so every set shows the same windows
    lb_mo = by_key["lbbest"]["mo"]
    seq_wp, _ = NL.wp_from_moments(lb_mo)
    picks = []
    for c in range(4):
        idx = np.flatnonzero((cls == c) & np.isfinite(seq_wp))
        picks.append(int(idx[np.argsort(seq_wp[idx])[len(idx) // 2]]))

    fig, axes = plt.subplots(4, 2, figsize=(17, 15), facecolor=SURFACE)
    L = a.window
    for row, i in enumerate(picks):
        s = best_window(Y[i], M[i], L)
        x = np.arange(s, s + L)
        for k in range(2):
            ax = axes[row, k]
            style(ax)
            shade_scored(ax, M[i, s:s + L], s)
            ax.step(x, Y[i, s:s + L, k], where="mid", color=C_TARGET, lw=2.0, zorder=3)
            for z, md in enumerate(MODELS):
                ax.plot(x, P[md["key"]][i, s:s + L, k], color=md["color"], ls=md.get("ls", "-"),
                        lw=1.3, alpha=0.95, zorder=4 + z)
            ax.axhline(0, color=MUTED, lw=0.6, zorder=1)
            sw = " · ".join(f"{float(NL.wp_from_moments(md['mo'][i])[1][k]):.3f}" for md in MODELS)
            ax.set_title(f"H seq {H[i]} · {CLASS_NAME[cls[i]]} · t{k}     per-seq WP(t{k}): {sw}",
                         loc="left", fontsize=10, color=INK)
            ax.set_xlim(s, s + L - 1)
            if row == 3:
                ax.set_xlabel("row (step)", color=INK2, fontsize=9)
            if k == 0:
                ax.set_ylabel("value", color=INK2, fontsize=9)
    handles = [Line2D([], [], color=C_TARGET, lw=2.0, drawstyle="steps-mid", label="target")]
    handles += [line_handle(md, label=f"{md['label']}  (H WP {md['wp']:.4f})") for md in MODELS]
    handles += [Patch(color=SCORED, label="scored rows")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=10, labelcolor=INK,
               bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(f"{S['title']}: median sequence of each tick class, {L}-row window with the most scored weight",
                 y=0.945, fontsize=12.5, color=INK)
    fig.text(0.5, 0.004, f"Per-seq {order}. WP is scale-invariant, so predictions sit inside the targets.\n{S['note']}",
             ha="center", fontsize=8.5, color=INK2, linespacing=1.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    fig.savefig(out / f"{a.set}_timeseries.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)

    # ------------------------------------------------------------------ figure 2: prediction vs target tick level, per tick class
    # Bins are integer ticks within one unit class: mixing classes in value bins makes fake dips (e.g. 0.66 = coarse 1-tick).
    wtot = np.array([np.abs(np.clip(Y[..., k][M], -2, 2)).sum() for k in range(2)])
    fig, axes = plt.subplots(2, 4, figsize=(19, 9.5), facecolor=SURFACE)
    for c in range(4):
        sel = cls == c
        Yc, Mc = Y[sel], M[sel]
        u = NL.UNITS[c]
        share = np.mean([np.abs(np.clip(Yc[..., k][Mc], -2, 2)).sum() / wtot[k] for k in range(2)])
        for k in range(2):
            ax = axes[k, c]
            style(ax)
            y = np.clip(Yc[..., k][Mc], -2, 2)
            t = np.round(y / u).astype(int)
            lv, inv, n = np.unique(t, return_inverse=True, return_counts=True)
            ok = (n >= 200) & (lv != 0)
            wps = []
            for z, md in enumerate(MODELS):
                p = np.clip(P[md["key"]][sel][..., k][Mc], -2, 2)
                mean = np.bincount(inv, weights=p) / n
                if md["key"] == "lbbest":
                    q = np.array([np.percentile(p[inv == j], [25, 75]) if ok[j] else [np.nan, np.nan]
                                  for j in range(len(lv))])
                    ax.fill_between(lv[ok], q[ok, 0], q[ok, 1], color=md["color"], alpha=0.13, lw=0, zorder=1)
                ax.plot(lv[ok], mean[ok], color=md["color"], ls=md.get("ls", "-"), lw=2.0, marker="o", ms=5,
                        mec=SURFACE, mew=1.2, zorder=3 + z)
                wps.append(float(NL.wp_from_moments(md["mo"][sel].sum(0))[1][k]))
            ax.axhline(0, color=MUTED, lw=0.6)
            ax.axvline(0, color=MUTED, lw=0.6)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_title(f"t{k} · WP " + " · ".join(f"{w:.3f}" for w in wps), loc="left", fontsize=9.5, color=INK)
            if k == 0:
                ax.text(0, 1.17, f"{CLASS_SHORT[c]} · {sel.sum()} seqs · {share:.0%} of weight",
                        transform=ax.transAxes, fontsize=10.5, color=INK, fontweight="bold")
            if k == 1:
                ax.set_xlabel(f"target t{k} in ticks (×{u:.3f})", color=INK2, fontsize=9)
            if c == 0:
                ax.set_ylabel(f"mean prediction t{k}", color=INK2, fontsize=9)
    handles = [line_handle(md, marker="o", ms=5, label=f"{md['label']}  (H WP {md['wp']:.4f})") for md in MODELS]
    handles += [Patch(color=BLUE, alpha=0.13, label=f"{by_key['lbbest']['label'].split(' · ')[0]}: 25–75% of its predictions")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=10, labelcolor=INK,
               bbox_to_anchor=(0.5, 0.995))
    fig.text(0.5, 0.005, f"Scored H rows, tick levels with ≥200 rows. Panel {order}. "
             "A flat line means the model cannot tell those target levels apart.",
             ha="center", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.015, 1, 0.87), h_pad=3.0)
    fig.savefig(out / f"{a.set}_binned.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)

    # ------------------------------------------------------------------ figure 3: WP gain vs the reference, by tick class
    ref = by_key[S["ref"]]
    others = [md for md in MODELS if md is not ref]
    groups = [("all H", np.ones(len(H), bool))] + [(CLASS_SHORT[c], cls == c) for c in range(4)]
    if S.get("nonfine"):                      # 2026-11-09 yardstick: its sign has matched every LB result
        groups.insert(1, ("non-fine\n(u.241+u.469+coarse)", cls != 0))
    fig, ax = plt.subplots(figsize=(13, 5.6), facecolor=SURFACE)
    style(ax)
    ax.grid(True, axis="y", color=GRID, lw=0.6)
    ax.grid(False, axis="x")
    off = np.linspace(-0.22, 0.22, len(others))
    print(f"\nWP gain vs {ref['label']} (paired bootstrap over sequences, 95% CI):")
    for z, md in enumerate(others):
        for g, (gname, sel) in enumerate(groups):
            b = NL.paired_bootstrap(md["mo"][sel], ref["mo"][sel], n_boot=2000, seed=0)
            lo, hi = b["ci95"]
            xg = g + off[z]
            # CI bars stay solid (short dashed bars vanish); dashed-line models get a hollow dot instead
            hollow = "ls" in md
            ax.plot([xg, xg], [lo, hi], color=md["color"], lw=2.0, zorder=3, solid_capstyle="round")
            ax.plot(xg, b["delta"], "o", ms=8, zorder=4, mfc=SURFACE if hollow else md["color"],
                    mec=md["color"] if hollow else SURFACE, mew=2)
            if g == 0:
                up = z % 2 == 0                   # alternate above / below the bar so neighbours never collide
                ax.annotate(f"{b['delta']:+.4f}", (xg, hi if up else lo), xytext=(0, 5 if up else -5),
                            textcoords="offset points", ha="center", va="bottom" if up else "top",
                            fontsize=8.5, color=INK2)
            print(f"  {md['key']:>7s} {gname:<18s} {b['delta']:+.4f}  CI [{lo:+.4f}, {hi:+.4f}]  P>0 {b['p_gt0']:.2f}")
    ax.axhline(0, color=MUTED, lw=1.0, zorder=2)
    ax.axvline(0.5, color=GRID, lw=1.0)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{gn}\n{int(sel.sum())} seqs" for gn, sel in groups], color=INK2, fontsize=9.5)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylabel(f"WP − WP of {ref['label'].split(' · ')[0]} model", color=INK2, fontsize=9.5)
    ax.set_title(f"Gain over {ref['label']} on H, by tick class (dot = gain, bar = 95% CI, paired over sequences)",
                 loc="left", fontsize=11, color=INK)
    handles = [Line2D([], [], color=md["color"], lw=2.0, marker="o", ms=7, mew=2,
                      mfc=SURFACE if "ls" in md else md["color"], label=md["label"]) for md in others]
    ax.legend(handles=handles, loc=S.get("gain_legend", "upper left"), frameon=False, fontsize=9.5, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out / f"{a.set}_gain.png", dpi=130, facecolor=SURFACE)
    plt.close(fig)

    print("\npicked H seqs (class -> valid group):", {c: H[i] for c, i in enumerate(picks)})
    print(out)


if __name__ == "__main__":
    main()
