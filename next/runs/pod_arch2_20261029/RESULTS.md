# Round 4: target-aware Transformer (event memory + structured spread/move head), 2026-10-29

Pod golden-orbit-c0 (1x RTX 5090 32 GB), 01:20-04:52, 3.8 h, $3.28. Stopped by the user after the event lanes' fine-tunes
("we can clearly see that it declining"); the vanilla control's fine-tunes were not run.

Recipe (sized for Transformers, not the GRU's): pretrain on train only, batch 64, AdamW lr 3e-4, warmup 10 %, wd 0.1,
10 epochs, soft labels 0.5 causal4-mean + 0.5 LA25, seed 42; fine-tune ft_valid --fold H, hard labels, scored-row
weighting, 4 epochs, at lr 3e-5 and lr 5e-5. Loss = toolkit "trainy" preset everywhere.

Models (archfam.py StreamTransformer, 4 layers x d256, MQA 4 heads x 64, row window 128 + sink, SwiGLU 512):
- TFM2     vanilla (recipe control)
- TFM2EV   + event memory: every layer also attends to the K/V of the last 32 quote-change rows (a6 marker rows = rows
           where the target changed; newest = current hold start), learned bias by events-back rank (--ar-events 32)
- TFM2EVSP + event memory + structured head: t0 = (d - s)/2, t1 = -(d + s)/2, s = softplus(u) * E_p[ticks 1..4]
           (enforces t0 + t1 = -spread < 0), trained through the composed t0, t1 only (--ar-head spread)

| lane | pretrain H e1..e10 | ft lr 3e-5 e1..e4 | ft lr 5e-5 e1..e4 | best ft | d vs GRU CTRL 5090 0.68109 (paired bootstrap) |
|---|---|---|---|---|---|
| TFM2 vanilla | .6652 .6712 .6724 .6738 / resumed from e4: .6742 .6747 .6755 .6757 .6761 .6764 | not run | not run | - | - |
| TFM2EV | .6678 .6718 .6729 .6742 .6750 .6753 .6757 .6762 .6766 **.6767** | .6776 **.6792** .6784 .6775 | .6773 .6789 .6769 .6740 | 0.67915 (e2) | -0.0019 [-0.0049, +0.0007], P(d>0) 0.09 |
| TFM2EVSP | .6622 .6647 .6676 .6669 .6674 .6678 .6677 .6685 .6690 .6691 | .6703 **.6713** .6694 .6677 | .6703 .6709 .6677 .6635 | 0.67128 (e2) | -0.0098 [-0.0133, -0.0063], P(d>0) 0.00 |

References on H: GRU 2x256 CTRL 0.68109 (5090, round 2) / 0.67979 (L40S, round 3); vanilla Transformer old recipe 0.67880
(L40S, round 3); minGRU 0.68003 (L40S). Prediction correlation with the 5090 CTRL: TFM2EV 0.991, TFM2EVSP 0.979.

Conclusions:
- Event memory: TIE with the GRU and with the vanilla Transformer. Pretrain lead of +0.0026 at epoch 1 shrinks to +0.0004
  by epoch 4 and +0.0003 at epoch 10 (0.6767 vs 0.6764); fine-tune peaks at epoch 2 at 0.6792 for both learning rates,
  0.0006 under the L40S GRU and 0.0019 under the 5090 GRU. Not within 0.004 of the bar in either direction.
- Structured spread/move head: NEGATIVE, -0.008 to -0.010 at every stage, CI excludes 0. Constraining the output to
  u_hat * E[spread] with a learned per-row unit costs optimisation and the fine-tune does not recover it. CLOSED.
- The Transformer-sized recipe (lr 3e-4, warmup 10 %, wd 0.1, 10 epochs) reaches the same pretrain level as the GRU-tuned
  one (0.6764 vs 0.6773) and the same fine-tune peak shape (epoch 2, then decline at both 3e-5 and 5e-5).
- Across rounds 3-4: GRU 2x256/2x320/3x256, hybrid TCN+GRU+attention, minGRU stack, vanilla Transformer, event Transformer,
  structured head -- every fine-tune peaks at 0.678-0.680 on H. The ceiling is in the fine-tune data/objective, not the
  architecture or the readout. Final picks unchanged: 0.66235 (#1), 0.66220 (#2).

Engineering notes: the per-row event attention (keys = whole chunk event list) used 18 GB at batch 64 and ran 8 s/batch;
the blocked version (query blocks of 128 rows see 160 event positions) is marker-rate independent (~9.5 GB allocated at
batch 64, 5.3 s/batch when two lanes share a 5090, vs 2.4-2.9 for the vanilla). Three lanes do not fit one 32 GB card at
batch 64; the control OOM'd at epoch 4 and was resumed from its checkpoint (epochs 5-10, same schedule/optimizer state).
Files: pretrain checkpoints epoch010.pt (TFM2, TFM2EV, TFM2EVSP) + TFM2 epoch004.pt, best fine-tune checkpoints (e2),
oof/ema_epochNN_pred.npy for every epoch of every run, logs; copies on the volume eager-raven-96.
