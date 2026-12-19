# Round 3: architecture families trained with the identical recipe (2026-10-28, pod cosmic-matrix-a6, 2x L40S, 1.9 h, $1.48)

Recipe for every lane: pretrain on train only, batch 64, AdamW lr 6e-4 wd 0.01, cosine, 7 epochs, soft labels
0.5 causal4-mean + 0.5 LA25, seed 42; then ft_valid --fold H --lr 1e-4 --epochs 6 --batch 32 (hard labels, scored-row
weighting). Loss = toolkit "trainy" preset everywhere (weighted Huber level + 0.15 weighted Pearson + 0.05 jump + 0.05 delta
in pretraining; level + Pearson on hard labels in the fine-tune). Nothing was tuned per architecture.

| lane | model | params | pretrain H e1..e7 | fine-tune H e1..e6 | best ft | d vs CTRL (paired bootstrap, CI95) |
|---|---|---|---|---|---|---|
| CTRL | 2x256 highway GRU (LB-0.66235 recipe) | 1.19M | .6711 .6737 .6749 .6755 .6753 .6758 .6760 | .6768 .6792 **.6798** .6792 .6791 .6778 | 0.67979 (e3) | reference; bit-identical to the earlier L40S run |
| TFM | StreamTransformer 4x d256, MQA W128 + sink, SwiGLU 512 | 2.38M | .6699 .6723 .6745 .6758 .6763 .6769 .6773 | .6754 **.6788** .6776 .6740 .6687 .6651 | 0.67880 (e2) | -0.0010 [-0.0057, +0.0037] |
| MGU | MinGRUStack 4x d256 (Griffin-style blocks) | 2.51M | .6721 .6730 .6747 .6760 .6761 .6770 .6773 | .6778 **.6800** .6789 .6736 .6635 .6539 | 0.68003 (e2) | +0.0002 [-0.0034, +0.0035] |
| MGU lr 5e-5 | same pretrain, fine-tune lr 5e-5 | | | .6783 **.6800** .6797 .6780 .6773 .6759 | 0.68000 (e2) | +0.0002 [-0.0036, +0.0037] |
| HYB | HybridTCNGRU (gated TCN + 2x256 GRU + local MQA W64) | 1.69M | .6704 .6723 .6738 .6749 .6749 .6753 .6755 | .6762 **.6780** .6775 .6750 .6713 .6665 | 0.67802 (e2) | -0.0018 [-0.0062, +0.0019] |

Prediction correlation with CTRL on scored H rows: TFM 0.989, MGU 0.992, HYB 0.994.

Conclusions (own numbers, not jy447's):
- No family clears the +0.004 bar; the Transformer and hybrid are below the GRU, the minGRU ties it (+0.0002, two learning rates).
- Transformer and minGRU PRETRAIN better than the GRU (+0.0013 at e7, joint best pretrain of the project, still rising at e7)
  but the fine-tune peak is the same ~0.680 for every backbone. The ceiling sits in the fine-tune step (R data + objective),
  not in the backbone. jy447's "linear recurrences lose by 0.007-0.052" does not hold here.
- The GRU-tuned recipe handicaps the challengers (schedule sized for the GRU, fine-tune lr 1e-4 collapses them after e2); a
  tailored round (10-12 epochs, lr 3e-4, warmup 10 %, wd 0.1, ft lr 2e-5..5e-5 x 3 ep) is the only open follow-up.
- Neither new backbone has a C-engine port; projected platform times at this size: TFM ~49 min, MGU ~47 min, HYB ~35 min.

Files: pretrain checkpoints epoch007.pt per lane, best fine-tune checkpoints, oof/ema_epochNN_pred.npy for every epoch of every
run (H groups in oof/groups.npy), logs pod_*.log, arch_chain.log. Also on the volume eager-raven-96 under /mnt/connectome/runs/.
