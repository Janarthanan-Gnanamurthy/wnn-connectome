"""Plots for the MTP (multi-token prediction) experiments -> prediction_plots/mtp/
  mtp_training.png  : H by epoch, 2x256 fine-tune (control / Arm A / Arm B) and 2x128 pretrain + fine-tune (D1 / D1+MTP),
                      absolute and as the difference from the control
  mtp_forecast.png  : forecast skill of the heads vs carrying the current prediction forward + one H sequence
  mtp_selfcorr.png  : test-time self-correction gain by step size (with the random-direction control) and which
                      sequences carry it"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
import plot_top3 as T  # noqa: E402
import mtp as MTP  # noqa: E402

OUT = NL.REPO / "prediction_plots" / "mtp"
OUT.mkdir(parents=True, exist_ok=True)
RUNS = NEXT / "runs"
PLUM = "#9b2c8a"
NEUTRAL = "#b5b3ad"


def latest(prefix):
    c = [p for p in sorted(RUNS.glob(prefix + "_2*")) if "ABORTED" not in p.name]
    return c[-1]


def hist(run):
    return [r["wp"] for r in json.loads((run / "summary.json").read_text())["history"]]


R = dict(ctrl=RUNS / "ftD256_H_20261027_040359", A=latest("ftMTP_A_H"), B=latest("ftMTP_B_H"),
         d1pre=RUNS / "D1_s42_LAe2e_20261027_011125", d1ft=RUNS / "ftD1_H_hard_20261027_015623",
         mpre=latest("D1MTP_s42_LAe2e"), mft=latest("ftD1MTP_H"))
Hh = {k: hist(v) for k, v in R.items()}
evA = json.loads((R["A"] / "mtp_eval_A.json").read_text())
ev128 = json.loads((R["mft"] / "mtp_eval_e6.json").read_text())


def foot(fig, text):
    fig.text(0.5, 0.012, text, ha="center", fontsize=9, color=T.INK2)


# ------------------------------------------------------------------------------------------------ 1. training
fig, axes = plt.subplots(2, 2, figsize=(13, 8.6), facecolor=T.SURFACE, gridspec_kw=dict(height_ratios=[1.35, 1]))
ep = np.arange(1, 7)
ax = axes[0, 0]
for key, lab, col, mk in (("ctrl", "LB-best fine-tune, no MTP (control)", T.BLUE, "o"),
                          ("A", "MTP heads, dropped at export (Arm A)", T.ORANGE, "s"),
                          ("B", "MTP heads feeding the output (Arm B)", PLUM, "D")):
    ax.plot(ep, Hh[key], color=col, lw=2, marker=mk, ms=6, label=lab, zorder=3)
ax.set_xticks(ep)
ax.set_xlabel("fine-tune epoch (on R)", color=T.INK2, fontsize=9)
ax.set_ylabel("H score (official weighted Pearson)", color=T.INK2, fontsize=9)
ax.set_title("2×256 · MTP added at fine-tune", loc="left", fontsize=10.5, color=T.INK)
ax.legend(loc="lower center", fontsize=8.5, frameon=False)
ax.text(0.98, 0.96, f"epoch 3 · control {Hh['ctrl'][2]:.4f} · A {Hh['A'][2]:.4f} · B {Hh['B'][2]:.4f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.8, color=T.INK)
ax = axes[0, 1]
x_pre, x_ft = np.arange(1, 6), np.arange(7, 13)
for pre, ft, lab, col, mk in (("d1pre", "d1ft", "D1 recipe, no MTP (control)", T.BLUE, "o"),
                              ("mpre", "mft", "D1 recipe + MTP in both stages", T.ORANGE, "s")):
    ax.plot(x_pre, Hh[pre], color=col, lw=2, marker=mk, ms=6, label=lab, zorder=3)
    ax.plot(x_ft, Hh[ft], color=col, lw=2, marker=mk, ms=6, zorder=3)
    ax.annotate(f"{Hh[ft][-1]:.4f}", (x_ft[-1], Hh[ft][-1]), xytext=(8, 0), textcoords="offset points", va="center",
                fontsize=8.8, color=T.INK)
ax.axvline(6, color=T.MUTED, lw=1, ls=(0, (3, 3)))
ax.set_xticks(list(x_pre) + list(x_ft))
ax.set_xticklabels([str(i) for i in range(1, 6)] + [str(i) for i in range(1, 7)])
ax.set_xlim(0.5, 13.2)
ax.set_xlabel("pretrain epoch (train.parquet)          |          fine-tune epoch (R)", color=T.INK2, fontsize=9)
ax.set_title("2×128 · MTP from pretraining", loc="left", fontsize=10.5, color=T.INK)
ax.legend(loc="lower right", fontsize=8.5, frameon=False)
for a_, k_ in ((axes[1, 0], "2x256"), (axes[1, 1], "2x128")):
    a_.axhline(0, color=T.INK2, lw=1)
    a_.axhline(0.003, color=T.MUTED, lw=1, ls=(0, (4, 3)))
    a_.text(0.02, 0.003, "  needed to count as real: +0.003", transform=a_.get_yaxis_transform(), va="bottom",
            fontsize=8.5, color=T.INK2)
    a_.set_ylim(-0.004, 0.0042)
    a_.set_ylabel("difference from the control", color=T.INK2, fontsize=9)
ax = axes[1, 0]
w = 0.36
for j, (key, col, lab) in enumerate((("A", T.ORANGE, "Arm A"), ("B", PLUM, "Arm B"))):
    d = np.asarray(Hh[key]) - np.asarray(Hh["ctrl"])
    ax.bar(ep + (j - 0.5) * w, d, width=w - 0.04, color=col, label=lab, zorder=3)
ax.set_xticks(ep)
ax.set_xlabel("fine-tune epoch", color=T.INK2, fontsize=9)
ax.legend(loc="lower right", fontsize=8.5, frameon=False, ncol=2)
ax = axes[1, 1]
dpre = np.asarray(Hh["mpre"]) - np.asarray(Hh["d1pre"])
dft = np.asarray(Hh["mft"]) - np.asarray(Hh["d1ft"])
ax.bar(x_pre, dpre, width=0.62, color=T.ORANGE, zorder=3)
ax.bar(x_ft, dft, width=0.62, color=T.ORANGE, zorder=3)
ax.axvline(6, color=T.MUTED, lw=1, ls=(0, (3, 3)))
ax.set_xticks(list(x_pre) + list(x_ft))
ax.set_xticklabels([str(i) for i in range(1, 6)] + [str(i) for i in range(1, 7)])
ax.set_xlim(0.5, 13.2)
ax.set_xlabel("pretrain epoch          |          fine-tune epoch", color=T.INK2, fontsize=9)
for a_ in axes.flat:
    T.style(a_)
fig.tight_layout(rect=(0, 0.035, 1, 1))
foot(fig, "H = 256 held-out validation sequences. Controls: LB-best's own fine-tune (top left) and D1 (top right), "
          "same recipes and seeds without the MTP heads.")
fig.savefig(OUT / "mtp_training.png", dpi=130, facecolor=T.SURFACE)
plt.close(fig)

# ------------------------------------------------------------------------------------------------ 2. forecasts
SEQ, K_, LO, HI = 88, 0, 2000, 2600
model, _, _ = MTP.load_mtp_checkpoint(R["A"] / "checkpoints" / "epoch003.pt", weights="ema")
model.eval()
X, Yq, _ = NL.SeqReader().read("valid", SEQ)
with torch.no_grad():
    Xt = torch.from_numpy(np.asarray(X, np.float32)[None])
    feats = NL.model_inputs(Xt, model.input_variant, exact_ema=NL.ema_exact_np(np.asarray(X, np.float32)[None]))
    y = model.forward_seq(feats, model.zero_hidden(1, "cpu"))[0][0].numpy()
    fy = model._last["fy"][0].view(-1, len(model.mtp_offsets), 2).numpy()
fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), facecolor=T.SURFACE, gridspec_kw=dict(width_ratios=[1, 1.55]))
ax = axes[0]
ks = model.mtp_offsets
sk = np.array([evA[f"skill_+{k}"] for k in ks])          # (K, 2): head, carry-forward
sk128 = np.array([ev128[f"skill_+{k}"] for k in ks])
xx = np.arange(len(ks))
ax.bar(xx - 0.2, sk[:, 1], width=0.36, color=NEUTRAL, label="current prediction carried forward", zorder=3)
ax.bar(xx + 0.2, sk[:, 0], width=0.36, color=T.ORANGE, label="forecast head (2×256, Arm A)", zorder=3)
for i in range(len(ks)):
    ax.annotate(f"+{sk[i, 0] - sk[i, 1]:.3f}", (xx[i] + 0.2, sk[i, 0]), xytext=(0, 4), textcoords="offset points",
                ha="center", fontsize=8.8, color=T.INK)
ax.set_xticks(xx)
ax.set_xticklabels([f"+{k} rows" for k in ks])
ax.set_ylabel("H score against the target k rows later", color=T.INK2, fontsize=9)
ax.set_ylim(0, 0.86)
ax.set_title("the heads do forecast the future", loc="left", fontsize=10.5, color=T.INK)
ax.legend(loc="upper right", fontsize=8.5, frameon=False)
ax.text(0.98, 0.80, "2×128 MTP-pretrained heads: " + " / ".join(f"+{sk128[i, 0] - sk128[i, 1]:.3f}" for i in range(len(ks))),
        transform=ax.transAxes, fontsize=8.5, color=T.INK2, va="top", ha="right")
ax = axes[1]
r = np.arange(LO, HI)
ax.step(r, np.clip(Yq[LO:HI, K_], -2, 2), where="post", color=T.INK, lw=1.6, label="target", zorder=4)
ax.plot(r, np.clip(y[LO:HI, K_], -2, 2), color=T.BLUE, lw=1.2, label="model output (row t)", zorder=3)
for j, (k, col, ls) in enumerate(((32, T.ORANGE, "-"), (128, PLUM, (0, (4, 2))))):
    jj = list(ks).index(k)
    f = np.full(HI - LO, np.nan)
    src = r - k
    ok = src >= 0
    f[ok] = fy[src[ok], jj, K_]
    ax.plot(r, np.clip(f, -2, 2), color=col, lw=1.6, ls=ls, label=f"forecast made {k} rows earlier", zorder=3)
ax.set_xlim(LO, HI)
ax.set_xlabel(f"row in sequence {SEQ} (t0)", color=T.INK2, fontsize=9)
ax.set_title(f"what the heads predict: sequence {SEQ}, t0, rows {LO:,}–{HI:,}", loc="left", fontsize=10.5, color=T.INK)
ax.set_ylim(-1.95, 2.05)
ax.legend(loc="upper left", fontsize=8.5, frameon=False, ncol=4)
for a_ in axes:
    T.style(a_)
fig.tight_layout(rect=(0, 0.035, 1, 1))
foot(fig, "Left: on H, forecasting row t+k from the hidden state at row t. Right: each forecast drawn at the row it is "
          "about (so it was made k rows before that row).")
fig.savefig(OUT / "mtp_forecast.png", dpi=130, facecolor=T.SURFACE)
plt.close(fig)

# ------------------------------------------------------------------------------------------------ 3. self-correction
H = NL.heldout_groups()
Yall = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], np.float32)
Mall = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
z = np.load(RUNS / "mtp_20261106" / "selfcorr_A_e3.npz")
M0 = NL.seq_moments(Yall, z["P0"], Mall)
ci = {}
for e in (10, 30, 100):
    for kind in ("PR", "PC"):
        b = NL.paired_bootstrap(NL.seq_moments(Yall, z[f"{kind}_{e}"], Mall), M0, 3000)
        ci[(kind, e)] = (b["delta"], b["ci95"])
fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), facecolor=T.SURFACE)
ax = axes[0]
etas = [0.1, 1, 3, 10, 30, 100]
gA = [evA["selfcorrect"][str(float(e))][2] for e in etas]
g128 = [ev128["selfcorrect"][str(float(e))][2] for e in etas]
ax.plot(etas, gA, color=T.ORANGE, lw=2, marker="s", ms=6, label="2×256 Arm A (fine-tune MTP)", zorder=3)
ax.plot(etas, g128, color=PLUM, lw=2, marker="D", ms=6, label="2×128 (MTP from pretraining)", zorder=3)
for e in (10, 30, 100):
    d, c = ci[("PR", e)]
    ax.errorbar([e], [d], yerr=[[d - c[0]], [c[1] - d]], color=T.ORANGE, capsize=4, lw=1.2, zorder=2)
ce = [10, 30, 100]
ax.plot(ce, [ci[("PC", e)][0] for e in ce], color=T.INK2, lw=1.6, marker="o", ms=5, ls=(0, (3, 2)),
        label="same-size nudge, random direction (control)", zorder=3)
ax.axhline(0, color=T.INK2, lw=1)
ax.axhline(0.003, color=T.MUTED, lw=1, ls=(0, (4, 3)))
ax.text(0.12, 0.003, " needed to count as real: +0.003", va="bottom", fontsize=8.5, color=T.INK2)
ax.set_xscale("log")
ax.set_xticks(etas)
ax.set_xticklabels([f"{e:g}" for e in etas])
ax.set_ylim(-0.008, 0.0055)
ax.set_xlabel("step size of the test-time correction", color=T.INK2, fontsize=9)
ax.set_ylabel("gain on H over no correction", color=T.INK2, fontsize=9)
ax.set_title("self-correction at test time: gain by step size", loc="left", fontsize=10.5, color=T.INK)
ax.legend(loc="lower left", fontsize=8.5, frameon=False)
ax.text(0.02, 0.45, "cross-fit (pick on one half, score the other):\n2×256 +0.0009 · 2×128 +0.0000",
        transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color=T.INK)
ax = axes[1]
E = 30
Mx = NL.seq_moments(Yall, z[f"PR_{E}"], Mall)
tot = NL.wp_from_moments(Mx.sum(0))[0] - NL.wp_from_moments(M0.sum(0))[0]
loo = np.array([tot - (NL.wp_from_moments(Mx.sum(0) - Mx[i])[0] - NL.wp_from_moments(M0.sum(0) - M0[i])[0])
                for i in range(len(H))])
order = np.argsort(-loo)
top = order[:25]
cols = [T.ORANGE if v > 0 else NEUTRAL for v in loo[top]]
ax.bar(np.arange(25), loo[top], color=cols, zorder=3)
for j in range(5):
    ax.annotate(str(int(H[top[j]])), (j, loo[top[j]]), xytext=(0, 3), textcoords="offset points", ha="center",
                va="bottom", fontsize=8, color=T.INK, rotation=0 if j == 0 else 90)
share5 = loo[order[:5]].sum() / tot
ax.axhline(0, color=T.INK2, lw=1)
ax.set_xticks([])
ax.set_xlabel("the 25 sequences that gain most, of 256 (labels: sequence number)", color=T.INK2, fontsize=9)
ax.set_ylabel("contribution to the pooled gain (H score)", color=T.INK2, fontsize=9)
ax.set_title(f"who gains: step 30, 2×256 Arm A (total {tot:+.4f})", loc="left", fontsize=10.5, color=T.INK)
ax.text(0.97, 0.92, f"top 5 carry {100 * share5:.0f}% of the gain\nthe other 251: {tot - loo[order[:5]].sum():+.4f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=9, color=T.INK)
for a_ in axes:
    T.style(a_)
fig.tight_layout(rect=(0, 0.035, 1, 1))
foot(fig, "Each H sequence gets its own nudge to the hidden state, updated every 100 rows from the input-change forecast "
          "errors once those inputs have arrived. Error bars: 95% paired bootstrap over sequences.")
fig.savefig(OUT / "mtp_selfcorr.png", dpi=130, facecolor=T.SURFACE)
plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("*.png")), f"| top-5 share {share5:.2f}, total {tot:+.4f}")
