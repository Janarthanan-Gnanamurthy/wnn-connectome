"""stats_skeptic: paired-bootstrap SE on H for fine-tune pairs (twins, F3/F4 analogs), from h_moments.npz."""
import sys
sys.path.insert(0, r"C:/Users/janag/AppData/Local/Temp/claude/8b04305891a6bd71/a1a52c62-22af-4dbb-9e72-79c288834909/scratchpad/p1")
import numpy as np
import ka_lib as K

def sd(a, b, idx, n_boot=3000, seed=0):
    n = len(idx); rng = np.random.default_rng(seed)
    C = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(np.float64)
    yb = (C @ K.YM[idx].reshape(n, -1)).reshape(n_boot, 2, 3)
    ab = (C @ a[idx].reshape(n, -1)).reshape(n_boot, 2, 3)
    bb = (C @ b[idx].reshape(n, -1)).reshape(n_boot, 2, 3)
    d = K.wp_sums(yb, ab) - K.wp_sums(yb, bb)
    return float(d.std())

def row(label, ra, ea, rb, eb):
    try:
        a, b = K.mom(ra, ea), K.mom(rb, eb)
    except KeyError as e:
        print("MISSING", label, e); return None
    dt, dn = K.wp(a) - K.wp(b), K.wp(a, K.NF) - K.wp(b, K.NF)
    st, sn = sd(a, b, K.ALL), sd(a, b, K.NF)
    print("%-46s tot %+.4f (se %.4f) | NF %+.4f (se %.4f) | NF abs %.4f %.4f" % (label, dt, st, dn, sn, K.wp(a, K.NF), K.wp(b, K.NF)))
    return dt, st, dn, sn

print("== fine-tune SEED / MACHINE twins (same recipe) ==")
tw = []
for e in (2, 3, 4, 6):
    tw.append(row(f"2x256 ftCTRL s43 vs s42 e{e}", "pod_rsem2_20261028/ftCTRL_H_s43", e, "pod_rsem2_20261028/ftCTRL_H_2", e) if False else
              row(f"2x256 ftCTRL s43 vs s42 e{e}", "pod_rsem2_20261028/ftCTRL_H_s43_20261028_133756", e, "pod_rsem2_20261028/ftCTRL_H_20261028_132551", e))
for e in (2, 3, 5):
    tw.append(row(f"RSEM T6 s43 vs s42 e{e}", "pod_rsem2_20261028/ftRSEM_T6_H_s43_20261028_133756", e, "pod_rsem2_20261028/ftRSEM_T6_H_20261028_132929", e))
    tw.append(row(f"RSEM T6E s43 vs s42 e{e}", "pod_rsem2_20261028/ftRSEM_T6E_H_s43_20261028_133756", e, "pod_rsem2_20261028/ftRSEM_T6E_H_20261028_132928", e))
for e in (1, 2, 3, 4):
    tw.append(row(f"3x320 laptop CTRL6 vs pod DBT e{e} (same seed)", "ftCTRL6_L3H320_H", e, "ftDBT_L3H320_H", e))
for e in (2, 3, 6):
    row(f"2x256 5090 ftCTRL vs L40S ftD256 e{e}", "pod_arch_20261028/ftCTRL_H_20261028_230916", e, "ftD256_H_2026", e)
    row(f"2x256 rsem2 ftCTRL(s42) vs L40S ftD256 e{e}", "pod_rsem2_20261028/ftCTRL_H_20261028_132551", e, "ftD256_H_2026", e)
row("2x128 pretrain T0 s43 vs s42 e5", "T0_trainonly_s43", 5, "T0_trainonly_s42", 5)
row("ADP43 vs ADP42 ft e3", "ftADP43_H", 3, "ftADP42_H", 3)
row("PB43 vs PB42 ft e3", "ftPB43_H", 3, "ftPB42_H", 3)
tw = [t for t in tw if t]
t = np.array(tw)
print("twin rows: rms observed tot %.4f, rms boot se tot %.4f | rms observed NF %.4f, rms boot se NF %.4f" % (
    np.sqrt((t[:, 0] ** 2).mean()), np.sqrt((t[:, 1] ** 2).mean()), np.sqrt((t[:, 2] ** 2).mean()), np.sqrt((t[:, 3] ** 2).mean())))

print("\n== fine-tune epoch contrasts on the LB-best and its laptop twin (S3) ==")
for run in ("ftDBT_L3H320_H", "ftCTRL6_L3H320_H"):
    for e in (1, 3, 4):
        row(f"{run} e{e} vs e2", run, e, run, 2)
    row(f"{run} e1 vs pretrain e7", run, 1, "DBT_L3H320_s42", 7)
    row(f"{run} e2 vs pretrain e7", run, 2, "DBT_L3H320_s42", 7)
    row(f"{run} e3 vs pretrain e7", run, 3, "DBT_L3H320_s42", 7)

print("\n== F3 analogs: soft-label fine-tunes (2x128) vs hard ==")
for e in (1, 2, 3, 6):
    row(f"D1 xfit_LAe2e vs hard e{e}", "ftD1_H_xfit_LAe2e", e, "ftD1_H_hard", e)
for e in (1, 2, 3, 6):
    row(f"D1 la_LAe2e vs hard e{e}", "ftD1_H_la_LAe2e", e, "ftD1_H_hard", e)
for e in (1, 2, 3, 6):
    row(f"T0 xfit_LAe2e vs hard(lr1e4) e{e}", "ftT0_H_xfit_LAe2e", e, "ftT0_H_lr1e4", e)

print("\n== other fine-tune-form pairs on the 3x320 (typical SE for a ft-variant delta) ==")
for e in (2, 3):
    row(f"U1 vs CTRL6 e{e}", "ftU1_L3H320_H", e, "ftCTRL6_L3H320_H", e)
    row(f"CROP8k vs CTRL6 e{e}", "ftCROP8k_L3H320_H", e, "ftCTRL6_L3H320_H", e)
    row(f"CWA vs CW_CTRL e{e}", "ftCW_CWA_H", e, "ftCW_CTRL_H", e)
    row(f"proto vs DBT e{e}", "ftDBT_L3H320proto_H", e, "ftDBT_L3H320_H", e)
row("MTP_A vs ftD256 e3", "ftMTP_A_H", 3, "ftD256_H_2026", 3)
print("\n== dropout-0.2 pretrain (confounded: low-rank gate) ==")
row("LGD2 (do 0.2) vs LG384 pretrain e7", "DBLK_LGD2_s42", 7, "DBLK_LG384_s42", 7)
for e in (2, 3, 4):
    row(f"ft LGD2 vs ft LG384 e{e}", "ftDBLK_LGD2_H", e, "ftDBLK_LG384_H", e)
print("\n== batch 128 vs 64 at 2x256 (P2 analog) ==")
for e in (2, 3):
    row(f"ftD256b128 vs ftD256 e{e}", "ftD256b128_H", e, "ftD256_H_2026", e)
print("\n== all-valid fine-tune vs R fine-tune can not be scored on H (in-sample) ==")
