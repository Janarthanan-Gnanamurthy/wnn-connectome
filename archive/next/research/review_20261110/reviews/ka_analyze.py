"""kill_audit analysis: re-score historical runs on NON-FINE H against their own-size controls (CPU, from h_moments.npz)."""
import json
import sys

import numpy as np

import ka_lib as K

out = []


def pr(*a):
    s = " ".join(str(x) for x in a)
    out.append(s)
    print(s)


# ---------------------------------------------------------------- A. sanity vs coarse_scan.json
js = json.loads((K.NEXT / "runs" / "coarse_scan.json").read_text())
dmax_all = dmax_co = 0.0
n = 0
for r in js:
    key = f"{r['run']}/oof/{r['file']}"
    if key in K.IDX and "all" in r:
        m = K.PM[K.IDX[key]]
        dmax_all = max(dmax_all, abs(K.wp(m) - r["all"]))
        dmax_co = max(dmax_co, abs(K.wp(m, K.CO) - r["coarse"]))
        n += 1
pr(f"## A. sanity: {n} files overlap coarse_scan.json; max |all diff| {dmax_all:.2e}, max |coarse diff| {dmax_co:.2e}")
pr(f"files scanned {len(K.NAMES)}; H classes fine/u241/u469/coarse = {len(K.FINE)}/{len(K.C1)}/{len(K.C2)}/{len(K.CO)}; "
   f"non-fine {len(K.NF)} (unchained {len(K.NFU)}, chained {len(K.NFC)}); unchained all {len(K.UN)}")
W = K.YM[:, :, 0].sum(1)
pr("weight share fine/u241/u469/coarse: " + " ".join(f"{W[ix].sum() / W.sum():.3f}" for ix in (K.FINE, K.C1, K.C2, K.CO)))


def M(run, ep):
    return K.mom(run, ep)


def show(label, a, b):
    pr(f"  {label:44s} {K.line(a, b)}")


# ---------------------------------------------------------------- B. yardsticks vs the LB
LB = [  # (label, run, epoch, LB)
    ("ftT0 2x128 hard-pre e6", "ftT0_H_lr1e4_20261026_201405", 6, 0.65765),
    ("D1 2x128 distill ft e6", "ftD1_H_hard_20261027_015623", 6, 0.65980),
    ("proto13 2x128 13-ep ft", "ftLVproto10r_H_20261105_003510", 3, 0.65554),
    ("TXC0 2x128 3ep-pre ft e3", "ftTX_C0_H_20261109_232346", 3, 0.66066),
    ("W256 2x256 ft e3", "ftD256_H_20261027_040359", 3, 0.66235),
    ("CH2000 2x256 ft e6", "ftD256_H_chunk2000_20261027_163206", 6, 0.6595),
    ("3x256 ft e2", "ftD256L3_H_20261027_220529", 2, 0.66366),
    ("3x256 e12 ft e2", "ftD256L3e12_H_20261107_222830", 2, 0.66194),
    ("4x256 ft e2", "ftD256L4_H_20261107_221455", 2, 0.66435),
    ("4x256 Big2 ft e2", "ftDBT_L4H256_H_20261108_013410", 2, 0.66439),
    ("3x320 Big2 ft e2 (LB-best)", "ftDBT_L3H320_H_20261108_012924", 2, 0.66505),
    ("3x320 pre7 only", "DBT_L3H320_s42_20261108_004503", 7, 0.66195),
    ("TD97 3x320 ft e2", "ftDTD_TD97_H_20261108_110535", 2, 0.66453),
    ("RSI1 3x384 resscale ft e2", "ftDBLK_RSI1_H_20261108_161053", 2, 0.66425),
    ("HS2 two-speed ft e2", "ftDHS_HS2_H_20261109_000646", 2, 0.66419),
    ("lab 3x352 b128 ft e2", "lab352_20261109/runs/ftDBT_L3H352_H_20261109_130105", 2, 0.66453),
]
pr("\n## B. LB-scored models with clean H predictions: every yardstick")
pr(f"  {'model':30s} {'LB':>8s} {'H all':>7s} {'nonfine':>7s} {'NFunch':>7s} {'unch':>7s} {'fine':>7s} {'u241':>7s} {'u469':>7s} {'coarse':>7s}")
rows = []
for lab, run, ep, lb in LB:
    try:
        s = K.scores(M(run, ep))
    except KeyError as e:
        pr("  MISSING", lab, e); continue
    rows.append((lab, lb, s))
    pr(f"  {lab:30s} {lb:8.5f} {s['all']:7.4f} {s['nf']:7.4f} {s['nfu']:7.4f} {s['un']:7.4f} {s['fine']:7.4f} {s['c1']:7.4f} {s['c2']:7.4f} {s['co']:7.4f}")

keys = [("all", "total H"), ("nf", "non-fine H"), ("nfu", "non-fine unchained"), ("un", "unchained total"), ("co", "coarse"),
        ("fine", "fine")]


def rank(x):
    return np.argsort(np.argsort(x)).astype(float)


lbv = np.array([r[1] for r in rows])
pr("\n  Spearman(LB, yardstick) over all models / pairwise sign agreement:")
for k, nm in keys:
    v = np.array([r[2][k] for r in rows])
    sp = np.corrcoef(rank(lbv), rank(v))[0, 1]
    res = {}
    for name, lo, hi in (("|dLB|>=0.001", 0.001, 9), ("|dLB|>=0.0004", 0.0004, 9), ("0.0004<=|dLB|<0.003", 0.0004, 0.003)):
        ok = tot = 0
        for i in range(len(rows)):
            for j in range(i):
                d = lbv[i] - lbv[j]
                if lo <= abs(d) < hi:
                    tot += 1; ok += int(np.sign(v[i] - v[j]) == np.sign(d))
        res[name] = f"{ok}/{tot}"
    pr(f"    {nm:20s} spearman {sp:+.3f} | " + " | ".join(f"{a} {b}" for a, b in res.items()))

# big-model family only (3-layer+ / 3x320-budget): the regime where selection matters now
big = [r for r in rows if any(t in r[0] for t in ("3x256", "4x256", "3x320", "TD97", "RSI1", "HS2", "3x352"))]
lbb = np.array([r[1] for r in big])
pr(f"\n  Big-model family only ({len(big)} models, LB range {lbb.min():.5f}-{lbb.max():.5f}):")
for k, nm in keys:
    v = np.array([r[2][k] for r in big])
    sp = np.corrcoef(rank(lbb), rank(v))[0, 1]
    pe = np.corrcoef(lbb, v)[0, 1]
    ok = tot = 0
    for i in range(len(big)):
        for j in range(i):
            d = lbb[i] - lbb[j]
            if abs(d) >= 0.0004:
                tot += 1; ok += int(np.sign(v[i] - v[j]) == np.sign(d))
    pr(f"    {nm:20s} spearman {sp:+.3f} pearson {pe:+.3f} | pair signs (|dLB|>=0.0004) {ok}/{tot}")

# ---------------------------------------------------------------- C. noise floors
pr("\n## C. noise floors on the yardsticks (same recipe, different seed / hardware)")
C_PAIRS = [
    ("T0 s43 vs s42 pretrain e5 (2x128 hard)", ("T0_trainonly_s43", 5), ("T0_trainonly_s42", 5)),
    ("D2 s43 vs D1 s42 ft e6 (2x128)", ("ftD2_H_20261027_035214", 6), ("ftD1_H_hard_20261027_015623", 6)),
    ("ftLVc (fresh opt) vs ftD1_H_hard e6", ("ftLVc_H_20261104_161737", 6), ("ftD1_H_hard_20261027_015623", 6)),
    ("2x256 ft 5090 vs L40S e3", ("pod_rsem_20261028/ftCTRL_H_20261028_004242", 3), ("ftD256_H_20261027_040359", 3)),
    ("2x256 ft 5090 vs L40S e2", ("pod_rsem_20261028/ftCTRL_H_20261028_004242", 2), ("ftD256_H_20261027_040359", 2)),
    ("2x256 ft seed43 vs seed42 e3 (5090)", ("pod_rsem2_20261028/ftCTRL_H_s43_20261028_133756", 3), ("pod_rsem2_20261028/ftCTRL_H_20261028_132551", 3)),
    ("2x256 ft seed43 vs seed42 e2 (5090)", ("pod_rsem2_20261028/ftCTRL_H_s43_20261028_133756", 2), ("pod_rsem2_20261028/ftCTRL_H_20261028_132551", 2)),
    ("3x320 ft laptop CTRL vs pod e2", ("ftCW_CTRL_H_20261109_053400", 2), ("ftDBT_L3H320_H_20261108_012924", 2)),
    ("3x320 ft laptop CTRL6 vs pod e3", ("ftCTRL6_L3H320_H_20261110_024646", 3), ("ftDBT_L3H320_H_20261108_012924", 3)),
    ("C43 vs D1 pretrain e3 (2x128, seed)", ("C43_20261107_154503", 3), ("D1_s42_LAe2e_20261027_011125", 3)),
]
for lab, a, b in C_PAIRS:
    try:
        show(lab, M(*a), M(*b))
    except KeyError as e:
        pr("  MISSING", lab, e)

# ---------------------------------------------------------------- D. dead ideas vs own-size controls
D1P, D1F, D2F = ("D1_s42_LAe2e_20261027_011125", 5), ("ftD1_H_hard_20261027_015623", 6), ("ftD2_H_20261027_035214", 6)
LVC = ("ftLVc_H_20261104_161737", 6)
W256P = ("pod_arch_20261028/CTRL_D256_20261028_222106", 7)
W256F = "ftD256_H_20261027_040359"
ARCHF = "pod_arch_20261028/ftCTRL_H_20261028_230916"
R1F = "pod_rsem_20261028/ftCTRL_H_20261028_004242"
R2F, R2F43 = "pod_rsem2_20261028/ftCTRL_H_20261028_132551", "pod_rsem2_20261028/ftCTRL_H_s43_20261028_133756"
BIGP, BIGF = ("DBT_L3H320_s42_20261108_004503", 7), "ftDBT_L3H320_H_20261108_012924"
T0F = "ftT0_H_lr1e4_20261026_201405"

GROUPS = [
    ("D-1  2x128 two-epoch pilots (paired pretrains, e2)", [
        ("deep-transition dt2 vs ctrl", ("DTP_dt2_h128", 2), ("DTP_ctrl_h128", 2)),
        ("i0-only vs ctrl", ("I0P_i0only_h128", 2), ("I0P_ctrl_h128", 2)),
        ("i1-book-drop vs ctrl", ("I1B_drop_h128", 2), ("I1B_ctrl_h128", 2)),
    ]),
    ("D-2  2x128 pretrain variants vs D1 pretrain e5 (distilled) or T0 (hard)", [
        ("CoLA in-place A1 vs T0 s42 (e5)", ("A1_s42", 5), ("T0_trainonly_s42", 5)),
        ("multiscale-EMA inputs Tms vs T0 s42", ("Tms_trainonly_s11", 5), ("T0_trainonly_s42", 5)),
        ("multiscale-EMA inputs Tms vs T0 s43", ("Tms_trainonly_s11", 5), ("T0_trainonly_s43", 5)),
        ("raw/plain/no-norm Traw vs T0 s42", ("Traw_trainonly_s12", 5), ("T0_trainonly_s42", 5)),
        ("distillation D1 vs T0 s42 (reference)", D1P, ("T0_trainonly_s42", 5)),
        ("TD97 labels pretrain vs D1", ("D_TD97_s42", 5), D1P),
        ("TD99 labels pretrain vs D1", ("D_TD99_s42", 5), D1P),
        ("level CE pretrain LVpre vs D1", ("D_LVpre_s42", 5), D1P),
        ("MTP pretrain vs D1", ("D1MTP_s42", 5), D1P),
        ("coarse-mix pretrain CMIX vs D1", ("CMIX_s42", 5), D1P),
        ("group-heads pretrain GRP vs D1", ("GRP_s42", 5), D1P),
        ("adapter G3 pretrain ADP42 vs D1", ("ADP42", 5), D1P),
        ("batch-Pearson pretrain PB42 vs D1", ("PB42", 5), D1P),
    ]),
    ("D-3  2x128 fine-tunes at e6 vs D1 (s42) / D2 (s43) / ftLVc (fresh-opt control)", [
        ("LA50 labels D3 vs D1", ("ftD3_LA50_H", 6), D1F),
        ("LA100 labels D5 vs D1", ("ftD5_H", 6), D1F),
        ("LA50 w_la .25 Sw25 vs D3", ("ftSw25_H", 6), ("ftD3_LA50_H", 6)),
        ("LA50 w_la .75 Sw75 vs D3", ("ftSw75_H", 6), ("ftD3_LA50_H", 6)),
        ("8 causal teachers Sc8 vs D3", ("ftSc8_H", 6), ("ftD3_LA50_H", 6)),
        ("ft with LA labels vs hard (D1)", ("ftD1_H_la_LAe2e", 6), D1F),
        ("ft with xfit LA labels vs hard (D1)", ("ftD1_H_xfit_LAe2e", 6), D1F),
        ("TD97 vs D1", ("ftD_TD97_H", 6), D1F),
        ("TD99 vs D1", ("ftD_TD99_H", 6), D1F),
        ("level head LV03 vs ftLVc", ("ftLV03_H", 6), LVC),
        ("level head LV1 vs ftLVc", ("ftLV1_H", 6), LVC),
        ("level CE from pretrain LVpre vs D1", ("ftLVpre_H", 6), D1F),
        ("LVy (|y| level weights) vs LVpre", ("ftLVy_H", 6), ("ftLVpre_H", 6)),
        ("LVs (sqrt|y|) vs LVpre", ("ftLVs_H", 6), ("ftLVpre_H", 6)),
        ("LVseq (filter NLL) vs LVpre", ("ftLVseq_H", 6), ("ftLVpre_H", 6)),
        ("LVseq2 vs LVpre", ("ftLVseq2_H", 6), ("ftLVpre_H", 6)),
        ("hypersphere proto 6ep vs ftLVc", ("ftLVproto_H", 6), LVC),
        ("HL-Gauss vs ftLVc", ("ftAUX_hlgauss_H", 6), LVC),
        ("CORAL vs ftLVc", ("ftAUX_coral_H", 6), LVC),
        ("TEA (e5) vs ftLVc e5", ("ftAUX_tea_H", 5), ("ftLVc_H_20261104_161737", 5)),
        ("proto 10ep s43 e10 vs ftLVc e6", ("ftLVproto10_H", 10), LVC),
        ("proto13 (10r e3) vs ftLVc e6  [LB -0.0043]", ("ftLVproto10r_H", 3), LVC),
        ("MTP from pretrain ftD1MTP vs D1", ("ftD1MTP_H", 6), D1F),
        ("coarse-mix M1 vs D1", ("ftCMIX_ft_H", 6), D1F),
        ("coarse-mix M2 vs D1", ("ftCMIX_pre_H", 6), D1F),
        ("group heads G1 vs D1", ("ftGRP_ft_H", 6), D1F),
        ("group heads G2 vs D1", ("ftGRP_pre_H", 6), D1F),
        ("group heads G2 vs D2", ("ftGRP_pre_H", 6), D2F),
        ("adapters G3 s42 vs D1", ("ftADP42_H", 6), D1F),
        ("adapters G3 s43 vs D2", ("ftADP43_H", 6), D2F),
        ("batch-Pearson PB42 vs D1", ("ftPB42_H_", 6), D1F),
        ("batch-Pearson PB43 vs D2", ("ftPB43_H_", 6), D2F),
        ("PB ft PB42p vs D1", ("ftPB42p_H", 6), D1F),
        ("PB ft PB43p vs D2", ("ftPB43p_H", 6), D2F),
        ("W1 (LA only) ft e3 vs C0 ft e3", ("ftTX_W1_H", 3), ("ftTX_C0_H", 3)),
        ("TXC0 ft e3 vs D1 ft e6  [LB +0.0009]", ("ftTX_C0_H", 3), D1F),
        ("D1 ft e3 vs D1 ft e6 (shorter ft)", ("ftD1_H_hard_20261027_015623", 3), D1F),
        ("D1 ft e2 vs D1 ft e6 (shorter ft)", ("ftD1_H_hard_20261027_015623", 2), D1F),
    ]),
    ("D-4  T0-base fine-tunes (2x128 hard pretrain) at e6 vs ftT0_lr1e4", [
        ("lattice head LBF1 e6 vs ftT0", ("LBF1_ft_T0", 6), (T0F, 6)),
        ("lattice head LBF1 e3 vs ftT0 e3", ("LBF1_ft_T0", 3), (T0F, 3)),
        ("ft lr 2e-4 vs 1e-4 (e6)", ("ftT0_H_lr2e4", 6), (T0F, 6)),
        ("ft LA labels vs hard (T0)", ("ftT0_H_la_LAe2e", 6), (T0F, 6)),
        ("ft xfit labels vs hard (T0)", ("ftT0_H_xfit_LAe2e", 6), (T0F, 6)),
    ]),
    ("D-5  2x256-budget pretrains (e7) vs 2x256 GRU pretrain e7", [
        ("3x256 depth vs 2x256  [LB +0.0013 after ft]", ("D256L3_s42", 7), W256P),
        ("W256 LA50 labels vs LA25", ("W256LA50_s42", 7), W256P),
        ("level-CE LV256 vs 2x256", ("D_LV256_s42", 7), W256P),
        ("latch detached vs 2x256", ("D_LATCHdet_s42", 7), W256P),
        ("TFM 4xd256 vs 2x256", ("pod_arch_20261028/TFM256L4", 7), W256P),
        ("minGRU 4xd256 vs 2x256", ("pod_arch_20261028/MGU256L4", 7), W256P),
        ("hybrid TCN+GRU+attn vs 2x256", ("pod_arch_20261028/HYB256", 7), W256P),
        ("SSM d192L4 (b32) vs 2x256", ("SSM_d192L4N64_b32_s42_20261105_152246", 7), W256P),
        ("TFM2EV events e10 vs 2x256 e7", ("pod_arch2_20261029/TFM2EV_", 10), W256P),
        ("TFM2EVSP spread head e10 vs 2x256 e7", ("pod_arch2_20261029/TFM2EVSP_", 10), W256P),
        ("minGRU 4xd256 vs 3x256 GRU (similar size)", ("pod_arch_20261028/MGU256L4", 7), ("D256L3_s42", 7)),
        ("TFM 4xd256 vs 3x256 GRU (similar size)", ("pod_arch_20261028/TFM256L4", 7), ("D256L3_s42", 7)),
        ("minGRU 4xd256 vs 3x320 Big2 pre (2.6M)", ("pod_arch_20261028/MGU256L4", 7), BIGP),
    ]),
    ("D-6  2x256-budget fine-tunes vs 2x256 GRU ft (same epoch; L40S control unless noted)", [
        ("3x256 e2 vs 2x256 e3  [LB +0.0013]", ("ftD256L3_H", 2), (W256F, 3)),
        ("3x256 e2 vs 2x256 e2", ("ftD256L3_H", 2), (W256F, 2)),
        ("chunk2000 e6 vs e3 ctrl  [LB -0.0029]", ("ftD256_H_chunk2000", 6), (W256F, 3)),
        ("chunk2000 e3 vs e3 ctrl", ("ftD256_H_chunk2000", 3), (W256F, 3)),
        ("chunk5000 e6 vs e3 ctrl", ("ftD256_H_chunk5000", 6), (W256F, 3)),
        ("ft lr5e-5 e6 vs lr1e-4 e3", ("ftD256LA25_lr5e5_H", 6), (W256F, 3)),
        ("batch-128 pretrain ft e3 vs b64 e3", ("ftD256b128_H", 3), (W256F, 3)),
        ("batch-128 pretrain ft e2 vs b64 e2", ("ftD256b128_H", 2), (W256F, 2)),
        ("W256 LA50 ft e3 vs LA25 e3", ("ftW256LA50_H", 3), (W256F, 3)),
        ("W256 LA100 ft e2 vs LA25 e2", ("ftW256LA100_H", 2), (W256F, 2)),
        ("2x320 LA50 ft e2 vs 2x256 LA25 e3", ("ftW320LA50_H", 2), (W256F, 3)),
        ("2x320 LA50 ft e2 vs 2x256 LA50 e2", ("ftW320LA50_H", 2), ("ftW256LA50_H", 2)),
        ("2x320 LA50 lr5e5 e2 vs 2x256 LA25 e3", ("ftW320LA50_lr5e5_H", 2), (W256F, 3)),
        ("level head LV256 e3 vs 2x256 e3", ("ftLV256_H", 3), (W256F, 3)),
        ("level head LV256 e2 vs 2x256 e2", ("ftLV256_H", 2), (W256F, 2)),
        ("latch detached mean head e3 vs e3", ("ftLATCHdet_H", 3), (W256F, 3)),
        ("MTP A e3 vs ctrl e3", ("ftMTP_A_H_20261106_170155", 3), (W256F, 3)),
        ("MTP B e3 vs ctrl e3", ("ftMTP_B_H", 3), (W256F, 3)),
        ("TFM e2 vs ctrl e2", ("pod_arch_20261028/ftTFM256L4_H", 2), (ARCHF, 2)),
        ("TFM e2 vs ctrl e3 (best vs best)", ("pod_arch_20261028/ftTFM256L4_H", 2), (ARCHF, 3)),
        ("minGRU e2 vs ctrl e2", ("pod_arch_20261028/ftMGU256L4_H", 2), (ARCHF, 2)),
        ("minGRU e2 vs ctrl e3 (best vs best)", ("pod_arch_20261028/ftMGU256L4_H", 2), (ARCHF, 3)),
        ("minGRU lr5e5 e2 vs ctrl e3", ("pod_arch_20261028/ftMGU256L4_lr5e5_H", 2), (ARCHF, 3)),
        ("minGRU lr5e5 e3 vs ctrl e3", ("pod_arch_20261028/ftMGU256L4_lr5e5_H", 3), (ARCHF, 3)),
        ("minGRU e2 vs 3x256 GRU e2 (similar size)", ("pod_arch_20261028/ftMGU256L4_H", 2), ("ftD256L3_H", 2)),
        ("hybrid e2 vs ctrl e2", ("pod_arch_20261028/ftHYB256_H", 2), (ARCHF, 2)),
        ("hybrid e2 vs ctrl e3 (best vs best)", ("pod_arch_20261028/ftHYB256_H", 2), (ARCHF, 3)),
        ("SSM e2 vs ctrl e2", ("ftSSM_d192L4N64", 2), (W256F, 2)),
        ("SSM e2 vs ctrl e3 (best vs best)", ("ftSSM_d192L4N64", 2), (W256F, 3)),
        ("TFM2EV lr3e-5 e2 vs ctrl e3", ("pod_arch2_20261029/ftTFM2EV_lr3e-5_H", 2), (W256F, 3)),
        ("TFM2EVSP lr3e-5 e2 vs ctrl e3", ("pod_arch2_20261029/ftTFM2EVSP_lr3e-5_H", 2), (W256F, 3)),
        ("RSEM R6 (5090) e3 vs CTRL 5090 e3", ("pod_rsem_20261028/ftRSEM_R6_H", 3), (R1F, 3)),
        ("RSEM R0 no-regime e2 vs CTRL 5090 e2", ("pod_rsem_20261028/ftRSEM_R0_H", 2), (R1F, 2)),
        ("RSEM T6 s42 e3 vs CTRL s42 e3", ("pod_rsem2_20261028/ftRSEM_T6_H_20261028_132929", 3), (R2F, 3)),
        ("RSEM T6 s43 e3 vs CTRL s43 e3", ("pod_rsem2_20261028/ftRSEM_T6_H_s43", 3), (R2F43, 3)),
        ("RSEM T6 s42 e5 vs CTRL s42 e5", ("pod_rsem2_20261028/ftRSEM_T6_H_20261028_132929", 5), (R2F, 5)),
        ("RSEM T6 s43 e5 vs CTRL s43 e5", ("pod_rsem2_20261028/ftRSEM_T6_H_s43", 5), (R2F43, 5)),
        ("RSEM T6 s42 e5 vs CTRL s42 e3 (best ctrl)", ("pod_rsem2_20261028/ftRSEM_T6_H_20261028_132929", 5), (R2F, 3)),
        ("RSEM T6E s42 e3 vs CTRL s42 e3", ("pod_rsem2_20261028/ftRSEM_T6E_H_20261028_132928", 3), (R2F, 3)),
        ("RSEM T6E s43 e3 vs CTRL s43 e3", ("pod_rsem2_20261028/ftRSEM_T6E_H_s43", 3), (R2F43, 3)),
    ]),
    ("D-7  3x320-budget (already judged on non-fine by M; reproduced as a check) vs LB-best ft e2", [
        ("3x320 ft e1 vs e2", (BIGF, 1), (BIGF, 2)),
        ("3x320 ft e3 vs e2", (BIGF, 3), (BIGF, 2)),
        ("pre7 only vs ft e2  [LB -0.0031]", BIGP, (BIGF, 2)),
        ("4x256 Big2 e2  [LB -0.0007]", ("ftDBT_L4H256_H", 2), (BIGF, 2)),
        ("TD97 e2  [LB -0.0005]", ("ftDTD_TD97_H", 2), (BIGF, 2)),
        ("TDMIX e2", ("ftDTD_TDMIX_H", 2), (BIGF, 2)),
        ("W384T plain e2", ("ftDTD_W384T_H", 2), (BIGF, 2)),
        ("RS384 e2", ("ftDBLK_RS384_H", 2), (BIGF, 2)),
        ("LG384 e2", ("ftDBLK_LG384_H", 2), (BIGF, 2)),
        ("LGD2 e2", ("ftDBLK_LGD2_H", 2), (BIGF, 2)),
        ("RSI1 e2  [LB -0.0008]", ("ftDBLK_RSI1_H", 2), (BIGF, 2)),
        ("HS1 e2", ("ftDHS_HS1_H", 2), (BIGF, 2)),
        ("HS2 e2  [LB -0.0009]", ("ftDHS_HS2_H", 2), (BIGF, 2)),
        ("lab 3x352 b128 e2  [LB -0.0005]", ("lab352_20261109/runs/ftDBT_L3H352_H", 2), (BIGF, 2)),
        ("proto head 3x320 e2", ("ftDBT_L3H320proto_H", 2), (BIGF, 2)),
        ("proto head 3x320 e3 vs e3", ("ftDBT_L3H320proto_H", 3), (BIGF, 3)),
        ("class-weight CWA e2 vs laptop CTRL e2", ("ftCW_CWA_H", 2), ("ftCW_CTRL_H", 2)),
        ("class-weight CWB e2 vs laptop CTRL e2", ("ftCW_CWB_H", 2), ("ftCW_CTRL_H", 2)),
        ("U1 (u=1.0) e2 vs laptop CTRL e2", ("ftU1_L3H320_H", 2), ("ftCW_CTRL_H", 2)),
        ("U1 (u=1.0) e3 vs laptop CTRL e3", ("ftU1_L3H320_H", 3), ("ftCW_CTRL_H", 3)),
        ("CROP8k e2 vs CTRL6 e2", ("ftCROP8k_L3H320_H", 2), ("ftCTRL6_L3H320_H", 2)),
        ("CROP8k e3 vs CTRL6 e2 (best vs best)", ("ftCROP8k_L3H320_H", 3), ("ftCTRL6_L3H320_H", 2)),
        ("old 4x256 e2 vs old 3x256 e2  [LB +0.0007]", ("ftD256L4_H", 2), ("ftD256L3_H", 2)),
        ("3x256 e12 e2 vs 3x256 e2  [LB -0.0017]", ("ftD256L3e12_H", 2), ("ftD256L3_H", 2)),
        ("4x256 Big2 e2 vs old 4x256 e2  [LB +0.0000]", ("ftDBT_L4H256_H", 2), ("ftD256L4_H", 2)),
        ("3x320 Big2 e2 vs old 3x256 e2  [LB +0.0014]", (BIGF, 2), ("ftD256L3_H", 2)),
    ]),
]
for title, pairs in GROUPS:
    pr(f"\n## {title}")
    for lab, a, b in pairs:
        try:
            show(lab, M(*a), M(*b))
        except KeyError as e:
            pr("  MISSING", lab, str(e)[:150])

(K.P1 / "kill_audit_rescore.txt").write_text("\n".join(out), encoding="utf-8")

# ---------------------------------------------------------------- E. full per-file table
import csv
with open(K.P1 / "kill_audit_all_files.csv", "w", newline="", encoding="utf-8") as f:
    wri = csv.writer(f)
    wri.writerow(["file", "H_all", "nonfine", "nonfine_unchained", "unchained_all", "fine", "u241", "u469", "coarse"])
    for i, nme in enumerate(K.NAMES):
        if np.isnan(K.PM[i]).any():
            continue
        s = K.scores(K.PM[i])
        wri.writerow([nme] + [f"{s[k]:.5f}" for k in ("all", "nf", "nfu", "un", "fine", "c1", "c2", "co")])
