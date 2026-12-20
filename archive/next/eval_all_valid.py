"""Score PRETRAIN checkpoints on ALL 1,873 valid sequences in ONE data pass (2026-11-10).
Why: pretrains never see valid, so all-valid WP is leak-free and has 7x the sequences of H (SE ~0.001 vs 0.002-0.004);
every pretrain comparison so far (sizes, labels, blocks) was judged on the 256 H seqs only. The LB rewards the
non-fine classes (rule 8/8), so non-fine WP is the headline number.
Outputs in --out: <tag>_moments.npy (1873,2,6 per-seq weighted moments), <tag>_scored_pred.npy (float32, scored rows
in sequence order), scored_index.npy (seq, row), results.json, REPORT.md.
usage: python eval_all_valid.py [--out runs/allvalid_YYYYMMDD] [--batch 32] [--models tag,tag] [--max-groups N]"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402

MODELS = [  # tag, pretrain checkpoint (EMA weights), note
    ("L3H320_big2", "runs/DBT_L3H320_s42_20261108_004503/checkpoints/epoch007.pt", "LB-best pretrain (ft -> 0.66505; pre-only 0.66195)"),
    ("L4H256_big2", "runs/DBT_L4H256_s42_20261108_004403/checkpoints/epoch007.pt", "4x256 Big2 labels (ft -> 0.66439)"),
    ("L4H256_old", "runs/D256L4_s42_20261107_212944/checkpoints/epoch007.pt", "4x256 old labels (ft -> 0.66435 / int8 0.66431)"),
    ("L3H256_old", "runs/D256L3_s42_20261027_200905/checkpoints/epoch007.pt", "3x256 old labels (ft -> 0.66366)"),
    ("L2H256_old", "runs/D256_s42_20261027_032829/checkpoints/epoch007.pt", "2x256 (ft -> 0.66235)"),
    ("L2H256_ctrl_l40s", "runs/pod_arch_20261028/CTRL_D256_20261028_222106/checkpoints/epoch007.pt", "2x256 same recipe, other GPU (noise pair)"),
    ("L3H256_e12", "runs/D256L3e12_s42_20261107_212814/checkpoints/epoch012.pt", "3x256 12-epoch pretrain (ft -> 0.66194)"),
    ("L3H320_TD97", "runs/DTD_TD97_s42_20261108_100706/checkpoints/epoch007.pt", "3x320 TD97 look-ahead labels (ft -> 0.66453)"),
    ("L3H320_TDMIX", "runs/DTD_TDMIX_s42_20261108_100806/checkpoints/epoch007.pt", "3x320 0.5 LA + 0.5 TD97 (not uploaded)"),
    ("L3H352_lab_b128", "runs/lab352_20261109/runs/DBT_L3H352_s42_20261109_121756/checkpoints/epoch007.pt", "3x352 batch 128 (ft -> 0.66453)"),
    ("L3H384_plain_TD97", "runs/DTD_W384T_s42_20261108_101735/checkpoints/epoch007.pt", "3x384 plain blocks + TD97"),
    ("L3H384_resscale01", "runs/DBLK_RS384_s42_20261108_124757/checkpoints/epoch007.pt", "3x384 resscale init 0.1"),
    ("L3H384_resscale1", "runs/DBLK_RSI1_s42_20261108_152729/checkpoints/epoch007.pt", "3x384 resscale init 1.0 (ft -> 0.66425)"),
    ("L3H384_lrgate", "runs/DBLK_LG384_s42_20261108_124857/checkpoints/epoch007.pt", "3x384 low-rank gate"),
    ("L3H384_lrgate_do2", "runs/DBLK_LGD2_s42_20261108_152629/checkpoints/epoch007.pt", "3x384 low-rank gate, dropout 0.2"),
    ("HS1_twospeed", "runs/DHS_HS1_s42_20261108_224343/checkpoints/epoch007.pt", "two-speed 2x256 + slow 3x512"),
    ("HS2_twospeed", "runs/DHS_HS2_s42_20261108_224443/checkpoints/epoch007.pt", "two-speed 3x256 + slow 3x384 (ft -> 0.66419)"),
    ("L2H320_LA50", "runs/W320LA50_s42_20261027_122033/checkpoints/epoch007.pt", "2x320 LA50 labels"),
    ("L2H256_LA50", "runs/W256LA50_s42_20261027_053206/checkpoints/epoch007.pt", "2x256 LA50 labels"),
    ("L2H256_LA100", "runs/W256LA100_s42_20261027_114928/checkpoints/epoch007.pt", "2x256 LA100 labels"),
]
REF = "L3H320_big2"
CLASS_NAMES = ["fine", "u241", "u469", "coarse"]

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=f"runs/allvalid_{time.strftime('%Y%m%d')}")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--chunk", type=int, default=1000)
ap.add_argument("--models", default=None, help="comma-separated tags (default all)")
ap.add_argument("--ckpt", action="append", default=[], metavar="TAG=PATH[=NOTE]",
                help="extra checkpoint(s) to evaluate (repeatable); with --models the listed tags are added to these")
ap.add_argument("--max-groups", type=int, default=0, help="smoke: only the first N valid groups")
a = ap.parse_args()
for spec in a.ckpt:
    parts = spec.split("=", 2)
    MODELS.append((parts[0], parts[1], parts[2] if len(parts) > 2 else "extra checkpoint"))
out = NEXT / a.out
out.mkdir(parents=True, exist_ok=True)
logf = open(out / "log.txt", "a", encoding="utf-8")


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    logf.write(line + "\n"); logf.flush()


dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
want = set(a.models.split(",")) | {s.split("=", 1)[0] for s in a.ckpt} if a.models else None
models, notes = {}, {}
for tag, p, note in MODELS:
    if want and tag not in want:
        continue
    pth = NEXT / p
    if not pth.exists():
        log(f"MISSING {tag}: {pth}"); continue
    m, _, meta = NL.load_checkpoint(pth, weights="auto", device=dev)
    m.eval()
    assert m.input_variant == "stream", (tag, m.input_variant)
    models[tag], notes[tag] = m, dict(note=note, path=p, weights=meta["weights_used"], arch=meta["arch"],
                                       params=int(sum(x.numel() for x in m.parameters())))
    log(f"loaded {tag}: {meta['weights_used']} weights, {notes[tag]['params']:,} params, {meta['arch']}")
if REF not in models:
    REF = next(iter(models))

cls = np.load(NEXT / "folds" / "valid_unit_class.npy")
folds = json.load(open(NEXT / "folds" / "folds_K5_chain2026.json"))
Hset = set(NL.heldout_groups())
chainedH = set()
for x, y in folds["links"]:
    if x in Hset and y not in Hset:
        chainedH.add(x)
    if y in Hset and x not in Hset:
        chainedH.add(y)
groups = list(range(NL.N_VALID))
if a.max_groups:
    groups = groups[: a.max_groups]
n = len(groups)
reader = NL.SeqReader()
loader = NL.BatchLoader(reader, [("valid", g) for g in groups], a.batch, shuffle_seed=None, prefetch=1)
moments = {t: np.zeros((n, 2, 6)) for t in models}
spreds = {t: [] for t in models}
sindex = []
tmodel = {t: 0.0 for t in models}
prev_tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
i0, t0 = 0, time.time()
log(f"{len(models)} models, {n} valid sequences, batch {a.batch}, device {dev}")
with torch.no_grad():
    for b in loader:
        X, Y, S = b["X"], b["Y"], b["S"]
        B = X.shape[0]
        E = NL.ema_exact_np(X)
        Xt = torch.from_numpy(X).to(dev)
        feats = NL.model_inputs(Xt, "stream", exact_ema=E)
        for tag, m in models.items():
            t1 = time.time()
            hs = m.zero_hidden(B, dev)
            outs = []
            for s in range(0, NL.SEQ_LEN, a.chunk):
                y, _, _, hs = m.forward_seq(feats[:, s:s + a.chunk], hs)
                outs.append(y.float().cpu().numpy())
            P = np.concatenate(outs, 1)
            moments[tag][i0:i0 + B] = NL.seq_moments(Y, P, S)
            spreds[tag].append(P[S].astype(np.float32))
            tmodel[tag] += time.time() - t1
        si, ri = np.nonzero(S)
        sindex.append(np.stack([np.asarray(groups)[i0 + si], ri], 1).astype(np.int32))
        i0 += B
        el = time.time() - t0
        log(f"  {i0}/{n} seqs, {el:.0f}s elapsed, ETA {el / i0 * (n - i0):.0f}s")
        del Xt, feats
torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev_tf32

np.save(out / "scored_index.npy", np.concatenate(sindex))
for tag in models:
    np.save(out / f"{tag}_moments.npy", moments[tag])
    np.save(out / f"{tag}_scored_pred.npy", np.concatenate(spreds[tag]))
gi = np.asarray(groups)
isH = np.array([g in Hset for g in gi])
isCh = np.array([g in chainedH for g in gi])
c = cls[gi]
nonfine = c != 0


def wp(M, sel):
    return float(NL.wp_from_moments(M[sel].sum(0))[0]) if sel.any() else float("nan")


def boot(Ma, Mb, sel):
    r = NL.paired_bootstrap(Ma[sel], Mb[sel], 1000)
    return {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in r.items()}


res = {}
for tag in models:
    M = moments[tag]
    r = dict(notes[tag], all=wp(M, np.ones(n, bool)), nonfine=wp(M, nonfine),
             per_class={CLASS_NAMES[k]: wp(M, c == k) for k in range(4)},
             H_all=wp(M, isH), H_nonfine=wp(M, isH & nonfine), R_nonfine=wp(M, ~isH & nonfine),
             H_unchained_nonfine=wp(M, isH & ~isCh & nonfine), seconds=round(tmodel[tag], 1))
    if tag != REF:
        r["vs_ref_all"] = boot(M, moments[REF], np.ones(n, bool))
        r["vs_ref_nonfine"] = boot(M, moments[REF], nonfine)
        r["vs_ref_R_nonfine"] = boot(M, moments[REF], ~isH & nonfine)
    res[tag] = r
json.dump(dict(ref=REF, n_groups=n, results=res), open(out / "results.json", "w"), indent=1, default=float)

lines = [f"# All-valid pretrain evaluation ({n} sequences, EMA weights, chunk {a.chunk})", "",
         f"Reference: {REF}. Paired bootstrap d = tag - ref (1000 resamples over sequences).", "",
         "| tag | params | all | NON-FINE | fine | u241 | u469 | coarse | H all | H non-fine | R non-fine | d non-fine vs ref [CI] | d all vs ref | note |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|"]
for tag, r in sorted(res.items(), key=lambda kv: -kv[1]["nonfine"]):
    pc = r["per_class"]

    def dci(k):
        if k not in r:
            return "ref"
        b = r[k]
        lo, hi = b["ci95"]
        return f"{b['delta']:+.4f} [{lo:+.4f},{hi:+.4f}] P>0 {b['p_gt0']:.2f}"
    lines.append(f"| {tag} | {r['params'] / 1e6:.2f}M | {r['all']:.4f} | **{r['nonfine']:.4f}** | {pc['fine']:.4f} | {pc['u241']:.4f} | "
                 f"{pc['u469']:.4f} | {pc['coarse']:.4f} | {r['H_all']:.4f} | {r['H_nonfine']:.4f} | {r['R_nonfine']:.4f} | "
                 f"{dci('vs_ref_nonfine')} | {dci('vs_ref_all')} | {r['note']} |")
(out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
log("\n".join(lines))
log("ALLVALID_DONE")
