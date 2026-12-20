"""SKEPTIC_LOSS S3 (diagnostic; GPU inference with frozen ckbest + closed-form ridge, NO training).
Re-check the loss researcher's free look-ahead teacher (E6) on the rows a STUDENT would actually be trained on:
  - H scored rows (metric)  -> should reproduce E6 (~0.755 with K10/25/50)
  - H unscored rows (|y| weights) and H all rows with (|y|+0.1) weights (student weighting)
  - train sequences (other regime; teacher fitted on R), all rows (|y|+0.1)
Two teacher fits: E6-style (R scored rows, |y|) and student-consistent (R all rows, |y|+0.1).
Model/feature code copied from e6_teacher.py (read-only import of src/trainer_resume.py)."""
import os, sys, time, random, importlib.util, json
import numpy as np, torch, pyarrow.parquet as pq
REPO = r"D:\wnn_connectome_starterpack"
sys.path.insert(0, REPO)
from utils import FEATURE_COLUMNS, TARGET_COLUMNS, WARMUP  # noqa
OUT = os.path.dirname(os.path.abspath(__file__))
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
spec = importlib.util.spec_from_file_location("trainer_resume", os.path.join(REPO, "src", "trainer_resume.py"))
tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)
ck = torch.load(os.path.join(REPO, "artifacts_resgru_auxiliary", "checkpoint_best.pt"), map_location="cpu", weights_only=False)
m = tr.ResConnectomeAuxiliaryGRU(dropout=0.1).cuda().eval()
m.load_state_dict(ck["model_state_dict"])
with torch.no_grad():
    for p, s in zip([p for p in m.parameters() if p.requires_grad], ck["ema_state_dict"]["shadow"]):
        p.copy_(s.cuda())
T = 20000; KS = [10, 25, 50]


class StreamGen:  # copy of e6_teacher.py / headrefit extract.py
    def __init__(self, X):
        self.X = X; self.prev = X[:, 0].clone(); self.ema = X[:, 0].clone()
        self.a = torch.tensor(0.1, device=X.device, dtype=torch.float32)

    def chunk(self, s, e):
        X = self.X; Bb, _, Dd = X.shape
        out = torch.empty((Bb, e - s, 3 * Dd), device=X.device)
        out[:, :, :Dd] = X[:, s:e]
        prevs = torch.cat([self.prev[:, None], X[:, s:e - 1]], 1) if s > 0 else torch.cat([X[:, :1], X[:, :e - 1]], 1)
        out[:, :, Dd:2 * Dd] = X[:, s:e] - prevs
        ema = self.ema
        for t in range(s, e):
            if t > 0:
                d = X[:, t] - ema; d = d * self.a; ema = ema + d
            out[:, t - s, 2 * Dd:] = X[:, t] - ema
        self.ema = ema; self.prev = X[:, e - 1].clone()
        return out


pfv = pq.ParquetFile(os.path.join(REPO, "datasets", "valid.parquet"))
pft = pq.ParquetFile(os.path.join(REPO, "datasets", "train.parquet"))
NG = pfv.num_row_groups
H = sorted(random.Random(42).sample(range(NG), 256)); Hs = set(H)
Rall = [g for g in range(NG) if g not in Hs]
NR, NH, NT = [int(a) for a in sys.argv[1:4]] if len(sys.argv) > 3 else (200, 128, 64)
Rsub = sorted(random.Random(5).sample(Rall, NR))
Hsub = sorted(random.Random(7).sample(H, NH))
Tsub = sorted(random.Random(11).sample(range(pft.num_row_groups), NT))
groups = [("v", g, 0) for g in Rsub] + [("v", g, 1) for g in Hsub] + [("t", g, 2) for g in Tsub]
D = 1 + 128 + 64 + 128 * len(KS)
# grams: [split(R,H,T), rowtype(scored,unscored), wslot(|y0|,|y1|,one)]
G = torch.zeros((3, 2, 3, D, D), dtype=torch.float64, device="cuda")
gv = torch.zeros((3, 2, 2, 2, D), dtype=torch.float64, device="cuda")   # [split,rt,target,wtype(|y|,one)]
sy = torch.zeros((3, 2, 2, 2), dtype=torch.float64, device="cuda")       # sum w*y^2
B = 16; t0 = time.time()
for b0 in range(0, len(groups), B):
    gb = groups[b0:b0 + B]; nb = len(gb)
    X = torch.empty((nb, T, 112), device="cuda"); Y = torch.empty((nb, T, 2), device="cuda"); SC = torch.zeros((nb, T), dtype=torch.bool, device="cuda")
    for i, (kind, g, _) in enumerate(gb):
        pf = pfv if kind == "v" else pft
        cols = list(FEATURE_COLUMNS) + list(TARGET_COLUMNS) + (["is_scored"] if kind == "v" else [])
        t = pf.read_row_group(g, columns=cols)
        X[i] = torch.from_numpy(np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)).cuda()
        Y[i] = torch.from_numpy(np.column_stack([t[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)).cuda()
        if kind == "v":
            sc = t["is_scored"].to_numpy().astype(bool); sc[:WARMUP] = False; SC[i] = torch.from_numpy(sc).cuda()
    Hst = torch.empty((nb, T, 128), device="cuda", dtype=torch.float16); Zst = torch.empty((nb, T, 64), device="cuda", dtype=torch.float16)
    sg = StreamGen(X); h0 = torch.zeros(1, nb, 128, device="cuda"); h1 = torch.zeros_like(h0)
    with torch.no_grad():
        for s in range(0, T, 500):
            sf = sg.chunk(s, s + 500)
            xx = m.input_proj(m.in_norm(sf)); xx, h0 = m.blocks[0](xx, h0); xx, h1 = m.blocks[1](xx, h1)
            h = m.out_norm(xx); Hst[:, s:s + 500] = h.half(); Zst[:, s:s + 500] = m.head_direct[1](m.head_direct[0](h)).half()
        for i, (kind, g, split) in enumerate(gb):
            ti = torch.arange(WARMUP, T - 50, device="cuda")  # rows with a full K=50 look-ahead (drops last 50 rows)
            parts = [torch.ones((len(ti), 1), device="cuda", dtype=torch.float64), Hst[i, ti].double(), Zst[i, ti].double()]
            for K in KS:
                parts.append(Hst[i, ti + K].double() - Hst[i, ti].double())
            V = torch.cat(parts, 1)
            yc = Y[i, ti].double().clamp(-2, 2)
            sc = SC[i, ti]
            for rt, rm in enumerate([sc, ~sc]):
                if not bool(rm.any()):
                    continue
                Vr = V[rm]; yr = yc[rm]
                G[split, rt, 2] += Vr.T @ Vr
                for tt in range(2):
                    a = yr[:, tt].abs()
                    G[split, rt, tt] += (Vr * a[:, None]).T @ Vr
                    gv[split, rt, tt, 0] += (Vr * a[:, None]).T @ yr[:, tt]; gv[split, rt, tt, 1] += Vr.T @ yr[:, tt]
                    sy[split, rt, tt, 0] += (a * yr[:, tt] ** 2).sum(); sy[split, rt, tt, 1] += (yr[:, tt] ** 2).sum()
    del X, Y, SC, Hst, Zst, sg; torch.cuda.empty_cache()
    print(b0 + nb, round(time.time() - t0, 1), flush=True)
G = G.cpu().numpy(); gv = gv.cpu().numpy(); sy = sy.cpu().numpy()
np.savez(os.path.join(OUT, "s3_grams.npz"), G=G, gv=gv, sy=sy)


def stats(split, tt, rts, floor):
    Gm = sum(G[split, rt, tt] + floor * G[split, rt, 2] for rt in rts)
    g_ = sum(gv[split, rt, tt, 0] + floor * gv[split, rt, tt, 1] for rt in rts)
    s_ = sum(sy[split, rt, tt, 0] + floor * sy[split, rt, tt, 1] for rt in rts)
    return Gm, g_, s_


def ridge(Gm, g_, lam, F):
    Gf = Gm[np.ix_(F, F)]; gf = g_[F]; W = Gf[0, 0]; mu = Gf[0, 1:] / W
    var = np.maximum(np.diag(Gf)[1:] / W - mu ** 2, 1e-12); P = np.zeros(len(F)); P[1:] = lam * W * var
    b = np.zeros(D); b[F] = np.linalg.solve(Gf + np.diag(P), gf); return b


def wp(Gm, g_, s_, b):
    W = Gm[0, 0]; Sy = g_[0]; Sp = (Gm @ b)[0]; Spp = b @ Gm @ b; Syp = g_ @ b
    return (Syp - Sy * Sp / W) / np.sqrt((s_ - Sy * Sy / W) * (Spp - Sp * Sp / W))


FS = {"causal": list(range(193)), "+K10": list(range(193 + 128)), "+K10,25": list(range(193 + 256)), "+K10,25,50": list(range(D))}
FITS = {"E6fit(R scored,|y|)": (0, [0], 0.0), "studentfit(R all,|y|+0.1)": (0, [0, 1], 0.1), "trainfit(T all,|y|+0.1;in-sample on T)": (2, [1], 0.1)}
EVALS = {"H scored |y| (metric)": (1, [0], 0.0), "H unscored |y|": (1, [1], 0.0), "H all |y|+0.1": (1, [0, 1], 0.1),
         "TRAIN all |y|+0.1": (2, [1], 0.1)}
res = {}
for fn, (fsp, frts, ffl) in FITS.items():
    for nm, F in FS.items():
        row = {}
        for en, (sp, erts, efl) in EVALS.items():
            r = []
            for tt in range(2):
                b = ridge(*stats(fsp, tt, frts, ffl)[:2], 0.1, F)
                r.append(wp(*stats(sp, tt, erts, efl), b))
            row[en] = float(np.mean(r))
        res[f"{fn} {nm}"] = row
        print(f"{fn:38s} {nm:11s} " + "  ".join(f"{k}: {v:.4f}" for k, v in row.items()), flush=True)
print("\nresidual-noise reduction fraction (WP_T^2 - WP_C^2)/(1 - WP_C^2), K10,25,50 vs causal:")
for fn in FITS:
    for en in EVALS:
        c = res[f"{fn} causal"][en]; tq = res[f"{fn} +K10,25,50"][en]
        print(f"  {fn:28s} {en:22s} causal {c:.4f} teacher {tq:.4f} gain {tq - c:+.4f} noise-red {(tq**2 - c**2) / (1 - c**2):.3f}")
json.dump(res, open(os.path.join(OUT, "s3_results.json"), "w"), indent=1)
