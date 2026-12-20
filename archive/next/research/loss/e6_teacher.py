"""LOSS E6 (diagnostic; GPU inference only + closed-form ridge, NO training): how good is a FREE look-ahead teacher
built from frozen ckbest states?  teacher(t) = ridge on [1, h_t, zd_t, h_{t+K}-h_t for K in (10,25,50)], fitted on
R-subset scored rows (|y| weights), scored on H scored rows.  Causal reference = [1, h_t, zd_t] on the same rows.
If the teacher is far above the causal readout, soft labels E[y | x_<=t+K] are cheap to produce (no teacher training)."""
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


class StreamGen:  # exact copy of headrefit/extract.py (solution.py float32 op order)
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


pf = pq.ParquetFile(os.path.join(REPO, "datasets", "valid.parquet"))
cols = list(FEATURE_COLUMNS) + list(TARGET_COLUMNS) + ["is_scored"]
NG = pf.num_row_groups
H = sorted(random.Random(42).sample(range(NG), 256)); Hs = set(H)
Rall = [g for g in range(NG) if g not in Hs]
NR = int(sys.argv[1]) if len(sys.argv) > 1 else 600
Rsub = sorted(random.Random(5).sample(Rall, NR))
groups = [(g, 0) for g in Rsub] + [(g, 1) for g in H]
D = 1 + 128 + 64 + 128 * len(KS)
GS = torch.zeros((2, 2, D, D), dtype=torch.float64, device="cuda")  # [split R/H, target]
gS = torch.zeros((2, 2, D), dtype=torch.float64, device="cuda"); sS = torch.zeros((2, 2), dtype=torch.float64, device="cuda")
B = 24; t0 = time.time()
for b0 in range(0, len(groups), B):
    gb = groups[b0:b0 + B]; nb = len(gb)
    X = torch.empty((nb, T, 112), device="cuda"); Y = torch.empty((nb, T, 2), device="cuda"); SC = torch.zeros((nb, T), dtype=torch.bool, device="cuda")
    for i, (g, _) in enumerate(gb):
        t = pf.read_row_group(g, columns=cols)
        X[i] = torch.from_numpy(np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)).cuda()
        Y[i] = torch.from_numpy(np.column_stack([t[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)).cuda()
        sc = t["is_scored"].to_numpy().astype(bool); sc[:WARMUP] = False; SC[i] = torch.from_numpy(sc).cuda()
    Hst = torch.empty((nb, T, 128), device="cuda", dtype=torch.float16); Zst = torch.empty((nb, T, 64), device="cuda", dtype=torch.float16)
    sg = StreamGen(X); h0 = torch.zeros(1, nb, 128, device="cuda"); h1 = torch.zeros_like(h0)
    with torch.no_grad():
        for s in range(0, T, 500):
            sf = sg.chunk(s, s + 500)
            xx = m.input_proj(m.in_norm(sf)); xx, h0 = m.blocks[0](xx, h0); xx, h1 = m.blocks[1](xx, h1)
            h = m.out_norm(xx); Hst[:, s:s + 500] = h.half(); Zst[:, s:s + 500] = m.head_direct[1](m.head_direct[0](h)).half()
        for i, (g, split) in enumerate(gb):
            ti = torch.nonzero(SC[i]).squeeze(1)
            parts = [torch.ones((len(ti), 1), device="cuda", dtype=torch.float64), Hst[i, ti].double(), Zst[i, ti].double()]
            for K in KS:
                tk = torch.clamp(ti + K, max=T - 1)
                parts.append((Hst[i, tk].double() - Hst[i, ti].double()))
            V = torch.cat(parts, 1)
            yc = Y[i, ti].double().clamp(-2, 2)
            for tt in range(2):
                w = yc[:, tt].abs()
                Vw = V * w[:, None]
                GS[split, tt] += Vw.T @ V; gS[split, tt] += Vw.T @ yc[:, tt]; sS[split, tt] += (w * yc[:, tt] ** 2).sum()
    del X, Y, SC, Hst, Zst, sg; torch.cuda.empty_cache()
    print(b0 + nb, round(time.time() - t0, 1), flush=True)
GS = GS.cpu().numpy(); gS = gS.cpu().numpy(); sS = sS.cpu().numpy()
np.savez(os.path.join(OUT, "e6_grams.npz"), GS=GS, gS=gS, sS=sS)


def ridge(Gm, gv, lam, F):
    Gf = Gm[np.ix_(F, F)]; gf = gv[F]; W = Gf[0, 0]; mu = Gf[0, 1:] / W
    var = np.maximum(np.diag(Gf)[1:] / W - mu ** 2, 1e-12); P = np.zeros(len(F)); P[1:] = lam * W * var
    b = np.zeros(D); b[F] = np.linalg.solve(Gf + np.diag(P), gf); return b


def wp(Gm, gv, s, b):
    W = Gm[0, 0]; Sy = gv[0]; Sp = (Gm @ b)[0]; Spp = b @ Gm @ b; Syp = gv @ b
    return (Syp - Sy * Sp / W) / np.sqrt((s - Sy * Sy / W) * (Spp - Sp * Sp / W))


FS = {"causal [1,h,zd]": list(range(193)), "+K10": list(range(193 + 128)), "+K10,25": list(range(193 + 256)), "+K10,25,50": list(range(D))}
res = {}
for nm, F in FS.items():
    for lam in [1e-3, 1e-1]:
        r = [wp(GS[1, tt], gS[1, tt], sS[1, tt], ridge(GS[0, tt], gS[0, tt], lam, F)) for tt in range(2)]
        res[f"{nm}|{lam}"] = r
        print(f"{nm:18s} lam={lam:g}  H WP={np.mean(r):.4f} (t0 {r[0]:.4f} t1 {r[1]:.4f})", flush=True)
json.dump(res, open(os.path.join(OUT, "e6_results.json"), "w"), indent=1)
