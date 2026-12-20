"""H checks with the LB-best predictions: exact metric equivalence, clip, scale, target structure, re-decomposed 'spread' oracle,
class exchange rates. CPU, read-only."""
import sys, io, random
from pathlib import Path
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, "D:/wnn_connectome_starterpack"); import utils as UT
NEXT = Path("D:/wnn_connectome_starterpack/next"); R = NEXT / "runs"; T = 20000
H = sorted(random.Random(42).sample(range(1873), 256))
Yr = np.asarray(np.load(NEXT / "cache" / "y.npy", mmap_mode="r")[H], np.float32)
M = np.asarray(np.load(NEXT / "cache" / "mask.npy", mmap_mode="r")[H]).astype(bool)
print("mask true on warm-up rows:", int(M[:, :99].sum())); M[:, :99] = False
VC = np.load(NEXT / "folds" / "valid_unit_class.npy")[H]; UN = np.array([0.12543, 0.24133, 0.46854, 0.65687])
P = np.asarray(np.load(R / "ftDBT_L3H320_H_20261108_012924/oof/ema_epoch02_pred.npy", mmap_mode="r")).astype(np.float32)
print("pred dtype/shape", P.dtype, P.shape, "nonfinite", int((~np.isfinite(P[:, 99:])).sum()))
# ---- 1. exact official metric three ways
acc = UT.GlobalAccumulator()
for i in range(256): acc.add(Yr[i], np.nan_to_num(P[i]), M[i])
r = acc.result(); print(f"1. official GlobalAccumulator: {r['weighted_pearson']:.8f} (t0 {r['t0']:.6f}, t1 {r['t1']:.6f}), rows {r['selected_rows']}")
idx = np.flatnonzero(M.ravel()); sid = idx // T; cls = VC[sid]
yraw = Yr.reshape(-1, 2)[idx]; praw = P.reshape(-1, 2)[idx]
off = np.mean([UT.weighted_pearson(yraw[:, k], praw[:, k]) for k in range(2)]); print(f"   official weighted_pearson pooled: {off:.8f}")
y = np.clip(yraw.astype(np.float64), -2, 2); p = np.clip(praw.astype(np.float64), -2, 2)
def wp(pp, sel=None, parts=False):
    out = []
    for k in range(2):
        yy, q = y[:, k], pp[:, k]
        if sel is not None: yy, q = yy[sel], q[sel]
        w = np.abs(yy); my = (w * yy).sum() / w.sum(); mq = (w * q).sum() / w.sum()
        out.append((w * (yy - my) * (q - mq)).sum() / np.sqrt((w * (yy - my) ** 2).sum() * (w * (q - mq) ** 2).sum()))
    return out if parts else float(np.mean(out))
base = wp(p); print(f"   local pooled formula: {base:.8f}  -> max abs diff vs official {abs(base-off):.2e}")
print("   per class (t0, t1):", {c: [round(v, 4) for v in wp(p, cls == c, True)] for c in range(4)})
# ---- 2. clip facts
for c in range(4):
    s = cls == c; w = np.abs(y[s]); cl = np.abs(yraw[s]) > 2
    print(f"2. class {c}: rows {s.sum()}, weight share {np.abs(y[s]).sum()/np.abs(y).sum():.3f}; target rows beyond +-2: {cl.mean():.4f}, their weight share in class {(w*cl).sum()/w.sum():.3f}; "
          f"|pred|>=2: {(np.abs(praw[s])>=2).mean():.5f}; pred abs pct50/99/max {np.percentile(np.abs(praw[s]),50):.2f}/{np.percentile(np.abs(praw[s]),99):.2f}/{np.abs(praw[s]).max():.2f}; ymin {yraw[s].min():.3f} ymax {yraw[s].max():.3f}")
# metric if the platform did NOT clip targets (sensitivity only)
def wp_noclip(pp):
    out = []
    for k in range(2):
        yy = yraw[:, k].astype(np.float64); q = pp[:, k]; w = np.abs(yy); my = (w*yy).sum()/w.sum(); mq = (w*q).sum()/w.sum()
        out.append((w*(yy-my)*(q-mq)).sum()/np.sqrt((w*(yy-my)**2).sum()*(w*(q-mq)**2).sum()))
    return float(np.mean(out))
print(f"   (sensitivity) same predictions scored without target clip: {wp_noclip(p):.5f}")
# ---- 3. scale / saturation (in-sample)
for k in (0.5, 1.5, 2.0, 3.0, 5.0): print(f"3. pred x{k} then clip: {wp(np.clip(praw.astype(np.float64)*k, -2, 2))-base:+.5f}", end=" | ")
print()
for g in (0.7, 0.85, 1.15, 1.3): print(f"   sign*|p|^{g}: {wp(np.clip(np.sign(praw)*np.abs(praw.astype(np.float64))**g, -2, 2))-base:+.5f}", end=" | ")
print()
# ---- 4. target structure: a = F-ask, b = bid-F; t0 = a - max(b,0), t1 = b - max(a,0)
u = UN[cls]; k0 = np.round(yraw[:, 0] / u).astype(int); k1 = np.round(yraw[:, 1] / u).astype(int)
names = ["fine", "u241", "u469", "coarse"]
state = np.full(len(k0), -1); Strue = np.full(len(k0), -99)
for c in range(4):
    s = cls == c; fl0, fl1 = k0[s].min(), k1[s].min()
    a = s & (k0 >= 0) & (k1 < 0); b = s & (k1 >= 0) & (k0 < 0); cc = s & (k0 < 0) & (k1 < 0); dd = s & (k0 >= 0) & (k1 >= 0)
    Sa = -k1[a] - 2 * k0[a]; Sb = -k0[b] - 2 * k1[b]; Sc = -(k0[cc] + k1[cc])
    fa = k1[a] == fl1; fb = k0[b] == fl0
    oka = (Sa >= 1) | fa; okb = (Sb >= 1) | fb
    print(f"4. {names[c]}: floor ticks t0 {fl0} t1 {fl1} (= {fl0*UN[c]:.3f} units); rows: F>=ask {a.sum()/s.sum():.3f}, F<=bid {b.sum()/s.sum():.3f}, inside {cc.sum()/s.sum():.3f}, both>=0 {dd.sum()/s.sum():.4f}")
    print(f"     consistent with t=a-b+ structure (S>=1 or at floor): F>=ask {oka.mean():.4f}, F<=bid {okb.mean():.4f}; at floor: {fa.mean():.3f}/{fb.mean():.3f}; implied real spread S (non-floor rows) distribution: "
          + str({int(v): round(float(n) / (len(Sa[~fa]) + len(Sb[~fb]) + len(Sc)), 3) for v, n in zip(*np.unique(np.clip(np.r_[Sa[~fa], Sb[~fb], Sc], -1, 6), return_counts=True))}))
    # sub-state: calm = F within one tick of touch (k0==0 or k1==0 or inside); move = k0>=1 or k1>=1
    st = np.where(k0 >= 1, 2, np.where(k1 >= 1, 3, np.where((k0 < 0) & (k1 < 0), 1, 0)))  # 0 touch, 1 inside, 2 up-move, 3 down-move
    state[s] = st[s]
calm = state <= 1; move = state >= 2
print(f"   scored rows: at-touch {np.mean(state==0):.3f}, inside {np.mean(state==1):.3f}, up-move {np.mean(state==2):.3f}, down-move {np.mean(state==3):.3f}; weight share of move rows {np.abs(y[move]).sum()/np.abs(y).sum():.3f}")
# ---- 5. lead's 'spread' oracle (true s=(t0+t1)/2 + predicted m), applied separately on calm and on move rows
s_t = (yraw[:, 0].astype(np.float64) + yraw[:, 1]) / 2; s_p = (p[:, 0] + p[:, 1]) / 2; m_p = (p[:, 0] - p[:, 1]) / 2
full = np.clip(np.stack([s_t + m_p, s_t - m_p], 1), -2, 2)
def part(sel):
    q = p.copy(); q[sel] = full[sel]; return q
co = cls == 3
print(f"5. 'true s + predicted m' oracle: all rows {wp(full)-base:+.4f} (coarse {wp(full, co)-wp(p, co):+.4f}); only on calm rows {wp(part(calm))-base:+.4f} (coarse {wp(part(calm), co)-wp(p, co):+.4f}); only on move rows {wp(part(move))-base:+.4f} (coarse {wp(part(move), co)-wp(p, co):+.4f})")
print(f"   coarse scored rows by lead's 'spread' -(t0+t1) in ticks vs my state: " + str({int(v): {int(sv): int(((np.round(-(yraw[co,0]+yraw[co,1])/UN[3]).astype(int)==v) & (state[co]==sv)).sum()) for sv in range(4)} for v in (0, 1, 2, 3)}))
# oracle that tells only calm-vs-move (binary), keeping the model's direction: replace prediction on move rows by class/target mean of truth over move rows with the model's sign
# ---- 6. class exchange rates: improve one class's predictions by eps toward truth, pooled gain per unit class gain
for c in range(4):
    s = cls == c; q = p.copy(); q[s] = p[s] + 0.02 * (y[s] - p[s]); dc = wp(q, s) - wp(p, s); dp = wp(q) - base
    print(f"6. class {names[c]}: class WP {wp(p, s):.4f}; +eps toward truth: class {dc:+.5f} -> pooled {dp:+.5f}; exchange rate {dp/dc:.3f}")
# leave-class-out pooled and 'between-class' check: pooled vs weight-averaged class WPs
wsh = np.array([np.abs(y[cls == c]).sum() for c in range(4)]); wsh /= wsh.sum()
print(f"   weight-averaged class WP {sum(wsh[c]*wp(p, cls==c) for c in range(4)):.4f} vs pooled {base:.4f}")
