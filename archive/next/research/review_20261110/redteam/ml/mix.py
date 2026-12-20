"""(1) all-valid pretrain score under other class mixes (LB level check, exchange rates under the LB mix);
(2) train vs valid target-state mix per class (targets only, a few row groups). CPU, read-only."""
import sys, io, json
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
NEXT = Path("D:/wnn_connectome_starterpack/next"); AV = NEXT / "runs" / "allvalid_20261110"
VC = np.load(NEXT / "folds" / "valid_unit_class.npy"); TC = np.load(NEXT / "folds" / "train_unit_class.npy")
print("valid class counts", np.bincount(VC), (np.bincount(VC)/len(VC)).round(3), "| train", np.bincount(TC[TC>=0]), (np.bincount(TC[TC>=0])/ (TC>=0).sum()).round(3), "unknown", int((TC<0).sum()))
m = np.load(AV / "L3H320_big2_moments.npy")   # (1873,2,6): sum w, wy, wp, wyy, wpp, wyp
def wp(ms):
    W, Sy, Sp, Syy, Spp, Syp = [ms[..., j] for j in range(6)]
    return float(((Syp - Sy*Sp/W)/np.sqrt((Syy - Sy*Sy/W)*(Spp - Sp*Sp/W))).mean())
vshare = np.bincount(VC)/len(VC)
print(f"1. L3H320_big2 pretrain (LB 0.66195): valid mix {wp(m.sum(0)):.4f}; per class {[round(wp(m[VC==c].sum(0)),4) for c in range(4)]}")
for nm, mix in (("jy447 LB-matched 15/14/30/41", [.15, .14, .30, .41]), ("train mix 12.3/11.9/32.9/43.0", [.123, .119, .329, .430]), ("coarse-heavy 10/10/30/50", [.10, .10, .30, .50])):
    sw = (np.array(mix)/vshare)[VC]; ms = (m * sw[:, None, None])
    wsh = [float(ms[VC==c][..., 0].sum()/ms[..., 0].sum()) for c in range(4)]
    print(f"   {nm}: pooled {wp(ms.sum(0)):.4f}; metric-weight share by class {[round(x,3) for x in wsh]}")
wsh = [float(m[VC==c][..., 0].sum()/m[..., 0].sum()) for c in range(4)]; print("   valid mix weight share by class", [round(x,3) for x in wsh])
# 2. state mix train vs valid
UN = [0.12543, 0.24133, 0.46854, 0.65687]; rng = np.random.default_rng(7)
pv = pq.ParquetFile("D:/wnn_connectome_starterpack/datasets/valid.parquet"); pt = pq.ParquetFile("D:/wnn_connectome_starterpack/datasets/train.parquet")
Mk = np.load(NEXT / "cache" / "mask.npy", mmap_mode="r")
def states(y, u):
    k0 = np.round(y[:, 0]/u).astype(int); k1 = np.round(y[:, 1]/u).astype(int)
    st = np.where(k0 >= 1, 2, np.where(k1 >= 1, 3, np.where((k0 < 0) & (k1 < 0), 1, 0)))
    return st, k0, k1
names = ["fine", "u241", "u469", "coarse"]; NS = 40
for c in range(4):
    out = {}
    for kind, pf, cl in (("train", pt, TC), ("valid", pv, VC)):
        seqs = rng.choice(np.flatnonzero(cl == c), NS, replace=False); S = []; A = []; SC = []; nchg = []
        for g in seqs:
            t = pf.read_row_group(int(g), columns=["t0", "t1"]); y = np.column_stack([t["t0"].to_numpy(), t["t1"].to_numpy()]).astype(np.float64)[99:]
            st, k0, k1 = states(y, UN[c]); S.append(st); A.append(np.abs(np.clip(y, -2, 2)))
            nchg.append(int((np.any(y[1:] != y[:-1], axis=1)).sum()))
            if kind == "valid": SC.append(np.asarray(Mk[g, 99:]).astype(bool))
        S = np.concatenate(S); A = np.concatenate(A)
        out[kind] = (np.bincount(S, minlength=4)/len(S), A.mean(0), np.mean(nchg))
        if kind == "valid":
            SC = np.concatenate(SC); out["valid_scored"] = (np.bincount(S[SC], minlength=4)/SC.sum(), A[SC].mean(0), np.nan)
            out["P(scored|state)"] = np.bincount(S[SC], minlength=4)/np.maximum(np.bincount(S, minlength=4), 1)
    print(f"2. {names[c]}: state shares [at-touch, inside, up-move, down-move], mean|clip y| (t0,t1), target changes per seq")
    for k in ("train", "valid", "valid_scored"):
        print(f"     {k:13s} {out[k][0].round(3).tolist()}  |y| {out[k][1].round(3).tolist()}  changes {out[k][2]:.0f}")
    pi = out["P(scored|state)"]; print(f"     P(scored|state) valid {pi.round(3).tolist()};  train rows reweighted by it -> state shares {(out['train'][0]*pi/ (out['train'][0]*pi).sum()).round(3).tolist()}")
