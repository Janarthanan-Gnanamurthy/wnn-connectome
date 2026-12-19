"""is_scored semantics from targets + mask only (valid, mmap, one sequence at a time). CPU, read-only."""
import sys, io, time
from pathlib import Path
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
NEXT = Path("D:/wnn_connectome_starterpack/next"); T = 20000
Y = np.load(NEXT / "cache" / "y.npy", mmap_mode="r"); M = np.load(NEXT / "cache" / "mask.npy", mmap_mode="r")
VC = np.load(NEXT / "folds" / "valid_unit_class.npy"); U = [0.125, 0.241, 0.469, 0.657]
print("y", Y.shape, Y.dtype, "mask", M.shape, M.dtype, "classes", np.bincount(VC))
N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
rng = np.random.default_rng(1); seqs = np.sort(rng.choice(1873, N, replace=False))
names = ["fine", "u241", "u469", "coarse"]
st = {c: dict(rows=0, sc=0, runs=[], gap=[], start_on_change=0, nstart=0, end_before_change=0, nend=0,
              holds_mixed=0, holds_sc=0, holds=0, hl_sc=[], hl_un=[], pos_sc=[], frac_by_dec=np.zeros(10), cnt_by_dec=np.zeros(10),
              S_sc={}, S_un={}, m_sc={}, m_un={}, firstsc=[], nrun=[]) for c in range(4)}
t0 = time.time()
for g in seqs:
    c = int(VC[g]); d = st[c]; y = np.asarray(Y[g], np.float64); m = np.asarray(M[g]).astype(bool).copy(); m[:99] = False
    d["rows"] += T - 99; d["sc"] += int(m.sum())
    # scored runs
    dm = np.diff(m.astype(np.int8)); s = np.flatnonzero(dm == 1) + 1; e = np.flatnonzero(dm == -1) + 1
    if m[0]: s = np.r_[0, s]
    if m[-1]: e = np.r_[e, T]
    d["runs"].extend((e - s).tolist()); d["nrun"].append(len(s))
    if len(s) > 1: d["gap"].extend((s[1:] - e[:-1]).tolist())
    ch = np.zeros(T, bool); ch[1:] = np.any(y[1:] != y[:-1], axis=1)  # target-change rows
    d["start_on_change"] += int(ch[s[s < T]].sum()); d["nstart"] += len(s)
    ee = e[e < T]; d["end_before_change"] += int(ch[ee].sum()); d["nend"] += len(ee)
    # holds by target change
    hs = np.r_[0, np.flatnonzero(ch)]; he = np.r_[hs[1:], T]; hl = he - hs
    cs = np.r_[0, np.cumsum(m)]; nsc = cs[he] - cs[hs]
    ok = hs >= 99
    d["holds"] += int(ok.sum()); d["holds_sc"] += int(((nsc > 0) & ok).sum()); d["holds_mixed"] += int(((nsc > 0) & (nsc < hl) & ok).sum())
    hid = np.repeat(np.arange(len(hs)), hl); pos = np.arange(T) - hs[hid]; hlr = hl[hid]
    d["hl_sc"].append(hlr[m]); d["hl_un"].append(hlr[~m & (np.arange(T) >= 99)][::7]); d["pos_sc"].append(pos[m])
    dec = (np.arange(T) * 10 // T); d["frac_by_dec"] += np.bincount(dec, m, 10); d["cnt_by_dec"] += np.bincount(dec, minlength=10)
    S = np.round(-(y[:, 0] + y[:, 1]) / U[c]).astype(int); mm = np.round((y[:, 0] - y[:, 1]) / U[c]).astype(int)
    v = np.arange(T) >= 99
    for arr, ks, ku in ((np.clip(S, -2, 6), "S_sc", "S_un"), (np.clip(np.abs(mm), 0, 12), "m_sc", "m_un")):
        a, b = np.unique(arr[m], return_counts=True)
        for i, j in zip(a, b): d[ks][int(i)] = d[ks].get(int(i), 0) + int(j)
        a, b = np.unique(arr[~m & v], return_counts=True)
        for i, j in zip(a, b): d[ku][int(i)] = d[ku].get(int(i), 0) + int(j)
    if len(s): d["firstsc"].append(int(s[0]))
print(f"read {N} seqs in {time.time()-t0:.0f}s")
q = lambda a, ps=(5, 25, 50, 75, 95, 99): np.percentile(np.asarray(a), ps).round(1).tolist() if len(a) else None
for c in range(4):
    d = st[c]
    if not d["rows"]: continue
    print(f"\n== {names[c]}: scored frac {d['sc']/d['rows']:.4f}; runs/seq mean {np.mean(d['nrun']):.1f} (min {min(d['nrun'])}, max {max(d['nrun'])}); run len pct {q(d['runs'])} mean {np.mean(d['runs']):.1f}; gap pct {q(d['gap'])}")
    print(f"   run starts on a target-change row: {d['start_on_change']/max(1,d['nstart']):.3f}; run ends at a target-change row: {d['end_before_change']/max(1,d['nend']):.3f}")
    print(f"   holds (by y change): {d['holds']}, with any scored row {d['holds_sc']/d['holds']:.4f}, mixed (part scored) {d['holds_mixed']/max(1,d['holds_sc']):.3f} of those")
    hs_ = np.concatenate(d["hl_sc"]); hu_ = np.concatenate(d["hl_un"]); ps_ = np.concatenate(d["pos_sc"])
    print(f"   hold length of the row's hold: scored pct {q(hs_)} | unscored pct {q(hu_)}")
    print(f"   position in hold of scored rows pct {q(ps_)}")
    print(f"   scored frac by step decile {(d['frac_by_dec']/d['cnt_by_dec']).round(3).tolist()}; first scored step pct {q(d['firstsc'])}")
    for ks, ku, nm in (("S_sc", "S_un", "spread ticks"), ("m_sc", "m_un", "|move| ticks")):
        keys = sorted(set(d[ks]) | set(d[ku])); ts, tu = sum(d[ks].values()), sum(d[ku].values())
        print(f"   {nm}: " + " ".join(f"{k}:{d[ks].get(k,0)/ts:.3f}/{d[ku].get(k,0)/tu:.3f}(P={d[ks].get(k,0)/max(1,d[ks].get(k,0)+d[ku].get(k,0)):.3f})" for k in keys))
