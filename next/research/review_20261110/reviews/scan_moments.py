"""kill_audit: ONE sequential CPU pass over saved H prediction files -> per-sequence weighted moments.
Read-only on the repo. Output: p1/h_moments.npz (+ scan_log.txt). No torch, no nextlib import.
Per file we keep (256, 2, 3) = sum w*p, w*p*p, w*y*p over scored rows (w=|clip y|); the y-side moments are shared.
"""
import ctypes
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

T0 = time.time()
CAP_S = 13.5 * 60
try:  # BELOW_NORMAL_PRIORITY_CLASS
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
except Exception:  # noqa: BLE001
    pass

NEXT = Path("D:/wnn_connectome_starterpack/next")
R = NEXT / "runs"
OUT = Path(sys.argv[1])
LOG = open(OUT / "scan_log.txt", "w", encoding="utf-8")


def log(*a):
    s = " ".join(str(x) for x in a)
    LOG.write(s + "\n"); LOG.flush()
    print(s, flush=True)


H = sorted(random.Random(42).sample(range(1873), 256))
hpos = {g: i for i, g in enumerate(H)}
T = 20000
Yall = np.load(NEXT / "cache" / "y.npy", mmap_mode="r")
Mall = np.load(NEXT / "cache" / "mask.npy", mmap_mode="r")
log("y", Yall.shape, Yall.dtype, "mask", Mall.shape, Mall.dtype)
Y = np.clip(np.asarray(Yall[H], np.float32), -2, 2)
M = np.asarray(Mall[H]).astype(bool)
M[:, :99] = False
idx = np.flatnonzero(M.ravel())
sid = (idx // T).astype(np.int64)
row = (idx % T).astype(np.int64)
ys = Y.reshape(-1, 2)[idx].astype(np.float64)
w = np.abs(ys)
del Y, Yall, Mall
ymom = np.zeros((256, 2, 3))
for k in range(2):
    ymom[:, k, 0] = np.bincount(sid, w[:, k], 256)
    ymom[:, k, 1] = np.bincount(sid, w[:, k] * ys[:, k], 256)
    ymom[:, k, 2] = np.bincount(sid, w[:, k] * ys[:, k] * ys[:, k], 256)
log("scored rows", len(idx), "setup s", round(time.time() - T0, 1))

SKIP = ("smoke", "_dry", "DRY", "ABORTED", "LBF_SMOKE")
dirs = sorted(p.parent for p in R.glob("**/oof") if p.is_dir())
dirs = [d for d in dirs if not any(s in d.name for s in SKIP)]
# main-folder runs first, nested pod folders after
dirs.sort(key=lambda d: (len(d.relative_to(R).parts), d.name))

names, pm, cover = [], [], []
nfiles = 0
stopped = False
for d in dirs:
    oof = d / "oof"
    gf = oof / "groups.npy"
    groups = None
    if gf.exists():
        groups = [int(g) for g in np.load(gf)]
    elif (d / "config.json").exists():
        try:
            cfg = json.loads((d / "config.json").read_text())
            groups = cfg.get("eval_groups") or (list(H) if cfg.get("args", {}).get("fold") == "H" else None)
        except Exception as e:  # noqa: BLE001
            log("cfg fail", d, e)
    files = sorted(f for f in oof.glob("ema_epoch*_pred.npy"))
    if not files:
        continue
    for f in files:
        if time.time() - T0 > CAP_S:
            stopped = True
            break
        try:
            P = np.load(f, mmap_mode="r")
            if P.ndim != 3 or P.shape[1] != T or P.shape[2] != 2:
                log("skip shape", f, P.shape); continue
            g = groups if groups is not None and len(groups) == P.shape[0] else (list(H) if P.shape[0] == 256 else None)
            if g is None:
                log("skip nogroups", f, P.shape); continue
            pos = {gg: i for i, gg in enumerate(g)}
            have = np.array([hh in pos for hh in H])
            if have.sum() < 90:
                log("skip fewH", f, int(have.sum())); continue
            prow = np.array([pos.get(hh, 0) for hh in H], np.int64)
            Pa = np.asarray(P)  # full sequential read (41 MB)
            ps = Pa.reshape(-1, 2)[prow[sid] * T + row].astype(np.float64)
            del Pa, P
            np.clip(ps, -2, 2, out=ps)
            m = np.zeros((256, 2, 3))
            for k in range(2):
                m[:, k, 0] = np.bincount(sid, w[:, k] * ps[:, k], 256)
                m[:, k, 1] = np.bincount(sid, w[:, k] * ps[:, k] * ps[:, k], 256)
                m[:, k, 2] = np.bincount(sid, w[:, k] * ys[:, k] * ps[:, k], 256)
            m[~have] = np.nan
            names.append(str(f.relative_to(R)).replace("\\", "/"))
            pm.append(m); cover.append(int(have.sum()))
            nfiles += 1
            if nfiles % 50 == 0:
                log(nfiles, "files", round(time.time() - T0, 1), "s", names[-1])
        except Exception as e:  # noqa: BLE001
            log("fail", f, repr(e))
    if stopped:
        log("TIME CAP reached at", d)
        break

np.savez_compressed(OUT / "h_moments.npz", names=np.array(names), pm=np.array(pm), ymom=ymom,
                    cover=np.array(cover), H=np.array(H))
log("DONE files", nfiles, "elapsed s", round(time.time() - T0, 1), "stopped", stopped)
