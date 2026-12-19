"""Precompute the rebuilt a6 of instrument 1 for every train sequence -> cache/iswap_a6_train.npy (float32
[10607, 20000], NaN = not done) + cache/iswap_a6_train_stats.npy ([10607, 3]: i0 marker rate, i1 price-change rate,
i1 predicted marker rate). CPU process pool; resumable (skips rows already finite).
usage: python iswap_build_a6.py [N_WORKERS]"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import iswap_lib as IL  # noqa: E402

N = 10607
STATS = IL.A6_CACHE.with_name("iswap_a6_train_stats.npy")
_rd = None
_mm = None


def work(g):
    global _rd
    if _rd is None:
        import nextlib as NL
        _rd = NL.SeqReader()
    X = _rd.read("train", int(g), targets=False)[0]
    a6, mk = IL.rebuild_a6(X, 52, threads=1)
    i0_mk = float((np.abs(X[:, 110] - IL.MK) < 1e-3).mean())
    i1_ch = float(((X[1:, 52:74] != X[:-1, 52:74]).any(1)).mean())
    return int(g), a6, (i0_mk, i1_ch, float(mk.mean()))


def main():
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    if not IL.A6_CACHE.exists():
        mm = np.lib.format.open_memmap(IL.A6_CACHE, mode="w+", dtype=np.float32, shape=(N, 20000))
        mm[:] = np.nan
        mm.flush()
        del mm
        np.save(STATS, np.full((N, 3), np.nan))
    mm = np.load(IL.A6_CACHE, mmap_mode="r+")
    todo = [g for g in range(N) if not np.isfinite(mm[g, :8]).all()]
    stats = np.load(STATS)
    print(f"{len(todo)} of {N} train sequences to do, {nw} processes", flush=True)
    t0 = time.time()
    done = 0
    with Pool(nw, maxtasksperchild=300) as pool:
        for g, a6, s in pool.imap_unordered(work, todo, chunksize=4):
            mm[g] = a6
            stats[g] = s
            done += 1
            if done % 250 == 0 or done == len(todo):
                mm.flush()
                np.save(STATS, stats)
                el = time.time() - t0
                print(f"  {done}/{len(todo)} ({el:.0f}s, eta {el / done * (len(todo) - done) / 60:.0f} min)", flush=True)
    mm.flush()
    np.save(STATS, stats)
    ok = np.isfinite(stats[:, 0])
    print(f"DONE. i0 marker rate {np.nanmean(stats[ok, 0]):.4f} | i1 price-change rate {np.nanmean(stats[ok, 1]):.4f} "
          f"| i1 predicted marker rate {np.nanmean(stats[ok, 2]):.4f} | marker/change i0 "
          f"{np.nanmean(stats[ok, 0]) / 0.1806:.3f} (approx) vs i1 {np.nanmean(stats[ok, 2]) / np.nanmean(stats[ok, 1]):.3f}")


if __name__ == "__main__":
    main()
