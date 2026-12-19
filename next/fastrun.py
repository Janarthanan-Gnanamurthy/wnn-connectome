"""Run train_member.py or ft_valid.py with a parallel parquet loader.

  python fastrun.py --workers 6 --prefetch 3 train_member.py --name m1 --hidden 192 --batch 32 ...
  python fastrun.py --workers 6 ft_valid.py --init ckbest --fold H

The stock BatchLoader reads the sequences of a batch one after another in one background thread
(~1.75 s per 32-sequence batch, close to the GPU step time). This wrapper reads them with a thread pool
(pyarrow releases the GIL; ~0.6 s per batch with 4-8 threads) and keeps the batch order and contents
identical, so training is unchanged apart from speed. --prefetch overrides the queue depth (batches ahead).
"""
from __future__ import annotations

import runpy
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import nextlib as NL  # noqa: E402


def _parse(argv):
    workers, prefetch, i = 6, None, 0
    while i < len(argv) and argv[i].startswith("--"):
        if argv[i] == "--workers":
            workers = int(argv[i + 1]); i += 2
        elif argv[i] == "--prefetch":
            prefetch = int(argv[i + 1]); i += 2
        else:
            raise SystemExit(f"unknown fastrun option {argv[i]}")
    if i >= len(argv) or argv[i] not in ("train_member.py", "ft_valid.py"):
        raise SystemExit("usage: fastrun.py [--workers N] [--prefetch N] train_member.py|ft_valid.py <args>")
    return workers, prefetch, argv[i], argv[i + 1:]


def main():
    workers, prefetch, script, rest = _parse(sys.argv[1:])
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="seqread")

    def _read_one(self, kind, g):
        v = self.cache.get((kind, g)) if self.cache else None
        if v is None:
            v = self.reader.read(kind, g)
            if self.cache:
                self.cache.put((kind, g), v)
        return v

    def _load(self, batch):
        vals = list(pool.map(lambda kg: _read_one(self, *kg), batch))   # map keeps batch order
        Xs, Ys, Ss = [], [], []
        for X, Y, S in vals:
            Xs.append(X); Ys.append(Y)
            Ss.append(S if S is not None else np.zeros(NL.SEQ_LEN, bool))
        has_s = np.array([self.reader.has_scored[k] for k, _ in batch])
        return dict(X=np.stack(Xs), Y=np.stack(Ys), S=np.stack(Ss), has_scored=has_s, items=list(batch))

    NL.BatchLoader._load = _load
    if prefetch is not None:
        orig_init = NL.BatchLoader.__init__

        def _init(self, *a, **k):
            orig_init(self, *a, **k)
            self.prefetch = max(self.prefetch, prefetch)
        NL.BatchLoader.__init__ = _init
    print(f"[fastrun] parallel loader: {workers} workers, prefetch override {prefetch}", flush=True)
    sys.argv = [str(HERE / script)] + rest
    runpy.run_path(str(HERE / script), run_name="__main__")


if __name__ == "__main__":
    main()
