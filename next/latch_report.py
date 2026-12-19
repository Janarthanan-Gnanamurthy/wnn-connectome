"""Lattice Latch report (local CPU, after the pod results are pulled): how the trained staircases MOVE and score on H,
next to the November-4 reference outputs, with the same scorecard (look_lab.scorecard / look_gap).

    ../venv/Scripts/python.exe -B latch_report.py [--out runs/pod_latch_<date>] [--epochs 3 6]

Rows: target, raw LB-best, snap to ticks, level decoder, LVpre + settling window (best look so far), and for each
latch run (ftLATCH_H = from scratch, ftLATCHb_H = LV256 init) the staircase at the requested fine-tune epochs, plus
the run's mean head at the same epochs (score vs LB-best, paired bootstrap over H sequences).
Writes <out>/RESULTS.md (and prints it).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nextlib as NL      # noqa: E402
import look_lab as LL     # noqa: E402
import plot_top3 as T     # noqa: E402

RUNS = HERE / "runs"
STAIR = RUNS / "stair_20261104"
# (run-name prefix, label, epochs shown); staircase files per epoch and gamma, gamma 1 = the training-time eval
RUN_ROWS = [
    ("D_LATCH_s42", "end to end, pretrain", [5, 7]),
    ("D_LATCHdet_s42", "detached, pretrain", [4, 7]),
    ("ftLATCHdet_H", "detached, fine-tuned", [3, 6]),
    ("ftLATCH_H", "end to end, fine-tuned", [3, 6]),
    ("ftLATCHb_H", "LV256 init, fine-tuned", [3, 6]),
]
GAMMAS = (1, 2, 3)


def latest(prefix):
    c = sorted(RUNS.glob(prefix + "_2*"))
    return c[-1] if c else None


def oof(run: Path, fname: str, H):
    f = run / "oof" / fname
    if not f.exists():
        return None
    P = np.load(f)
    g = list(np.load(run / "oof" / "groups.npy"))
    assert g == list(H), f"{run.name}: oof groups are not H in H order"
    return np.asarray(P, np.float32)


def row(name, A, Y, M, cls, mk):
    sc = LL.scorecard(A, Y, M, cls, mk)
    gaps = [LL.look_gap(A, Y, cls, c) for c in range(4)]
    s = sc["all"]
    return (f"| {name} | {LL.wp(A, Y, M):.4f} | {100 * s['flat']:.1f}% | {s['jumps']:.1f} | {s['nomarker_jumps']:.1f} | "
            f"{s['peak_exact']:.3f} | {s['peak_precision']:.3f} | {s['small_exact']:.3f} | "
            + " / ".join(f"{g:.2f}" for g in gaps) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--epochs", type=int, nargs="+", default=[3, 6])
    a = ap.parse_args()
    out = Path(a.out) if a.out else (sorted(RUNS.glob("pod_latch_2*")) or [RUNS / "pod_latch_report"])[-1]
    out.mkdir(parents=True, exist_ok=True)
    H = NL.heldout_groups()
    Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], dtype=np.float32)
    M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
    cls = NL.valid_classes()[H]
    mk = LL.markers_H(H)
    P0 = T.load_src(*T.LBBEST["src"][0], H)
    lines = ["# Lattice Latch on H (256 held-out valid sequences, rows after warm-up, both targets)", "",
             "WP = official weighted Pearson on scored rows. flat = rows equal to the previous row. jumps and off-marker "
             "jumps per 1000 rows (the target never jumps off a marker). peak exact / precision = |y|>=1 rows on the "
             "exact tick level / big outputs that are right. look gap per class = histogram gap + 2|log jump-rate ratio| "
             "(0 = moves like the target).", "",
             "| output | WP | flat | jumps/1k | off-marker/1k | peak exact | peak precision | small exact | look gap c0/c1/c2/c3 |",
             "|---|---|---|---|---|---|---|---|---|",
             row("target", Y, Y, M, cls, mk), row("raw LB-best (LB 0.66235)", P0, Y, M, cls, mk)]
    for f, name in [("snap1_H.npy", "snap to ticks"), ("decoder_H.npy", "level decoder (Nov 4)"),
                    ("settle_LVpre_H.npy", "LVpre + settling window (Nov 4 best look)")]:
        if (STAIR / f).exists():
            lines.append(row(name, np.load(STAIR / f), Y, M, cls, mk))
    mean_lines = ["", "## Mean head of the latch runs (the continuous output that would ship) vs LB-best", "",
                  "| run | epoch | WP | vs LB-best (paired, CI95, P>0) |", "|---|---|---|---|"]
    Mb = NL.seq_moments(Y, P0, M)
    found = False
    for prefix, label, epochs in RUN_ROWS:
        run = latest(prefix)
        if run is None:
            continue
        found = True
        for e in epochs:
            for g in GAMMAS:
                fname = f"stair_epoch{e:02d}_pred.npy" if g == 1 else f"stair_g{g:g}_epoch{e:02d}_pred.npy"
                S = oof(run, fname, H)
                if S is not None:
                    lines.append(row(f"{label} e{e}, gamma {g:g}", S, Y, M, cls, mk))
            Pm = oof(run, f"ema_epoch{e:02d}_pred.npy", H)
            if Pm is not None:
                bs = NL.paired_bootstrap(NL.seq_moments(Y, Pm, M), Mb, 2000)
                mean_lines.append(f"| {run.name} | {e} | {bs['wp_a']:.4f} | {bs['delta']:+.4f} "
                                  f"[{bs['ci95'][0]:+.4f}, {bs['ci95'][1]:+.4f}] {bs['p_gt0']:.2f} |")
    hist = ["", "## Per-epoch logs", ""]
    for run in [latest(p) for p, _, _ in RUN_ROWS]:
        if run is None:
            continue
        mf = run / "metrics.jsonl"
        if not mf.exists():
            continue
        hist.append(f"{run.name}:")
        for ln in mf.read_text().splitlines():
            r = json.loads(ln)
            st = r.get("stair") or {}
            la = (st.get("look") or {}).get("all", {})
            hist.append(f"- epoch {r['epoch']}: mean WP {r['wp']:.4f}" + (
                f" | staircase WP {st['wp']:.4f}, flat {100 * la.get('flat', 0):.1f}%, off-marker "
                f"{la.get('offmarker_jumps_per_1k', 0):.1f}/1k, peak exact {la.get('peak_exact', 0):.3f}, "
                f"price {st.get('price', 0):.2f}" if st else (f" | staircase eval error {r['stair_error']}" if "stair_error" in r else "")))
    txt = "\n".join(lines + mean_lines + hist + ([""] if found else ["", "(no latch fine-tune runs found locally)"]))
    (out / "RESULTS.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
