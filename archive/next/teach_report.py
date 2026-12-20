"""ROUND 5 report: score the pulled pod_teach.sh results on H (CPU only).

  ../venv/Scripts/python.exe teach_report.py runs/pod_teach_<date> [--ref K25] [--epochs 3 6]

For every arm (ft_<ARM>_s<SEED>_<ts> dirs): fine-tune H WP per epoch (metrics.jsonl), the teacher's H WP (T_<ARM> log),
and at the given fixed epochs: per-seed paired bootstrap vs the reference arm with the same seed, plus the 2-seed
average-prediction comparison (less seed noise) and the quantile-mapped (per tick class, 2-fold cross-fit) score.
Writes <dir>/RESULTS.md. Gate (plan): >= +0.002 raw vs K25 with the QM score moving the same way -> wide confirmation.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nextlib as NL  # noqa: E402
import plot_postproc as PP  # noqa: E402

RX = re.compile(r"^ft_(?P<arm>[A-Za-z0-9]+)_s(?P<seed>\d+)_\d{8}_\d{6}$")


def load_metrics(d: Path) -> dict:
    out = {}
    f = d / "metrics.jsonl"
    if f.exists():
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if "wp" in r and "epoch" in r:
                out[int(r["epoch"])] = float(r["wp"])
    return out


def teacher_wp(root: Path, arm: str):
    for d in sorted(root.glob(f"T_{arm}_s44_*")):
        m = re.findall(r"teacher WP ([0-9.]+)", (d / "log.txt").read_text(errors="ignore")) if (d / "log.txt").exists() else []
        if m:
            return float(m[-1])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--ref", default="K25")
    ap.add_argument("--epochs", type=int, nargs="+", default=[3, 6])
    a = ap.parse_args()
    root = Path(a.dir)
    runs = defaultdict(dict)                     # arm -> seed -> run dir (latest)
    for d in sorted(root.iterdir()):
        m = RX.match(d.name)
        if m and d.is_dir():
            runs[m["arm"]][int(m["seed"])] = d
    if not runs:
        raise SystemExit(f"no ft_<ARM>_s<SEED>_<ts> dirs in {root}")
    arms = sorted(runs, key=lambda x: (x != a.ref, x))
    lines = [f"# ROUND 5 results ({root.name})", "",
             f"Reference arm: {a.ref}. H = 256 held-out valid sequences. Fixed epochs {a.epochs} (6 = the D1 convention).", ""]

    # ---- per-epoch table from metrics
    lines += ["## Fine-tune H WP per epoch", "", "| arm | teacher WP | seed | " + " | ".join(f"e{e}" for e in range(1, 7)) + " |",
              "|---|---|---|" + "---|" * 6]
    for arm in arms:
        tw = teacher_wp(root, arm)
        for seed, d in sorted(runs[arm].items()):
            m = load_metrics(d)
            lines.append(f"| {arm} | {'' if tw is None else f'{tw:.4f}'} | {seed} | "
                         + " | ".join(f"{m[e]:.4f}" if e in m else "" for e in range(1, 7)) + " |")
    lines.append("")

    # ---- paired comparisons at fixed epochs
    H = NL.heldout_groups()
    Yall = np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")
    Mall = np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")
    cls_all = NL.valid_classes()
    for ep in a.epochs:
        preds = defaultdict(dict)
        groups = None
        for arm in arms:
            for seed, d in runs[arm].items():
                f = d / "oof" / f"ema_epoch{ep:02d}_pred.npy"
                g = d / "oof" / "groups.npy"
                if f.exists() and g.exists():
                    gg = [int(x) for x in np.load(g)]
                    groups = groups or gg
                    if gg != groups:
                        raise SystemExit(f"{d}: eval groups differ from the other runs")
                    preds[arm][seed] = np.load(f).astype(np.float32)
        if a.ref not in preds or groups is None:
            lines += [f"## Epoch {ep}: reference predictions missing", ""]
            continue
        Y = np.asarray(Yall[groups], dtype=np.float32)
        M = np.asarray(Mall[groups]).astype(bool)
        cls = cls_all[groups]
        fold = np.arange(len(groups)) % 2
        mo = lambda P: NL.seq_moments(Y, P, M)                      # noqa: E731
        wp = lambda P: float(NL.wp_from_moments(mo(P).sum(0))[0])   # noqa: E731
        lines += [f"## Epoch {ep}: paired vs {a.ref} ({len(groups)} seqs{'' if groups == list(H) else ', NOT the standard H'})", "",
                  "| arm | per-seed WP | per-seed delta vs ref (95% CI) | 2-seed avg WP | 2-seed delta (95% CI) | P>0 | QM WP (2-seed) | QM delta |",
                  "|---|---|---|---|---|---|---|---|"]
        ref_avg = np.mean([preds[a.ref][s] for s in sorted(preds[a.ref])], axis=0)
        ref_mo = mo(ref_avg)
        ref_qm = wp(PP.apply_maps(ref_avg, Y, M, cls, fold, "qmap", per_class=True))
        for arm in arms:
            if arm not in preds:
                continue
            seeds = sorted(preds[arm])
            per = []
            for s in seeds:
                if arm != a.ref and s in preds[a.ref]:
                    b = NL.paired_bootstrap(mo(preds[arm][s]), mo(preds[a.ref][s]), n_boot=2000, seed=0)
                    per.append(f"s{s} {b['delta']:+.4f} [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}]")
            per_wps = " / ".join(f"{wp(preds[arm][s]):.4f}" for s in seeds)
            avg = np.mean([preds[arm][s] for s in seeds], axis=0)
            qm = wp(PP.apply_maps(avg, Y, M, cls, fold, "qmap", per_class=True))
            if arm == a.ref:
                lines.append(f"| **{arm}** (ref) | {per_wps} | | {wp(avg):.4f} | | | {qm:.4f} | |")
                continue
            b2 = NL.paired_bootstrap(mo(avg), ref_mo, n_boot=2000, seed=0)
            lines.append(f"| {arm} | {per_wps} | {'; '.join(per)} | {b2['wp_a']:.4f} | {b2['delta']:+.4f} "
                         f"[{b2['ci95'][0]:+.4f}, {b2['ci95'][1]:+.4f}] | {b2['p_gt0']:.2f} | {qm:.4f} | {qm - ref_qm:+.4f} |")
        lines.append("")
    lines += ["Gate (plan_20261103_distmatch.md): an arm goes to the wide 2x256 confirmation only with a 2-seed delta",
              ">= +0.002 vs K25 and a QM delta of the same sign. Uploads still need +0.004 on H or the 5-fold gate.", ""]
    out = root / "RESULTS.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
