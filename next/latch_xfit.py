"""Honest checks of the confidence gate (decoding only), called by latch_conf.py --xfit with the decoded staircases:
  1 split halves : H split into two halves (alternating sequences). Every setting is scored on each half; a setting is
                   picked on one half by a fixed rule and reported on the OTHER half (cross-fitted), both ways.
  2 per class    : the entry threshold is picked separately for each tick class (classes are whole sequences), on one
                   half, and the combined staircase (each sequence decoded with its class's threshold) is scored on the
                   other half.
Rules (fixed before looking): 'no-cost' = most exact peaks with WP >= plain - 0.001 on the picking half;
                              'peaks'   = most exact peaks with WP >= plain - 0.005.
Writes runs/latch_local_20261106/XFIT<_tag>.md.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import nextlib as NL
import look_lab as LL

CLASS_NAMES = ["fine u0.125", "u0.241", "u0.469", "coarse u0.657"]
RULES = {"no-cost": 0.001, "peaks": 0.005}


def metrics(A, Y, M, cls, mk, idx):
    idx = np.asarray(idx)
    sc = LL.scorecard(A[idx], Y[idx], M[idx], cls[idx], mk[idx])
    w = NL.wp_official(Y[idx], A[idx], M[idx])
    s = sc["all"]
    return dict(wp=w["wp"], flat=s["flat"], offmk=s["nomarker_jumps"], peaks=s["peak_exact"], prec=s["peak_precision"])


def pick(table, plain, slack):
    """most peaks among settings whose WP >= WP(plain) - slack (the plain setting always qualifies)."""
    base = table[plain]["wp"] - slack
    ok = [n for n, r in table.items() if r["wp"] >= base]
    return max(ok, key=lambda n: (table[n]["peaks"], table[n]["wp"]))


def run(P: dict, Y, M, cls, mk, plain: str, out: Path, tag: str = ""):
    n = len(cls)
    half = np.arange(n) % 2
    halves = [np.flatnonzero(half == h) for h in (0, 1)]
    names = list(P)
    lines = ["# Confidence gate: split-half checks (H, decoding only)", "",
             f"Settings {', '.join(names)}; plain = {plain}. Halves = alternating H sequences "
             f"({len(halves[0])} / {len(halves[1])}). Rules: " + "; ".join(f"{k}: most peaks with WP >= plain - {v}"
                                                                           for k, v in RULES.items()), ""]
    # ---- 1: every setting on each half
    tab = [{nm: metrics(P[nm], Y, M, cls, mk, halves[h]) for nm in names} for h in (0, 1)]
    lines += ["## 1. Every setting on each half", "",
              "| setting | WP half A | WP half B | peaks A | peaks B | right big picks A | right big picks B | flat A | off-marker/1k A |",
              "|---|---|---|---|---|---|---|---|---|"]
    for nm in names:
        a, b = tab[0][nm], tab[1][nm]
        lines.append(f"| {nm} | {a['wp']:.4f} | {b['wp']:.4f} | {a['peaks']:.3f} | {b['peaks']:.3f} | {a['prec']:.3f} | "
                     f"{b['prec']:.3f} | {100 * a['flat']:.1f}% | {a['offmk']:.1f} |")
    lines += ["", "## 1. Picked on one half, scored on the other", "",
              "| rule | picked on A -> scored on B | WP B (plain) | peaks B (plain) | picked on B -> scored on A | WP A (plain) | peaks A (plain) |",
              "|---|---|---|---|---|---|---|"]
    for rule, slack in RULES.items():
        pa, pb = pick(tab[0], plain, slack), pick(tab[1], plain, slack)
        rb, ra = tab[1][pa], tab[0][pb]
        lines.append(f"| {rule} | {pa} | {rb['wp']:.4f} ({tab[1][plain]['wp']:.4f}) | {rb['peaks']:.3f} ({tab[1][plain]['peaks']:.3f}) | "
                     f"{pb} | {ra['wp']:.4f} ({tab[0][plain]['wp']:.4f}) | {ra['peaks']:.3f} ({tab[0][plain]['peaks']:.3f}) |")
    # ---- 2: per-class thresholds
    lines += ["", "## 2. Per-class thresholds (picked per class on one half, combined, scored on the other)", ""]
    per = [[{nm: metrics(P[nm], Y, M, cls, mk, halves[h][cls[halves[h]] == c]) for nm in names}
            if (cls[halves[h]] == c).any() else None for c in range(4)] for h in (0, 1)]
    lines += ["| class | setting | WP A | WP B | peaks A | peaks B | right big picks A | right big picks B |",
              "|---|---|---|---|---|---|---|---|"]
    for c in range(4):
        for nm in names:
            a, b = per[0][c][nm], per[1][c][nm]
            lines.append(f"| {CLASS_NAMES[c]} | {nm} | {a['wp']:.4f} | {b['wp']:.4f} | {a['peaks']:.3f} | {b['peaks']:.3f} | "
                         f"{a['prec']:.3f} | {b['prec']:.3f} |")
    lines += ["", "| rule | per-class picks on A (fine / u0.241 / u0.469 / coarse) | combined on B: WP, peaks, right picks "
              "(plain) | per-class picks on B | combined on A (plain) |", "|---|---|---|---|---|"]
    for rule, slack in RULES.items():
        res = []
        for src, dst in ((0, 1), (1, 0)):
            picks = [pick(per[src][c], plain, slack) for c in range(4)]
            A = np.empty_like(P[plain])
            for i in range(n):
                A[i] = P[picks[cls[i]]][i]
            r, r0 = metrics(A, Y, M, cls, mk, halves[dst]), tab[dst][plain]
            res.append((picks, r, r0))
        (pa, rb, rb0), (pb, ra, ra0) = res
        lines.append(f"| {rule} | {' / '.join(pa)} | {rb['wp']:.4f}, {rb['peaks']:.3f}, {rb['prec']:.3f} "
                     f"({rb0['wp']:.4f}, {rb0['peaks']:.3f}, {rb0['prec']:.3f}) | {' / '.join(pb)} | "
                     f"{ra['wp']:.4f}, {ra['peaks']:.3f}, {ra['prec']:.3f} ({ra0['wp']:.4f}, {ra0['peaks']:.3f}, {ra0['prec']:.3f}) |")
    f = out / f"XFIT{'_' + tag if tag else ''}.md"
    f.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return f
