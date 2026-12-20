"""Confidence-gated commit to big levels on a trained Lattice Latch (decoding only, no training).

Rule (latch.latch_scan, model.conf_tau / conf_keep / conf_big):
  enter : a row whose most likely level holds >= tau of the level head's probability, is big (|value| >= 1) and lies
          further out than the weighted-mean level commits to that level at once (marker rows: the jump posterior's
          most likely level, same test)
  hold  : with keep, a committed big level is not revised away while the head still gives it >= keep
  else  : the trained latch rule (weighted-mean level, learned revision cost)
Grid: gamma {1, 2} x tau {0.5, 0.6, 0.7, 0.8} x keep {off, tau - 0.2}, plus the two plain latches. One GRU pass per
chunk feeds every setting. Scored on H with the look scorecard (look_lab) and the official metric.

    ../venv/Scripts/python.exe -B latch_conf.py [--ckpt runs/ftLATCHdet_H_.../checkpoints/epoch003.pt] [--save NAME ...]
-> runs/latch_local_20261106/CONF.md + conf_grid.json; --save writes the named settings' staircases for the plots.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nextlib as NL      # noqa: E402
import latch as LT        # noqa: E402
import look_lab as LL     # noqa: E402

OUT = HERE / "runs" / "latch_local_20261106"
STAIR = HERE / "runs" / "stair_20261104"


def configs(gammas=(1, 2), taus=(0.5, 0.6, 0.7, 0.8), drops=(None, 0.2), rhos=(None,), keep_frac=None):
    """plain latches + every (gamma, rho, tau, keep = tau - drop) gated setting; rho None = single-row confidence."""
    cfg = [dict(name=f"g{g:g}", gamma=g, tau=None, keep=None, rho=None) for g in gammas]
    for g in gammas:
        for rho in rhos:
            for tau in taus:
                for d in ([None] if keep_frac is not None else drops):
                    keep = round(tau * keep_frac, 3) if keep_frac is not None else (None if d is None else round(tau - d, 3))
                    cfg.append(dict(name=f"g{g:g}" + (f"_r{rho:g}" if rho is not None else "") + f"_t{tau:g}"
                                    + (f"_k{keep:g}" if keep is not None else ""), gamma=g, tau=tau, keep=keep, rho=rho))
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--save", nargs="*", default=[], help="setting names whose staircases are saved for plots")
    ap.add_argument("--only", nargs="*", default=[], help="decode only these settings (default: the whole grid)")
    ap.add_argument("--gammas", type=float, nargs="+", default=[1, 2])
    ap.add_argument("--taus", type=float, nargs="+", default=[0.5, 0.6, 0.7, 0.8])
    ap.add_argument("--drops", type=float, nargs="+", default=[-1, 0.2], help="keep = tau - drop; -1 = no keep")
    ap.add_argument("--rhos", type=float, nargs="+", default=[-1], help="hold-accumulation decay; -1 = single row")
    ap.add_argument("--tag", default="", help="output names CONF<_tag>.md / conf_grid<_tag>.json")
    ap.add_argument("--keep-frac", type=float, default=None, help="keep = tau * this (overrides --drops)")
    ap.add_argument("--xfit", action="store_true", help="split-half and per-class checks (latch_xfit.py) -> XFIT<_tag>.md")
    ap.add_argument("--learned", action="store_true",
                    help="add a setting 'learned' per gamma: the checkpoint's learned per-class thresholds (keep = tau / 2)")
    a = ap.parse_args()
    ck = Path(a.ckpt) if a.ckpt else sorted((HERE / "runs").glob("ftLATCHdet_H_2*"))[-1] / "checkpoints" / "epoch003.pt"
    run = ck.resolve().parent.parent
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m, raw, meta = LT.load_latch_checkpoint(ck, weights="ema")
    m.to(dev).eval()
    assert m.input_variant == "stream"
    H = NL.heldout_groups()
    n, L, nl = len(H), NL.SEQ_LEN, m.n_layers
    grid = configs([g for g in a.gammas], a.taus, [None if d < 0 else d for d in a.drops],
                   [None if r < 0 else r for r in a.rhos], a.keep_frac)
    if a.learned:
        grid += [dict(name=f"g{g:g}_learned", gamma=g, tau=None, keep=None, rho=None, learned=True) for g in a.gammas]
    cfgs = [c for c in grid if not a.only or c["name"] in a.only]
    P = {c["name"]: np.zeros((n, L, 2), np.float32) for c in cfgs}
    gate_rows = {c["name"]: [0, 0] for c in cfgs}
    Y = np.zeros((n, L, 2), np.float32)
    M = np.zeros((n, L), bool)
    reader = NL.SeqReader()
    loader = NL.BatchLoader(reader, [("valid", int(g)) for g in H], a.batch, shuffle_seed=None, prefetch=1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    i0 = 0
    with torch.no_grad():
        for b in loader:
            X = b["X"]
            B = X.shape[0]
            feats = NL.model_inputs(torch.from_numpy(X).to(dev), "stream", exact_ema=NL.ema_exact_np(X))
            hs = m.zero_hidden(B, dev)[:nl]
            st = {c["name"]: m.zero_latch(B, dev) for c in cfgs}
            acc_st = {c["name"]: None for c in cfgs}
            for s0 in range(0, L, 1000):
                fc = feats[:, s0:s0 + 1000]
                h, hs = m.backbone(fc, hs)
                lg, jo, go, mk = m.head_level(h), m.head_jump(h), m.head_gate(h), LT.marker_of(fc)
                for c in cfgs:
                    m.set_latch_cfg(gamma=c["gamma"])
                    m.conf_tau, m.conf_keep = c["tau"], c["keep"]
                    m.conf_learn = bool(c.get("learned", False))
                    m.conf_keep_frac = 0.5 if m.conf_learn else None
                    acc = None if c["rho"] is None or c["tau"] is None else dict(rho=c["rho"], state=acc_st[c["name"]])
                    out = LT.latch_scan(m, lg, jo, go, mk, st[c["name"]], acc=acc)
                    st[c["name"]] = out["state"]
                    acc_st[c["name"]] = out["acc_state"]
                    P[c["name"]][i0:i0 + B, s0:s0 + 1000] = out["hard"].float().cpu().numpy()
                    if out["gate"] is not None:
                        gate_rows[c["name"]][0] += int(out["gate"].sum())
                    gate_rows[c["name"]][1] += out["gate"].numel() if out["gate"] is not None else 0
            Y[i0:i0 + B] = b["Y"]
            M[i0:i0 + B] = b["S"]
            i0 += B
            print(f"  decoded {i0}/{n} seqs x {len(cfgs)} settings ({time.time() - t0:.0f}s)", flush=True)
    cls = NL.valid_classes()[H]
    mk_all = LL.markers_H(H)
    rows, recs = [], []
    for c in cfgs:
        A = P[c["name"]]
        sc = LL.scorecard(A, Y, M, cls, mk_all)["all"]
        wp = NL.wp_official(Y, A, M)
        g = gate_rows[c["name"]]
        rec = dict(c, wp=wp["wp"], t0=wp["t0"], t1=wp["t1"], flat=sc["flat"], jumps=sc["jumps"], offmk=sc["nomarker_jumps"],
                   peak_exact=sc["peak_exact"], peak_precision=sc["peak_precision"], small_exact=sc["small_exact"],
                   gated_share=(g[0] / g[1]) if g[1] else 0.0)
        recs.append(rec)
        tau_txt = ("learned " + "/".join(f"{float(t):.2f}" for t in m.conf_taus().detach().cpu())
                   if c.get("learned") else (c['tau'] if c['tau'] is not None else '-'))
        rows.append(f"| {c['name']} | {c['gamma']:g} | {c['rho'] if c['rho'] is not None else '-'} | {tau_txt} | "
                    f"{c['keep'] if c['keep'] is not None else '-'} | {rec['wp']:.4f} | {100 * rec['flat']:.1f}% | "
                    f"{rec['jumps']:.0f} | {rec['offmk']:.1f} | {rec['peak_exact']:.3f} | {rec['peak_precision']:.3f} | "
                    f"{rec['small_exact']:.3f} | {100 * rec['gated_share']:.2f}% |")
        print(rows[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    head = ["# Confidence-gated big commits on the latch (H, decoding only)", "",
            f"checkpoint {ck} (EMA, md5 {meta['md5']})", "",
            "| setting | gamma | rho (hold) | tau (enter) | keep | WP | flat | jumps/1k | off-marker/1k | peak exact | "
            "peak precision | small exact | rows gated |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    ref = ["", "References: level decoder 0.6362 / flat 90.1% / off-marker 56.6 / peaks 0.148 / precision 0.119; "
           "LVpre + settling window 0.4453 / 90.3% / 28.6 / 0.246 / 0.146; raw LB-best 0.6798 / peaks 0.025."]
    if not a.only:
        (OUT / f"CONF{'_' + a.tag if a.tag else ''}.md").write_text("\n".join(head + rows + ref) + "\n", encoding="utf-8")
        (OUT / f"conf_grid{'_' + a.tag if a.tag else ''}.json").write_text(json.dumps(dict(ckpt=str(ck), results=recs), indent=1, default=float))
    if a.xfit:
        import latch_xfit as XF
        XF.run({c["name"]: P[c["name"]] for c in cfgs}, Y, M, cls, mk_all, plain=cfgs[0]["name"], out=OUT, tag=a.tag)
    for name in a.save:
        f = NL.assert_safe_output(run / "oof" / f"stair_conf_{name}_epoch{int(raw.get('epoch') or 0):02d}_pred.npy")
        np.save(f, P[name])
        np.save(NL.assert_safe_output(STAIR / f"latchconf_{name}_H.npy"), P[name])
        print("saved", f.name)
    print(f"done in {time.time() - t0:.0f}s -> {OUT / 'CONF.md'}")


if __name__ == "__main__":
    main()
