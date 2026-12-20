"""Cross-RUN weight soup (uniform average of the EMA weights of several checkpoints of the SAME architecture and init),
written as a toolkit checkpoint that package_engine2.sh / export_ckpt.py / valzip.py / engine_eval.py accept.

Why a new script: soup_eval.py averages epochs of ONE run only, and its --save leaves the first epoch's
`ema_state_dict` in the file, so `--weights ema` (hard-coded in package_engine2.sh) would package the first epoch.

  python soup_runs.py --name soupF1_L3H320_e2 --epoch 2 \
      --ckpts runs/ftSEED43_.../checkpoints/epoch002.pt runs/ftSEED44_.../checkpoints/epoch002.pt ...
Writes  <runs-root>/<name>_<ts>/checkpoints/epoch<E>.pt   (model_state_dict == ema shadow == the soup)
        <runs-root>/<name>_<ts>/oof/groups.npy, oof/ema_epoch<E>_pred.npy   (torch predictions on the first --eval-n H seqs)
        <runs-root>/<name>_<ts>/config.json, soup.json
Inference only (no optimizer step). --device cpu works (slow: use --eval-n 16 for a smoke test).
Place this file in next/ (it imports nextlib from its own folder, or from NEXT_DIR)."""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(os.environ.get("NEXT_DIR", Path(__file__).resolve().parent))
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import nextlib as NL  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--epoch", type=int, required=True, help="epoch number the soup file is stored under (packer contract)")
    ap.add_argument("--runs-root", default=None)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--eval-n", type=int, default=256, help="H sequences to predict (256 = what valzip / engine_eval need)")
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--allow-different-init", action="store_true")
    a = ap.parse_args()
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    models, metas, cks = [], [], []
    for p in a.ckpts:
        m, ck, meta = NL.load_checkpoint(p, weights="ema", device="cpu")
        models.append(m); metas.append(meta); cks.append(ck)
    arch0 = metas[0]["arch"]
    inits = {str((ck.get("init_meta") or {}).get("md5")) for ck in cks}
    for meta in metas[1:]:
        if meta["arch"] != arch0:
            raise SystemExit(f"architectures differ: {meta['arch']} vs {arch0}")
    if len(inits) > 1 and not a.allow_different_init:
        raise SystemExit(f"members come from different init checkpoints {inits}: a weight soup needs ONE init")
    sds = [{k: v.detach().clone() for k, v in m.state_dict().items()} for m in models]
    avg = {}
    for k, v in sds[0].items():
        avg[k] = (sum(sd[k].double() for sd in sds) / len(sds)).to(v.dtype) if v.is_floating_point() else v
    soup = copy.deepcopy(models[0])
    soup.load_state_dict(avg, strict=True)
    run = NL.RunDir(a.name, a.runs_root)
    members = [dict(path=str(Path(p).resolve()), md5=meta["md5"], epoch=meta["epoch"], weights=meta["weights_used"])
               for p, meta in zip(a.ckpts, metas)]
    keep = {k: v for k, v in cks[0].items() if k not in ("optimizer_state_dict", "scheduler_state_dict",
                                                         "scaler_state_dict", "model_state_dict", "ema_state_dict",
                                                         "epoch", "metrics", "best_val_wp")}
    payload = dict(keep, epoch=a.epoch, best_val_wp=None, arch=soup.arch(),
                   model_state_dict={k: v.detach().cpu() for k, v in soup.state_dict().items()},
                   ema_state_dict={"decay": float(cks[0]["ema_state_dict"].get("decay", 0.999)),
                                   "shadow": [p.detach().cpu().clone() for p in soup.parameters()]},
                   soup_members=members)
    out = run.save_torch(f"checkpoints/epoch{a.epoch:03d}.pt", payload)
    # self-check: the file, loaded the way the packer loads it, IS the average
    chk, _, cm = NL.load_checkpoint(out, weights="ema", device="cpu")
    worst = max(float((chk.state_dict()[k].double() - avg[k].double()).abs().max()) for k in avg if avg[k].is_floating_point())
    assert cm["weights_used"] == "ema" and worst == 0.0, (cm["weights_used"], worst)
    run.log(f"soup of {len(sds)} checkpoints -> {out} (reload as EMA: max|d| vs average {worst:.1e}); digest {NL.params_digest(chk)}")
    run.save_json("config.json", dict(argv=sys.argv, args=dict(vars(a), fold="H"), arch=soup.arch(), script="soup_runs.py"))
    rec = dict(members=members, epoch=a.epoch, n_members=len(sds), init_md5=sorted(inits))
    if a.eval_n > 0:
        H = NL.heldout_groups()[: a.eval_n]
        reader = NL.SeqReader()
        P, Y, M = NL.predict_groups(soup.to(dev), reader, H, batch=a.eval_batch, device=dev)
        run.save_npy("oof/groups.npy", np.asarray(H))
        run.save_npy(f"oof/ema_epoch{a.epoch:02d}_pred.npy", P)
        cls = NL.valid_classes()[np.asarray(H)]
        Ms = NL.seq_moments(Y, P, M)
        rec["soup"] = dict(all=float(NL.wp_from_moments(Ms.sum(0))[0]), nonfine=float(NL.wp_from_moments(Ms[cls != 0].sum(0))[0]))
        run.log(f"soup on {len(H)} H seqs: WP all {rec['soup']['all']:.5f} non-fine {rec['soup']['nonfine']:.5f}")
        Pm = []
        for p, meta in zip(a.ckpts, metas):                # members' own saved H predictions, when present
            f = Path(p).resolve().parent.parent / "oof" / f"ema_epoch{int(meta['epoch']):02d}_pred.npy"
            gf = f.parent / "groups.npy"
            if not f.exists():
                continue
            g = list(np.load(gf)) if gf.exists() else list(NL.heldout_groups())
            if not set(H) <= set(g):
                continue
            Pi = np.asarray(np.load(f, mmap_mode="r")[[g.index(h) for h in H]], np.float32)
            Mi = NL.seq_moments(Y, Pi, M)
            run.log(f"   member {Path(p).parent.parent.name} e{meta['epoch']}: all {NL.wp_from_moments(Mi.sum(0))[0]:.5f} "
                    f"non-fine {NL.wp_from_moments(Mi[cls != 0].sum(0))[0]:.5f}")
            Pm.append(Pi)
        if len(Pm) == len(a.ckpts):
            Pb = np.mean(Pm, axis=0)
            Mb = NL.seq_moments(Y, Pb, M)
            b = NL.paired_bootstrap(Ms, Mb, 1000)
            req = np.zeros(P.shape[:2], bool); req[:, NL.WARMUP:] = True
            rec["prediction_mean"] = dict(all=float(NL.wp_from_moments(Mb.sum(0))[0]),
                                          nonfine=float(NL.wp_from_moments(Mb[cls != 0].sum(0))[0]),
                                          soup_minus_predmean=b["delta"], ci95=b["ci95"],
                                          mean_abs_diff=float(np.abs(P - Pb)[req].mean()))
            run.log(f"   prediction mean of the members: all {rec['prediction_mean']['all']:.5f} non-fine "
                    f"{rec['prediction_mean']['nonfine']:.5f} | soup - prediction mean {b['delta']:+.5f} CI {b['ci95']} "
                    f"| mean |soup - mean| {rec['prediction_mean']['mean_abs_diff']:.2e}")
    run.save_json("soup.json", rec)
    run.log("SOUP_DONE")


if __name__ == "__main__":
    main()
