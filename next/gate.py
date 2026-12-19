"""OOF gate: pool out-of-fold predictions of K fine-tune runs (ft_valid.py --folds K --fold i) and compare them
with a base model's predictions on exactly the same rows (official global weighted Pearson, scored rows, step>=99).

Reports  Delta = WP(fine-tuned OOF) - WP(base)  with a paired bootstrap over sequences, for
  all     : every pooled sequence
  H       : the 256 held-out sequences (clean: neither the base nor the fine-tune trained on them)
  R       : the other valid sequences. CAUTION: every existing base model (ckbest, epoch5, ...) TRAINED on R, so the
            base is in-sample there while the fine-tuned OOF prediction is not (it was fine-tuned on the other folds,
            starting from that base). Delta_R is therefore biased AGAINST the fine-tune (conservative), unless the base
            was trained without valid (train_member.py --no-include-valid).
  per tick-unit class (0.125 / 0.241 / 0.469 / 0.657).

Usage:
  python gate.py --runs runs/ft_ckbest_k5f0_* runs/ft_ckbest_k5f1_* ... [--epoch N] [--base ckbest|epoch5|PATH]
  python gate.py --runs runs/ft_ckbest_H_*  --base ckbest            # single H-fold run (H only)
Output: printed table + runs/gate_<name>_<timestamp>/gate.json
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL          # noqa: E402

CLASS_NAMES = ["u0.125", "u0.241", "u0.469", "u0.657"]
# config keys that legitimately differ between the K fold runs of one variant (review fix)
_CFG_IGNORE = ("fold", "name", "runs_root", "no_export", "prefetch", "eval_batch", "ram_cache_gb", "resume",
               "fp16_pkg", "eval_raw", "base_cache")
ALLOW_MIXED = [False]


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run dirs (globs allowed)")
    ap.add_argument("--epoch", type=int, default=None, help="epoch to gate (default: last epoch common to all runs)")
    ap.add_argument("--weights", default="ema", choices=["ema", "raw"])
    ap.add_argument("--base", default="ckbest", help="ckbest | epoch5 | cklatest | path to (1873,20000,2) .npy")
    ap.add_argument("--base2", default=None, help="optional second reference (e.g. epoch5)")
    ap.add_argument("--runs2", nargs="+", default=None,
                    help="compare against the pooled OOF of another set of fold runs (variant A vs variant B, paired)")
    ap.add_argument("--epoch2", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--allow-partial", action="store_true", help="do not require full coverage of the K folds")
    ap.add_argument("--allow-mixed-configs", action="store_true",
                    help="pool fold runs even if their training settings differ (normally refused)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--runs-root", default=None)
    ap.add_argument("--no-save", action="store_true")
    return ap.parse_args()


def resolve_base(b):
    if b in ("ckbest", "epoch5", "cklatest"):
        p = NL.find_base_cache(b)
        if p is None:
            raise FileNotFoundError(f"no cache for {b}; build it with make_base_cache.py")
        return p
    return Path(b)


def load_targets(groups):
    yc, mc = NL.ERR_CACHE / "y.npy", NL.ERR_CACHE / "mask.npy"
    if yc.exists() and mc.exists():
        Yall = np.load(yc, mmap_mode="r")
        Mall = np.load(mc, mmap_mode="r")
        return np.stack([np.asarray(Yall[g]) for g in groups]), np.stack([np.asarray(Mall[g]) for g in groups])
    r = NL.SeqReader()
    Ys, Ms = [], []
    for g in groups:
        _, Y, S = r.read("valid", g)
        Ys.append(Y)
        Ms.append(S)
    return np.stack(Ys), np.stack(Ms)


def pooled_oof(patterns, weights, epoch_req, allow_partial):
    """Return (dirs, run_info, epoch, sorted groups, pooled predictions) for a set of fold runs."""
    dirs = []
    for pat in patterns:
        hits = sorted(glob.glob(pat)) or [pat]
        dirs += [Path(h) for h in hits]
    a = argparse.Namespace(weights=weights, epoch=epoch_req, allow_partial=allow_partial)
    groups_all, preds_all, run_info = [], [], []
    ks = set()
    # review fix: refuse to pool fold runs trained with different settings (e.g. an old crashed attempt of the
    # same tag with other flags) and flag forward-only dry runs, which would otherwise be gated silently.
    cfg_ref, cfg_ref_dir = None, None
    for d in dirs:
        cp = d / "config.json"
        if not cp.exists():
            continue
        args = dict(json.loads(cp.read_text()).get("args", {}))
        if args.get("dry_run"):
            print(f"WARNING: {d.name} is a --dry-run (forward-only, untrained) run", flush=True)
        for k in _CFG_IGNORE:
            args.pop(k, None)
        if cfg_ref is None:
            cfg_ref, cfg_ref_dir = args, d
        elif args != cfg_ref and not ALLOW_MIXED[0]:
            diff = {k: (cfg_ref.get(k), args.get(k)) for k in set(cfg_ref) | set(args) if cfg_ref.get(k) != args.get(k)}
            raise ValueError(f"runs {cfg_ref_dir.name} and {d.name} were trained with different settings {diff}; "
                             "pass --allow-mixed-configs to pool them anyway")
    for d in dirs:
        split = json.loads((d / "split.json").read_text())
        oof = d / "oof"
        g = np.load(oof / "groups.npy")
        eps = sorted(int(p.name.split("_epoch")[1][:2]) for p in oof.glob(f"{a.weights}_epoch*_pred.npy"))
        if not eps:
            raise FileNotFoundError(f"no OOF predictions in {oof}")
        run_info.append(dict(dir=str(d), split=split.get("split"), K=split.get("K"), fold=split.get("fold"),
                             epochs=eps, n=int(len(g)), in_sample=bool(split.get("eval_is_in_sample", False))))
        if split.get("eval_is_in_sample"):
            raise ValueError(f"{d} is a --final run: its eval set is in-sample and cannot be gated")
        ks.add((split.get("K"), split.get("fold_seed")))
    epoch = a.epoch if a.epoch is not None else min(max(r["epochs"]) for r in run_info)
    for d, ri in zip(dirs, run_info):
        if epoch not in ri["epochs"]:
            raise FileNotFoundError(f"{d} has no epoch {epoch} OOF (has {ri['epochs']})")
        g = np.load(d / "oof" / "groups.npy")
        P = np.load(d / "oof" / f"{a.weights}_epoch{epoch:02d}_pred.npy", mmap_mode="r")
        groups_all.append(g)
        preds_all.append(P)
    G = np.concatenate(groups_all)
    if len(set(G.tolist())) != len(G):
        raise ValueError("overlapping eval groups across runs -- not a valid OOF set")
    if len(ks) > 1:
        raise ValueError(f"runs come from different fold schemes: {ks}")
    K = next(iter(ks))[0]
    complete = None
    if K:
        folds = sorted(r["fold"] for r in run_info)
        complete = folds == list(range(K))
        if not complete and not a.allow_partial:
            raise ValueError(f"folds present {folds} != 0..{K - 1}; pass --allow-partial to gate a subset")
    order = np.argsort(G)
    G = G[order]
    P = np.concatenate([np.asarray(p) for p in preds_all])[order]
    return dirs, run_info, epoch, K, complete, G, P


def main():
    a = parse()
    ALLOW_MIXED[0] = a.allow_mixed_configs
    dirs, run_info, epoch, K, complete, G, P = pooled_oof(a.runs, a.weights, a.epoch, a.allow_partial)
    Y, M = load_targets(G)
    if a.runs2:
        _, _, ep2, _, _, G2, B = pooled_oof(a.runs2, a.weights, a.epoch2, a.allow_partial)
        if not np.array_equal(G, G2):
            raise ValueError("--runs2 covers different sequences")
        base_p = Path(f"OOF of {len(a.runs2)} run pattern(s), epoch {ep2}")
    else:
        base_p = resolve_base(a.base)
        Ball = np.load(base_p, mmap_mode="r")
        B = np.stack([np.asarray(Ball[g]) for g in G]).astype(np.float32)
    cls = NL.valid_classes()[G]
    Hs = set(NL.heldout_groups())
    inH = np.array([g in Hs for g in G])

    Mft = NL.seq_moments(Y, P, M)
    Mb = NL.seq_moments(Y, B, M)
    off_ft = NL.wp_official(Y, P, M)
    off_b = NL.wp_official(Y, B, M)
    out = dict(epoch=epoch, weights=a.weights, base=str(base_p), n_seqs=int(len(G)), K=K, complete_folds=complete,
               official=dict(ft=off_ft, base=off_b), runs=run_info)
    subsets = {"all": np.ones(len(G), bool), "H": inH, "R(base in-sample)": ~inH}
    for c in range(4):
        subsets[f"class {CLASS_NAMES[c]}"] = cls == c
    res = {}
    for k, sel in subsets.items():
        if sel.sum() >= 2:
            res[k] = NL.paired_bootstrap(Mft[sel], Mb[sel], a.n_boot, seed=1)
    out["delta_vs_base"] = res
    if a.base2:
        b2 = resolve_base(a.base2)
        B2all = np.load(b2, mmap_mode="r")
        B2 = np.stack([np.asarray(B2all[g]) for g in G]).astype(np.float32)
        Mb2 = NL.seq_moments(Y, B2, M)
        out["delta_vs_base2"] = dict(base2=str(b2), **{k: NL.paired_bootstrap(Mft[s], Mb2[s], a.n_boot, seed=1)
                                                        for k, s in subsets.items() if s.sum() >= 2})
    # consistency: moment WP == official accumulator
    out["moment_vs_official_abs_diff"] = abs(res["all"]["wp_a"] - off_ft["wp"])
    print(f"gate: {len(dirs)} runs, epoch {epoch} ({a.weights}), {len(G)} sequences, {int(M.sum())} scored rows; base {base_p.name}")
    print(f"official WP  fine-tuned {off_ft['wp']:.6f} (t0 {off_ft['t0']:.6f} t1 {off_ft['t1']:.6f})   "
          f"base {off_b['wp']:.6f} (t0 {off_b['t0']:.6f} t1 {off_b['t1']:.6f})")
    print(f"{'subset':22s} {'n':>5s} {'WP_ft':>9s} {'WP_base':>9s} {'delta':>9s} {'boot SE':>8s} {'95% CI':>22s} {'P(>0)':>6s}")
    for k, r in res.items():
        print(f"{k:22s} {r['n_seqs']:5d} {r['wp_a']:9.5f} {r['wp_b']:9.5f} {r['delta']:+9.5f} {r['boot_se']:8.5f} "
              f"[{r['ci95'][0]:+.5f}, {r['ci95'][1]:+.5f}] {r['p_gt0']:6.3f}")
    if a.base2:
        r = out["delta_vs_base2"]["all"]
        print(f"vs base2 {Path(a.base2).name}: delta {r['delta']:+.5f} CI [{r['ci95'][0]:+.5f}, {r['ci95'][1]:+.5f}]")
    if not a.no_save:
        run = NL.RunDir(a.name or f"gate_{Path(dirs[0]).name.split('_k')[0]}_e{epoch}", a.runs_root)
        run.save_json("gate.json", out)
        print("saved", run.path / "gate.json")
    return out


if __name__ == "__main__":
    main()
