"""engine2 packager: C-engine submission from K structurally different members (nothing is uploaded).

usage:
  python make_solution.py OUT_DIR MEMBER [MEMBER ...] [--weights w0,w1,...] [--fp16] [--probe N] [--signature]
                          [--fallback-members N] [--check-rows N]
MEMBER:
  path/to/ckpt.pt[::opts]   trainy epoch file (resgru_auxiliary_epoch5.pt, with its calibration), trainer_resume
                            checkpoint (checkpoint_best.pt; EMA shadow by default), toolkit checkpoint
                            (runs/<run>/checkpoints/epochNNN.pt; arch from the checkpoint or the run's config.json)
                            -- any variant: stream | multiscale | raw_std, highway | plain, (no) in/out norm, 1-4 layers
     opts (comma separated): ema | raw | nocal | cal=a0/a1/b0/b1
  path/to/model.onnx        legacy CalibratedStepModel export (stream + highway + 2 layers only)
  random:H[:seed][:k=v,..]  random weights (timing only); keys input=stream|multiscale|raw_std, alphas=a/b/c,
                            block=highway|plain, in_norm=0|1, out_norm=0|1, layers=N, hd=64
--weights      per-member output weights (default equal 1/K; not renormalised)
--fp16         store matrices as fp16 (C engine converts with F16C; use for K >= 2 or H >= 192)
--probe N      add N zero-weight copies of member 0 (timing probe: same predictions, (K+N)-member run time)
--signature    if the ORT fallback is used, zero predictions on rows with step % 64 == 0 (probe builds only)
--fallback-members N   members in the ORT fallback graph (default 1 = member 0; put the cheapest strong member first)
--check-rows N         after packaging, run the package (C engine) on N synthetic rows and compare every member
                       with the float64 reference (default 0 = rely on the start-up self-test)
Every member is verified at load time against its source (an independent float64 torch module built from the
original state_dict, or ORT on the original ONNX). The zip is written deterministically. Refuses to overwrite.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np        # noqa: E402
import e2_extract as ex   # noqa: E402
import e2_package as ep   # noqa: E402


def parse(argv):
    a = list(argv)
    opt = dict(fp16=False, probe=0, signature=False, weights=None, fallback=1, check_rows=0)

    def take(flag, conv):
        if flag in a:
            i = a.index(flag); v = conv(a[i + 1]); del a[i: i + 2]; return v
        return None
    v = take("--probe", int); opt["probe"] = v or 0
    v = take("--weights", lambda s: [float(x) for x in s.split(",")]); opt["weights"] = v
    v = take("--fallback-members", int); opt["fallback"] = v or 1
    v = take("--check-rows", int); opt["check_rows"] = v or 0
    for f, k in (("--fp16", "fp16"), ("--signature", "signature")):
        if f in a:
            a.remove(f); opt[k] = True
    if len(a) < 2 or any(x.startswith("--") for x in a):
        sys.exit(__doc__)
    return a[0], a[1:], opt


def check_package(out_dir, n_rows=600):
    """C engine of the built package vs the float64 reference of every member on synthetic rows."""
    mod = ep.load_solution(out_dir)
    pm = mod.PredictionModel()
    if pm.engine != "c":
        raise RuntimeError(f"C engine not selected: {pm.log}")
    Ws, cfgs, wts, bank, _ = mod._load_package()
    X = ex.random_walk(n_rows, seed=11)
    resets = np.zeros(n_rows, bool); resets[0] = True
    out = pm.c.run_rows(X, resets)
    errs = []
    for k, (W, c) in enumerate(zip(Ws, cfgs)):
        R = mod._ref_member({kk: np.asarray(v, np.float32) for kk, v in W.items()}, c, X, resets)
        errs.append(float(np.abs(out[:, 2 + 2 * k: 4 + 2 * k] - R).max()))
    return dict(engine=pm.engine, variant=pm.c_variant, selftest_err=pm.self_test_err, member_err=errs)


def main(argv):
    out, specs, opt = parse(argv)
    members = []
    for sp in specs:
        W, c, d = ex.load_member(sp)
        members.append((W, c, d))
        print("member", len(members) - 1, ":", d, flush=True)
    info = ep.build(out, members, weights=opt["weights"], fp16=opt["fp16"], probe=opt["probe"],
                    signature=opt["signature"], fallback=opt["fallback"])
    if opt["check_rows"]:
        r = check_package(out, opt["check_rows"])
        print("check:", r)
    return info


if __name__ == "__main__":
    main(sys.argv[1:])
