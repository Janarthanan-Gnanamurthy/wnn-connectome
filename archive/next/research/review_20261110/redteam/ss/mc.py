"""stats_skeptic Monte-Carlo: public-LB best after the draft plan. Units = LB delta vs 0.66505.
Noise model: upload = recipe effect + pretrain-idiosyncratic part (persists across re-fine-tunes of the same
pretrain) + fine-tune-seed part (re-drawn per fine-tune; soups average it)."""
import numpy as np
rng = np.random.default_rng(7)
N = 400_000
T668, T10 = 0.668 - 0.66505, 0.67342 - 0.66505

def run(name, intervals, gate_mode, twins_uploaded=1, verbose=True):
    s_ft = rng.uniform(0.00010, 0.00025, N)       # per-upload sd, fine-tune seed part
    s_pp = rng.uniform(0.00010, 0.00030, N)       # per-upload sd, pretrain part
    e_base_ft = rng.normal(0, 1, N) * s_ft        # base's own draws (base observed = 0 by definition)
    e_base_pp = (0.5 + 0.8 * rng.normal(0, 1, N)) * s_pp   # selected as best of ~7 designs -> positive bias
    mu_same_pre = -e_base_ft                      # expected score of a re-fine-tune of the SAME pretrain
    mu_new_pre = -e_base_ft - e_base_pp           # expected score of the same recipe with a NEW pretrain
    ups = {}
    eff = intervals(N)
    # S3 (same pretrain, same seed, other machine: noise ~0)
    ups["S3_e1"] = eff["e1"] + rng.normal(0, 0.00005, N)
    ups["S3_e3"] = eff["e3"] + rng.normal(0, 0.00005, N)
    # F1 twins + soup
    tw = mu_same_pre[:, None] + rng.normal(0, 1, (N, 4)) * s_ft[:, None]
    for i in range(twins_uploaded):
        ups[f"F1_twin{i}"] = tw[:, i]
    ups["F1_soup"] = mu_same_pre + eff["soup"] + rng.normal(0, 1, N) * s_ft / 2
    ups["F2_soup5"] = mu_same_pre + eff["f2"] + rng.normal(0, 1, N) * s_ft / np.sqrt(5)
    ups["F3_soft"] = mu_same_pre + eff["f3"] + rng.normal(0, 1, N) * s_ft
    ups["F4_replay"] = mu_same_pre + eff["f4"] + rng.normal(0, 1, N) * s_ft
    # pretrain lanes
    lane_pp = {}
    lanes = ["p1", "p2", "p3", "p4"]
    obs = {}
    for l in lanes:
        lane_pp[l] = rng.normal(0, 1, N) * s_pp
        obs[l] = mu_new_pre + eff[l] + lane_pp[l] + rng.normal(0, 1, N) * s_ft
    if gate_mode == "draft":      # all-valid gate >= +0.0010: AV delta = k*effect + noise
        k = rng.uniform(0.4, 1.0, N)
        for l in lanes:
            kk = k if l == "p1" else rng.uniform(0.0, 0.5, N)   # regularisers: mechanism invisible on all-valid (12-epoch: +0.0001)
            av = kk * eff[l] + rng.normal(0, 0.0006, N)
            passed = av >= 0.0010
            obs[l] = np.where(passed, obs[l], -1.0)
    for l in lanes:
        ups["P_" + l] = obs[l]
    O = np.stack([obs[l] for l in lanes], 1)
    best = O.argmax(1); bo = O.max(1)
    E = np.stack([eff[l] for l in lanes], 1)[np.arange(N), best]
    PP = np.stack([lane_pp[l] for l in lanes], 1)[np.arange(N), best]
    # combo: 4-seed soup on the best observed lane if it beat the base by >= 0.0003; + F3 form if F3 observed > F1 twin mean
    do = bo >= 0.0003
    f3_use = (ups["F3_soft"] > ups["F1_soup"]) 
    combo = mu_new_pre + E + PP + eff["soup"] + np.where(f3_use, eff["f3"], 0.0) + rng.normal(0, 1, N) * s_ft / 2
    ups["combo"] = np.where(do, combo, -1.0)
    A = np.stack(list(ups.values()), 1)
    mx = np.maximum(A.max(1), 0.0)
    gain = mx
    if verbose:
        print(f"\n== {name} ==")
        print("P(new public best) %.3f | P(>=0.6655) %.3f | P(>=0.6660) %.3f | P(>=0.6665) %.3f | P(>=0.667) %.3f | P(>=0.668) %.4f | P(>=0.6734) %.5f" % (
            (A.max(1) > 0).mean(), (mx >= 0.00045).mean(), (mx >= 0.00095).mean(), (mx >= 0.00145).mean(), (mx >= 0.00195).mean(),
            (mx >= T668).mean(), (mx >= T10).mean()))
        q = np.percentile(gain, [5, 25, 50, 75, 95, 99])
        print("gain of the public best: mean %+.5f | 5/25/50/75/95/99%% = %s" % (gain.mean(), " ".join("%+.5f" % x for x in q)))
        w = A.argmax(1); names = list(ups.keys())
        sh = [(names[i], float(((w == i) & (A.max(1) > 0)).mean())) for i in range(len(names))]
        print("who holds the new best:", ", ".join("%s %.2f" % (n, s) for n, s in sorted(sh, key=lambda x: -x[1]) if s >= 0.01))
        for n in names:
            v = ups[n]; ok = v > -0.5
            print("   %-10s uploaded %.2f | P(>base) %.3f | mean %+.5f sd %.5f" % (n, ok.mean(), (v > 0).mean(), v[ok].mean(), v[ok].std()))
    return gain

def mine(n):
    law = rng.random(n) < 0.45
    common = rng.normal(0, 1, n)
    reg = lambda m, s: m + s * (np.sqrt(0.4) * common + np.sqrt(0.6) * rng.normal(0, 1, n))
    return dict(
        e1=rng.normal(-0.0012, 0.0010, n), e3=rng.normal(-0.0008, 0.0006, n),
        soup=rng.uniform(0.0001, 0.0003, n),
        f2=rng.normal(0.0002, 0.0003, n), f3=rng.normal(0.0001, 0.0004, n), f4=rng.normal(-0.0001, 0.0004, n),
        p1=np.where(law, rng.normal(0.0010, 0.0003, n), rng.normal(-0.0001, 0.0003, n)),
        p2=reg(0.0001, 0.0006), p3=reg(-0.0001, 0.0005), p4=reg(0.0, 0.0005))

def draft(n):  # the draft's own ranges, uniform
    U = lambda a, b: rng.uniform(a, b, n)
    return dict(e1=rng.normal(-0.0012, 0.0010, n), e3=rng.normal(-0.0008, 0.0006, n),   # draft gives no number: use mine
                soup=U(0.0003, 0.0008), f2=U(0.0, 0.001), f3=U(-0.0003, 0.0008), f4=U(-0.0005, 0.001),
                p1=rng.normal(0.0003, 0.0007, n), p2=U(0, 0.001), p3=U(0, 0.0007), p4=U(0, 0.001))

g1 = run("MY intervals, DRAFT gates (all-valid >= +0.0010 before a lane is uploaded), 1 twin", mine, "draft", 1)
g2 = run("MY intervals, LB judges every lane (no all-valid gate), 1 twin", mine, "lb", 1)
g3 = run("MY intervals, LB judges every lane, all 4 twins uploaded", mine, "lb", 4)
g4 = run("DRAFT's own intervals (uniform over its ranges), LB judges every lane, 1 twin", draft, "lb", 1)
g5 = run("DRAFT's own intervals, DRAFT gates", draft, "draft", 1)

# null plan: zero true effect everywhere, only noise draws (how much of 'new best' is free)
def null(n):
    z = np.zeros(n)
    return dict(e1=z - 1, e3=z - 1, soup=z, f2=z, f3=z, f4=z, p1=z, p2=z, p3=z, p4=z)
g0 = run("NULL: every item has exactly zero true effect (pure noise draws), LB judges, 1 twin", null, "lb", 1)
g00 = run("NULL, 4 twins", null, "lb", 4)
