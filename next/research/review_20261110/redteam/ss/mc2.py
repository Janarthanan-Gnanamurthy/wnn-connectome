"""stats_skeptic Monte-Carlo 2: sensitivity (noise scale, full additivity) and rank at the close with board drift."""
import numpy as np
rng = np.random.default_rng(11)
N = 400_000
T668, T10 = 0.668 - 0.66505, 0.67342 - 0.66505

def mine(n, widen=1.0):
    law = rng.random(n) < 0.45
    common = rng.normal(0, 1, n)
    reg = lambda m, s: m + widen * s * (np.sqrt(0.4) * common + np.sqrt(0.6) * rng.normal(0, 1, n))
    return dict(e1=rng.normal(-0.0012, 0.0010, n), e3=rng.normal(-0.0008, 0.0006, n),
                soup=rng.uniform(0.0001, 0.0003, n), f2=rng.normal(0.0002, 0.0003 * widen, n),
                f3=rng.normal(0.0001, 0.0004 * widen, n), f4=rng.normal(-0.0001, 0.0004 * widen, n),
                p1=np.where(law, rng.normal(0.0010, 0.0003, n), rng.normal(-0.0001, 0.0003, n)),
                p2=reg(0.0001, 0.0006), p3=reg(-0.0001, 0.0005), p4=reg(0.0, 0.0005))
def draft(n, widen=1.0):
    U = lambda a, b: rng.uniform(a, b, n)
    return dict(e1=rng.normal(-0.0012, 0.0010, n), e3=rng.normal(-0.0008, 0.0006, n), soup=U(0.0003, 0.0008), f2=U(0.0, 0.001),
                f3=U(-0.0003, 0.0008), f4=U(-0.0005, 0.001), p1=rng.normal(0.0003, 0.0007, n), p2=U(0, 0.001), p3=U(0, 0.0007), p4=U(0, 0.001))

def sim(eff, noise_hi=(0.00025, 0.00030), additive="realistic", gate=False):
    s_ft = rng.uniform(0.00010, noise_hi[0], N); s_pp = rng.uniform(0.00010, noise_hi[1], N)
    e_bft = rng.normal(0, 1, N) * s_ft; e_bpp = (0.5 + 0.8 * rng.normal(0, 1, N)) * s_pp
    mu_s, mu_n = -e_bft, -e_bft - e_bpp
    z = lambda s: rng.normal(0, 1, N) * s
    ups = [eff["e1"], eff["e3"], mu_s + z(s_ft), mu_s + eff["soup"] + z(s_ft / 2), mu_s + eff["f2"] + z(s_ft / np.sqrt(5)),
           mu_s + eff["f3"] + z(s_ft), mu_s + eff["f4"] + z(s_ft)]
    f3o, f4o, f2o, so = ups[5], ups[6], ups[4], ups[3]
    lanes = ["p1", "p2", "p3", "p4"]; pp = {l: z(s_pp) for l in lanes}
    obs = {l: mu_n + eff[l] + pp[l] + z(s_ft) for l in lanes}
    if gate:
        for l in lanes:
            kk = rng.uniform(0.4, 1.0, N) if l == "p1" else rng.uniform(0.0, 0.5, N)
            obs[l] = np.where(kk * eff[l] + rng.normal(0, 0.0006, N) >= 0.0010, obs[l], -1.0)
    O = np.stack([obs[l] for l in lanes], 1); b = O.argmax(1); bo = O.max(1); ar = np.arange(N)
    E = np.stack([eff[l] for l in lanes], 1)[ar, b]; PP = np.stack([pp[l] for l in lanes], 1)[ar, b]
    use_lane = bo >= 0.0003
    base_combo = np.where(use_lane, mu_n + E + PP, mu_s)       # else stay on the LB-best pretrain
    if additive == "realistic":      # soup + F3 form if it looked better than the soup on the LB
        c = base_combo + eff["soup"] + np.where(f3o > so, eff["f3"], 0.0) + z(s_ft / 2)
    else:                            # every fine-tune item that looked positive on the LB is stacked, fully additive
        c = base_combo + eff["soup"] + np.where(f3o > 0, eff["f3"], 0.0) + np.where(f4o > 0, eff["f4"], 0.0) \
            + np.where(f2o > so, eff["f2"] - eff["soup"], 0.0).clip(min=0) + z(s_ft / 2)
    A = np.stack(ups + [obs[l] for l in lanes] + [c], 1)
    return np.maximum(A.max(1), 0.0), (A.max(1) > 0).mean()

def report(name, g, pnew):
    d100 = rng.uniform(0.0, 0.0016, N)      # rise of the #100 score by the close (0..+0.0003/day x 5.4 days)
    d50 = rng.uniform(0.0005, 0.0030, N)    # rise of the #50 score by the close (assumed; places 10-100 are compressing upward)
    print("%-78s P(new best) %.3f | mean %+.5f med %+.5f p95 %+.5f | P>=.666 %.3f P>=.667 %.3f P>=.668 %.4f P>=.6734 %.5f | at close: P(top100) %.3f P(top50) %.4f" % (
        name, pnew, g.mean(), np.median(g), np.percentile(g, 95), (g >= 0.00095).mean(), (g >= 0.00195).mean(), (g >= T668).mean(), (g >= T10).mean(),
        (g >= 0.00021 + d100).mean(), (g >= 0.00299 + d50).mean()))

report("mine, LB judges, realistic stacking", *sim(mine(N)))
report("mine, DRAFT gates, realistic stacking", *sim(mine(N), gate=True))
report("mine, LB judges, FULL additivity of every positive item", *sim(mine(N), additive="full"))
report("mine, LB judges, noise up to 0.0005/0.0005 per upload", *sim(mine(N), noise_hi=(0.0005, 0.0005)))
report("mine with all effect sds x1.5, LB judges, full additivity", *sim(mine(N, 1.5), additive="full"))
report("mine with effect sds x2 AND noise up to 0.0005 AND full additivity (extreme)", *sim(mine(N, 2.0), noise_hi=(0.0005, 0.0005), additive="full"))
report("DRAFT intervals, LB judges, realistic stacking", *sim(draft(N)))
report("DRAFT intervals, LB judges, FULL additivity", *sim(draft(N), additive="full"))
report("DRAFT intervals, DRAFT gates, FULL additivity", *sim(draft(N), additive="full", gate=True))
