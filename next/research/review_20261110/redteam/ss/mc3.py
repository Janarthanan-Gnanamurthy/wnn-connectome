"""stats_skeptic: value of one upload slot per item = E[max(0, score - 0.66505)], and gate operating characteristics."""
import numpy as np
from math import erf, sqrt
rng = np.random.default_rng(3); N = 1_000_000
s_ft = rng.uniform(0.00010, 0.00025, N); s_pp = rng.uniform(0.00010, 0.00030, N)
e_bft = rng.normal(0, 1, N) * s_ft; e_bpp = (0.5 + 0.8 * rng.normal(0, 1, N)) * s_pp
mu_s, mu_n = -e_bft, -e_bft - e_bpp
z = lambda s: rng.normal(0, 1, N) * s
law = rng.random(N) < 0.45
items = {
 "S2 prelude rebuild (bit-identical 0.66499)": np.full(N, -0.00006),
 "S3 e1": rng.normal(-0.0012, 0.0010, N), "S3 e3": rng.normal(-0.0008, 0.0006, N),
 "F1 one seed twin": mu_s + z(s_ft),
 "F1 4-seed soup": mu_s + rng.uniform(0.0001, 0.0003, N) + z(s_ft / 2),
 "F2 5-fold soup": mu_s + rng.normal(0.0002, 0.0003, N) + z(s_ft / sqrt(5)),
 "F3 soft-label ft": mu_s + rng.normal(0.0001, 0.0004, N) + z(s_ft),
 "F4 replay ft": mu_s + rng.normal(-0.0001, 0.0004, N) + z(s_ft),
 "P1 3x384": mu_n + np.where(law, rng.normal(0.0010, 0.0003, N), rng.normal(-0.0001, 0.0003, N)) + z(s_pp) + z(s_ft),
 "P2 b32 x 4 ep": mu_n + rng.normal(0.0001, 0.0006, N) + z(s_pp) + z(s_ft),
 "P3 dropout 0.2": mu_n + rng.normal(-0.0001, 0.0005, N) + z(s_pp) + z(s_ft),
 "P4 wd 0.05": mu_n + rng.normal(0.0, 0.0005, N) + z(s_pp) + z(s_ft),
}
print("%-44s  mean     5%%      95%%     P(>0.66505)  E[max(0,gain)]  P(>=+0.0005)" % "item (score - 0.66505)")
for k, v in items.items():
    print("%-44s %+.5f %+.5f %+.5f   %.2f        %+.5f        %.3f" % (k, v.mean(), np.percentile(v, 5), np.percentile(v, 95), (v > 0).mean(), np.maximum(v, 0).mean(), (v >= 0.0005).mean()))
tw = mu_s[:, None] + rng.normal(0, 1, (N, 4)) * s_ft[:, None]
print("4 seed twins: P(at least one > 0.66505) %.3f ; with the 4-seed soup too %.3f ; E[max(0,best twin)] %+.5f" % (
    (tw.max(1) > 0).mean(), (np.maximum(tw.max(1), items["F1 4-seed soup"]) > 0).mean(), np.maximum(tw.max(1), 0).mean()))

Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
print("\nGate operating characteristics (normal approximation)")
print("A. draft pretrain gate: all-valid NF delta >= +0.0010; paired sampling SE 0.00043 (measured, 19 pairs), plus AV-vs-LB scatter -> total sd 0.0006")
for name, mean in (("true LB gain 0, AV mean 0", 0.0), ("capacity lane, LB +0.0010 -> AV mean +0.0006 (history: +0.0011, -0.0004, +0.0004 for LB +0.0013, +0.0007, +0.0007)", 0.0006),
                   ("regulariser lane that works on LB (+0.0010) -> AV mean +0.0001 (12-epoch precedent: AV +0.0001 for LB -0.0017)", 0.0001)):
    print("   P(pass) %.2f  [sampling only: %.2f]  | %s" % (1 - Phi((0.0010 - mean) / 0.0006), 1 - Phi((0.0010 - mean) / 0.00043), name))
print("B. proposed non-inferiority gate: all-valid NF delta >= -0.0008")
for name, mean in (("equal model", 0.0), ("broken lane at -0.0015 (TD97 / 3x384 plain level)", -0.0015), ("lane at -0.0004 (HS2 / 3x352 / 4x256 level)", -0.0004)):
    print("   P(pass) %.2f | %s" % (1 - Phi((-0.0008 - mean) / 0.00043), name))
print("C. 5-fold cross-fit as a gate for a fine-tune-form change (F3 / F4): rule 'delta >= +0.0010'")
for se in (0.0004, 0.0005, 0.0007, 0.0009):
    row = []
    for eff in (0.0, 0.0006, 0.0010, 0.0015):
        row.append("eff %+.4f: P(pass) %.2f" % (eff, 1 - Phi((0.0010 - eff) / se)))
    print("   SE %.4f (MDE 80%% power, 2-sided 5%% = %.4f): %s" % (se, 2.8 * se, " | ".join(row)))
print("D. one seed twin as a noise measurement: 95%% CI for sigma from one difference d = [%.2f|d|, %.1f|d|]; from 4 twins + base (4 dof) = [0.60 s, 2.87 s]" % (1 / sqrt(2 * 5.024), 1 / sqrt(2 * 0.000982)))
