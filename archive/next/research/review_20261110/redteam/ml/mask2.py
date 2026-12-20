"""Which row features define is_scored? Univariate scan on a few valid sequences per class. CPU, read-only."""
import sys, io, time
from pathlib import Path
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
NEXT = Path(r"D:\wnn_connectome_starterpack\next"); sys.path.insert(0, str(NEXT))
import nextlib as NL
try:
    import lightgbm; print("lightgbm", lightgbm.__version__)
except Exception as e: print("no lightgbm", e)
print("UNITS", NL.UNITS, "A6", NL.A6_COL_RAW, NL.MARKER_VALUE)
vc = NL.valid_classes(); reader = NL.SeqReader()
print("train groups", reader.n_groups("train"), "valid", reader.n_groups("valid"), reader.has_scored)
NPER = int(sys.argv[1]) if len(sys.argv) > 1 else 6
rng = np.random.default_rng(3); COLS = NL.FEATURE_COLUMNS
for c in range(4):
    seqs = rng.choice(np.flatnonzero(vc == c), NPER, replace=False)
    n = 0; nsc = 0
    code_sc = np.zeros(112); code_all = np.zeros(112); chg_sc = np.zeros(112); chg_all = np.zeros(112)
    for g in seqs:
        X, Y, S = reader.read("valid", int(g)); S = S.copy(); v = np.arange(20000) >= 99
        code = np.abs(X + 5.19934) < 1e-3
        chg = np.zeros_like(code); chg[1:] = X[1:] != X[:-1]
        n += v.sum(); nsc += S.sum()
        code_sc += code[S].sum(0); code_all += code[v].sum(0); chg_sc += chg[S].sum(0); chg_all += chg[v].sum(0)
    base = nsc / n
    print(f"\n== class {c}: {NPER} seqs, scored base rate {base:.4f}")
    # P(scored | code_j), P(code_j | scored), same for change
    def show(nm, a_sc, a_all):
        with np.errstate(divide="ignore", invalid="ignore"):
            p_s_given = a_sc / a_all; p_given_s = a_sc / nsc; p_given_all = a_all / n
        o = np.argsort(-np.nan_to_num(np.abs(p_s_given - base) * np.sqrt(a_all)))[:14]
        print(f"  {nm}: column  P(event)  P(event|scored)  P(scored|event)")
        for j in o:
            print(f"     {COLS[j]:8s} {p_given_all[j]:.4f}  {p_given_s[j]:.4f}  {p_s_given[j]:.4f}")
    show("code -5.199", code_sc, code_all); show("changed vs prev row", chg_sc, chg_all)
    grp = {"i0_p": slice(0, 22), "i0_v": slice(22, 44), "i0_dp": slice(44, 48), "i0_dv": slice(48, 52), "i1_p": slice(52, 74), "i1_v": slice(74, 96), "i1_dp": slice(96, 100), "i1_dv": slice(100, 104), "a": slice(104, 112)}
