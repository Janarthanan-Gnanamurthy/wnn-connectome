"""Mine every run with saved H predictions for its COARSE score (96 coarse H seqs) vs the other classes (CPU)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL  # noqa: E402
R = Path(__file__).resolve().parent / "runs"
H = list(NL.heldout_groups()); vc = NL.valid_classes()
CO = [g for g in H if vc[g] == 3]; OT = [g for g in H if vc[g] != 3]
Yall = np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r"); Mall = np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")
YC, MC = np.asarray(Yall[CO], np.float32), np.asarray(Mall[CO]).astype(bool)
YO, MO = np.asarray(Yall[OT], np.float32), np.asarray(Mall[OT]).astype(bool)
YH, MH = np.asarray(Yall[H], np.float32), np.asarray(Mall[H]).astype(bool)
rows = []
for oof in sorted(R.glob("*/oof")):
    gf = oof / "groups.npy"
    if not gf.exists():
        continue
    groups = [int(g) for g in np.load(gf)]
    pos = {g: i for i, g in enumerate(groups)}
    if not all(g in pos for g in CO):
        continue
    full = all(g in pos for g in H)
    for f in sorted(oof.glob("*_pred*.npy")):
        try:
            P = np.load(f, mmap_mode="r")
            if P.shape[0] != len(groups) or P.ndim != 3:
                continue
            pc = np.asarray(P[[pos[g] for g in CO]], np.float32)
            rec = dict(run=oof.parent.name, file=f.name, coarse=NL.wp_official(YC, pc, MC)["wp"])
            if full:
                rec["other"] = NL.wp_official(YO, np.asarray(P[[pos[g] for g in OT]], np.float32), MO)["wp"]
                rec["all"] = NL.wp_official(YH, np.asarray(P[[pos[g] for g in H]], np.float32), MH)["wp"]
            rows.append(rec)
        except Exception as e:  # noqa: BLE001
            print("skip", f, e)
print(f"{len(rows)} prediction files from {len({r['run'] for r in rows})} runs")
(R / "coarse_scan.json").write_text(json.dumps(rows, indent=1))
best = {}
for r in rows:
    if r["run"] not in best or r["coarse"] > best[r["run"]]["coarse"]:
        best[r["run"]] = r
top = sorted(best.values(), key=lambda r: -r["coarse"])
lb = [r for r in rows if r["run"] == "ftD256_H_20261027_040359" and r["file"] == "ema_epoch03_pred.npy"][0]
print(f"LB-best: coarse {lb['coarse']:.4f}, other {lb['other']:.4f}, all {lb['all']:.4f}\n")
print(f"{'run (best coarse epoch)':58s} {'file':28s} {'coarse':>7s} {'other':>7s} {'all H':>7s}")
for r in top[:22]:
    print(f"{r['run'][:58]:58s} {r['file'][:28]:28s} {r['coarse']:7.4f} {r.get('other', float('nan')):7.4f} {r.get('all', float('nan')):7.4f}")
