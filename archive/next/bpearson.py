"""Pure batch-Pearson training objective (user 2026-11-07: "try the pure batch pearson pretrain").

The metric is ONE |y|-weighted Pearson pooled over every scored row of every sequence. The D1 recipe trains
(|y|+0.1)-weighted MSE + 0.15 x (1 - Pearson of the current 1000-row chunk). This objective replaces BOTH with
the pooled Pearson itself, as close to the metric as TBPTT allows.

Caveats handled (each one would silently break a naive version):
 1 POOLING. A chunk (32 seqs x 1000 rows) is one optimizer step, so a "batch" Pearson can't be backpropagated in one
   piece. StreamingPearson keeps detached weighted moments of the last ~1/(1-decay) chunks (decay 0.95 ~ 20 chunks
   = one batch of 32 x 20,000 rows) and adds the current chunk's moments WITH gradient: the gradient is the pooled
   Pearson's gradient at the pooled means / variances (the per-chunk term centres on the chunk's own means instead).
 2 GRADIENT SCALE. d rho_pooled / d p_i ~ 1/(pooled weight): ~20x smaller than a chunk-normalised loss, which would
   shrink the output gradient against the jump/delta aux heads and grad-clip. Multiplied by (pooled weight / chunk
   weight) (detached) so per-row gradients are on the chunk scale again.
 3 SCALE / OFFSET DRIFT. Pearson is blind to a global scale and offset; AdamW weight decay then shrinks the output
   with nothing pushing back (fp16 precision loss), or noise inflates it into the metric's +-2 clip. A tiny anchor
   pulls the pooled weighted mean to the target's and the pooled sd to rho * sd(target) (the scale an MSE model
   has, so clipping / export / downstream code see the usual range). It acts on 2 degrees of freedom per target.
 4 WEIGHTS. Pearson weights |clip(y)| * s exactly as the D1 corr term (hard label; the soft target only as target).
 5 MEMORY ONLY ADVANCES ON TRAINING CALLS (grad enabled): no-grad logging / dry-run calls never pollute it.
 6 NO EDITS TO SHARED FILES: install() monkeypatches softlabels.compute_loss_soft (pretrain) or nextlib.compute_loss
   (fine-tune) inside this process only; the original runs with lambda_corr 0, its level-MSE is subtracted
   (exact: the level branch then gets zero gradient) and the batch-Pearson term added. Jump/delta aux unchanged.
Runner: python bpearson.py --entry pre|ft [--bp-* flags] <train_distill.py / ft_valid.py arguments>"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
EPS = 1e-6


class StreamingPearson:
    """1 - |w|-weighted Pearson over (detached memory of recent chunks) + (current chunk, with gradient), per target."""

    def __init__(self, decay: float = 0.95, anchor: float = 0.1, log_every: int = 2000, log=print):
        self.decay, self.anchor, self.log_every, self.log = float(decay), float(anchor), int(log_every), log
        self.mem = None
        self.calls = 0
        self._acc = []

    @staticmethod
    def moments(p, t, w):
        """(6, K): sum w, sum w p, sum w t, sum w p^2, sum w t^2, sum w p t over (B, L)"""
        return torch.stack([w.sum((0, 1)), (w * p).sum((0, 1)), (w * t).sum((0, 1)), (w * p * p).sum((0, 1)),
                            (w * t * t).sum((0, 1)), (w * p * t).sum((0, 1))])

    @staticmethod
    def stats(m):
        sw = m[0].clamp_min(EPS)
        mp, mt = m[1] / sw, m[2] / sw
        vp = (m[3] / sw - mp * mp).clamp_min(EPS)
        vt = (m[4] / sw - mt * mt).clamp_min(EPS)
        cov = m[5] / sw - mp * mt
        return sw, mp, mt, vp, vt, cov / torch.sqrt(vp * vt)

    def loss(self, pred, target, w):
        p, t, w = pred.float(), target.float(), w.float()
        mc = self.moments(p, t, w)
        mem = torch.zeros_like(mc) if self.mem is None else self.mem
        tot = mem + mc
        sw, mp, mt, vp, vt, rho = self.stats(tot)
        ratio = (sw / mc[0].clamp_min(EPS)).detach()
        l_pear = (ratio * (1.0 - rho)).mean()
        tsd = rho.detach().clamp_min(0.05) * vt.detach().sqrt()
        l_anc = (ratio * ((mp - mt.detach()) ** 2 / vt.detach() + (0.5 * torch.log(vp) - torch.log(tsd)) ** 2)).mean()
        sd_ratio = (vp.detach().sqrt() / tsd)
        if torch.is_grad_enabled():
            self.mem = self.decay * mem + mc.detach()
            self.calls += 1
            self._acc.append(torch.cat([(1.0 - rho).detach(), sd_ratio, (mp - mt).detach() / vt.detach().sqrt()]))
            if self.log_every and self.calls % self.log_every == 0:
                a = torch.stack(self._acc).mean(0).tolist()
                self._acc = []
                self.log(f"  batch-Pearson (last {self.log_every} chunks): 1 - pooled rho t0 {a[0]:.4f} t1 {a[1]:.4f} | "
                         f"pred sd / anchor sd t0 {a[2]:.3f} t1 {a[3]:.3f} | mean offset (target sds) t0 {a[4]:+.3f} "
                         f"t1 {a[5]:+.3f}")
        return l_pear + self.anchor * l_anc, dict(one_minus_rho=(1.0 - rho).mean().detach(), anchor=l_anc.detach())


CFG = dict(lam=1.0, keep_mse=0.0)
SP = None


def _combine(total, parts, lb, info):
    total = total - (1.0 - CFG["keep_mse"]) * parts["level"] + CFG["lam"] * lb
    parts = dict(parts)
    parts["corr"] = info["one_minus_rho"]          # the log line's 'corr' = 1 - pooled rho; 'level' = MSE (not trained)
    return total, parts


def install(entry: str, decay: float, anchor: float, lam: float, keep_mse: float, log_every: int = 2000, log=print):
    """Patch the loss used by train_distill (entry 'pre') or ft_valid (entry 'ft') in this process."""
    global SP
    import nextlib as NL
    SP = StreamingPearson(decay, anchor, log_every, log)
    CFG.update(lam=float(lam), keep_mse=float(keep_mse))
    if entry == "pre":
        import softlabels as SL
        orig = SL.compute_loss_soft

        def compute_loss_soft_bp(pred, p_logits, delta, y, y_tgt, s, cfg, batch_wsum=None, aux_mask=None, want_hard=True):
            total, parts = orig(pred, p_logits, delta, y, y_tgt, s, replace(cfg, lambda_corr=0.0), batch_wsum, aux_mask,
                                want_hard)
            yc = y.clamp(-2.0, 2.0)
            yt = yc if y_tgt is None else y_tgt.clamp(-2.0, 2.0)
            lb, info = SP.loss(pred, yt, yc.abs() * s.unsqueeze(-1))
            return _combine(total, parts, lb, info)
        SL.compute_loss_soft = compute_loss_soft_bp
        return orig
    if entry == "ft":
        orig = NL.compute_loss

        def compute_loss_bp(pred, p_logits, delta, y, s, cfg, batch_wsum=None, aux_mask=None):
            total, parts = orig(pred, p_logits, delta, y, s, replace(cfg, lambda_corr=0.0), batch_wsum, aux_mask)
            yc = y.clamp(-2.0, 2.0)
            lb, info = SP.loss(pred, yc, yc.abs() * s.unsqueeze(-1))
            return _combine(total, parts, lb, info)
        NL.compute_loss = compute_loss_bp
        return orig
    raise ValueError(entry)


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--entry", choices=["pre", "ft"], required=True)
    ap.add_argument("--bp-decay", type=float, default=0.95, help="memory decay per chunk (0.95 ~ 20 chunks = one batch)")
    ap.add_argument("--bp-anchor", type=float, default=0.1, help="weight of the scale / offset anchor")
    ap.add_argument("--bp-lambda", type=float, default=1.0)
    ap.add_argument("--bp-keep-mse", type=float, default=0.0, help="0 = pure Pearson; 1 = keep the level MSE too")
    ap.add_argument("--bp-log-every", type=int, default=2000)
    a, rest = ap.parse_known_args()
    conf = dict(entry=a.entry, decay=a.bp_decay, anchor=a.bp_anchor, lam=a.bp_lambda, keep_mse=a.bp_keep_mse)
    print(f"batch-Pearson objective: {json.dumps(conf)} | output loss = {a.bp_lambda} x (1 - pooled weighted Pearson) "
          f"+ {a.bp_anchor} x anchor{' + level MSE' if a.bp_keep_mse else ' (no MSE, no per-chunk Pearson)'}", flush=True)
    install(a.entry, a.bp_decay, a.bp_anchor, a.bp_lambda, a.bp_keep_mse, a.bp_log_every,
            log=lambda m: print(m, flush=True))
    name = rest[rest.index("--name") + 1] if "--name" in rest else None
    if a.entry == "pre":
        import train_distill as TD
        TD.main(rest)
    else:
        import ft_valid as FV
        sys.argv = ["ft_valid.py"] + rest
        FV.main()
    if name:
        runs = sorted((NEXT / "runs").glob(f"{name}_2*"))
        if runs:
            (runs[-1] / "bp_config.json").write_text(json.dumps(conf, indent=1))


if __name__ == "__main__":
    main()
