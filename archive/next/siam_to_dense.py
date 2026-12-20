"""Convert a SiameseGRU checkpoint (train_distill.py --siam-layers N) into the exactly equivalent dense
ResConnectomeAuxiliaryGRU checkpoint (toolkit format), so ft_valid.py --init, export_ckpt.py and the C engines work
unchanged. The EMA weights are materialised (the output has no ema_state_dict: its stored weights ARE the EMA weights).
usage: python siam_to_dense.py <siamese epochNNN.pt> <out dense .pt> [--raw]      (--raw: stored weights instead of EMA)
Self-check: Siamese vs dense forward on random input with carried hidden state (max |diff| must be < 1e-4)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL  # noqa: E402


def load_siamese(path, use_ema=True):
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    arch = dict(ck["arch"])
    siam = int(arch.pop("siam_layers"))
    kw = {k: v for k, v in arch.items() if k in NL._ARCH_KEYS}
    model = NL.SiameseGRU(siam_layers=siam, **kw)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    used = "raw"
    if use_ema and "ema_state_dict" in ck:
        params = list(model.parameters())
        shadow = ck["ema_state_dict"]["shadow"]
        assert len(params) == len(shadow), (len(params), len(shadow))
        with torch.no_grad():
            for p, s in zip(params, shadow):
                p.copy_(s)
        used = "ema"
    return model.eval(), ck, kw, used


def to_dense(model, kw):
    dense = NL.ResConnectomeAuxiliaryGRU(**kw)
    dense.load_state_dict(model.to_dense_state_dict(), strict=True)
    return dense.eval()


@torch.no_grad()
def check(model, dense, T=400, B=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, T, model.in_dim, generator=g)
    hs = [torch.randn(1, B, model.hidden_dim, generator=g) * 0.3 for _ in range(model.n_layers)]
    ya, pa, _, na = model.forward_seq(x, [h.clone() for h in hs])
    yb, pb, _, nb = dense.forward_seq(x, [h.clone() for h in hs])
    d = max(float((ya - yb).abs().max()), float((pa - pb).abs().max()), max(float((a - b).abs().max()) for a, b in zip(na, nb)))
    return d


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    model, ck, kw, used = load_siamese(src, use_ema="--raw" not in sys.argv)
    dense = to_dense(model, kw)
    d = check(model, dense)
    n_s = sum(p.numel() for p in model.parameters()); n_d = sum(p.numel() for p in dense.parameters())
    print(f"siamese {src} ({used} weights, {n_s:,} params) -> dense {n_d:,} params; max |diff| {d:.2e}")
    assert d < 1e-4, "Siamese and dense models disagree"
    payload = dict(epoch=ck.get("epoch"), global_step=ck.get("global_step"), best_val_wp=ck.get("best_val_wp"),
                   model_state_dict=dense.state_dict(), arch=dense.arch(), siam_source=str(src), siam_weights=used,
                   siam_layers=model.siam_layers)
    for k in ("cal_alpha", "cal_beta"):
        if k in ck:
            payload[k] = ck[k]
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(dst))
    print(f"wrote {dst}")
