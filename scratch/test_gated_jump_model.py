"""
Test script for ResConnectomeGatedJumpGRU architecture.
Verifies PyTorch forward/backward pass, multi-task losses, ONNX export, and CPU latency.
"""
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import onnxruntime as ort

class ScaledTanh(nn.Module):
    def __init__(self, scale: float = 2.05):
        super().__init__()
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x) * self.scale


class ResConnectomeGatedJumpGRU(nn.Module):
    """
    Hold-or-jump gated recurrent model for discrete, piecewise-constant financial targets.
    
    Backbone: 2-layer residual GRU (hidden_dim=128).
    Heads:
      - p_jump: Sigmoid head predicting jump probability P(|Delta y| > tau).
      - delta: Huber-trained regression head for jump magnitude Delta y.
      - level_direct: Direct level head (ScaledTanh) providing absolute macroeconomic anchor.
    
    Internal Recurrent State:
      - y_prev: internal level estimate (initialized to 0 at start of sequence).
      Effective jump innovation: Delta_eff = p_jump * delta.
      Accumulated level: y_accum = y_prev + cumsum(Delta_eff).
      Final prediction: (1 - alpha) * y_accum + alpha * level_direct.
    """
    def __init__(
        self,
        input_dim: int = 112,
        hidden_dim: int = 128,
        output_dim: int = 2,
        dropout: float = 0.10,
        clip_scale: float = 2.05,
        anchor_alpha: float = 0.20,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.clip_scale = clip_scale
        self.anchor_alpha = anchor_alpha

        # 1. Feature projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # 2. Residual GRU backbone
        self.gru0 = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.gru1 = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

        # 3. Dedicated Multi-Task Heads
        # Jump classification logits
        self.head_p = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, output_dim),
        )

        # Delta regression head
        self.head_delta = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, output_dim),
        )

        # Direct absolute level head
        self.head_level = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, output_dim),
            ScaledTanh(scale=clip_scale),
        )

    def forward(
        self,
        x: torch.Tensor,
        h0: torch.Tensor,
        h1: torch.Tensor,
        y_prev: torch.Tensor,
    ):
        """
        x: (B, T, 112)
        h0: (1, B, 128)
        h1: (1, B, 128)
        y_prev: (B, 2) or (1, B, 2)
        """
        B, T, _ = x.shape
        proj = self.input_proj(x)
        out0, next_h0 = self.gru0(proj, h0)
        out1, next_h1 = self.gru1(out0, h1)
        h_res = self.norm(out0 + out1)
        h = self.drop(h_res)

        # Compute heads
        p_logits = self.head_p(h)                     # (B, T, 2)
        p_jump = torch.sigmoid(p_logits)              # (B, T, 2)
        delta = self.head_delta(h)                    # (B, T, 2)
        level_direct = self.head_level(h)             # (B, T, 2)

        # Gated hold-or-jump recurrence
        # Ensure y_prev has shape (B, 2)
        if y_prev.dim() == 3:
            y_base = y_prev.squeeze(0)
        else:
            y_base = y_prev

        delta_eff = p_jump * delta                    # (B, T, 2)
        y_accum = y_base.unsqueeze(1) + torch.cumsum(delta_eff, dim=1) # (B, T, 2)

        # Anchored combination to prevent drift over 20,000 steps
        pred_raw = (1.0 - self.anchor_alpha) * y_accum + self.anchor_alpha * level_direct
        pred = pred_raw.clamp(-self.clip_scale, self.clip_scale)

        next_y = y_accum[:, -1]                       # (B, 2)
        return pred, p_logits, p_jump, delta, level_direct, next_h0, next_h1, next_y


def multi_task_gated_loss(
    pred: torch.Tensor,
    p_logits: torch.Tensor,
    delta: torch.Tensor,
    level_direct: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    lambda_jump: float = 0.10,
    lambda_delta: float = 0.10,
    lambda_direct: float = 0.20,
    tau: float = 0.05,
    huber_delta: float = 1.0,
    pos_weight: float = 2.0,
    eps: float = 1e-6,
):
    """
    Computes combined multi-task loss:
      1. Composite level loss (MSE on pred vs target)
      2. Jump classification loss (BCE on p_logits vs |Delta y| > tau)
      3. Delta regression loss (Huber on delta vs Delta y where jump occurs)
      4. Direct level loss (MSE on level_direct vs target)
    """
    valid = mask.bool()
    valid_f = valid.unsqueeze(-1).to(pred.dtype)
    target_clip = target.clamp(-2.0, 2.0)

    # 1. Composite Level Loss
    loss_level = ((pred - target_clip).square() * valid_f).sum() / (valid_f.sum() * 2 + eps)

    # 2. Direct Level Loss (stability anchor)
    loss_direct = ((level_direct - target_clip).square() * valid_f).sum() / (valid_f.sum() * 2 + eps)

    # 3. Transitions between adjacent timesteps within sequence
    dy = target_clip[:, 1:] - target_clip[:, :-1]
    adj_valid = (valid[:, 1:] & valid[:, :-1]).unsqueeze(-1).to(pred.dtype)
    jump_gt = (dy.abs() > tau).to(pred.dtype)

    # Jump Classification Loss (weighted BCE)
    pw = torch.tensor([pos_weight], device=pred.device, dtype=pred.dtype)
    bce_raw = F.binary_cross_entropy_with_logits(
        p_logits[:, 1:], jump_gt, pos_weight=pw, reduction="none"
    )
    loss_jump = (bce_raw * adj_valid).sum() / (adj_valid.sum() * 2 + eps)

    # Delta Regression Loss (Huber on jump positions only)
    huber_raw = F.huber_loss(delta[:, 1:], dy, delta=huber_delta, reduction="none")
    jump_weights = jump_gt * adj_valid

    per_target_delta = []
    for j in range(2):
        w_j = jump_weights[..., j]
        num = (w_j * huber_raw[..., j]).sum()
        den = w_j.sum() + eps
        per_target_delta.append(num / den)
    loss_delta = torch.stack(per_target_delta).mean()

    # Total loss
    total_loss = (
        loss_level
        + lambda_direct * loss_direct
        + lambda_jump * loss_jump
        + lambda_delta * loss_delta
    )
    return total_loss, loss_level, loss_direct, loss_jump, loss_delta


def main():
    print("Testing ResConnectomeGatedJumpGRU...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResConnectomeGatedJumpGRU().to(device)

    B, T = 4, 100
    x = torch.randn(B, T, 112, device=device)
    h0 = torch.zeros(1, B, 128, device=device)
    h1 = torch.zeros(1, B, 128, device=device)
    y_prev = torch.zeros(B, 2, device=device)
    target = torch.randn(B, T, 2, device=device)
    mask = torch.ones(B, T, device=device)

    # Forward pass
    pred, p_logits, p_jump, delta, level_direct, next_h0, next_h1, next_y = model(
        x, h0, h1, y_prev
    )
    print("Forward pass successful. Output shape:", pred.shape)

    # Loss computation
    tot, l_lev, l_dir, l_jmp, l_del = multi_task_gated_loss(
        pred, p_logits, delta, level_direct, target, mask
    )
    print(f"Losses: Total={tot.item():.4f}, Level={l_lev.item():.4f}, Direct={l_dir.item():.4f}, Jump={l_jmp.item():.4f}, Delta={l_del.item():.4f}")

    tot.backward()
    print("Backward pass successful. Grad norm:", model.input_proj[0].weight.grad.norm().item())

    # Test single-step export for ONNX
    print("\nExporting single-step ONNX model...")
    class StepModel(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x, h0, h1, y_prev):
            pred, _, _, _, _, next_h0, next_h1, next_y = self.net(x, h0, h1, y_prev)
            return pred, next_h0, next_h1, next_y.unsqueeze(0)

    step_model = StepModel(model).eval()
    dummy_x = torch.randn(1, 1, 112, device=device)
    dummy_h0 = torch.zeros(1, 1, 128, device=device)
    dummy_h1 = torch.zeros(1, 1, 128, device=device)
    dummy_y = torch.zeros(1, 1, 2, device=device)

    onnx_path = "scratch/test_step.onnx"
    torch.onnx.export(
        step_model,
        (dummy_x, dummy_h0, dummy_h1, dummy_y),
        onnx_path,
        input_names=["features", "hidden_0", "hidden_1", "y_prev"],
        output_names=["prediction", "next_h0", "next_h1", "next_y"],
        opset_version=14,
    )
    print("ONNX export succeeded!")

    # Benchmark ONNX Runtime latency on CPU
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_in = {
        "features": np.zeros((1, 1, 112), dtype=np.float32),
        "hidden_0": np.zeros((1, 1, 128), dtype=np.float32),
        "hidden_1": np.zeros((1, 1, 128), dtype=np.float32),
        "y_prev": np.zeros((1, 1, 2), dtype=np.float32),
    }

    # Warmup
    for _ in range(50):
        session.run(None, ort_in)

    N = 1000
    t0 = time.time()
    for _ in range(N):
        session.run(None, ort_in)
    us_per_step = (time.time() - t0) / N * 1e6
    est_runtime_min = (us_per_step * 25.6e6) / 1e6 / 60
    print(f"ONNX CPU Single-step Latency: {us_per_step:.2f} us / step")
    print(f"Estimated Test Set Runtime (25.6M steps): {est_runtime_min:.2f} minutes")

if __name__ == "__main__":
    main()
