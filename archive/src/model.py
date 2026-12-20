"""
ResConnectome: Enhanced Recurrent Neural Network for High-Frequency Return Prediction.

Designed for the Wunder Fund Alfa Connectome Competition.
Features:
- Latent Feature Projection with LayerNorm and GELU
- Multi-layer Residual GRU with LayerNorm stabilization
- Multi-task decoupled regression head for (t0, t1)
- Calibrated output scaling to prevent clipping saturation at [-2, 2]
- Dual execution:
    1. Single-step stateful execution for online predict(data_point) callback (<70 us/call)
    2. Vectorized sequence execution for batched training and fast validation
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResGRUBlock(nn.Module):
    """Residual GRU block with LayerNorm for stable 20,000-step recurrent dynamics."""
    def __init__(self, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, D), h: (1, B, D)
        out, next_h = self.gru(x, h)
        out = self.norm(x + self.dropout(out))
        return out, next_h


class ResConnectome(nn.Module):
    def __init__(
        self,
        input_dim: int = 112,
        hidden_dim: int = 128,
        num_layers: int = 2,
        head_dim: int = 64,
        dropout: float = 0.05,
        target_scale: float = 0.65,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.target_scale = target_scale

        # 1. Feature Embedding: Projects features into latent space with LayerNorm
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )

        # 2. Recurrent Backbone: Stack of Residual GRU blocks
        self.blocks = nn.ModuleList([
            ResGRUBlock(hidden_dim, dropout=dropout) for _ in range(num_layers)
        ])

        # 3. Multi-task Prediction Head
        self.head_shared = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )
        self.head_t0 = nn.Linear(head_dim, 1)
        self.head_t1 = nn.Linear(head_dim, 1)

        # Output gain and bias (calibrated to ensure predictions have optimal std ~0.65 and mean ~0)
        self.scale = nn.Parameter(torch.tensor([target_scale, target_scale], dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(2, dtype=torch.float32))

    def forward_features(self, x: torch.Tensor, hiddens: Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        # x: (B, T, 112)
        feat = self.input_proj(x)
        next_hiddens = []
        curr = feat
        for i, block in enumerate(self.blocks):
            curr, next_h = block(curr, hiddens[i])
            next_hiddens.append(next_h)
        return curr, tuple(next_hiddens)

    def forward(
        self,
        features: torch.Tensor,
        hidden_0: torch.Tensor,
        hidden_1: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward method compatible with both (B, T, 112) sequences and (1, 1, 112) single steps.
        Matches the exact baseline ONNX interface:
        Inputs: features, hidden_0, hidden_1
        Outputs: prediction, next_hidden_0, next_hidden_1
        """
        hiddens = (hidden_0, hidden_1)
        h_out, (next_h0, next_h1) = self.forward_features(features, hiddens)

        head_feat = self.head_shared(h_out)
        out_t0 = self.head_t0(head_feat)
        out_t1 = self.head_t1(head_feat)
        raw_pred = torch.cat([out_t0, out_t1], dim=-1) # (B, T, 2)

        # Calibrated output projection: smooth tanh scaling so predictions never saturate [-2, 2]
        pred = torch.tanh(raw_pred) * self.scale + self.bias
        return pred, next_h0, next_h1


def export_to_onnx(model: ResConnectome, step_path: str, seq_path: str):
    """Exports both single-step and vectorized ONNX models for submission and validation."""
    model.eval()

    # 1. Export single-step ONNX (for PredictionModel row-by-row predict())
    dummy_feat = torch.zeros(1, 1, 112, dtype=torch.float32)
    dummy_h0 = torch.zeros(1, 1, model.hidden_dim, dtype=torch.float32)
    dummy_h1 = torch.zeros(1, 1, model.hidden_dim, dtype=torch.float32)

    torch.onnx.export(
        model,
        (dummy_feat, dummy_h0, dummy_h1),
        step_path,
        input_names=["features", "hidden_0", "hidden_1"],
        output_names=["prediction", "next_hidden_0", "next_hidden_1"],
        dynamic_axes=None, # Fixed 1x1 shapes for maximum single-thread CPU performance
        opset_version=17,
    )

    # 2. Export sequence ONNX (for fast batched validation / local scoring)
    dummy_seq_feat = torch.zeros(2, 100, 112, dtype=torch.float32)
    dummy_seq_h0 = torch.zeros(1, 2, model.hidden_dim, dtype=torch.float32)
    dummy_seq_h1 = torch.zeros(1, 2, model.hidden_dim, dtype=torch.float32)

    torch.onnx.export(
        model,
        (dummy_seq_feat, dummy_seq_h0, dummy_seq_h1),
        seq_path,
        input_names=["features", "hidden_0", "hidden_1"],
        output_names=["prediction", "next_hidden_0", "next_hidden_1"],
        dynamic_axes={
            "features": {0: "B", 1: "T"},
            "hidden_0": {1: "B"},
            "hidden_1": {1: "B"},
            "prediction": {0: "B", 1: "T"},
            "next_hidden_0": {1: "B"},
            "next_hidden_1": {1: "B"},
        },
        opset_version=17,
    )
    print(f"Exported step model to {step_path} and seq model to {seq_path}")
