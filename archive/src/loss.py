"""
Differentiable Weighted Pearson Correlation Loss and Evaluation Utilities.
Directly optimizes the Alfa Connectome Global WP objective:
    Metric: Global WP = (rho_w(t0) + rho_w(t1)) / 2
    Weights: w_i = |clip(y_i, -2, 2)| on scored rows
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DifferentiableWeightedPearsonLoss(nn.Module):
    """
    Computes (1 - Weighted Pearson Correlation) over selected / scored rows.
    Includes an auxiliary smooth Huber loss to stabilize early training steps.
    """
    def __init__(self, clip_val: float = 2.0, huber_weight: float = 0.05, eps: float = 1e-7):
        super().__init__()
        self.clip_val = clip_val
        self.huber_weight = huber_weight
        self.eps = eps

    def forward(
        self,
        pred: torch.Tensor,     # (B, T, 2) or (N, 2)
        target: torch.Tensor,   # (B, T, 2) or (N, 2)
        mask: torch.Tensor,     # (B, T) or (N,) boolean
    ) -> torch.Tensor:
        # Flatten across batch and time if 3D
        if pred.ndim == 3:
            B, T, C = pred.shape
            pred = pred.reshape(-1, C)
            target = target.reshape(-1, C)
            mask = mask.reshape(-1)

        mask_bool = mask.bool()
        if not mask_bool.any():
            return torch.tensor(0.0, device=pred.device, requires_grad=True)

        p_sel = pred[mask_bool]     # (M, 2)
        y_sel = target[mask_bool]   # (M, 2)

        # Target clipping and weights
        y_clipped = torch.clamp(y_sel, -self.clip_val, self.clip_val)
        p_clipped = torch.clamp(p_sel, -self.clip_val, self.clip_val)
        weights = torch.abs(y_clipped) # (M, 2)

        loss_wp_list = []
        for side in range(2):
            w = weights[:, side]
            total_w = torch.sum(w) + self.eps

            y_side = y_clipped[:, side]
            p_side = p_clipped[:, side]

            mean_y = torch.sum(w * y_side) / total_w
            mean_p = torch.sum(w * p_side) / total_w

            y_c = y_side - mean_y
            p_c = p_side - mean_p

            cov = torch.sum(w * y_c * p_c) / total_w
            var_y = torch.sum(w * y_c * y_c) / total_w
            var_p = torch.sum(w * p_c * p_c) / total_w

            std_y = torch.sqrt(torch.clamp(var_y, min=self.eps))
            std_p = torch.sqrt(torch.clamp(var_p, min=self.eps))

            corr = cov / (std_y * std_p + self.eps)
            corr = torch.clamp(corr, -1.0, 1.0)
            loss_wp_list.append(1.0 - corr)

        wp_loss = (loss_wp_list[0] + loss_wp_list[1]) / 2.0

        if self.huber_weight > 0:
            huber = F.smooth_l1_loss(p_clipped, y_clipped, reduction="none")
            huber_loss = torch.sum(weights * huber) / (torch.sum(weights) + self.eps)
            return wp_loss + self.huber_weight * huber_loss

        return wp_loss
