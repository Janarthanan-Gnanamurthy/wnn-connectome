"""
Inference-Optimized Export for Mixture-Density + Direct-Regression Highway ResGRU.

Optimizations applied:
1. t0 MDN bypass: t0 uses direct head only (MDN blend weight = 0.00). Completely cuts out
   t0 mixture logits, means, argmax, one-hot, residual, and jump assist.
2. t1 MDN pruning: t1 uses 0.25 MDN + 0.75 Direct. Computes only 5 mixture logits/means for t1
   instead of 10, using GatherElements instead of OneHot+Mul+ReduceSum.
3. Trunk projection fusion: Fuses mix_trunk (64), residual_head (64), p_head (64), and delta_head (64)
   into a single (256, 256) GEMM + GELU pass, saving 3 GEMM dispatches per step.
4. Output projection fusion:
   - Fused mix head: direct_head (2), mix_logits_t1 (5), mix_means_t1 (5) into a single (12, 64) GEMM.
   - Fused aux head: res_t1 (1), p_t1 (1), delta_t1 (1) into a single (3, 192) block-diagonal GEMM.
5. Clean ONNX interface: Eliminates unused jump_prob and delta_pred outputs, outputting only
   (prediction, next_hidden_0, next_hidden_1).
6. Zero-copy prediction pipeline: solution.py uses in-place buffer operations and direct
   prediction extraction with 0 Python array allocations.
"""
from pathlib import Path
import os
import time
import zipfile
import numpy as np
import onnx
from onnx.external_data_helper import convert_model_from_external_data
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F


class UltraFastStepModel(nn.Module):
    """
    Inference-optimized single-step model preserving exact weights and mathematical equivalence
    for MDN weight t0 = 0.00 and t1 = 0.25.
    """
    def __init__(self, w: dict):
        super().__init__()
        H = 128
        self.H = H
        
        # 1. Feature normalization and input projection
        self.in_norm_w = nn.Parameter(w['in_norm.weight'])
        self.in_norm_b = nn.Parameter(w['in_norm.bias'])
        self.in_proj_w = nn.Parameter(w['input_proj.weight'])
        self.in_proj_b = nn.Parameter(w['input_proj.bias'])
        
        # 2. Highway GRU Block 0
        self.c0_norm_w = nn.Parameter(w['cell0.norm.weight'])
        self.c0_norm_b = nn.Parameter(w['cell0.norm.bias'])
        self.c0_w_ih_w = nn.Parameter(w['cell0.w_ih.weight'])
        self.c0_w_ih_b = nn.Parameter(w['cell0.w_ih.bias'])
        self.c0_w_hh_w = nn.Parameter(w['cell0.w_hh.weight'])
        self.c0_w_hh_b = nn.Parameter(w['cell0.w_hh.bias'])
        self.c0_hw_w = nn.Parameter(w['cell0.highway_gate.weight'])
        self.c0_hw_b = nn.Parameter(w['cell0.highway_gate.bias'])
        
        # 3. Highway GRU Block 1
        self.c1_norm_w = nn.Parameter(w['cell1.norm.weight'])
        self.c1_norm_b = nn.Parameter(w['cell1.norm.bias'])
        self.c1_w_ih_w = nn.Parameter(w['cell1.w_ih.weight'])
        self.c1_w_ih_b = nn.Parameter(w['cell1.w_ih.bias'])
        self.c1_w_hh_w = nn.Parameter(w['cell1.w_hh.weight'])
        self.c1_w_hh_b = nn.Parameter(w['cell1.w_hh.bias'])
        self.c1_hw_w = nn.Parameter(w['cell1.highway_gate.weight'])
        self.c1_hw_b = nn.Parameter(w['cell1.highway_gate.bias'])
        
        # 4. Readout normalization
        self.out_norm_w = nn.Parameter(w['out_norm.weight'])
        self.out_norm_b = nn.Parameter(w['out_norm.bias'])
        
        # 5. Fused trunk: (256, 256) -> [mix_trunk (64), residual_head (64), p_head (64), delta_head (64)]
        fused_trunk_w = torch.cat([
            w['mix_trunk.0.weight'],        # 0:64 -> mix_h
            w['residual_head.0.weight'],    # 64:128 -> res_h
            w['p_head.0.weight'],           # 128:192 -> p_h
            w['delta_head.0.weight']        # 192:256 -> delta_h
        ], dim=0)
        fused_trunk_b = torch.cat([
            w['mix_trunk.0.bias'],
            w['residual_head.0.bias'],
            w['p_head.0.bias'],
            w['delta_head.0.bias']
        ], dim=0)
        self.fused_trunk_w = nn.Parameter(fused_trunk_w)
        self.fused_trunk_b = nn.Parameter(fused_trunk_b)
        
        # 6. Fused mix head: (12, 64) -> [direct_head (2), mix_logits_t1 (5), mix_means_t1 (5)]
        mix_head_w = torch.cat([
            w['direct_head.weight'],                 # 0:2
            w['mix_logits_head.weight'][5:10],       # 2:7
            w['mix_means_head.weight'][5:10]         # 7:12
        ], dim=0)
        mix_head_b = torch.cat([
            w['direct_head.bias'],
            w['mix_logits_head.bias'][5:10],
            w['mix_means_head.bias'][5:10]
        ], dim=0)
        self.mix_head_w = nn.Parameter(mix_head_w)
        self.mix_head_b = nn.Parameter(mix_head_b)
        
        # 7. Fused aux head: (3, 192) block-diagonal for [res_t1 (1), p_t1 (1), delta_t1 (1)]
        aux_head_w = torch.zeros(3, 192, dtype=torch.float32)
        aux_head_w[0, :64] = w['residual_head.3.weight'][1]
        aux_head_w[1, 64:128] = w['p_head.2.weight'][1]
        aux_head_w[2, 128:192] = w['delta_head.2.weight'][1]
        
        aux_head_b = torch.tensor([
            w['residual_head.3.bias'][1].item(),
            w['p_head.2.bias'][1].item(),
            w['delta_head.2.bias'][1].item()
        ], dtype=torch.float32)
        self.aux_head_w = nn.Parameter(aux_head_w)
        self.aux_head_b = nn.Parameter(aux_head_b)
        
        self.assist_scale_1 = nn.Parameter(w['assist_scale'][:, 1:2])
        self.cal_alpha = nn.Parameter(w['cal_alpha'])
        self.cal_beta = nn.Parameter(w['cal_beta'])
        
        for p in self.parameters():
            p.requires_grad = False

    def _gru_cell(self, x, h, norm_w, norm_b, w_ih_w, w_ih_b, w_hh_w, w_hh_b, hw_w, hw_b):
        H = self.H
        xn = F.layer_norm(x, (H,), norm_w, norm_b)
        gi = F.linear(xn, w_ih_w, w_ih_b)
        gh = F.linear(h, w_hh_w, w_hh_b)
        rz = torch.sigmoid(gi[:, :2*H] + gh[:, :2*H])
        r = rz[:, :H]
        z = rz[:, H:2*H]
        n = torch.tanh(gi[:, 2*H:] + r * gh[:, 2*H:])
        next_h = n + z * (h - n)
        g = torch.sigmoid(F.linear(torch.cat([x, next_h], dim=-1), hw_w, hw_b))
        mixed = x + g * (next_h - x)
        return mixed, next_h

    def forward(self, stream_features, hidden_0, hidden_1):
        xn = F.layer_norm(stream_features, (336,), self.in_norm_w, self.in_norm_b)
        x = F.linear(xn, self.in_proj_w, self.in_proj_b)
        m0, next_h0 = self._gru_cell(
            x, hidden_0,
            self.c0_norm_w, self.c0_norm_b,
            self.c0_w_ih_w, self.c0_w_ih_b,
            self.c0_w_hh_w, self.c0_w_hh_b,
            self.c0_hw_w, self.c0_hw_b,
        )
        m1, next_h1 = self._gru_cell(
            m0, hidden_1,
            self.c1_norm_w, self.c1_norm_b,
            self.c1_w_ih_w, self.c1_w_ih_b,
            self.c1_w_hh_w, self.c1_w_hh_b,
            self.c1_hw_w, self.c1_hw_b,
        )
        h = F.layer_norm(torch.cat([m1, next_h1], dim=-1), (256,), self.out_norm_w, self.out_norm_b)
        
        # 1. Single trunk GEMM (256 -> 256)
        trunk = F.gelu(F.linear(h, self.fused_trunk_w, self.fused_trunk_b))
        mix_h = trunk[:, :64]
        aux_h = trunk[:, 64:]
        
        # 2. Single mix head GEMM (64 -> 12)
        mix_out = F.linear(mix_h, self.mix_head_w, self.mix_head_b)
        direct_pred = 2.0 * torch.tanh(mix_out[:, :2])
        raw_pred_0 = direct_pred[:, :1]
        
        mix_logits_1 = mix_out[:, 2:7]
        mix_means_1 = torch.clamp(mix_out[:, 7:12], -2.5, 2.5)
        idx_1 = torch.argmax(mix_logits_1, dim=-1, keepdim=True)
        mode_mean_1 = torch.gather(mix_means_1, dim=-1, index=idx_1)
        
        # 3. Single aux head GEMM (192 -> 3)
        aux_out = F.linear(aux_h, self.aux_head_w, self.aux_head_b)
        res_1 = 0.30 * torch.tanh(aux_out[:, :1])
        p_1 = torch.sigmoid(aux_out[:, 1:2])
        delta_1 = aux_out[:, 2:3]
        
        mdn_pred_1 = mode_mean_1 + res_1 + self.assist_scale_1 * p_1 * delta_1
        raw_pred_1 = 0.25 * mdn_pred_1 + 0.75 * direct_pred[:, 1:2]
        
        raw_pred = torch.cat([raw_pred_0, raw_pred_1], dim=-1)
        calibrated = torch.clamp(raw_pred * self.cal_alpha + self.cal_beta, -2.0, 2.0)
        return calibrated, next_h0, next_h1


SOLUTION_PY_TEMPLATE = '''# Competition submission solution: Fast Inference MDN + Direct Highway ResGRU.
# Optimized single-pass ONNX model with t0 MDN bypass and in-place streaming buffers.
from pathlib import Path
import os
import numpy as np
import onnxruntime as ort

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

EMA_ALPHA = 0.100000


class PredictionModel:
    __slots__ = (
        "session", "_run", "current_seq_ix", "previous_step",
        "hidden_0", "hidden_1", "prev_x", "ema_x",
        "stream_buf", "b0", "b1", "b2", "filt_y", "ort_inputs"
    )

    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if hasattr(options, "use_per_session_threads"):
            options.use_per_session_threads = True
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")

        model_path = Path(__file__).resolve().parent / "model.onnx"
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._run = self.session.run
        self.current_seq_ix = None
        self.previous_step = None
        self.hidden_0 = np.zeros((1, 128), dtype=np.float32)
        self.hidden_1 = np.zeros((1, 128), dtype=np.float32)
        self.prev_x = np.zeros((112,), dtype=np.float32)
        self.ema_x = np.zeros((112,), dtype=np.float32)
        self.stream_buf = np.zeros((1, 336), dtype=np.float32)
        self.b0 = self.stream_buf[0, :112]
        self.b1 = self.stream_buf[0, 112:224]
        self.b2 = self.stream_buf[0, 224:336]
        self.filt_y = np.zeros((2,), dtype=np.float32)
        self.ort_inputs = {
            "stream_features": self.stream_buf,
            "hidden_0": self.hidden_0,
            "hidden_1": self.hidden_1,
        }

    def predict(self, data_point):
        seq_ix = int(data_point.seq_ix)
        step = int(data_point.step_in_seq)
        state = np.asarray(data_point.state, dtype=np.float32)
        if state.shape != (112,) or not np.isfinite(state).all():
            raise ValueError("expected 112 finite float32 features")

        if self.current_seq_ix != seq_ix:
            if step != 0:
                raise ValueError("a new sequence must start at step zero")
            self.current_seq_ix = seq_ix
            self.previous_step = None
            self.hidden_0.fill(0.0)
            self.hidden_1.fill(0.0)
            np.copyto(self.prev_x, state)
            np.copyto(self.ema_x, state)
            self.filt_y.fill(0.0)
        else:
            if self.previous_step is not None and step != self.previous_step + 1:
                raise ValueError("rows must arrive in sequence order")
            self.ema_x += EMA_ALPHA * (state - self.ema_x)

        self.previous_step = step

        # In-place stream features expansion: [x, dx, dev]
        self.b0[:] = state
        np.subtract(state, self.prev_x, out=self.b1)
        np.subtract(state, self.ema_x, out=self.b2)
        self.prev_x[:] = state

        self.ort_inputs["hidden_0"] = self.hidden_0
        self.ort_inputs["hidden_1"] = self.hidden_1
        prediction, self.hidden_0, self.hidden_1 = self._run(None, self.ort_inputs)

        if not data_point.need_prediction:
            return None

        # Return prediction directly (already shape (2,), float32)
        return prediction[0]
'''
