"""
Open-Channel Recurrent-Depth Looped Transformer for MLX (Llama & Qwen3, BF16 & 4-bit Quantized).

Implements the causal open-channel recurrent architecture designed to eliminate
the Step-0 LoRA shortcut and 55x Pre-Norm RMS scale suppression:
1. Frozen Base Model by reference (zero weight duplication; supports both BF16 & QuantizedLinear).
2. WorkspaceEntry (at entry to pass p >= 1):
     s_hat = rms_match(norm_s(s_{p-1}), stop_grad(anchor))
     delta = rms_match(B(A([norm_s(s_{p-1}), norm_a(anchor)])), stop_grad(anchor))
     x_0^{(p)} = anchor + gs_eff * (s_hat - anchor) + tanh(gm) * delta
   with (p_idx, rem_idx) pass conditioning and Partial-Span Anchor Dropout (force_carry mask).
3. Per-layer CrossPassMixer (before each core layer j on pass p >= 1):
     delta = rms_match(B(A(norm(m_{p-1, j}))), stop_grad(x))
     x = x + tanh(delta_kappa(p, r)) * x + tanh(gamma(p, r)) * delta
4. Two-Phase Support:
   - Phase A (Zero-LoRA Scaffold Warmup): lora_enabled=False -> 0 active LoRA params,
     so 100% of any gain over T=1 is guaranteed pure recurrent depth.
   - Phase B (Joint Open-Channel): Core LoRA active ONLY on passes p >= 1 (Pass 0 is
     always bit-exact Stock!), plus partial Coda LoRA with the final N readout layers
     frozen to preserve output/EOS/<think> calibration.
5. LoopCD-Hidden (Hidden-State Contrastive Decoding before Coda):
     h_exit = s_{T-1} + omega * (s_{T-1} - s_ref),  ref in {'prev', 'first'}
6. Built-in Same-Weights 5-Arm Causal Controls:
   - mode='stock'      : T=1 exact frozen Stock base model (0 adapters)
   - mode='control_t1' : 1-Pass Same-LoRA (Core + Coda LoRAs ON, T=1, zero recurrence)
   - mode='anchor_only': T>=2 passes with cross-pass state carry zeroed (gs=0, mixer=0)
   - mode='loop'       : Full Open-Channel recurrence (T=2, 3, 4, optional LoopCD)
"""

from dataclasses import dataclass, asdict
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.utils
from mlx_lm.models.activations import swiglu
from mlx_lm.models.base import create_attention_mask, scaled_dot_product_attention
from mlx_lm.models.cache import KVCache


PROJ_SPECS = [
    ("self_attn", "q_proj"),
    ("self_attn", "k_proj"),
    ("self_attn", "v_proj"),
    ("self_attn", "o_proj"),
    ("mlp", "gate_proj"),
    ("mlp", "up_proj"),
    ("mlp", "down_proj"),
]


def _rms_match(src: mx.array, ref: mx.array, eps: float = 1e-6) -> mx.array:
    """Match per-token RMS norm of `src` to `ref` in FP32."""
    src_rms = mx.sqrt(mx.mean(src * src, axis=-1, keepdims=True) + eps)
    ref_rms = mx.sqrt(mx.mean(ref * ref, axis=-1, keepdims=True) + eps)
    return src * (ref_rms / src_rms)


class LoRAPairFP32(nn.Module):
    """Low-rank delta_W = (x @ A.T) @ B.T stored in FP32 for clean small-step updates."""

    def __init__(self, in_dim: int, out_dim: int, rank: int, seed_offset: int = 0):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = rank
        rng = np.random.default_rng(2026 + seed_offset)
        scale = 1.0 / math.sqrt(in_dim)
        self.a = mx.array(rng.normal(0.0, scale, size=(rank, in_dim)).astype(np.float32))
        self.b = mx.zeros((out_dim, rank), dtype=mx.float32)

    def __call__(self, x: mx.array, gain: Optional[mx.array] = None) -> mx.array:
        xf = x.astype(mx.float32)
        out = (xf @ self.a.T) @ self.b.T
        if gain is not None:
            out = out * gain
        return out.astype(x.dtype)


class BlockLoRA(nn.Module):
    """All 7 linear projections LoRA bundle for a single TransformerBlock (Llama or Qwen3)."""

    def __init__(self, args: Any, rank: int, max_extra_passes: int = 0, seed_base: int = 0):
        super().__init__()
        dim = args.hidden_size
        head_dim = getattr(args, "head_dim", None) or (dim // args.num_attention_heads)
        q_dim = args.num_attention_heads * head_dim
        kv_dim = args.num_key_value_heads * head_dim
        mlp_dim = args.intermediate_size

        self.q_proj = LoRAPairFP32(dim, q_dim, rank, seed_base + 1)
        self.k_proj = LoRAPairFP32(dim, kv_dim, rank, seed_base + 2)
        self.v_proj = LoRAPairFP32(dim, kv_dim, rank, seed_base + 3)
        self.o_proj = LoRAPairFP32(q_dim, dim, rank, seed_base + 4)
        self.gate_proj = LoRAPairFP32(dim, mlp_dim, rank, seed_base + 5)
        self.up_proj = LoRAPairFP32(dim, mlp_dim, rank, seed_base + 6)
        self.down_proj = LoRAPairFP32(mlp_dim, dim, rank, seed_base + 7)

        self.has_pass_scale = max_extra_passes > 0
        if self.has_pass_scale:
            self.pass_scale = mx.zeros((max_extra_passes,), dtype=mx.float32)
            self.rem_scale = mx.zeros((max_extra_passes,), dtype=mx.float32)

    def get_gain(self, p_idx: Optional[int], rem_idx: Optional[int]) -> Optional[mx.array]:
        if not self.has_pass_scale or p_idx is None or rem_idx is None:
            return None
        cap = int(self.pass_scale.shape[0]) - 1
        pi = max(0, min(int(p_idx), cap))
        ri = max(0, min(int(rem_idx), cap))
        return 1.0 + mx.tanh(self.pass_scale[pi] + self.rem_scale[ri])


class WorkspaceEntry(nn.Module):
    """
    Zero-init full-width anchor-grounded Open-Channel recurrent entry gate for pass p >= 1.

        s_hat = rms_match(norm_s(s_{p-1}), stop_grad(anchor))
        delta = rms_match(B(A([norm_s(s_{p-1}), norm_a(anchor)])), stop_grad(anchor))
        x_0^{(p)} = anchor + gs_eff * (s_hat - anchor) + tanh(gm) * delta

    At initialization: g_state = 0, g_mix = 0 -> x_0^{(p)} == anchor bit-exactly,
    while (s_hat - anchor) is full-rank and RMS-matched so dL/dg_state != 0 at step 0.
    """

    def __init__(
        self,
        hidden: int,
        rank: int = 128,
        max_extra_passes: int = 3,
        delta_rms_match: bool = True,
        tie_scalar_gate: bool = False,
        seed: int = 42,
    ):
        super().__init__()
        self.hidden = hidden
        self.delta_rms_match = bool(delta_rms_match)
        self.tie_scalar_gate = bool(tie_scalar_gate)
        self.norm_s = nn.RMSNorm(hidden)
        self.norm_a = nn.RMSNorm(hidden)

        eff_rank = min(rank, hidden)
        rng = np.random.default_rng(seed)
        a_scale = 1.0 / math.sqrt(hidden * 2)
        b_scale = (1.0 / math.sqrt(eff_rank)) if self.delta_rms_match else 1e-3
        self.entry_a = mx.array(rng.normal(0.0, a_scale, size=(eff_rank, hidden * 2)).astype(np.float32))
        self.entry_b = mx.array(rng.normal(0.0, b_scale, size=(hidden, eff_rank)).astype(np.float32))

        g_shape = (1,) if self.tie_scalar_gate else (hidden,)
        self.g_state_base = mx.zeros(g_shape, dtype=mx.float32)
        self.g_mix_base = mx.zeros(g_shape, dtype=mx.float32)
        self.has_pass_gates = max_extra_passes > 0
        if self.has_pass_gates:
            self.g_state_pass = mx.zeros((max_extra_passes,) + g_shape, dtype=mx.float32)
            self.g_state_rem = mx.zeros((max_extra_passes,) + g_shape, dtype=mx.float32)
            self.g_mix_pass = mx.zeros((max_extra_passes,) + g_shape, dtype=mx.float32)
            self.g_mix_rem = mx.zeros((max_extra_passes,) + g_shape, dtype=mx.float32)

    def _effective_gates(self, p_idx: Optional[int], rem_idx: Optional[int]) -> Tuple[mx.array, mx.array]:
        gs = self.g_state_base
        gm = self.g_mix_base
        if self.has_pass_gates and p_idx is not None and rem_idx is not None:
            cap = int(self.g_state_pass.shape[0]) - 1
            pi = max(0, min(int(p_idx), cap))
            ri = max(0, min(int(rem_idx), cap))
            gs = gs + self.g_state_pass[pi] + self.g_state_rem[ri]
            gm = gm + self.g_mix_pass[pi] + self.g_mix_rem[ri]
        return gs, gm

    def __call__(
        self,
        anchor: mx.array,
        s_prev: mx.array,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        carry_mask: Optional[mx.array] = None,
        anchor_only: bool = False,
    ) -> mx.array:
        if anchor_only:
            return anchor

        af = anchor.astype(mx.float32)
        sf = s_prev.astype(mx.float32)
        ns = self.norm_s(sf)
        na = self.norm_a(af)
        ref_af = mx.stop_gradient(af) if self.delta_rms_match else af
        s_hat = _rms_match(ns, ref_af)

        cat = mx.concatenate([ns, na], axis=-1)
        delta = (cat @ self.entry_a.T) @ self.entry_b.T

        gs, gm = self._effective_gates(p_idx, rem_idx)
        gs_eff = mx.tanh(gs)
        if carry_mask is not None:
            # carry_mask: [B, L, 1] float32 in {0.0, 1.0}; where 1.0 force full state carry
            gs_eff = carry_mask + (1.0 - carry_mask) * gs_eff

        if self.delta_rms_match:
            delta_scaled = _rms_match(delta, ref_af)
            out = af + gs_eff * (s_hat - af) + mx.tanh(gm) * delta_scaled
        else:
            out = af + gs_eff * (s_hat - af) + gm * delta
        return out.astype(anchor.dtype)

    def gate_stats(self, T: int = 3) -> Dict[str, float]:
        stats = {}
        for p in range(1, T):
            p_idx = p - 1
            rem_idx = T - 1 - p
            gs, gm = self._effective_gates(p_idx, rem_idx)
            tgs = mx.abs(mx.tanh(gs))
            tgm = mx.abs(mx.tanh(gm)) if self.delta_rms_match else mx.abs(gm)
            stats[f"gs_p{p}_mean"] = float(mx.mean(tgs).item())
            stats[f"gs_p{p}_max"] = float(mx.max(tgs).item())
            stats[f"gm_p{p}_mean"] = float(mx.mean(tgm).item())
        return stats


class CrossPassMixer(nn.Module):
    """
    Zero-init FP32 low-rank cross-pass message from layer j's hidden state in pass p-1.

        delta_scaled = rms_match(B(A(norm(m_prev))), stop_grad(x))
        out = x + tanh(delta_kappa(p, r)) * x + tanh(gamma(p, r)) * delta_scaled
    """

    def __init__(
        self,
        hidden: int,
        rank: int = 64,
        max_extra_passes: int = 3,
        delta_rms_match: bool = True,
        seed: int = 100,
    ):
        super().__init__()
        self.delta_rms_match = bool(delta_rms_match)
        self.norm = nn.RMSNorm(hidden)
        eff_rank = min(rank, hidden)
        rng = np.random.default_rng(seed)
        a_scale = 1.0 / math.sqrt(hidden)
        b_scale = (1.0 / math.sqrt(eff_rank)) if self.delta_rms_match else 1e-3
        self.mix_a = mx.array(rng.normal(0.0, a_scale, size=(eff_rank, hidden)).astype(np.float32))
        self.mix_b = mx.array(rng.normal(0.0, b_scale, size=(hidden, eff_rank)).astype(np.float32))

        self.gamma = mx.zeros((hidden,), dtype=mx.float32)
        self.delta_kappa = mx.zeros((hidden,), dtype=mx.float32)
        self.has_pass_gates = max_extra_passes > 0
        if self.has_pass_gates:
            self.gamma_pass = mx.zeros((max_extra_passes, hidden), dtype=mx.float32)
            self.gamma_rem = mx.zeros((max_extra_passes, hidden), dtype=mx.float32)
            self.dkappa_pass = mx.zeros((max_extra_passes, hidden), dtype=mx.float32)
            self.dkappa_rem = mx.zeros((max_extra_passes, hidden), dtype=mx.float32)

    def _effective_gates(self, p_idx: Optional[int], rem_idx: Optional[int]) -> Tuple[mx.array, mx.array]:
        g = self.gamma
        dk = self.delta_kappa
        if self.has_pass_gates and p_idx is not None and rem_idx is not None:
            cap = int(self.gamma_pass.shape[0]) - 1
            pi = max(0, min(int(p_idx), cap))
            ri = max(0, min(int(rem_idx), cap))
            g = g + self.gamma_pass[pi] + self.gamma_rem[ri]
            dk = dk + self.dkappa_pass[pi] + self.dkappa_rem[ri]
        return g, dk

    def __call__(
        self,
        x: mx.array,
        m_prev: mx.array,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        anchor_only: bool = False,
    ) -> mx.array:
        if anchor_only:
            return x
        u = self.norm(m_prev.astype(mx.float32))
        delta = (u @ self.mix_a.T) @ self.mix_b.T
        xf = x.astype(mx.float32)
        g, dk = self._effective_gates(p_idx, rem_idx)
        if self.delta_rms_match:
            delta_scaled = _rms_match(delta, mx.stop_gradient(xf))
            out = xf + mx.tanh(dk) * xf + mx.tanh(g) * delta_scaled
        else:
            out = xf + dk * xf + g * delta
        return out.astype(x.dtype)


def apply_block_universal(
    block: nn.Module,
    x: mx.array,
    mask: Optional[mx.array] = None,
    cache: Optional[Any] = None,
    lora: Optional[BlockLoRA] = None,
    p_idx: Optional[int] = None,
    rem_idx: Optional[int] = None,
) -> mx.array:
    """
    Execute a Llama or Qwen3 TransformerBlock (BF16 or 4-bit QuantizedLinear) with optional BlockLoRA.
    Matches mlx_lm's native block bit-for-bit when lora is None.
    """
    if lora is None:
        return block(x, mask=mask, cache=cache)

    gain = lora.get_gain(p_idx, rem_idx)
    h_norm = block.input_layernorm(x)
    attn = block.self_attn
    B, L, _ = h_norm.shape

    q = attn.q_proj(h_norm) + lora.q_proj(h_norm, gain=gain)
    k = attn.k_proj(h_norm) + lora.k_proj(h_norm, gain=gain)
    v = attn.v_proj(h_norm) + lora.v_proj(h_norm, gain=gain)

    if hasattr(attn, "q_norm") and attn.q_norm is not None:
        # Qwen3 style per-head QK RMSNorm
        q = attn.q_norm(q.reshape(B, L, attn.n_heads, -1)).transpose(0, 2, 1, 3)
        k = attn.k_norm(k.reshape(B, L, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3)
    else:
        # Llama / Kanana / HyperCLOVAX style
        q = q.reshape(B, L, attn.n_heads, -1).transpose(0, 2, 1, 3)
        k = k.reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
    v = v.reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)

    if cache is not None:
        q = attn.rope(q, offset=cache.offset)
        k = attn.rope(k, offset=cache.offset)
        k, v = cache.update_and_fetch(k, v)
    else:
        q = attn.rope(q)
        k = attn.rope(k)

    out = scaled_dot_product_attention(q, k, v, cache=cache, scale=attn.scale, mask=mask)
    out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
    attn_out = attn.o_proj(out) + lora.o_proj(out, gain=gain)
    h = x + attn_out

    h_post = block.post_attention_layernorm(h)
    mlp = block.mlp
    g = mlp.gate_proj(h_post) + lora.gate_proj(h_post, gain=gain)
    u = mlp.up_proj(h_post) + lora.up_proj(h_post, gain=gain)
    act = swiglu(g, u)
    mlp_out = mlp.down_proj(act) + lora.down_proj(act, gain=gain)
    return h + mlp_out


@dataclass
class OpenChannelConfig:
    model_id: str
    core_start: int
    core_end: int                  # exclusive: core layers are [core_start .. core_end-1]
    n_coda_lora_layers: int = 0    # adapt first n_coda_lora_layers of coda, freeze remaining readout layers!
    entry_rank: int = 128
    mixer_rank: int = 64
    use_mixers: bool = True
    lora_rank: int = 16
    use_lora: bool = False         # False in Phase A (0-LoRA), True in Phase B!
    max_extra_passes: int = 3      # supports up to T = 1 + max_extra_passes (e.g. T=4)
    delta_rms_match: bool = True
    tie_scalar_gate: bool = False
    default_loops: int = 2
    loopcd_omega: float = 0.0
    loopcd_ref: str = "prev"       # 'prev' (s_{T-1} - s_{T-2}) or 'first' (s_{T-1} - s_0)


class OpenChannelLoopedModel(nn.Module):
    """
    Wraps any frozen mlx_lm Llama or Qwen3 model with Open-Channel recurrent depth.
    Zero base weight duplication; Pass 0 (T=1) is mathematically bit-exact Stock.
    """

    def __init__(self, base_model: nn.Module, cfg: OpenChannelConfig):
        super().__init__()
        self.base = base_model
        self.cfg = cfg
        self.args = base_model.args
        self.n_layers = len(base_model.layers)
        self.core_start = cfg.core_start
        self.core_end = cfg.core_end
        self.n_core = cfg.core_end - cfg.core_start
        self.n_coda = self.n_layers - cfg.core_end
        self.n_coda_lora = min(cfg.n_coda_lora_layers, self.n_coda)

        hidden = self.args.hidden_size
        self.workspace_entry = WorkspaceEntry(
            hidden=hidden,
            rank=cfg.entry_rank,
            max_extra_passes=cfg.max_extra_passes,
            delta_rms_match=cfg.delta_rms_match,
            tie_scalar_gate=cfg.tie_scalar_gate,
            seed=42,
        )

        if cfg.use_mixers:
            self.mixers = [
                CrossPassMixer(
                    hidden=hidden,
                    rank=cfg.mixer_rank,
                    max_extra_passes=cfg.max_extra_passes,
                    delta_rms_match=cfg.delta_rms_match,
                    seed=100 + j * 17,
                )
                for j in range(self.n_core)
            ]
        else:
            self.mixers = []

        if cfg.lora_rank > 0:
            self.core_loras = [
                BlockLoRA(
                    self.args,
                    rank=cfg.lora_rank,
                    max_extra_passes=cfg.max_extra_passes,
                    seed_base=1000 + j * 20,
                )
                for j in range(self.n_core)
            ]
            self.coda_loras = [
                BlockLoRA(
                    self.args,
                    rank=cfg.lora_rank,
                    max_extra_passes=0,
                    seed_base=5000 + j * 20,
                )
                for j in range(self.n_coda_lora)
            ]
        else:
            self.core_loras = []
            self.coda_loras = []

        # Runtime switches for eval/ablation
        self.eval_mode: str = "loop"  # 'stock', 'control_t1', 'anchor_only', 'loop'
        self.eval_loopcd_omega: float = cfg.loopcd_omega
        self.eval_loopcd_ref: str = cfg.loopcd_ref

    def _embed(self, inputs: mx.array) -> mx.array:
        return self.base.model.embed_tokens(inputs)

    def _project_logits(self, h: mx.array) -> mx.array:
        out = self.base.model.norm(h)
        if getattr(self.args, "tie_word_embeddings", False):
            return self.base.model.embed_tokens.as_linear(out)
        return self.base.lm_head(out)

    def _run_coda(
        self,
        h: mx.array,
        mask: Optional[mx.array],
        caches: Optional[List[Any]],
        use_coda_lora: bool,
    ) -> mx.array:
        for j in range(self.n_coda):
            layer_idx = self.core_end + j
            c = caches[j] if caches is not None else None
            lora = (self.coda_loras[j] if (use_coda_lora and j < len(self.coda_loras)) else None)
            h = apply_block_universal(self.base.layers[layer_idx], h, mask=mask, cache=c, lora=lora)
        return self._project_logits(h)

    def compute_frozen_prefix(self, inputs: mx.array) -> Tuple[mx.array, mx.array, List[mx.array], mx.array, Optional[mx.array]]:
        """
        Compute detached frozen Prelude anchor, Pass 0 output s_0, Pass 0 per-layer states m_0,
        and free T=1 Stock teacher logits z_1 = FrozenCoda(s_0).
        Used in training so autograd NEVER differentiates through Prelude, Pass 0, or Teacher!
        """
        h = self._embed(inputs)
        mask = create_attention_mask(h, None)
        for i in range(self.core_start):
            h = self.base.layers[i](h, mask=mask, cache=None)
        anchor = mx.stop_gradient(h)

        # Pass 0 (strictly frozen stock core)
        s = anchor
        m0_states: List[mx.array] = []
        for j in range(self.n_core):
            m0_states.append(mx.stop_gradient(s))
            s = self.base.layers[self.core_start + j](s, mask=mask, cache=None)
        s0 = mx.stop_gradient(s)

        # Free T=1 Stock Teacher logits
        z1 = mx.stop_gradient(self._run_coda(s0, mask=mask, caches=None, use_coda_lora=False))
        return anchor, s0, m0_states, z1, mask

    def forward_train_passes(
        self,
        anchor: mx.array,
        s0: mx.array,
        m0_states: List[mx.array],
        mask: Optional[mx.array],
        num_loops: int = 3,
        need_prev_logits: bool = False,
        carry_mask: Optional[mx.array] = None,
        lora_active: Optional[bool] = None,
    ) -> Tuple[mx.array, Optional[mx.array]]:
        """
        Differentiable training forward starting from detached (anchor, s0, m0_states)
        at an exact target depth `num_loops` (so (p_idx, rem_idx) matches inference 100%!).
        Returns (final_logits, prev_logits_or_None) where prev_logits is computed at pass
        num_loops-1 with stop_gradient when need_prev_logits=True (for Dual Progressive Margin).
        """
        use_lora = self.cfg.use_lora if lora_active is None else lora_active
        use_lora = bool(use_lora and len(self.core_loras) > 0)

        s_prev = s0
        m_prev = m0_states
        prev_logits: Optional[mx.array] = None

        for p in range(1, num_loops):
            p_idx = p - 1
            rem_idx = num_loops - 1 - p
            x = self.workspace_entry(
                anchor, s_prev, p_idx=p_idx, rem_idx=rem_idx, carry_mask=carry_mask, anchor_only=False
            )
            m_curr: List[mx.array] = []
            for j in range(self.n_core):
                if len(self.mixers) > 0:
                    x = self.mixers[j](x, m_prev[j], p_idx=p_idx, rem_idx=rem_idx, anchor_only=False)
                m_curr.append(x)
                lora = self.core_loras[j] if use_lora else None
                x = apply_block_universal(
                    self.base.layers[self.core_start + j],
                    x,
                    mask=mask,
                    cache=None,
                    lora=lora,
                    p_idx=p_idx,
                    rem_idx=rem_idx,
                )
            s_prev = x
            m_prev = m_curr
            if need_prev_logits and p == num_loops - 2:
                prev_logits = mx.stop_gradient(
                    self._run_coda(mx.stop_gradient(s_prev), mask=mask, caches=None, use_coda_lora=use_lora)
                )

        final_logits = self._run_coda(s_prev, mask=mask, caches=None, use_coda_lora=use_lora)
        return final_logits, prev_logits

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[List[Any]] = None,
        num_loops: Optional[int] = None,
        mode: Optional[str] = None,
        loopcd_omega: Optional[float] = None,
        loopcd_ref: Optional[str] = None,
    ) -> mx.array:
        """
        Unified inference forward supporting KV cache, all 5 causal control arms, and LoopCD-Hidden.
        Cache slot layout:
          [0 .. core_start-1]                         : Prelude KV caches
          [core_start + p*n_core .. + (p+1)*n_core-1] : Core pass p KV caches (p = 0 .. T-1)
          [core_start + T*n_core .. end]              : Coda KV caches
        """
        m = mode if mode is not None else self.eval_mode
        T = num_loops if num_loops is not None else self.cfg.default_loops
        if m in ("stock", "control_t1"):
            T = 1
        omega = self.eval_loopcd_omega if loopcd_omega is None else loopcd_omega
        cd_ref = self.eval_loopcd_ref if loopcd_ref is None else loopcd_ref
        anchor_only = (m == "anchor_only")
        use_lora = bool(self.cfg.use_lora and len(self.core_loras) > 0 and m != "stock")

        total_slots = self.core_start + T * self.n_core + self.n_coda
        if cache is None:
            cache = [None] * total_slots

        h = self._embed(inputs)
        mask = create_attention_mask(h, cache[0])

        # 1. Frozen Prelude
        for i in range(self.core_start):
            h = self.base.layers[i](h, mask=mask, cache=cache[i])
        anchor = h

        # 2. Pass 0 (bit-exact stock unless mode == 'control_t1')
        s = anchor
        m_prev: List[mx.array] = []
        p0_lora_on = bool(m == "control_t1" and use_lora)
        slot = self.core_start
        for j in range(self.n_core):
            m_prev.append(s)
            lora = self.core_loras[j] if p0_lora_on else None
            s = apply_block_universal(
                self.base.layers[self.core_start + j],
                s,
                mask=mask,
                cache=cache[slot + j],
                lora=lora,
                p_idx=0 if p0_lora_on else None,
                rem_idx=0 if p0_lora_on else None,
            )
        slot += self.n_core
        pass_outputs: List[mx.array] = [s]

        # 3. Extra recurrent passes p = 1 .. T-1
        for p in range(1, T):
            p_idx = p - 1
            rem_idx = T - 1 - p
            x = self.workspace_entry(
                anchor, pass_outputs[-1], p_idx=p_idx, rem_idx=rem_idx, anchor_only=anchor_only
            )
            m_curr: List[mx.array] = []
            for j in range(self.n_core):
                if len(self.mixers) > 0:
                    x = self.mixers[j](x, m_prev[j], p_idx=p_idx, rem_idx=rem_idx, anchor_only=anchor_only)
                m_curr.append(x)
                lora = self.core_loras[j] if use_lora else None
                x = apply_block_universal(
                    self.base.layers[self.core_start + j],
                    x,
                    mask=mask,
                    cache=cache[slot + j],
                    lora=lora,
                    p_idx=p_idx,
                    rem_idx=rem_idx,
                )
            slot += self.n_core
            m_prev = m_curr
            pass_outputs.append(x)

        # 4. Optional LoopCD-Hidden contrastive step before Coda
        h_exit = pass_outputs[-1]
        if m == "loop" and T >= 2 and abs(omega) > 1e-9:
            ref_h = pass_outputs[-2] if cd_ref == "prev" else pass_outputs[0]
            h_exit = (h_exit.astype(mx.float32) + float(omega) * (h_exit.astype(mx.float32) - ref_h.astype(mx.float32))).astype(h_exit.dtype)

        # 5. Coda (Coda LoRA active iff (T > 1 or control_t1) and use_lora)
        use_coda_lora = bool(use_lora and (T > 1 or m == "control_t1"))
        coda_caches = cache[slot: slot + self.n_coda]
        return self._run_coda(h_exit, mask=mask, caches=coda_caches, use_coda_lora=use_coda_lora)

    def make_cache(self, num_loops: Optional[int] = None, mode: Optional[str] = None) -> List[KVCache]:
        m = mode if mode is not None else self.eval_mode
        T = 1 if m in ("stock", "control_t1") else (num_loops if num_loops is not None else self.cfg.default_loops)
        total = self.core_start + T * self.n_core + self.n_coda
        return [KVCache() for _ in range(total)]

    def configure_trainable(self, phase: str = "A") -> Dict[str, int]:
        """
        Freeze 100% of base model and configure trainable Open-Channel adapter modules.
        - phase='A' (0-LoRA Scaffold Warmup): ONLY WorkspaceEntry + CrossPassMixers trainable!
        - phase='B' (Joint Open-Channel): WorkspaceEntry + CrossPassMixers + Core/Coda LoRAs trainable!
        """
        self.freeze()
        self.workspace_entry.unfreeze()
        for mxr in self.mixers:
            mxr.unfreeze()
        if phase.upper() == "B":
            self.cfg.use_lora = True
            for lr in self.core_loras:
                lr.unfreeze()
            for lr in self.coda_loras:
                lr.unfreeze()
        else:
            self.cfg.use_lora = False

        flat = mlx.utils.tree_flatten(self.trainable_parameters())
        n_entry = sum(v.size for k, v in flat if k.startswith("workspace_entry"))
        n_mixers = sum(v.size for k, v in flat if k.startswith("mixers"))
        n_loras = sum(v.size for k, v in flat if "loras" in k)
        return {
            "total_trainable": int(n_entry + n_mixers + n_loras),
            "entry": int(n_entry),
            "mixers": int(n_mixers),
            "loras": int(n_loras),
        }

    def gate_diagnostics(self, T: int = 3) -> Dict[str, float]:
        d = self.workspace_entry.gate_stats(T=T)
        if len(self.mixers) > 0:
            gammas = []
            dkappas = []
            for p in range(1, T):
                p_idx = p - 1
                rem_idx = T - 1 - p
                for mxr in self.mixers:
                    g, dk = mxr._effective_gates(p_idx, rem_idx)
                    gammas.append(float(mx.mean(mx.abs(mx.tanh(g))).item()))
                    dkappas.append(float(mx.mean(mx.abs(mx.tanh(dk))).item()))
            d["mixer_gamma_mean"] = float(np.mean(gammas))
            d["mixer_gamma_max"] = float(np.max(gammas))
            d["mixer_dkappa_mean"] = float(np.mean(dkappas))
        return d

    def save_adapter(self, out_dir: str, meta: Optional[Dict[str, Any]] = None):
        """Save ONLY the tiny Open-Channel adapter weights (base model stays untouched!)."""
        os.makedirs(out_dir, exist_ok=True)
        flat = mlx.utils.tree_flatten(self.parameters())
        adapter_weights = {k: v for k, v in flat if not k.startswith("base.")}
        mx.save_safetensors(os.path.join(out_dir, "adapter.safetensors"), adapter_weights)
        payload = {"cfg": asdict(self.cfg)}
        if meta is not None:
            payload["meta"] = meta
        with open(os.path.join(out_dir, "adapter_config.json"), "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    @classmethod
    def load_adapter(cls, base_model: nn.Module, adapter_dir: str) -> "OpenChannelLoopedModel":
        with open(os.path.join(adapter_dir, "adapter_config.json"), "r", encoding="utf-8") as f:
            payload = json.load(f)
        cfg = OpenChannelConfig(**payload["cfg"])
        model = cls(base_model, cfg)
        weights = mx.load(os.path.join(adapter_dir, "adapter.safetensors"))
        model.load_weights(list(weights.items()), strict=False)
        mx.eval(model.parameters())
        return model


class MultiGroupAdamW:
    """
    Clean FP32 decoupled AdamW with separate learning-rate multipliers, weight decay,
    and per-group gradient norm clipping for:
      - 'gates' : g_state*, g_mix*, gamma*, delta_kappa*, pass_scale*, rem_scale* (high LR, wd=0.0!)
      - 'entry' : entry_a/b, mix_a/b, norm_s/a/norm (base LR, wd=0.01)
      - 'lora'  : core_loras / coda_loras a/b (lower lora_lr, wd=0.01)
    Solves the Adam zero-init gate step-size ceiling (sum_t lr_t).
    """

    def __init__(
        self,
        base_lr: float = 2e-4,
        gate_lr_mult: float = 25.0,
        lora_lr: float = 3e-5,
        weight_decay: float = 0.01,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        clip_norm: float = 1.0,
    ):
        self.base_lr = base_lr
        self.gate_lr_mult = gate_lr_mult
        self.lora_lr = lora_lr
        self.weight_decay = weight_decay
        self.b1, self.b2 = betas
        self.eps = eps
        self.clip_norm = clip_norm
        self.step_count = 0
        self.m: Dict[str, mx.array] = {}
        self.v: Dict[str, mx.array] = {}

    @staticmethod
    def classify_key(k: str) -> str:
        leaf = k.split(".")[-1]
        if any(tok in leaf for tok in ("g_state", "g_mix", "gamma", "delta_kappa", "dkappa", "pass_scale", "rem_scale")):
            return "gates"
        if "loras" in k:
            return "lora"
        return "entry"

    def step(
        self,
        model: OpenChannelLoopedModel,
        grads_tree: Any,
        lr_scale: float = 1.0,
    ) -> Dict[str, float]:
        self.step_count += 1
        t = self.step_count
        bc1 = 1.0 - (self.b1 ** t)
        bc2 = 1.0 - (self.b2 ** t)

        flat_params = dict(mlx.utils.tree_flatten(model.trainable_parameters()))
        flat_grads = dict(mlx.utils.tree_flatten(grads_tree))

        # Group-wise global L2 gradient clipping
        group_sq: Dict[str, float] = {"gates": 0.0, "entry": 0.0, "lora": 0.0}
        for k, g in flat_grads.items():
            if k not in flat_params:
                continue
            grp = self.classify_key(k)
            group_sq[grp] += float(mx.sum(g.astype(mx.float32) ** 2).item())
        group_norms = {grp: math.sqrt(sq) for grp, sq in group_sq.items()}
        group_clips = {
            grp: (self.clip_norm / max(self.clip_norm, nrm)) if self.clip_norm > 0 else 1.0
            for grp, nrm in group_norms.items()
        }

        updated_pairs = []
        for k, p in flat_params.items():
            if k not in flat_grads:
                continue
            grp = self.classify_key(k)
            g = flat_grads[k].astype(mx.float32) * group_clips[grp]
            pf = p.astype(mx.float32)

            if grp == "gates":
                lr = self.base_lr * self.gate_lr_mult * lr_scale
                wd = 0.0
            elif grp == "lora":
                lr = self.lora_lr * lr_scale
                wd = self.weight_decay
            else:
                lr = self.base_lr * lr_scale
                wd = 0.0 if ("norm" in k) else self.weight_decay

            if k not in self.m:
                self.m[k] = mx.zeros_like(pf)
                self.v[k] = mx.zeros_like(pf)

            m_new = self.b1 * self.m[k] + (1.0 - self.b1) * g
            v_new = self.b2 * self.v[k] + (1.0 - self.b2) * (g * g)
            self.m[k] = m_new
            self.v[k] = v_new

            m_hat = m_new / bc1
            v_hat = v_new / bc2
            if wd > 0.0:
                pf = pf * (1.0 - lr * wd)
            p_new = pf - lr * m_hat / (mx.sqrt(v_hat) + self.eps)
            updated_pairs.append((k, p_new.astype(p.dtype)))

        model.update(mlx.utils.tree_unflatten(updated_pairs))
        mx.eval(model.trainable_parameters(), list(self.m.values()), list(self.v.values()))
        return group_norms


def sparse_topk_kl_div(
    student_logits: mx.array,
    teacher_logits: mx.array,
    valid_mask: mx.array,
    topk: int = 128,
) -> mx.array:
    """
    Fast memory-efficient exact-tail top-K teacher KL divergence:
    Matches top-K teacher logits exactly plus residual tail-mass probability.
    """
    # student_logits, teacher_logits: [B, L, V]
    z_t = teacher_logits.astype(mx.float32)
    z_s = student_logits.astype(mx.float32)

    # Full log-partition in FP32
    lse_t = mx.logsumexp(z_t, axis=-1, keepdims=True)
    lse_s = mx.logsumexp(z_s, axis=-1, keepdims=True)

    # Top-K teacher indices (argpartition is O(V))
    V = z_t.shape[-1]
    k_eff = min(topk, V - 1)
    idx = mx.argpartition(-z_t, kth=k_eff, axis=-1)[..., :k_eff]

    zt_k = mx.take_along_axis(z_t, idx, axis=-1)
    zs_k = mx.take_along_axis(z_s, idx, axis=-1)

    log_pt_k = zt_k - lse_t
    log_ps_k = zs_k - lse_s
    pt_k = mx.exp(log_pt_k)
    ps_k = mx.exp(log_ps_k)

    # Residual tail mass
    pt_tail = mx.clip(1.0 - mx.sum(pt_k, axis=-1), 1e-7, 1.0)
    ps_tail = mx.clip(1.0 - mx.sum(ps_k, axis=-1), 1e-7, 1.0)

    kl_tok = mx.sum(pt_k * (log_pt_k - log_ps_k), axis=-1) + pt_tail * (mx.log(pt_tail) - mx.log(ps_tail))
    kl_tok = mx.maximum(kl_tok, 0.0)
    return mx.sum(kl_tok * valid_mask) / (mx.sum(valid_mask) + 1e-6)
