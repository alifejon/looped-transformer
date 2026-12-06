"""
LoopedLlama: Flexible MLX Looped Transformer Converted from a Standard Llama Model.

Supports three unified paradigms of Standard -> Looped Transformer conversion:
1. Strict Looped Transformer (Weight-Tied Recursive Transformer):
   - Arbitrary schedule mapping virtual depth steps d in [0..D-1] to unique physical layers.
   - E.g. Prelude (P) + Shared Core (C layers x K loops) + Coda (D_c), Full-Cycle, or Block-Repeat.
   - Optional loop-specific RMSNorms (0.009% params) vs strictly shared RMSNorms.
   - Initialization modes: 'average', 'middle', 'first', 'last'.

2. Relaxed Recursive Transformer (Bae et al., ICLR 2025):
   - Shared physical core weights + per-virtual-step depth-wise LoRA adapters (rank r).
   - Exact Truncated-SVD initialization on the weight residual (W_orig - W_shared).

3. Test-Time Compute / Depth-Upscaled Looped Transformer (Prelude-Core-Coda TTC):
   - Run the shared core k = 1, 2, 3, ... times at inference time.
   - Supports naive looping AND Gated Recurrent Refinement with Input Injection:
       h_in = h + beta_t * h_prelude
       h_next = h + alpha_t * (Core(h_in) - h)
     where alpha_t, beta_t are learnable per-channel vectors (initialized near 0 for smooth identity start).
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import copy
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.utils
from mlx_lm.models.llama import ModelArgs, Attention, MLP, TransformerBlock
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


class LoRAPair(nn.Module):
    """Low-rank residual delta_W = B @ A applied as (x @ A.T) @ B.T."""

    def __init__(self, in_dim: int, out_dim: int, rank: int, dtype=mx.bfloat16):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = rank
        self.a = mx.zeros((rank, in_dim), dtype=dtype)
        self.b = mx.zeros((out_dim, rank), dtype=dtype)

    def __call__(self, x: mx.array) -> mx.array:
        return (x @ self.a.T) @ self.b.T


class StepLoRA(nn.Module):
    """Depth-wise LoRA bundle for all 7 linear projections of a single virtual depth step."""

    def __init__(self, args: ModelArgs, rank: int, dtype=mx.bfloat16):
        super().__init__()
        dim = args.hidden_size
        head_dim = args.head_dim or (dim // args.num_attention_heads)
        q_dim = args.num_attention_heads * head_dim
        kv_dim = args.num_key_value_heads * head_dim
        mlp_dim = args.intermediate_size

        self.q_proj = LoRAPair(dim, q_dim, rank, dtype=dtype)
        self.k_proj = LoRAPair(dim, kv_dim, rank, dtype=dtype)
        self.v_proj = LoRAPair(dim, kv_dim, rank, dtype=dtype)
        self.o_proj = LoRAPair(q_dim, dim, rank, dtype=dtype)
        self.gate_proj = LoRAPair(dim, mlp_dim, rank, dtype=dtype)
        self.up_proj = LoRAPair(dim, mlp_dim, rank, dtype=dtype)
        self.down_proj = LoRAPair(mlp_dim, dim, rank, dtype=dtype)


class StepNorms(nn.Module):
    """Depth-specific RMSNorm pair for a single virtual depth step."""

    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(hidden_size, eps=eps)
        self.post_attention_layernorm = nn.RMSNorm(hidden_size, eps=eps)


class LoopGate(nn.Module):
    """Channel-wise selective residual gate & input-injection gate for extra TTC loops."""

    def __init__(self, hidden_size: int, init_alpha: float = 0.05, init_beta: float = 0.0):
        super().__init__()
        raw_a = float(np.arctanh(np.clip(init_alpha, -0.99, 0.99)))
        raw_b = float(np.arctanh(np.clip(init_beta, -0.99, 0.99)))
        self.alpha_raw = mx.full((hidden_size,), raw_a, dtype=mx.float32)
        self.beta_raw = mx.full((hidden_size,), raw_b, dtype=mx.float32)

    def alpha(self, dtype, h: Optional[mx.array] = None) -> mx.array:
        return mx.tanh(self.alpha_raw).astype(dtype)

    def beta(self, dtype, h: Optional[mx.array] = None) -> mx.array:
        return mx.tanh(self.beta_raw).astype(dtype)


class SelectiveLoopGate(nn.Module):
    """
    Token-Adaptive Selective Residual Gate for Gated-TTC v2:
      alpha(h) = tanh(W2(SiLU(W1(RMSNorm(h)))) + alpha_raw)
      beta     = tanh(beta_raw)
    Initialized at exact zero (W2=0, alpha_raw=0, beta_raw=0) so k=1,2,3 all start
    at 100% mathematical identity to the pretrained base model, then selectively
    activate recurrent refinement on tokens where extra depth helps.
    """

    def __init__(self, hidden_size: int, bottleneck: int = 64, init_alpha: float = 0.0, init_beta: float = 0.0, eps: float = 1e-5):
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size, eps=eps)
        self.w1 = nn.Linear(hidden_size, bottleneck, bias=False)
        self.w2 = nn.Linear(bottleneck, hidden_size, bias=False)
        # Zero-init w2 so alpha(h) == tanh(alpha_raw) == 0 at step 0 while w1 provides immediate gradient
        self.w2.weight = mx.zeros_like(self.w2.weight)
        raw_a = float(np.arctanh(np.clip(init_alpha, -0.99, 0.99)))
        raw_b = float(np.arctanh(np.clip(init_beta, -0.99, 0.99)))
        self.alpha_raw = mx.full((hidden_size,), raw_a, dtype=mx.float32)
        self.beta_raw = mx.full((hidden_size,), raw_b, dtype=mx.float32)

    def alpha(self, dtype, h: Optional[mx.array] = None) -> mx.array:
        if h is None:
            return mx.tanh(self.alpha_raw).astype(dtype)
        z = nn.silu(self.w1(self.norm(h)))
        raw = self.w2(z).astype(mx.float32) + self.alpha_raw
        return mx.tanh(raw).astype(dtype)

    def beta(self, dtype, h: Optional[mx.array] = None) -> mx.array:
        return mx.tanh(self.beta_raw).astype(dtype)


def apply_block_with_overrides(
    block: TransformerBlock,
    x: mx.array,
    mask: Optional[mx.array] = None,
    cache: Optional[Any] = None,
    norms: Optional[StepNorms] = None,
    lora: Optional[StepLoRA] = None,
) -> mx.array:
    """Execute a physical TransformerBlock with optional per-step RMSNorms and depth-wise LoRA."""
    in_norm = norms.input_layernorm if norms is not None else block.input_layernorm
    post_norm = norms.post_attention_layernorm if norms is not None else block.post_attention_layernorm

    h_norm = in_norm(x)
    attn = block.self_attn
    B, L, _ = h_norm.shape

    q = attn.q_proj(h_norm)
    k = attn.k_proj(h_norm)
    v = attn.v_proj(h_norm)
    if lora is not None:
        q = q + lora.q_proj(h_norm)
        k = k + lora.k_proj(h_norm)
        v = v + lora.v_proj(h_norm)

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
    attn_out = attn.o_proj(out)
    if lora is not None:
        attn_out = attn_out + lora.o_proj(out)

    h = x + attn_out

    h_post = post_norm(h)
    mlp = block.mlp
    g = mlp.gate_proj(h_post)
    u = mlp.up_proj(h_post)
    if lora is not None:
        g = g + lora.gate_proj(h_post)
        u = u + lora.up_proj(h_post)
    act = swiglu(g, u)
    mlp_out = mlp.down_proj(act)
    if lora is not None:
        mlp_out = mlp_out + lora.down_proj(act)

    return h + mlp_out


@dataclass
class LoopedConfig:
    """Configuration defining how a standard Transformer is converted to a Looped Transformer."""
    name: str
    # Maps each virtual depth step d -> physical unique layer index p in [0 .. num_unique_layers-1]
    schedule: List[int]
    # Prelude / Core / Coda indices (in terms of physical layer indices) for variable-loop inference
    prelude_phys: List[int] = field(default_factory=list)
    core_phys: List[int] = field(default_factory=list)
    coda_phys: List[int] = field(default_factory=list)
    default_loops: int = 2
    separate_norms: bool = True
    lora_rank: int = 0
    # Which virtual steps receive LoRA (by default, only steps mapped to shared physical layers)
    lora_on_shared_only: bool = True
    init_mode: str = "average"  # 'average', 'middle', 'first', 'last'
    # TTC gated extra-loop mode
    ttc_mode: bool = False
    ttc_max_loops: int = 4
    ttc_init_alpha: float = 0.05
    ttc_init_beta: float = 0.0
    ttc_lora_rank: int = 0  # optional lightweight LoRA specifically for extra TTC loops t >= 1
    ttc_selective_gate: bool = False  # token-adaptive selective residual gate (v2)
    ttc_share_lora: bool = False      # share one recurrent LoRA across all extra loops t >= 1 (v2)


def build_pcc_config(
    name: str,
    n_prelude: int,
    n_core: int,
    n_loops: int,
    n_coda: int,
    separate_norms: bool = True,
    lora_rank: int = 0,
    init_mode: str = "average",
) -> LoopedConfig:
    """Build a Prelude-Core-Coda LoopedConfig. Total virtual depth = P + C*K + D."""
    prelude = list(range(n_prelude))
    core = list(range(n_prelude, n_prelude + n_core))
    coda = list(range(n_prelude + n_core, n_prelude + n_core + n_coda))
    schedule = prelude + core * n_loops + coda
    return LoopedConfig(
        name=name,
        schedule=schedule,
        prelude_phys=prelude,
        core_phys=core,
        coda_phys=coda,
        default_loops=n_loops,
        separate_norms=separate_norms,
        lora_rank=lora_rank,
        init_mode=init_mode,
    )


def build_block_repeat_config(
    name: str,
    n_unique: int = 12,
    repeats: int = 2,
    separate_norms: bool = True,
    lora_rank: int = 0,
    init_mode: str = "average",
) -> LoopedConfig:
    """Adjacent block repeat: [0,0, 1,1, ..., 11,11]."""
    schedule = []
    for p in range(n_unique):
        schedule.extend([p] * repeats)
    return LoopedConfig(
        name=name,
        schedule=schedule,
        prelude_phys=[],
        core_phys=list(range(n_unique)),
        coda_phys=[],
        default_loops=repeats,
        separate_norms=separate_norms,
        lora_rank=lora_rank,
        init_mode=init_mode,
    )


class LoopedLlamaModel(nn.Module):
    """Looped Transformer converted from a pretrained standard Llama Model."""

    def __init__(self, args: ModelArgs, loop_cfg: LoopedConfig):
        super().__init__()
        self.args = args
        self.loop_cfg = loop_cfg
        self.schedule = list(loop_cfg.schedule)
        self.num_unique_layers = max(self.schedule) + 1
        self.virtual_depth = len(self.schedule)

        # Count how many virtual steps use each physical layer
        phys_counts = {}
        for p in self.schedule:
            phys_counts[p] = phys_counts.get(p, 0) + 1
        self.shared_phys = {p for p, c in phys_counts.items() if c > 1}

        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [TransformerBlock(args=args, use_sliding=False) for _ in range(self.num_unique_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

        # Per-virtual-step RMSNorms (only ~0.009% of total params!)
        if loop_cfg.separate_norms:
            self.step_norms = [
                StepNorms(args.hidden_size, args.rms_norm_eps) for _ in range(self.virtual_depth)
            ]
        else:
            self.step_norms = []

        # Per-virtual-step Depth-wise LoRA (Relaxed Recursive Transformer)
        self.step_lora_map: Dict[int, int] = {}
        self.step_loras: List[StepLoRA] = []
        if loop_cfg.lora_rank > 0:
            for d, p in enumerate(self.schedule):
                if (not loop_cfg.lora_on_shared_only) or (p in self.shared_phys):
                    self.step_lora_map[d] = len(self.step_loras)
                    self.step_loras.append(StepLoRA(args, loop_cfg.lora_rank, dtype=mx.bfloat16))

        # TTC Gated Recurrent Extra-Loop components (for t >= 1 extra loops in Prelude-Core-Coda)
        if loop_cfg.ttc_mode:
            max_extra = max(1, loop_cfg.ttc_max_loops - 1)
            if loop_cfg.ttc_selective_gate:
                self.ttc_gates = [
                    SelectiveLoopGate(args.hidden_size, bottleneck=64, init_alpha=loop_cfg.ttc_init_alpha, init_beta=loop_cfg.ttc_init_beta, eps=args.rms_norm_eps)
                    for _ in range(max_extra)
                ]
            else:
                self.ttc_gates = [
                    LoopGate(args.hidden_size, loop_cfg.ttc_init_alpha, loop_cfg.ttc_init_beta)
                    for _ in range(max_extra)
                ]
            # Extra loop norms for each extra loop iteration x core layer
            self.ttc_extra_norms = [
                [StepNorms(args.hidden_size, args.rms_norm_eps) for _ in loop_cfg.core_phys]
                for _ in range(max_extra)
            ]
            if loop_cfg.ttc_lora_rank > 0:
                n_lora_slots = 1 if loop_cfg.ttc_share_lora else max_extra
                self.ttc_extra_loras = [
                    [StepLoRA(args, loop_cfg.ttc_lora_rank, dtype=mx.bfloat16) for _ in loop_cfg.core_phys]
                    for _ in range(n_lora_slots)
                ]
            else:
                self.ttc_extra_loras = []
        else:
            self.ttc_gates = []
            self.ttc_extra_norms = []
            self.ttc_extra_loras = []

    def _project_logits(self, h: mx.array) -> mx.array:
        out = self.norm(h)
        if self.args.tie_word_embeddings:
            return self.embed_tokens.as_linear(out)
        return self.lm_head(out)

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[List[Any]] = None,
        num_loops: Optional[int] = None,
    ) -> mx.array:
        if self.loop_cfg.ttc_mode:
            k = num_loops if num_loops is not None else self.loop_cfg.default_loops
            return self.forward_ttc(inputs, num_loops=k, cache=cache)

        if num_loops is not None and num_loops != self.loop_cfg.default_loops and len(self.loop_cfg.core_phys) > 0:
            return self.forward_variable_loops(inputs, num_loops=num_loops, cache=cache)

        h = self.embed_tokens(inputs)
        if cache is None:
            cache = [None] * self.virtual_depth
        mask = create_attention_mask(h, cache[0])

        for d, phys_idx in enumerate(self.schedule):
            norms = self.step_norms[d] if self.loop_cfg.separate_norms else None
            lora = self.step_loras[self.step_lora_map[d]] if d in self.step_lora_map else None
            h = apply_block_with_overrides(
                self.layers[phys_idx], h, mask=mask, cache=cache[d], norms=norms, lora=lora
            )

        return self._project_logits(h)

    def forward_variable_loops(
        self,
        inputs: mx.array,
        num_loops: int,
        cache: Optional[List[Any]] = None,
        return_hidden_stats: bool = False,
    ):
        """Run Prelude -> Core x num_loops -> Coda (for Early-Exit or Extra-Loop evaluation)."""
        cfg = self.loop_cfg
        n_p = len(cfg.prelude_phys)
        n_c = len(cfg.core_phys)
        n_d = len(cfg.coda_phys)
        total_steps = n_p + n_c * num_loops + n_d

        h = self.embed_tokens(inputs)
        if cache is None:
            cache = [None] * total_steps
        mask = create_attention_mask(h, cache[0])

        step = 0
        hidden_norms = []
        # Prelude
        for i, p in enumerate(cfg.prelude_phys):
            norms = self.step_norms[i] if self.loop_cfg.separate_norms else None
            lora = self.step_loras[self.step_lora_map[i]] if i in self.step_lora_map else None
            h = apply_block_with_overrides(self.layers[p], h, mask=mask, cache=cache[step], norms=norms, lora=lora)
            step += 1

        # Core x num_loops
        for loop_idx in range(num_loops):
            # Clamp loop index to available trained norm/lora slot if num_loops > default_loops
            slot_loop = min(loop_idx, cfg.default_loops - 1)
            for j, p in enumerate(cfg.core_phys):
                d_ref = n_p + slot_loop * n_c + j
                norms = self.step_norms[d_ref] if self.loop_cfg.separate_norms else None
                lora = self.step_loras[self.step_lora_map[d_ref]] if d_ref in self.step_lora_map else None
                h = apply_block_with_overrides(self.layers[p], h, mask=mask, cache=cache[step], norms=norms, lora=lora)
                step += 1
            if return_hidden_stats:
                hidden_norms.append(float(mx.mean(mx.sqrt(mx.sum(h.astype(mx.float32) ** 2, axis=-1))).item()))

        # Coda
        coda_start = n_p + cfg.default_loops * n_c
        for j, p in enumerate(cfg.coda_phys):
            d_ref = coda_start + j
            norms = self.step_norms[d_ref] if self.loop_cfg.separate_norms else None
            lora = self.step_loras[self.step_lora_map[d_ref]] if d_ref in self.step_lora_map else None
            h = apply_block_with_overrides(self.layers[p], h, mask=mask, cache=cache[step], norms=norms, lora=lora)
            step += 1

        logits = self._project_logits(h)
        if return_hidden_stats:
            return logits, hidden_norms
        return logits

    def forward_multi_k(self, inputs: mx.array, k_list: List[int]) -> Dict[int, mx.array]:
        """
        Shared-prefix multi-loop forward for Prelude-Core-Coda models:
        Runs Prelude once and Core up to max(k_list), branching into Coda at each k in k_list.
        Avoids redundant recomputation during multi-loop deep supervision training.
        """
        cfg = self.loop_cfg
        n_p = len(cfg.prelude_phys)
        n_c = len(cfg.core_phys)
        coda_start = n_p + cfg.default_loops * n_c
        max_k = max(k_list)
        k_set = set(k_list)

        h = self.embed_tokens(inputs)
        mask = create_attention_mask(h, None)

        for i, p in enumerate(cfg.prelude_phys):
            norms = self.step_norms[i] if cfg.separate_norms else None
            lora = self.step_loras[self.step_lora_map[i]] if i in self.step_lora_map else None
            h = apply_block_with_overrides(self.layers[p], h, mask=mask, cache=None, norms=norms, lora=lora)

        outs: Dict[int, mx.array] = {}
        for loop_idx in range(max_k):
            slot_loop = min(loop_idx, cfg.default_loops - 1)
            for j, p in enumerate(cfg.core_phys):
                d_ref = n_p + slot_loop * n_c + j
                norms = self.step_norms[d_ref] if cfg.separate_norms else None
                lora = self.step_loras[self.step_lora_map[d_ref]] if d_ref in self.step_lora_map else None
                h = apply_block_with_overrides(self.layers[p], h, mask=mask, cache=None, norms=norms, lora=lora)
            k_now = loop_idx + 1
            if k_now in k_set:
                hc = h
                for j, p in enumerate(cfg.coda_phys):
                    d_ref = coda_start + j
                    norms = self.step_norms[d_ref] if cfg.separate_norms else None
                    lora = self.step_loras[self.step_lora_map[d_ref]] if d_ref in self.step_lora_map else None
                    hc = apply_block_with_overrides(self.layers[p], hc, mask=mask, cache=None, norms=norms, lora=lora)
                outs[k_now] = self._project_logits(hc)
        return outs

    def forward_ttc(
        self,
        inputs: mx.array,
        num_loops: int = 2,
        cache: Optional[List[Any]] = None,
        return_all_k: Optional[List[int]] = None,
    ):
        """
        Gated Test-Time Compute (TTC) Looped Forward:
        - k=1: Prelude -> Core (exact pretrained identity!) -> Coda
        - k>=2: Extra gated core passes with input injection before Coda:
            h_in = h + beta_{t} * h_prelude
            h_cand = Core_t(h_in)
            h = h + alpha_{t} * (h_cand - h)
        If return_all_k is specified (e.g., [1, 2, 3]), returns dict {k: logits_k} sharing Prelude & early loops!
        """
        cfg = self.loop_cfg
        max_k = max(return_all_k) if return_all_k is not None else num_loops
        total_steps = len(cfg.prelude_phys) + len(cfg.core_phys) * max_k + len(cfg.coda_phys)
        h = self.embed_tokens(inputs)
        if cache is None:
            cache = [None] * total_steps
        mask = create_attention_mask(h, cache[0])

        step = 0
        # Prelude
        for i, p in enumerate(cfg.prelude_phys):
            norms = self.step_norms[i] if cfg.separate_norms else None
            h = apply_block_with_overrides(self.layers[p], h, mask=mask, cache=cache[step], norms=norms)
            step += 1

        h_prelude = h
        n_p = len(cfg.prelude_phys)
        n_c = len(cfg.core_phys)
        coda_start = n_p + n_c

        def run_coda(h_curr, step_offset):
            hc = h_curr
            for j, p in enumerate(cfg.coda_phys):
                d_ref = coda_start + j
                norms = self.step_norms[d_ref] if cfg.separate_norms else None
                c = cache[step_offset + j] if cache is not None and (step_offset + j) < len(cache) else None
                hc = apply_block_with_overrides(self.layers[p], hc, mask=mask, cache=c, norms=norms)
            return self._project_logits(hc)

        outputs = {}
        for loop_idx in range(max_k):
            if loop_idx == 0:
                # Standard base pass through Core
                for j, p in enumerate(cfg.core_phys):
                    d_ref = n_p + j
                    norms = self.step_norms[d_ref] if cfg.separate_norms else None
                    h = apply_block_with_overrides(self.layers[p], h, mask=mask, cache=cache[step], norms=norms)
                    step += 1
            else:
                # Extra gated refinement pass
                g_idx = min(loop_idx - 1, len(self.ttc_gates) - 1)
                gate = self.ttc_gates[g_idx]
                h_in = h + gate.beta(h.dtype, h) * h_prelude
                h_cand = h_in
                lora_slot = 0 if cfg.ttc_share_lora else g_idx
                for j, p in enumerate(cfg.core_phys):
                    norms = self.ttc_extra_norms[g_idx][j]
                    lora = self.ttc_extra_loras[lora_slot][j] if len(self.ttc_extra_loras) > 0 else None
                    h_cand = apply_block_with_overrides(
                        self.layers[p], h_cand, mask=mask, cache=cache[step], norms=norms, lora=lora
                    )
                    step += 1
                h = h + gate.alpha(h.dtype, h) * (h_cand - h)

            k_now = loop_idx + 1
            if return_all_k is not None and k_now in return_all_k:
                outputs[k_now] = run_coda(h, step)

        if return_all_k is not None:
            return outputs
        return run_coda(h, step)

    def make_cache(self, num_loops: Optional[int] = None):
        if self.loop_cfg.ttc_mode:
            k = num_loops if num_loops is not None else self.loop_cfg.default_loops
            n = len(self.loop_cfg.prelude_phys) + len(self.loop_cfg.core_phys) * k + len(self.loop_cfg.coda_phys)
            return [KVCache() for _ in range(n)]
        if num_loops is not None and num_loops != self.loop_cfg.default_loops and len(self.loop_cfg.core_phys) > 0:
            n = len(self.loop_cfg.prelude_phys) + len(self.loop_cfg.core_phys) * num_loops + len(self.loop_cfg.coda_phys)
            return [KVCache() for _ in range(n)]
        return [KVCache() for _ in range(self.virtual_depth)]

    def count_parameters(self) -> Dict[str, int]:
        flat = mlx.utils.tree_flatten(self.parameters())
        total = sum(v.size for _, v in flat)
        embed = sum(v.size for k, v in flat if "embed_tokens" in k or "lm_head" in k)
        core_layers = sum(v.size for k, v in flat if k.startswith("layers."))
        step_norms = sum(v.size for k, v in flat if "step_norms" in k or "ttc_extra_norms" in k)
        lora = sum(v.size for k, v in flat if "step_loras" in k or "ttc_extra_loras" in k)
        gates = sum(v.size for k, v in flat if "ttc_gates" in k)
        return {
            "total": int(total),
            "embed": int(embed),
            "unique_layers": int(core_layers),
            "step_norms": int(step_norms),
            "lora": int(lora),
            "gates": int(gates),
            "non_embed": int(total - embed),
        }


def convert_standard_to_looped(
    src_model,
    loop_cfg: LoopedConfig,
    svd_init_lora: bool = True,
    align_norms_to_source: bool = False,
    lora_init: Optional[str] = None,
) -> LoopedLlamaModel:
    """
    Convert a pretrained standard Llama model (mlx_lm.models.llama.Model) into a LoopedLlamaModel.
    - align_norms_to_source: if True, initializes per-step RMSNorms from the matched physical source
      layer so channel scaling matches W_p at step 0 while remaining free to diverge during uptraining.
    - lora_init: 'svd' (Truncated SVD of W_orig - W_shared), 'zero' (A~Normal, B=0 for exact base start),
      or None (falls back to 'svd' if svd_init_lora else 'zero').
    """
    args = src_model.args
    n_src = len(src_model.layers)
    assert len(loop_cfg.schedule) == n_src, (
        f"Schedule virtual depth ({len(loop_cfg.schedule)}) must match source layers ({n_src}) "
        f"for 1-to-1 layer mapping."
    )

    looped = LoopedLlamaModel(args, loop_cfg)

    # 1. Copy embeddings & final norm (and lm_head if untied)
    looped.embed_tokens.weight = mx.array(src_model.model.embed_tokens.weight)
    looped.norm.weight = mx.array(src_model.model.norm.weight)
    if not args.tie_word_embeddings:
        looped.lm_head.weight = mx.array(src_model.lm_head.weight)

    # 2. Group source layer indices mapped to each physical unique layer
    phys_to_src: Dict[int, List[int]] = {}
    for d, p in enumerate(loop_cfg.schedule):
        phys_to_src.setdefault(p, []).append(d)

    # 3. Initialize physical unique layers according to init_mode
    for p, src_indices in phys_to_src.items():
        dst_layer = looped.layers[p]
        if loop_cfg.init_mode == "first":
            chosen = [src_indices[0]]
        elif loop_cfg.init_mode == "last":
            chosen = [src_indices[-1]]
        elif loop_cfg.init_mode == "middle":
            chosen = [src_indices[len(src_indices) // 2]]
        elif loop_cfg.init_mode == "average":
            chosen = src_indices
        else:
            raise ValueError(f"Unknown init_mode: {loop_cfg.init_mode}")

        for sub, name in PROJ_SPECS:
            ws = [
                getattr(getattr(src_model.layers[idx], sub), name).weight.astype(mx.float32)
                for idx in chosen
            ]
            w_init = sum(ws) / len(ws)
            getattr(getattr(dst_layer, sub), name).weight = w_init.astype(mx.bfloat16)

        # Also initialize physical layer's own norms (used if separate_norms=False)
        for norm_name in ("input_layernorm", "post_attention_layernorm"):
            ns = [getattr(src_model.layers[idx], norm_name).weight.astype(mx.float32) for idx in chosen]
            getattr(dst_layer, norm_name).weight = (sum(ns) / len(ns)).astype(mx.bfloat16)

    # 4. Initialize per-virtual-step RMSNorms if separate_norms=True
    if loop_cfg.separate_norms:
        for d, p in enumerate(loop_cfg.schedule):
            if align_norms_to_source:
                looped.step_norms[d].input_layernorm.weight = mx.array(
                    looped.layers[p].input_layernorm.weight
                )
                looped.step_norms[d].post_attention_layernorm.weight = mx.array(
                    looped.layers[p].post_attention_layernorm.weight
                )
            else:
                looped.step_norms[d].input_layernorm.weight = mx.array(
                    src_model.layers[d].input_layernorm.weight
                )
                looped.step_norms[d].post_attention_layernorm.weight = mx.array(
                    src_model.layers[d].post_attention_layernorm.weight
                )

    # 5. Initialize depth-wise LoRA ('svd' vs 'zero')
    effective_lora_init = lora_init if lora_init is not None else ("svd" if svd_init_lora else "zero")
    if loop_cfg.lora_rank > 0 and effective_lora_init == "svd":
        r = loop_cfg.lora_rank
        for d, lora_idx in looped.step_lora_map.items():
            p = loop_cfg.schedule[d]
            src_layer = src_model.layers[d]
            shared_layer = looped.layers[p]
            lora_mod = looped.step_loras[lora_idx]
            for sub, name in PROJ_SPECS:
                w_orig = np.array(getattr(getattr(src_layer, sub), name).weight.astype(mx.float32))
                w_base = np.array(getattr(getattr(shared_layer, sub), name).weight.astype(mx.float32))
                diff = w_orig - w_base
                U, S, Vt = np.linalg.svd(diff, full_matrices=False)
                r_eff = min(r, len(S))
                sqrt_s = np.sqrt(np.maximum(S[:r_eff], 0.0))
                B = U[:, :r_eff] * sqrt_s[None, :]
                A = sqrt_s[:, None] * Vt[:r_eff, :]
                pair = getattr(lora_mod, name)
                if r_eff < r:
                    B_pad = np.zeros((B.shape[0], r), dtype=np.float32)
                    A_pad = np.zeros((r, A.shape[1]), dtype=np.float32)
                    B_pad[:, :r_eff] = B
                    A_pad[:r_eff, :] = A
                    B, A = B_pad, A_pad
                pair.a = mx.array(A).astype(mx.bfloat16)
                pair.b = mx.array(B).astype(mx.bfloat16)
    elif loop_cfg.lora_rank > 0 and effective_lora_init == "zero":
        rng = np.random.default_rng(42)
        for d, lora_idx in looped.step_lora_map.items():
            lora_mod = looped.step_loras[lora_idx]
            for _, name in PROJ_SPECS:
                pair = getattr(lora_mod, name)
                scale = 1.0 / np.sqrt(pair.in_dim)
                pair.a = mx.array(rng.normal(0.0, scale, size=(pair.rank, pair.in_dim))).astype(mx.bfloat16)
                pair.b = mx.zeros((pair.out_dim, pair.rank), dtype=mx.bfloat16)

    # 6. If TTC mode, initialize extra-loop norms from the corresponding Core layer norms
    if loop_cfg.ttc_mode:
        n_p = len(loop_cfg.prelude_phys)
        for g_idx in range(len(looped.ttc_extra_norms)):
            for j, p in enumerate(loop_cfg.core_phys):
                src_d = n_p + j
                looped.ttc_extra_norms[g_idx][j].input_layernorm.weight = mx.array(
                    src_model.layers[src_d].input_layernorm.weight
                )
                looped.ttc_extra_norms[g_idx][j].post_attention_layernorm.weight = mx.array(
                    src_model.layers[src_d].post_attention_layernorm.weight
                )
        # Note: ttc_extra_loras are zero-initialized (B=0, A=small Gaussian) so extra loops start clean
        if loop_cfg.ttc_lora_rank > 0:
            rng = np.random.default_rng(42)
            for g_idx in range(len(looped.ttc_extra_loras)):
                for j in range(len(loop_cfg.core_phys)):
                    lora_mod = looped.ttc_extra_loras[g_idx][j]
                    for _, name in PROJ_SPECS:
                        pair = getattr(lora_mod, name)
                        scale = 1.0 / np.sqrt(pair.in_dim)
                        pair.a = mx.array(rng.normal(0.0, scale, size=(pair.rank, pair.in_dim))).astype(mx.bfloat16)
                        pair.b = mx.zeros((pair.out_dim, pair.rank), dtype=mx.bfloat16)

    mx.eval(looped.parameters())
    return looped


def load_base_llama(model_id: str):
    """
    Load a Hugging Face Llama-architecture model + tokenizer in MLX.
    Handles models with explicit head_dim where hidden_size % num_attention_heads != 0
    (e.g., Kakao Kanana-1.5-2.1B) cleanly under transformers >= 5.x.
    """
    import json
    from pathlib import Path
    from huggingface_hub import snapshot_download
    from mlx_lm.utils import load_model
    from transformers import PreTrainedTokenizerFast

    local_dir = Path(snapshot_download(model_id))
    model, _ = load_model(local_dir)
    tcfg_path = local_dir / "tokenizer_config.json"
    tcfg = json.load(open(tcfg_path, "r", encoding="utf-8")) if tcfg_path.exists() else {}
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(local_dir / "tokenizer.json"),
        bos_token=tcfg.get("bos_token"),
        eos_token=tcfg.get("eos_token"),
        pad_token=tcfg.get("pad_token") or tcfg.get("eos_token"),
    )
    return model, tok


def load_looped_from_dir(model_dir: str):
    """Load a self-contained LoopedLlamaModel + tokenizer from a local directory."""
    import json
    import os
    from transformers import PreTrainedTokenizerFast

    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        args = ModelArgs.from_dict(json.load(f))
    with open(os.path.join(model_dir, "loop_config.json"), "r", encoding="utf-8") as f:
        lcfg = LoopedConfig(**json.load(f)["loop_cfg"])
    model = LoopedLlamaModel(args, lcfg)
    weights = mx.load(os.path.join(model_dir, "model.safetensors"))
    model.load_weights(list(weights.items()))
    mx.eval(model.parameters())
    tcfg_path = os.path.join(model_dir, "tokenizer_config.json")
    tcfg = json.load(open(tcfg_path, "r", encoding="utf-8")) if os.path.exists(tcfg_path) else {}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=os.path.join(model_dir, "tokenizer.json"),
        bos_token=tcfg.get("bos_token"),
        eos_token=tcfg.get("eos_token"),
        pad_token=tcfg.get("pad_token") or tcfg.get("eos_token"),
    )
    return model, tokenizer


def load_looped_from_hf(repo_id: str = "alifejon/HyperCLOVA-X-SEED-0.5B-Looped-TTC-Gated"):
    """Download and load a LoopedLlamaModel + tokenizer directly from Hugging Face Hub."""
    from huggingface_hub import snapshot_download

    local_dir = snapshot_download(repo_id)
    return load_looped_from_dir(local_dir)
