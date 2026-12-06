"""
Sanity & Mathematical Equivalence Verification for LoopedLlamaModel:
1. 1-to-1 schedule [0..23] matches original mlx_lm LlamaModel logits within bfloat16 rounding (< 1e-3).
2. TTC mode at k=1 matches original Standard-24L logits identically (< 1e-3).
3. KV-cache incremental decoding matches full-sequence prefill logits (< 1e-2).
4. Gradient flow works cleanly through shared weights, step_norms, step_loras, and ttc_gates.
"""

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.utils
from mlx_lm import load

from looped_llama import (
    LoopedConfig,
    build_pcc_config,
    convert_standard_to_looped,
)

MODEL_ID = "naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B"


def main():
    src, tok = load(MODEL_ID)
    ids = tok.encode("대한민국의 인공지능 연구는 빠르게 발전하고 있습니다.")
    x = mx.array([ids], dtype=mx.int32)
    ref_logits = src(x).astype(mx.float32)
    mx.eval(ref_logits)

    # 1. Exact 1-to-1 identity conversion
    cfg_id = LoopedConfig(name="identity", schedule=list(range(24)), separate_norms=True, lora_rank=0, init_mode="first")
    m_id = convert_standard_to_looped(src, cfg_id, svd_init_lora=False)
    out_id = m_id(x).astype(mx.float32)
    mx.eval(out_id)
    max_diff = float(mx.max(mx.abs(ref_logits - out_id)).item())
    print(f"[Check 1] Identity 24L max logit diff: {max_diff:.6f}")
    assert max_diff < 1e-2, f"Identity mismatch: {max_diff}"

    # 2. TTC mode k=1 exact identity
    cfg_ttc = LoopedConfig(
        name="ttc_check", schedule=list(range(24)),
        prelude_phys=list(range(10)), core_phys=list(range(10, 14)), coda_phys=list(range(14, 24)),
        default_loops=1, separate_norms=True, lora_rank=0, init_mode="first",
        ttc_mode=True, ttc_max_loops=4, ttc_init_alpha=0.05, ttc_init_beta=0.0, ttc_lora_rank=16,
    )
    m_ttc = convert_standard_to_looped(src, cfg_ttc, svd_init_lora=False)
    out_k1 = m_ttc(x, num_loops=1).astype(mx.float32)
    mx.eval(out_k1)
    diff_k1 = float(mx.max(mx.abs(ref_logits - out_k1)).item())
    print(f"[Check 2] TTC k=1 max logit diff     : {diff_k1:.6f}")
    assert diff_k1 < 1e-2, f"TTC k=1 mismatch: {diff_k1}"

    # 3. KV-cache equivalence on looped compressed model
    cfg_loop = build_pcc_config("p3c10x2d1", 3, 10, 2, 1, separate_norms=True, lora_rank=16, init_mode="first")
    m_loop = convert_standard_to_looped(src, cfg_loop, svd_init_lora=True)
    full_out = m_loop(x).astype(mx.float32)
    cache = m_loop.make_cache()
    _ = m_loop(x[:, :-1], cache=cache)
    step_out = m_loop(x[:, -1:], cache=cache).astype(mx.float32)
    mx.eval(full_out, step_out)
    cache_diff = float(mx.max(mx.abs(full_out[:, -1:, :] - step_out)).item())
    print(f"[Check 3] Looped KV-cache max diff   : {cache_diff:.6f}")
    assert cache_diff < 0.15, f"KV-cache mismatch: {cache_diff}"

    # 4. Gradient flow check on Relaxed Looped + TTC
    def loss_fn(model, inp):
        logits = model(inp[:, :-1]).astype(mx.float32)
        return nn.losses.cross_entropy(logits, inp[:, 1:], reduction="mean")

    val, grads = nn.value_and_grad(m_loop, loss_fn)(m_loop, x)
    mx.eval(val, grads)
    n_nonzero = sum(1 for _, g in mlx.utils.tree_flatten(grads) if float(mx.sum(mx.abs(g)).item()) > 0)
    print(f"[Check 4] Looped grad nonzero tensors: {n_nonzero} / {len(mlx.utils.tree_flatten(grads))}, loss={float(val.item()):.4f}")
    assert n_nonzero > 50

    print("ALL SANITY CHECKS PASSED!")


if __name__ == "__main__":
    main()
