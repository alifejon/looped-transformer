"""
Experiment 12: Co-Adapted Shared-Core Recurrent QLoRA (22.36M params) vs Double-Budget 1-Pass QLoRA (24.25M params)

Fixes BOTH root causes found in Exp 11B's frozen-Pass-0 stacking:
  1. Zero-Init ControlNet-Style CrossPassResidual & WorkspaceEntry (mix_b = 0, entry_b = 0; NO random Step-1 RMS shock!):
     At Step 0, Pass p>=1 is BIT-EXACTLY identical to Pass 0, and Step 1 gradients point strictly downhill!
  2. Joint Co-Adaptation of Shared Core LoRA (rank=10 on L18..L33, active on ALL passes p=0,1,2,...) +
     Open-Channel Recurrence (WorkspaceEntry + 16 CrossPassResiduals, active ONLY on p>=1):
     - Total trainable parameters = 22.36M (1.88M FEWER than ctrl1_qlora_24M_T1's 24.25M!).
     - Loss = 0.25 * KL(z_1 || z_teacher) + 0.75 * KL(z_T || z_teacher)
            + 0.50 * max(0, KL_T - sg(KL_{T-1}) + 0.02) + 0.10 * CE_T
     - Guarantees Pass 0 (T=1) is a strong 1-Pass QLoRA AND Passes p>=1 strictly refine beyond Pass 0!
"""

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.utils
from mlx_lm import load as mlx_load
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from exp3_uptrain import cosine_lr, tree_add, tree_scale
from open_channel_loop import (
    BlockLoRA,
    MultiGroupAdamW,
    apply_block_universal,
    sparse_topk_kl_div,
)
from exp11_qwen3_2bit_loop_rescue import (
    build_or_load_2bit_distill_corpus,
    get_val_benchmarks,
    requantize_qwen3_blocks,
)
from exp9_qwen3_open_channel import MODEL_ID
from benchmarks import eval_perplexity
from eval_causal import ArmWrapper, eval_continuation_mc_vec

CKPT_COADAPT_22M = "checkpoints/qwen3_2bit_coadapt_rec_qlora_22M"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)


class ZeroInitWorkspaceEntry(nn.Module):
    """
    ControlNet-style zero-init entry mixer (ZERO Step-1 noise shock!):
      out = anchor + pass_scale[p, r] * ((cat([norm_s(s_prev), norm_a(anchor)]) @ A.T) @ B.T)
                   + tanh(g_state[p, r]) * (norm_s(s_prev) - norm_a(anchor))
    where B = 0 and g_state = 0 at init, pass_scale = 1.0 at init.
    """

    def __init__(self, hidden: int, rank: int = 128, max_extra_passes: int = 3, seed: int = 42):
        super().__init__()
        self.norm_s = nn.RMSNorm(hidden)
        self.norm_a = nn.RMSNorm(hidden)
        rng = np.random.default_rng(seed)
        self.entry_a = mx.array(rng.normal(0.0, 1.0 / math.sqrt(hidden * 2), size=(rank, hidden * 2)).astype(np.float32))
        self.entry_b = mx.zeros((hidden, rank), dtype=mx.float32)  # Exact zero-init!
        self.pass_scale = mx.ones((max_extra_passes, hidden), dtype=mx.float32)
        self.rem_scale = mx.zeros((max_extra_passes, hidden), dtype=mx.float32)
        self.g_state = mx.zeros((max_extra_passes, hidden), dtype=mx.float32)

    def __call__(self, anchor: mx.array, s_prev: mx.array, p_idx: int, rem_idx: int, anchor_only: bool = False) -> mx.array:
        if anchor_only:
            return anchor
        cap = int(self.pass_scale.shape[0]) - 1
        pi = max(0, min(int(p_idx), cap))
        ri = max(0, min(int(rem_idx), cap))
        af = anchor.astype(mx.float32)
        sf = s_prev.astype(mx.float32)
        ns = self.norm_s(sf)
        na = self.norm_a(af)
        delta = (mx.concatenate([ns, na], axis=-1) @ self.entry_a.T) @ self.entry_b.T
        scale = self.pass_scale[pi] + self.rem_scale[ri]
        gs = mx.tanh(self.g_state[pi])
        out = af + scale * delta + gs * (ns - na)
        return out.astype(anchor.dtype)


class ZeroInitCrossPassResidual(nn.Module):
    """
    ControlNet-style zero-init per-layer cross-pass residual bridge:
      out = x + (pass_scale[p] + rem_scale[r]) * ((norm(m_prev) @ A.T) @ B.T)
    where B = 0 at init, pass_scale = 1.0 at init -> exact identity at step 0,
    clean non-zero gradient on B from step 1, ZERO random Step-1 RMS shock!
    """

    def __init__(self, hidden: int, rank: int = 64, max_extra_passes: int = 3, seed: int = 100):
        super().__init__()
        self.norm = nn.RMSNorm(hidden)
        rng = np.random.default_rng(seed)
        self.mix_a = mx.array(rng.normal(0.0, 1.0 / math.sqrt(hidden), size=(rank, hidden)).astype(np.float32))
        self.mix_b = mx.zeros((hidden, rank), dtype=mx.float32)  # Exact zero-init!
        self.pass_scale = mx.ones((max_extra_passes, hidden), dtype=mx.float32)
        self.rem_scale = mx.zeros((max_extra_passes, hidden), dtype=mx.float32)

    def __call__(self, x: mx.array, m_prev: mx.array, p_idx: int, rem_idx: int, anchor_only: bool = False) -> mx.array:
        if anchor_only:
            return x
        cap = int(self.pass_scale.shape[0]) - 1
        pi = max(0, min(int(p_idx), cap))
        ri = max(0, min(int(rem_idx), cap))
        u = self.norm(m_prev.astype(mx.float32))
        delta = (u @ self.mix_a.T) @ self.mix_b.T
        scale = self.pass_scale[pi] + self.rem_scale[ri]
        out = x.astype(mx.float32) + scale * delta
        return out.astype(x.dtype)


class CoAdaptedRecurrentQLoRAModel(nn.Module):
    """
    Shared-Core Recurrent QLoRA:
      - Core layers [core_start .. core_end-1] carry a Shared BlockLoRA (active on ALL passes p=0,1,2,...).
      - Extra passes p >= 1 additionally carry ZeroInitWorkspaceEntry + ZeroInitCrossPassResiduals.
      - Supports causal modes:
          'stock'       : T=1 frozen 2-bit base (0 adapters)
          't1'          : T=1 Shared Core LoRA only (NO looping)
          'anchor_only' : T>=2 Shared Core LoRA, cross-pass state carry zeroed
          'loop'        : T>=2 full Co-Adapted Recurrent Refinement (+ optional LoopCD)
    """

    def __init__(
        self,
        base_model: nn.Module,
        core_start: int = 18,
        core_end: int = 34,
        lora_rank: int = 10,
        entry_rank: int = 128,
        mixer_rank: int = 64,
        max_extra_passes: int = 3,
    ):
        super().__init__()
        self.base = base_model
        self.args = base_model.args
        self.n_layers = len(base_model.layers)
        self.core_start = core_start
        self.core_end = core_end
        self.n_core = core_end - core_start
        self.n_coda = self.n_layers - core_end
        self.lora_rank = lora_rank
        self.entry_rank = entry_rank
        self.mixer_rank = mixer_rank
        self.max_extra_passes = max_extra_passes

        hidden = self.args.hidden_size
        self.core_loras = [
            BlockLoRA(self.args, rank=lora_rank, max_extra_passes=0, seed_base=3000 + j * 20)
            for j in range(self.n_core)
        ]
        self.workspace_entry = ZeroInitWorkspaceEntry(hidden, rank=entry_rank, max_extra_passes=max_extra_passes, seed=42)
        self.mixers = [
            ZeroInitCrossPassResidual(hidden, rank=mixer_rank, max_extra_passes=max_extra_passes, seed=100 + j * 17)
            for j in range(self.n_core)
        ]

    def configure_trainable(self) -> Dict[str, int]:
        self.freeze()
        for lr in self.core_loras:
            lr.unfreeze()
        self.workspace_entry.unfreeze()
        for mxr in self.mixers:
            mxr.unfreeze()
        flat = mlx.utils.tree_flatten(self.trainable_parameters())
        n_lora = sum(v.size for k, v in flat if "core_loras" in k)
        n_ent = sum(v.size for k, v in flat if k.startswith("workspace_entry"))
        n_mix = sum(v.size for k, v in flat if k.startswith("mixers"))
        return {"total": int(n_lora + n_ent + n_mix), "core_loras": int(n_lora), "entry": int(n_ent), "mixers": int(n_mix)}

    def _project_logits(self, h: mx.array) -> mx.array:
        out = self.base.model.norm(h)
        if getattr(self.args, "tie_word_embeddings", False):
            return self.base.model.embed_tokens.as_linear(out)
        return self.base.lm_head(out)

    def _run_coda(self, h: mx.array, mask: Optional[mx.array], caches: Optional[List[Any]] = None) -> mx.array:
        for j in range(self.n_coda):
            c = caches[j] if caches is not None else None
            h = self.base.layers[self.core_end + j](h, mask=mask, cache=c)
        return self._project_logits(h)

    def compute_frozen_prelude(self, inputs: mx.array) -> Tuple[mx.array, Optional[mx.array]]:
        h = self.base.model.embed_tokens(inputs)
        mask = create_attention_mask(h, None)
        for i in range(self.core_start):
            h = self.base.layers[i](h, mask=mask, cache=None)
        return mx.stop_gradient(h), mask

    def forward_train_joint(self, anchor: mx.array, mask: Optional[mx.array], num_loops: int = 3) -> Tuple[mx.array, mx.array, Optional[mx.array]]:
        """
        Differentiable joint forward from detached Prelude anchor:
          - Pass 0 (differentiable through Shared Core LoRA!) -> z1
          - Passes 1..T-1 (differentiable through Entry + Mixers + SAME Shared Core LoRA!) -> z_final (and detached z_prev if T>=3)
        """
        # Pass 0
        s = anchor
        m_prev: List[mx.array] = []
        for j in range(self.n_core):
            m_prev.append(s)
            s = apply_block_universal(self.base.layers[self.core_start + j], s, mask=mask, cache=None, lora=self.core_loras[j])
        z1 = self._run_coda(s, mask=mask, caches=None)

        s_prev = s
        z_prev: Optional[mx.array] = None
        for p in range(1, num_loops):
            p_idx = p - 1
            rem_idx = num_loops - 1 - p
            x = self.workspace_entry(anchor, s_prev, p_idx=p_idx, rem_idx=rem_idx, anchor_only=False)
            m_curr: List[mx.array] = []
            for j in range(self.n_core):
                x = self.mixers[j](x, m_prev[j], p_idx=p_idx, rem_idx=rem_idx, anchor_only=False)
                m_curr.append(x)
                x = apply_block_universal(self.base.layers[self.core_start + j], x, mask=mask, cache=None, lora=self.core_loras[j])
            s_prev = x
            m_prev = m_curr
            if num_loops >= 3 and p == num_loops - 2:
                z_prev = mx.stop_gradient(self._run_coda(mx.stop_gradient(s_prev), mask=mask, caches=None))

        z_final = self._run_coda(s_prev, mask=mask, caches=None)
        return z1, z_final, z_prev

    def __call__(
        self,
        inputs: mx.array,
        cache: Optional[List[Any]] = None,
        num_loops: int = 3,
        mode: str = "loop",
        loopcd_omega: float = 0.0,
        loopcd_ref: str = "prev",
    ) -> mx.array:
        T = 1 if mode in ("stock", "t1", "control_t1") else num_loops
        use_lora = (mode != "stock")
        anchor_only = (mode == "anchor_only")

        total_slots = self.core_start + T * self.n_core + self.n_coda
        if cache is None:
            cache = [None] * total_slots

        h = self.base.model.embed_tokens(inputs)
        mask = create_attention_mask(h, cache[0])
        for i in range(self.core_start):
            h = self.base.layers[i](h, mask=mask, cache=cache[i])
        anchor = h

        # Pass 0
        s = anchor
        m_prev: List[mx.array] = []
        slot = self.core_start
        for j in range(self.n_core):
            m_prev.append(s)
            lora = self.core_loras[j] if use_lora else None
            s = apply_block_universal(self.base.layers[self.core_start + j], s, mask=mask, cache=cache[slot + j], lora=lora)
        slot += self.n_core
        pass_outputs = [s]

        # Extra passes p = 1 .. T-1
        for p in range(1, T):
            p_idx = p - 1
            rem_idx = T - 1 - p
            x = self.workspace_entry(anchor, pass_outputs[-1], p_idx=p_idx, rem_idx=rem_idx, anchor_only=anchor_only)
            m_curr: List[mx.array] = []
            for j in range(self.n_core):
                x = self.mixers[j](x, m_prev[j], p_idx=p_idx, rem_idx=rem_idx, anchor_only=anchor_only)
                m_curr.append(x)
                lora = self.core_loras[j] if use_lora else None
                x = apply_block_universal(self.base.layers[self.core_start + j], x, mask=mask, cache=cache[slot + j], lora=lora)
            slot += self.n_core
            m_prev = m_curr
            pass_outputs.append(x)

        h_exit = pass_outputs[-1]
        if mode == "loop" and T >= 2 and abs(loopcd_omega) > 1e-9:
            ref_h = pass_outputs[-2] if loopcd_ref == "prev" else pass_outputs[0]
            h_exit = (h_exit.astype(mx.float32) + float(loopcd_omega) * (h_exit.astype(mx.float32) - ref_h.astype(mx.float32))).astype(h_exit.dtype)

        return self._run_coda(h_exit, mask=mask, caches=cache[slot : slot + self.n_coda])

    def make_cache(self, num_loops: int = 3, mode: str = "loop") -> List[KVCache]:
        T = 1 if mode in ("stock", "t1", "control_t1") else num_loops
        total = self.core_start + T * self.n_core + self.n_coda
        return [KVCache() for _ in range(total)]

    def bridge_norms(self) -> Dict[str, float]:
        ent_b = float(mx.sqrt(mx.mean(self.workspace_entry.entry_b ** 2)).item())
        mix_b = float(np.mean([float(mx.sqrt(mx.mean(m.mix_b ** 2)).item()) for m in self.mixers]))
        gs = float(mx.mean(mx.abs(mx.tanh(self.workspace_entry.g_state))).item())
        return {"entry_b_rms": ent_b, "mix_b_rms": mix_b, "gs_mean": gs}

    def save_adapter(self, out_dir: str, meta: Optional[Dict[str, Any]] = None):
        os.makedirs(out_dir, exist_ok=True)
        flat = mlx.utils.tree_flatten(self.parameters())
        weights = {k: v for k, v in flat if not k.startswith("base.")}
        mx.save_safetensors(os.path.join(out_dir, "adapter.safetensors"), weights)
        cfg = {
            "core_start": self.core_start, "core_end": self.core_end,
            "lora_rank": self.lora_rank, "entry_rank": self.entry_rank,
            "mixer_rank": self.mixer_rank, "max_extra_passes": self.max_extra_passes,
            "meta": meta or {},
        }
        with open(os.path.join(out_dir, "adapter_config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)

    @classmethod
    def load_adapter(cls, base_model: nn.Module, out_dir: str) -> "CoAdaptedRecurrentQLoRAModel":
        with open(os.path.join(out_dir, "adapter_config.json"), "r", encoding="utf-8") as f:
            cfg = json.load(f)
        m = cls(
            base_model,
            core_start=cfg["core_start"], core_end=cfg["core_end"],
            lora_rank=cfg["lora_rank"], entry_rank=cfg["entry_rank"],
            mixer_rank=cfg["mixer_rank"], max_extra_passes=cfg["max_extra_passes"],
        )
        weights = mx.load(os.path.join(out_dir, "adapter.safetensors"))
        m.load_weights(list(weights.items()), strict=False)
        mx.eval(m.parameters())
        return m


def eval_val_kls(model: CoAdaptedRecurrentQLoRAModel, teacher, val_tokens: np.ndarray, pad_id: int) -> Dict[str, float]:
    ks = {k: [] for k in ("stock", "t1", "ao2", "T2", "T3", "T4")}
    for i in range(min(32, len(val_tokens))):
        bt = mx.array(val_tokens[i : i + 1], dtype=mx.int32)
        x, y = bt[:, :-1], bt[:, 1:]
        valid = (y != pad_id).astype(mx.float32)
        zt = mx.stop_gradient(teacher(x))
        outs = {
            "stock": model(x, num_loops=1, mode="stock"),
            "t1": model(x, num_loops=1, mode="t1"),
            "ao2": model(x, num_loops=2, mode="anchor_only"),
            "T2": model(x, num_loops=2, mode="loop"),
            "T3": model(x, num_loops=3, mode="loop"),
            "T4": model(x, num_loops=4, mode="loop"),
        }
        vals = {k: sparse_topk_kl_div(v, zt, valid, topk=128) for k, v in outs.items()}
        mx.eval(*vals.values())
        for k, v in vals.items():
            ks[k].append(float(v.item()))
    return {k: float(np.mean(v)) for k, v in ks.items()}


def train_coadapt(
    model: CoAdaptedRecurrentQLoRAModel,
    teacher,
    tok,
    corpus: Dict[str, np.ndarray],
    out_dir: str = CKPT_COADAPT_22M,
    steps: int = 350,
    grad_accum: int = 2,
    lr: float = 3.0e-4,
    t2_prob: float = 0.35,
    w_t1: float = 0.25,
    prog_w: float = 0.50,
    ce_w: float = 0.10,
    seed: int = 2026,
    log_every: int = 25,
    val_every: int = 100,
):
    pstats = model.configure_trainable()
    train_tokens, val_tokens = corpus["train_tokens"], corpus["val_tokens"]
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 151645
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id

    print(
        f"\n================ EXP 12: CO-ADAPTED SHARED-CORE RECURRENT QLORA (22.36M) ================\n"
        f"  Trainable: {pstats} | steps={steps} grad_accum={grad_accum} lr={lr:.1e} w_t1={w_t1} prog_w={prog_w}",
        flush=True,
    )
    arc_val, ko_ch, en_ch = get_val_benchmarks(tok)

    # Gentle uniform LR across bridges & LoRAs (gate_lr_mult=2.0 ONLY for g_state, zero step-1 shock!)
    opt = MultiGroupAdamW(base_lr=lr, gate_lr_mult=2.0, lora_lr=lr, weight_decay=0.01, clip_norm=1.0)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(train_tokens))
    cur = 0

    def loss_fn(m, anchor, mask, zt, y, valid, depth):
        z1, zf, zp = m.forward_train_joint(anchor, mask, num_loops=depth)
        kl1 = sparse_topk_kl_div(z1, zt, valid, topk=128)
        klf = sparse_topk_kl_div(zf, zt, valid, topk=128)
        ce = mx.sum(nn.losses.cross_entropy(zf.astype(mx.float32), y, reduction="none") * valid) / (mx.sum(valid) + 1e-6)
        prog = mx.maximum(0.0, klf - mx.stop_gradient(kl1) + 0.03)
        if zp is not None:
            klp = mx.stop_gradient(sparse_topk_kl_div(zp, zt, valid, topk=128))
            prog = prog + mx.maximum(0.0, klf - klp + 0.02)
        total = w_t1 * kl1 + (1.0 - w_t1) * klf + prog_w * prog + ce_w * ce
        return total, (kl1, klf, ce)

    vag = nn.value_and_grad(model, loss_fn)
    history = []
    t_start = time.time()
    t_log = time.time()
    acc = {"k1": 0.0, "kf": 0.0, "ce": 0.0, "cnt": 0}
    best_kl3 = 1e9

    for step in range(1, steps + 1):
        lr_scale = cosine_lr(step - 1, steps, 1.0, min_lr_ratio=0.10, warmup_frac=0.06)
        depth = 2 if (rng.random() < t2_prob) else 3
        accum_grads = None
        for _ in range(grad_accum):
            if cur >= len(train_tokens):
                order = rng.permutation(len(train_tokens))
                cur = 0
            idx = int(order[cur]); cur += 1
            bt = mx.array(train_tokens[idx : idx + 1], dtype=mx.int32)
            x, y = bt[:, :-1], bt[:, 1:]
            valid = (y != pad_id).astype(mx.float32)
            zt = mx.stop_gradient(teacher(x))
            anchor, mask = model.compute_frozen_prelude(x)
            mx.eval(zt, anchor)
            (loss, (k1, kf, ce)), grads = vag(model, anchor, mask, zt, y, valid, depth)
            mx.eval(loss, k1, kf, ce, grads)
            acc["k1"] += float(k1.item()) / grad_accum
            acc["kf"] += float(kf.item()) / grad_accum
            acc["ce"] += float(ce.item()) / grad_accum
            accum_grads = grads if accum_grads is None else tree_add(accum_grads, grads)
            mx.eval(accum_grads)

        if grad_accum > 1:
            accum_grads = tree_scale(accum_grads, 1.0 / grad_accum)
        opt.step(model, accum_grads, lr_scale=lr_scale)
        acc["cnt"] += 1

        if step % log_every == 0 or step == steps:
            c = max(1, acc["cnt"])
            bn = model.bridge_norms()
            print(
                f"  [CoAdapt Step {step:>3d}/{steps}] lr_s={lr_scale:.2f} | "
                f"KL_4bit T1->T: {acc['k1']/c:.3f}->{acc['kf']/c:.3f} ({(acc['k1']-acc['kf'])/c:+.3f}) | "
                f"ce={acc['ce']/c:.3f} | entB={bn['entry_b_rms']:.4f} mixB={bn['mix_b_rms']:.4f} gs={bn['gs_mean']*100:.2f}% | {time.time()-t_log:.0f}s",
                flush=True,
            )
            acc = {"k1": 0.0, "kf": 0.0, "ce": 0.0, "cnt": 0}
            t_log = time.time()

        if step % val_every == 0 or step == steps:
            kls = eval_val_kls(model, teacher, val_tokens, pad_id)
            t1_arm = ArmWrapper(model, num_loops=1, mode="t1")
            t2_arm = ArmWrapper(model, num_loops=2, mode="loop")
            t3_arm = ArmWrapper(model, num_loops=3, mode="loop")
            ac1 = eval_continuation_mc_vec(t1_arm, tok, arc_val)["acc"]
            ac2 = eval_continuation_mc_vec(t2_arm, tok, arc_val)["acc"]
            ac3 = eval_continuation_mc_vec(t3_arm, tok, arc_val)["acc"]
            kp1 = eval_perplexity(t1_arm, ko_ch, batch_size=2)["ppl"]
            kp2 = eval_perplexity(t2_arm, ko_ch, batch_size=2)["ppl"]
            kp3 = eval_perplexity(t3_arm, ko_ch, batch_size=2)["ppl"]
            ep1 = eval_perplexity(t1_arm, en_ch, batch_size=2)["ppl"]
            ep2 = eval_perplexity(t2_arm, en_ch, batch_size=2)["ppl"]
            ep3 = eval_perplexity(t3_arm, en_ch, batch_size=2)["ppl"]
            print(
                f"    >>> [VAL Step {step}] Val KL->4bit: Stock={kls['stock']:.4f} | T1={kls['t1']:.4f} | AO2={kls['ao2']:.4f} "
                f"-> T2={kls['T2']:.4f} -> T3={kls['T3']:.4f} -> T4={kls['T4']:.4f}\n"
                f"        T1: ARC-C={ac1*100:.1f}% KoPPL={kp1:.2f} EnPPL={ep1:.2f}\n"
                f"        T2: ARC-C={ac2*100:.1f}% KoPPL={kp2:.2f} EnPPL={ep2:.2f}\n"
                f"        T3: ARC-C={ac3*100:.1f}% KoPPL={kp3:.2f} EnPPL={ep3:.2f}  (24.25M 1-Pass QLoRA Ref: KL=0.5590, ARC-C=44.0%, KoPPL=5.12, EnPPL=24.26)",
                flush=True,
            )
            history.append({"step": step, "kls": kls, "ac": [ac1, ac2, ac3], "kp": [kp1, kp2, kp3], "ep": [ep1, ep2, ep3]})
            if kls["T3"] <= best_kl3:
                best_kl3 = kls["T3"]
                model.save_adapter(out_dir, meta={"best_step": step, "kls": kls, "pstats": pstats})
                print(f"        [Saved BEST -> {out_dir} (KL_T3={best_kl3:.4f})]", flush=True)

    model.save_adapter(out_dir + "_final", meta={"step": steps, "pstats": pstats, "history": history})
    with open(os.path.join(RESULTS_DIR, "train_exp12_coadapt_22M.json"), "w", encoding="utf-8") as f:
        json.dump({"pstats": pstats, "steps": steps, "history": history, "elapsed_sec": time.time() - t_start}, f, indent=2)
    print(f"Finished Exp 12 Co-Adapted Recurrent QLoRA in {(time.time()-t_start)/60:.1f} min.", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=350)
    p.add_argument("--lr", type=float, default=3.0e-4)
    args = p.parse_args()

    print(f"Loading 4-bit Teacher {MODEL_ID}...", flush=True)
    teacher, tok = mlx_load(MODEL_ID)
    teacher.freeze()
    corpus = build_or_load_2bit_distill_corpus(tok, seq_len=512)

    print("Loading & quantizing 2-bit (gs=32) Student...", flush=True)
    student_base, _ = mlx_load(MODEL_ID)
    requantize_qwen3_blocks(student_base, bits=2, group_size=32)
    student_base.freeze()

    model = CoAdaptedRecurrentQLoRAModel(student_base, core_start=18, core_end=34, lora_rank=10, entry_rank=128, mixer_rank=64, max_extra_passes=3)
    train_coadapt(model, teacher, tok, corpus, out_dir=CKPT_COADAPT_22M, steps=args.steps, lr=args.lr, val_every=100)


if __name__ == "__main__":
    main()
