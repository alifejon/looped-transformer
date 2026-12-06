"""
Experiment 3: Uptraining / Knowledge Distillation Conversion Engine (MLX)

Converts standard pretrained HyperCLOVAX-SEED-Text-Instruct-0.5B into trained
Looped Transformers via:
  1. Compression-oriented Looped Conversion (Teacher Logit KL + Hard CE):
     - Strict Looped Transformer (pure weight tying + loop-specific RMSNorms)
     - Relaxed Looped Transformer (weight tying + SVD-initialized depth-wise LoRA)
     - Adaptive 3x Multi-Loop Looped Transformer (50% layer compression + deep supervision k=1,2,3)
  2. Depth-Upscaling Test-Time Compute Conversion (Gated TTC Looped Transformer):
     - Exact base preservation at k=1 (depth 24), training gated extra loops for k=2 (depth 28) & k=3 (depth 32)
       using ground-truth Cross-Entropy so extra loops surpass the original 24-layer model!

Saves trained checkpoints (safetensors + config json) and training curves to checkpoints/ & results/.
"""

import argparse
import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx.utils
from mlx_lm import load

from looped_llama import (
    LoopedConfig,
    LoopedLlamaModel,
    build_pcc_config,
    build_block_repeat_config,
    convert_standard_to_looped,
)
from data_uptrain import build_or_load_uptrain_chunks
from benchmarks import BenchmarkDataCache, eval_perplexity

MODEL_ID = "naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B"
CKPT_DIR = "checkpoints"
RESULTS_DIR = "results"
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def save_looped_checkpoint(model: LoopedLlamaModel, name: str, meta: Dict[str, Any]):
    cdir = os.path.join(CKPT_DIR, name)
    os.makedirs(cdir, exist_ok=True)
    # Cast weights cleanly back to bfloat16 (matching original Standard-24L precision/footprint)
    weights = {
        k: (v.astype(mx.bfloat16) if v.dtype == mx.float32 and "raw" not in k else v)
        for k, v in mlx.utils.tree_flatten(model.parameters())
    }
    mx.save_safetensors(os.path.join(cdir, "model.safetensors"), weights)
    cfg_dict = {
        "loop_cfg": model.loop_cfg.__dict__,
        "meta": meta,
    }
    with open(os.path.join(cdir, "loop_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg_dict, f, indent=2, ensure_ascii=False)
    print(f"Saved checkpoint to {cdir}")


def load_looped_checkpoint(src_model, name: str) -> Tuple[LoopedLlamaModel, Dict[str, Any]]:
    cdir = os.path.join(CKPT_DIR, name)
    with open(os.path.join(cdir, "loop_config.json"), "r", encoding="utf-8") as f:
        cfg_dict = json.load(f)
    loop_cfg = LoopedConfig(**cfg_dict["loop_cfg"])
    model = LoopedLlamaModel(src_model.args, loop_cfg)
    weights = mx.load(os.path.join(cdir, "model.safetensors"))
    model.load_weights(list(weights.items()))
    mx.eval(model.parameters())
    return model, cfg_dict.get("meta", {})


def cosine_lr(step: int, total_steps: int, peak_lr: float, min_lr_ratio: float = 0.05, warmup_frac: float = 0.06) -> float:
    warmup_steps = max(1, int(total_steps * warmup_frac))
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def kl_ce_loss_fn(student_logits: mx.array, teacher_logits: mx.array, targets: mx.array, kl_weight: float = 0.7, temp: float = 1.0):
    s = student_logits.astype(mx.float32)
    ce = nn.losses.cross_entropy(s, targets, reduction="mean")
    if kl_weight <= 0.0:
        return ce, ce, mx.array(0.0)
    t = teacher_logits.astype(mx.float32)
    log_pt = nn.log_softmax(t / temp, axis=-1)
    pt = mx.exp(log_pt)
    log_ps = nn.log_softmax(s / temp, axis=-1)
    kl = mx.mean(mx.sum(pt * (log_pt - log_ps), axis=-1)) * (temp * temp)
    total = kl_weight * kl + (1.0 - kl_weight) * ce
    return total, ce, kl


def tree_add(a, b):
    return mlx.utils.tree_map(lambda x, y: x + y, a, b)


def tree_scale(a, s: float):
    return mlx.utils.tree_map(lambda x: x * s, a)


def clip_grads(grads, max_norm: float = 1.0):
    flat = [v for _, v in mlx.utils.tree_flatten(grads)]
    sq_sum = sum(mx.sum(g.astype(mx.float32) ** 2) for g in flat)
    norm = mx.sqrt(sq_sum + 1e-12)
    scale = mx.minimum(mx.array(1.0, dtype=mx.float32), max_norm / (norm + 1e-6))
    return mlx.utils.tree_map(lambda g: (g.astype(mx.float32) * scale).astype(g.dtype), grads), norm


def uptrain_compression_model(
    teacher_model,
    student_model: LoopedLlamaModel,
    train_chunks: np.ndarray,
    val_ko_chunks: List[List[int]],
    val_en_chunks: List[List[int]],
    run_name: str,
    steps: int = 600,
    micro_batch: int = 4,
    grad_accum: int = 1,
    seq_len: int = 256,
    peak_lr: float = 2.5e-5,
    kl_weight: float = 0.75,
    temp: float = 1.0,
    multi_loop_weights: Optional[Dict[int, float]] = None,
    freeze_embed: bool = True,
    eval_every: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Distillation uptraining loop in float32 master precision (avoiding bf16 ULP stalls at low LR).
    """
    print(f"\n================ UPTRAINING: {run_name} ================")
    # Promote student to float32 master weights for precise small-LR recurrent updates
    student_model.set_dtype(mx.float32)
    mx.eval(student_model.parameters())

    pcounts = student_model.count_parameters()
    toks_per_step = micro_batch * grad_accum * seq_len
    print(
        f"  Params: total={pcounts['total']/1e6:.2f}M, non-embed={pcounts['non_embed']/1e6:.2f}M, "
        f"lora={pcounts['lora']/1e6:.2f}M | steps={steps}, eff_batch={micro_batch*grad_accum}x{seq_len}={toks_per_step} tok/step"
    )
    print(f"  Total training tokens: {steps * toks_per_step / 1e6:.2f}M | peak_lr={peak_lr}, kl_w={kl_weight}, dtype=float32")

    if freeze_embed:
        student_model.embed_tokens.freeze()
    trainable_flat = mlx.utils.tree_flatten(student_model.trainable_parameters())
    trainable_n = sum(v.size for _, v in trainable_flat)
    print(f"  Trainable parameters: {trainable_n/1e6:.2f}M (freeze_embed={freeze_embed})")

    optimizer = optim.AdamW(learning_rate=peak_lr, weight_decay=0.01)

    def forward_loss(model, x, y, teacher_logits):
        if multi_loop_weights is None:
            s_logits = model(x)
            total, ce, kl = kl_ce_loss_fn(s_logits, teacher_logits, y, kl_weight=kl_weight, temp=temp)
            return total, (ce, kl)
        else:
            k_list = sorted(multi_loop_weights.keys())
            outs = model.forward_multi_k(x, k_list)
            total = mx.array(0.0, dtype=mx.float32)
            ce_main = mx.array(0.0, dtype=mx.float32)
            kl_main = mx.array(0.0, dtype=mx.float32)
            max_k = k_list[-1]
            for k in k_list:
                w = multi_loop_weights[k]
                lk, cek, klk = kl_ce_loss_fn(outs[k], teacher_logits, y, kl_weight=kl_weight, temp=temp)
                total = total + w * lk
                if k == max_k:
                    ce_main = cek
                    kl_main = klk
            return total, (ce_main, kl_main)

    loss_and_grad = nn.value_and_grad(student_model, forward_loss)

    rng = np.random.default_rng(seed)
    n_data = len(train_chunks)
    max_offset = max(1, train_chunks.shape[1] - seq_len + 1)
    history = []

    val_ko0 = eval_perplexity(student_model, val_ko_chunks, batch_size=4)
    val_en0 = eval_perplexity(student_model, val_en_chunks, batch_size=4)
    print(f"  [Step   0/{steps}] Val Ko-PPL={val_ko0['ppl']:.3f} | Val En-PPL={val_en0['ppl']:.3f}")
    history.append({"step": 0, "tokens": 0, "val_ko_ppl": val_ko0["ppl"], "val_en_ppl": val_en0["ppl"]})

    t_start = time.time()
    t_log = time.time()
    loss_acc, ce_acc, kl_acc, log_n = 0.0, 0.0, 0.0, 0

    for step in range(1, steps + 1):
        lr_now = cosine_lr(step - 1, steps, peak_lr, min_lr_ratio=0.05, warmup_frac=0.08)
        optimizer.learning_rate = lr_now

        accum_grads = None
        step_loss = 0.0
        step_ce = 0.0
        step_kl = 0.0

        for _ in range(grad_accum):
            idxs = rng.integers(0, n_data, size=micro_batch)
            off = int(rng.integers(0, max_offset)) if max_offset > 1 else 0
            batch = mx.array(train_chunks[idxs, off : off + seq_len], dtype=mx.int32)
            x = batch[:, :-1]
            y = batch[:, 1:]

            t_logits = mx.stop_gradient(teacher_model(x))
            mx.eval(t_logits)

            (loss, (ce, kl)), grads = loss_and_grad(student_model, x, y, t_logits)
            mx.eval(loss, ce, kl, grads)

            step_loss += float(loss.item()) / grad_accum
            step_ce += float(ce.item()) / grad_accum
            step_kl += float(kl.item()) / grad_accum

            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = tree_add(accum_grads, grads)
                mx.eval(accum_grads)

        if grad_accum > 1:
            accum_grads = tree_scale(accum_grads, 1.0 / grad_accum)
        accum_grads, gnorm = clip_grads(accum_grads, max_norm=1.0)
        optimizer.update(student_model, accum_grads)
        mx.eval(student_model.parameters(), optimizer.state, gnorm)

        loss_acc += step_loss
        ce_acc += step_ce
        kl_acc += step_kl
        log_n += 1

        if step % 50 == 0 or step == steps:
            dt = time.time() - t_log
            tok_s = (log_n * micro_batch * grad_accum * (seq_len - 1)) / max(1e-6, dt)
            print(
                f"  [Step {step:>3d}/{steps}] lr={lr_now:.2e} | loss={loss_acc/log_n:.4f} "
                f"(ce={ce_acc/log_n:.4f}, kl={kl_acc/log_n:.4f}) | gnorm={float(gnorm.item()):.2f} | {tok_s:.0f} tok/s"
            )
            loss_acc = ce_acc = kl_acc = 0.0
            log_n = 0
            t_log = time.time()

        if step % eval_every == 0 or step == steps:
            vk = eval_perplexity(student_model, val_ko_chunks, batch_size=4)
            ve = eval_perplexity(student_model, val_en_chunks, batch_size=4)
            rec = {
                "step": step,
                "tokens": step * toks_per_step,
                "train_loss": step_loss,
                "train_ce": step_ce,
                "train_kl": step_kl,
                "val_ko_ppl": vk["ppl"],
                "val_en_ppl": ve["ppl"],
                "elapsed_sec": time.time() - t_start,
            }
            if multi_loop_weights is not None:
                rec["multi_loop_ko_ppl"] = {}
                for k in sorted(multi_loop_weights.keys()):
                    vk_k = eval_perplexity(student_model, val_ko_chunks, batch_size=4, num_loops=k)
                    rec["multi_loop_ko_ppl"][str(k)] = vk_k["ppl"]
                k_str = ", ".join(f"k={k}:{v:.3f}" for k, v in rec["multi_loop_ko_ppl"].items())
                print(f"    -> Val Ko-PPL ({k_str}) | Val En-PPL={ve['ppl']:.3f}")
            else:
                print(f"    -> Val Ko-PPL={vk['ppl']:.3f} | Val En-PPL={ve['ppl']:.3f}")
            history.append(rec)

    if freeze_embed:
        student_model.embed_tokens.unfreeze()

    elapsed = time.time() - t_start
    meta = {
        "run_name": run_name,
        "steps": steps,
        "tokens_trained": steps * toks_per_step,
        "peak_lr": peak_lr,
        "kl_weight": kl_weight,
        "temp": temp,
        "multi_loop_weights": multi_loop_weights,
        "params": pcounts,
        "elapsed_sec": elapsed,
        "history": history,
    }
    save_looped_checkpoint(student_model, run_name, meta)
    with open(os.path.join(RESULTS_DIR, f"train_{run_name}.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Finished {run_name} in {elapsed:.1f}s")
    return meta


def uptrain_ttc_model(
    student_model: LoopedLlamaModel,
    train_chunks: np.ndarray,
    val_ko_chunks: List[List[int]],
    val_en_chunks: List[List[int]],
    run_name: str,
    steps: int = 350,
    micro_batch: int = 4,
    grad_accum: int = 2,
    seq_len: int = 256,
    peak_lr: float = 2e-4,
    eval_every: int = 70,
    seed: int = 123,
) -> Dict[str, Any]:
    """
    Train Gated Depth-Upscaling TTC Looped Transformer:
    - Base k=1 layers (embed, layers, step_norms, final norm) are FROZEN -> exact original 24L at k=1!
    - Trains ONLY extra-loop components in float32: ttc_gates, ttc_extra_norms, ttc_extra_loras!
    - Objective: Pure Ground-Truth Cross-Entropy across k=2 (depth 28) and k=3 (depth 32)
      so extra loops learn iterative latent refinement that improves beyond k=1!
    """
    print(f"\n================ UPTRAINING TTC: {run_name} ================")
    student_model.set_dtype(mx.float32)
    student_model.freeze()
    # Unfreeze ONLY TTC extra-loop parameters (base k=1 stays exact Standard-24L!)
    for g in student_model.ttc_gates:
        g.unfreeze()
    for norm_list in student_model.ttc_extra_norms:
        for nm in norm_list:
            nm.unfreeze()
    for lora_list in student_model.ttc_extra_loras:
        for lr_mod in lora_list:
            lr_mod.unfreeze()
    mx.eval(student_model.parameters())

    pcounts = student_model.count_parameters()
    trainable_n = sum(v.size for _, v in mlx.utils.tree_flatten(student_model.trainable_parameters()))
    toks_per_step = micro_batch * grad_accum * seq_len
    print(f"  Total params={pcounts['total']/1e6:.2f}M | Trainable extra-loop params={trainable_n/1e6:.2f}M ({trainable_n/pcounts['total']*100:.2f}%)")

    optimizer = optim.AdamW(learning_rate=peak_lr, weight_decay=0.01)

    def forward_ttc_loss(model, x, y):
        outs = model.forward_ttc(x, return_all_k=[2, 3])
        ce2 = nn.losses.cross_entropy(outs[2].astype(mx.float32), y, reduction="mean")
        ce3 = nn.losses.cross_entropy(outs[3].astype(mx.float32), y, reduction="mean")
        total = 0.45 * ce2 + 0.55 * ce3
        return total, (ce2, ce3)

    loss_and_grad = nn.value_and_grad(student_model, forward_ttc_loss)
    rng = np.random.default_rng(seed)
    n_data = len(train_chunks)
    max_offset = max(1, train_chunks.shape[1] - seq_len + 1)
    history = []

    def eval_all_k():
        res_k = {}
        for k in [1, 2, 3]:
            vk = eval_perplexity(student_model, val_ko_chunks, batch_size=4, num_loops=k)
            ve = eval_perplexity(student_model, val_en_chunks, batch_size=4, num_loops=k)
            res_k[str(k)] = {"ko_ppl": vk["ppl"], "en_ppl": ve["ppl"]}
        return res_k

    init_k = eval_all_k()
    print(f"  [Step   0/{steps}] " + " | ".join(f"k={k}: Ko={v['ko_ppl']:.3f}, En={v['en_ppl']:.3f}" for k, v in init_k.items()))
    history.append({"step": 0, "tokens": 0, "val_by_k": init_k})

    t_start = time.time()
    t_log = time.time()
    c2_acc = c3_acc = 0.0
    log_n = 0

    for step in range(1, steps + 1):
        lr_now = cosine_lr(step - 1, steps, peak_lr, min_lr_ratio=0.05, warmup_frac=0.08)
        optimizer.learning_rate = lr_now

        accum_grads = None
        s_c2 = s_c3 = 0.0
        for _ in range(grad_accum):
            idxs = rng.integers(0, n_data, size=micro_batch)
            off = int(rng.integers(0, max_offset)) if max_offset > 1 else 0
            batch = mx.array(train_chunks[idxs, off : off + seq_len], dtype=mx.int32)
            x, y = batch[:, :-1], batch[:, 1:]
            (loss, (ce2, ce3)), grads = loss_and_grad(student_model, x, y)
            mx.eval(loss, ce2, ce3, grads)
            s_c2 += float(ce2.item()) / grad_accum
            s_c3 += float(ce3.item()) / grad_accum
            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = tree_add(accum_grads, grads)
                mx.eval(accum_grads)

        if grad_accum > 1:
            accum_grads = tree_scale(accum_grads, 1.0 / grad_accum)
        accum_grads, gnorm = clip_grads(accum_grads, max_norm=1.0)
        optimizer.update(student_model, accum_grads)
        mx.eval(student_model.parameters(), optimizer.state, gnorm)

        c2_acc += s_c2
        c3_acc += s_c3
        log_n += 1

        if step % 50 == 0 or step == steps:
            dt = time.time() - t_log
            tok_s = (log_n * micro_batch * grad_accum * (seq_len - 1)) / max(1e-6, dt)
            alphas = [round(float(mx.mean(mx.abs(g.alpha(mx.float32))).item()), 4) for g in student_model.ttc_gates[:2]]
            betas = [round(float(mx.mean(mx.abs(g.beta(mx.float32))).item()), 4) for g in student_model.ttc_gates[:2]]
            print(
                f"  [Step {step:>3d}/{steps}] lr={lr_now:.2e} | ce2={c2_acc/log_n:.4f} ce3={c3_acc/log_n:.4f} "
                f"| |a|={alphas} |b|={betas} | {tok_s:.0f} tok/s"
            )
            c2_acc = c3_acc = 0.0
            log_n = 0
            t_log = time.time()

        if step % eval_every == 0 or step == steps:
            rk = eval_all_k()
            print("    -> " + " | ".join(f"k={k}: Ko={v['ko_ppl']:.3f}, En={v['en_ppl']:.3f}" for k, v in rk.items()))
            history.append({
                "step": step,
                "tokens": step * toks_per_step,
                "val_by_k": rk,
                "elapsed_sec": time.time() - t_start,
            })

    student_model.unfreeze()
    elapsed = time.time() - t_start
    meta = {
        "run_name": run_name,
        "steps": steps,
        "tokens_trained": steps * toks_per_step,
        "peak_lr": peak_lr,
        "trainable_params": int(trainable_n),
        "params": pcounts,
        "elapsed_sec": elapsed,
        "history": history,
    }
    save_looped_checkpoint(student_model, run_name, meta)
    with open(os.path.join(RESULTS_DIR, f"train_{run_name}.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Finished TTC {run_name} in {elapsed:.1f}s")
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", type=str, required=True, choices=[
        "strict_2x", "relaxed_zero_2x", "relaxed_svd_2x", "adaptive_3x", "ttc_gated", "all"
    ])
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--lora_rank", type=int, default=64)
    args = parser.parse_args()

    print(f"Loading teacher {MODEL_ID}...")
    teacher, tokenizer = load(MODEL_ID)
    train_chunks = build_or_load_uptrain_chunks(tokenizer, seq_len=512, max_chunks=12000)
    data_cache = BenchmarkDataCache(tokenizer, fast_mode=True)
    val_ko = data_cache.get_ko_ppl_chunks(512, 24)
    val_en = data_cache.get_en_ppl_chunks(512, 24)

    variants = (
        ["strict_2x", "relaxed_zero_2x", "relaxed_svd_2x", "adaptive_3x", "ttc_gated"]
        if args.variant == "all"
        else [args.variant]
    )

    for v in variants:
        if v == "strict_2x":
            cfg = build_pcc_config("strict_2x", 2, 10, 2, 2, separate_norms=True, lora_rank=0, init_mode="last")
            student = convert_standard_to_looped(teacher, cfg, svd_init_lora=False, align_norms_to_source=True)
            uptrain_compression_model(
                teacher, student, train_chunks, val_ko, val_en,
                run_name="looped_strict_2x", steps=args.steps, peak_lr=2.5e-5, kl_weight=0.75, temp=1.0,
            )
            del student

        elif v == "relaxed_zero_2x":
            cfg = build_pcc_config("relaxed_zero_2x", 2, 10, 2, 2, separate_norms=True, lora_rank=args.lora_rank, init_mode="last")
            student = convert_standard_to_looped(teacher, cfg, align_norms_to_source=True, lora_init="zero")
            uptrain_compression_model(
                teacher, student, train_chunks, val_ko, val_en,
                run_name="looped_relaxed_zero_2x", steps=args.steps, peak_lr=2.5e-5, kl_weight=0.75, temp=1.0,
            )
            del student

        elif v == "relaxed_svd_2x":
            cfg = build_pcc_config("relaxed_svd_2x", 2, 10, 2, 2, separate_norms=True, lora_rank=args.lora_rank, init_mode="average")
            student = convert_standard_to_looped(teacher, cfg, align_norms_to_source=False, lora_init="svd")
            uptrain_compression_model(
                teacher, student, train_chunks, val_ko, val_en,
                run_name="looped_relaxed_svd_2x", steps=args.steps, peak_lr=2.5e-5, kl_weight=0.75, temp=1.0,
            )
            del student

        elif v == "adaptive_3x":
            cfg = build_pcc_config("adaptive_3x", 5, 6, 3, 1, separate_norms=True, lora_rank=args.lora_rank, init_mode="middle")
            student = convert_standard_to_looped(teacher, cfg, align_norms_to_source=True, lora_init="zero")
            uptrain_compression_model(
                teacher, student, train_chunks, val_ko, val_en,
                run_name="looped_adaptive_3x", steps=args.steps, peak_lr=2.5e-5, kl_weight=0.75, temp=1.0,
                multi_loop_weights={1: 0.10, 2: 0.20, 3: 0.70},
            )
            del student

        elif v == "ttc_gated":
            cfg = LoopedConfig(
                name="ttc_gated",
                schedule=list(range(24)),
                prelude_phys=list(range(10)),
                core_phys=list(range(10, 14)),
                coda_phys=list(range(14, 24)),
                default_loops=1,
                separate_norms=True,
                lora_rank=0,
                init_mode="first",
                ttc_mode=True,
                ttc_max_loops=4,
                ttc_init_alpha=0.05,
                ttc_init_beta=0.0,
                ttc_lora_rank=32,
            )
            student = convert_standard_to_looped(teacher, cfg, svd_init_lora=False)
            uptrain_ttc_model(
                student, train_chunks, val_ko, val_en,
                run_name="looped_ttc_gated", steps=min(args.steps, 350), peak_lr=1.5e-4,
            )
            del student


if __name__ == "__main__":
    main()
