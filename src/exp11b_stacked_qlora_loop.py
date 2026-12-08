"""
Experiment 11B: Stacked 1-Pass QLoRA + Open-Channel Looped Denoising vs Double-Budget 1-Pass QLoRA (24.25M)

Proves whether Recurrent Looping (T=2/3/4) adds IRREPLACEABLE computational power STRICTLY BEYOND
both static QLoRA (same weights T=1) AND an Equal-Total-Parameter 1-Pass QLoRA (rank=20, 24.25M params, T=1)!

Architecture:
  - Base: Qwen3-8B 2-bit (gs=32) + frozen 1-Pass QLoRA (rank=10 on L18..L33 = 12.12M params) baked into L18..L33.
    -> Pass 0 (T=1) IS bit-for-bit `ctrl1_qlora_12M_T1` (ARC-C 41.50%, KoPPL 5.41, EnPPL 18.99, Val KL 0.5816)!
  - Stacked Open-Channel Loop (0-LoRA on top = +11.01M params -> 23.13M total):
    -> Attaches WorkspaceEntry + 16 CrossPassMixers on L18..L33.
    -> At T=1 / Anchor-Only T=2: exact 1-Pass QLoRA (12.12M).
    -> At T=2 / T=3 / T=4: iteratively refines the ALREADY-QLoRA-patched representations!
  - Ultimate Equal-Budget 1-Pass Control (`ctrl1_qlora_24M_T1`):
    -> rank=20 on L18..L33 = 24.25M FP16 params (MORE params than Stacked 23.13M!), T=1 ONLY, trained for 400 steps
       with IDENTICAL 4-bit Teacher KL distillation + data!
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load as mlx_load

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from open_channel_loop import (
    BlockLoRA,
    OpenChannelConfig,
    OpenChannelLoopedModel,
    apply_block_universal,
)
from exp11_qwen3_2bit_loop_rescue import (
    CKPT_2BIT_CTRL1,
    EqualParam1PassLoRAModel,
    build_or_load_2bit_distill_corpus,
    requantize_qwen3_blocks,
    train_2bit_ctrl1_qlora,
    train_2bit_open_channel,
)
from exp9_qwen3_open_channel import MODEL_ID

CKPT_STACKED_LOOP = "checkpoints/qwen3_2bit_stacked_qlora_loop"
CKPT_CTRL1_24M = "checkpoints/qwen3_2bit_ctrl1_qlora_24M"


class FrozenLoRAPatchedBlock(nn.Module):
    """Wraps a frozen 2-bit TransformerBlock + a frozen 1-Pass BlockLoRA with identical __call__ signature."""

    def __init__(self, block: nn.Module, lora: BlockLoRA):
        super().__init__()
        self.block = block
        self.lora = lora

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None, cache: Optional[Any] = None) -> mx.array:
        return apply_block_universal(self.block, x, mask=mask, cache=cache, lora=self.lora)


def patch_student_with_frozen_qlora(student_base: nn.Module, qlora_dir: str = CKPT_2BIT_CTRL1) -> nn.Module:
    """Attach frozen 1-Pass QLoRA adapters directly onto L18..L33 blocks so Pass 0 == 1-Pass QLoRA."""
    ctrl = EqualParam1PassLoRAModel.load_adapter(student_base, qlora_dir)
    ctrl.freeze()
    for j in range(ctrl.core_end - ctrl.core_start):
        li = ctrl.core_start + j
        patched = FrozenLoRAPatchedBlock(student_base.layers[li], ctrl.loras[j])
        patched.freeze()
        student_base.layers[li] = patched
    student_base.freeze()
    mx.eval(student_base.parameters())
    print(f"Patched frozen 1-Pass QLoRA ({qlora_dir}, L{ctrl.core_start}..{ctrl.core_end-1}, rank={ctrl.lora_rank}) into base blocks.", flush=True)
    return student_base


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", type=str, required=True, choices=["train_stacked", "train_ctrl24m", "train_all"])
    p.add_argument("--steps_stacked", type=int, default=250)
    p.add_argument("--steps_ctrl24m", type=int, default=400)
    args = p.parse_args()

    print(f"Loading 4-bit Teacher {MODEL_ID}...", flush=True)
    teacher, tok = mlx_load(MODEL_ID)
    teacher.freeze()
    corpus = build_or_load_2bit_distill_corpus(tok, seq_len=512)

    if args.stage in ("train_stacked", "train_all"):
        print("Loading 2-bit (gs=32) Student & baking frozen 1-Pass QLoRA (12.12M) into Pass 0...", flush=True)
        student_base, _ = mlx_load(MODEL_ID)
        requantize_qwen3_blocks(student_base, bits=2, group_size=32)
        patch_student_with_frozen_qlora(student_base, CKPT_2BIT_CTRL1)

        cfg = OpenChannelConfig(
            model_id=MODEL_ID + "-2bit-gs32-stacked-qlora12M",
            core_start=18,
            core_end=34,          # L18..L33 (already QLoRA-patched!)
            n_coda_lora_layers=0,
            entry_rank=128,
            mixer_rank=64,
            use_mixers=True,
            lora_rank=0,          # Strictly 0-LoRA on top! Only +11.01M Open-Channel (23.13M total)
            use_lora=False,
            max_extra_passes=3,   # Supports T=2, T=3, T=4!
            delta_rms_match=True,
        )
        model = OpenChannelLoopedModel(student_base, cfg)
        train_2bit_open_channel(
            model, teacher, tok, corpus, phase="A", out_dir=CKPT_STACKED_LOOP,
            steps=args.steps_stacked, grad_accum=2, base_lr=2.5e-4, gate_lr_mult=15.0,
            t2_prob=0.35, prog_w=0.75, ce_w=0.10, anchor_dropout=0.0, val_every=125,
        )
        del model, student_base

    if args.stage in ("train_ctrl24m", "train_all"):
        print("Loading fresh 2-bit (gs=32) Student for Double-Budget 1-Pass QLoRA Control (rank=20 = 24.25M, T=1)...", flush=True)
        student_base2, _ = mlx_load(MODEL_ID)
        requantize_qwen3_blocks(student_base2, bits=2, group_size=32)
        student_base2.freeze()
        ctrl24 = EqualParam1PassLoRAModel(student_base2, core_start=18, core_end=34, lora_rank=20)
        train_2bit_ctrl1_qlora(
            ctrl24, teacher, tok, corpus, out_dir=CKPT_CTRL1_24M,
            steps=args.steps_ctrl24m, grad_accum=2, lr=3.0e-4, ce_w=0.10, val_every=100,
        )


if __name__ == "__main__":
    main()
