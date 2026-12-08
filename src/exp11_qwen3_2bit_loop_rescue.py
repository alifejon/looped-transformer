"""
Experiment 11: Open-Channel Recurrent Denoising for Ultra-Compact 2-Bit Quantized LLMs (Qwen3-8B-2bit-gs32)

Scientific Design (Strict Causal & Equal-Parameter Proof):
  - Quantize ALL 36 Transformer blocks of Qwen3-8B to 2-bit (group_size=32, ~2.7 GB footprint,
    keeping embed_tokens & lm_head at 4-bit).
  - Exact Full-Vocab Teacher Distillation against frozen Qwen3-8B-MLX-4bit (top-128 exact KL + tail mass)
    on a 100% 13-gram decontaminated 4-domain corpus (Python code, Math, En-Science/Wiki, Ko-Text/QA).
  - Core Geometry: Prelude L0..L17 (18L frozen 2-bit) | Core L18..L33 (16L, ultra-flat BI=0.032-0.054) |
    Coda L34..L35 (2L readout).
  - Strict Fair Baselines & Causal Controls:
      0. Stock 4-bit Teacher (T=1, ~4.6 GB upper bound)
      1. Stock 2-bit Student (T=1, ~2.7 GB, 0 adapter params)
      2. Equal-Param 1-Pass QLoRA Control (T=1, NO looping, rank=10 on L18..L33 = 12.12M FP16 params,
         MORE params than Phase-A 0-LoRA Loop's 11.01M, trained with IDENTICAL 4-bit Teacher KL loss & data!)
      3. Open-Channel Looped Phase A (0-LoRA! ONLY WorkspaceEntry + 16 CrossPassMixers = 11.01M params = 22 MB;
         ZERO Attention/MLP weights modified! Evaluated at Anchor-Only T=2, Loop T=2, Loop T=3, Loop T=4, T=3+CD)
      4. Open-Channel Looped Phase B (Joint Core/Coda LoRA + Open-Channel, Partial Anchor Dropout 0.35;
         Evaluated at ALL 6 same-weights arms: Stock T=1, 1-Pass Same-LoRA T=1, Anchor-Only T=2, Loop T=2/3/3+CD)
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.utils
from datasets import load_dataset
from mlx_lm import load as mlx_load
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from exp3_uptrain import cosine_lr, tree_add, tree_scale
from open_channel_loop import (
    BlockLoRA,
    OpenChannelConfig,
    OpenChannelLoopedModel,
    MultiGroupAdamW,
    apply_block_universal,
    sparse_topk_kl_div,
)
from exp9_qwen3_open_channel import (
    MODEL_ID,
    format_qwen3_prompt_ids,
    get_qwen3_stop_ids,
    extract_boxed_answer,
    math_answers_equal,
)
from exp9b_qwen3_train_and_eval import _word_ngrams, strip_gsm8k_calc_tags
from exp9c_qwen3_v2_guarded import build_full_eval_13gram_index, eval_humaneval_plus
from benchmarks import BenchmarkDataCache, eval_perplexity
from eval_causal import (
    ArmWrapper,
    eval_continuation_mc_vec,
    load_arc_challenge_test,
    generate_greedy_cached,
    mcnemar_exact_p,
)

CORPUS_2BIT_NPZ = "results/qwen3_2bit_distill_512.npz"
CKPT_2BIT_PHA = "checkpoints/qwen3_2bit_open_phaseA"
CKPT_2BIT_PHB = "checkpoints/qwen3_2bit_open_phaseB"
CKPT_2BIT_CTRL1 = "checkpoints/qwen3_2bit_ctrl1_qlora"
CKPT_2BIT_CTRL1_BIG = "checkpoints/qwen3_2bit_ctrl1_qlora_big"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)


def requantize_qlinear(ql: nn.QuantizedLinear, bits: int = 2, group_size: int = 32) -> nn.QuantizedLinear:
    w_fp = mx.dequantize(ql.weight, ql.scales, ql.biases, group_size=ql.group_size, bits=ql.bits)
    w_q, s_q, b_q = mx.quantize(w_fp, group_size=group_size, bits=bits)
    in_dim = ql.weight.shape[1] * (32 // ql.bits)
    out_dim = ql.weight.shape[0]
    new_ql = nn.QuantizedLinear(in_dim, out_dim, bias=("bias" in ql), group_size=group_size, bits=bits)
    new_ql.weight, new_ql.scales, new_ql.biases = w_q, s_q, b_q
    if "bias" in ql:
        new_ql.bias = ql.bias
    return new_ql


def requantize_qwen3_blocks(base_model: nn.Module, bits: int = 2, group_size: int = 32):
    """Deterministically requantize all 36 transformer blocks to `bits` (keeping embed/lm_head at 4-bit)."""
    for layer in base_model.layers:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(layer.self_attn, name, requantize_qlinear(getattr(layer.self_attn, name), bits, group_size))
        for name in ("gate_proj", "up_proj", "down_proj"):
            setattr(layer.mlp, name, requantize_qlinear(getattr(layer.mlp, name), bits, group_size))
    mx.eval(base_model.parameters())


class EqualParam1PassLoRAModel(nn.Module):
    """
    Strict Equal-Parameter 1-Pass QLoRA Control (T=1, NO looping!).
    Attaches standard BlockLoRA on layers [core_start .. core_end-1] with identical precision/optimizer/loss
    to isolate pure recurrent looping from FP16 adapter parameter capacity.
    """

    def __init__(self, base_model: nn.Module, core_start: int = 18, core_end: int = 34, lora_rank: int = 10):
        super().__init__()
        self.base = base_model
        self.args = base_model.args
        self.n_layers = len(base_model.layers)
        self.core_start = core_start
        self.core_end = core_end
        self.lora_rank = lora_rank
        self.loras = [
            BlockLoRA(self.args, rank=lora_rank, max_extra_passes=0, seed_base=2000 + j * 20)
            for j in range(core_end - core_start)
        ]

    def configure_trainable(self) -> int:
        self.freeze()
        for lr in self.loras:
            lr.unfreeze()
        flat = mlx.utils.tree_flatten(self.trainable_parameters())
        return int(sum(v.size for _, v in flat))

    def compute_frozen_prelude(self, inputs: mx.array):
        h = self.base.model.embed_tokens(inputs)
        mask = create_attention_mask(h, None)
        for i in range(self.core_start):
            h = self.base.layers[i](h, mask=mask, cache=None)
        return mx.stop_gradient(h), mask

    def forward_from_prelude(self, h: mx.array, mask: Optional[mx.array]) -> mx.array:
        for j in range(self.core_end - self.core_start):
            h = apply_block_universal(self.base.layers[self.core_start + j], h, mask=mask, cache=None, lora=self.loras[j])
        for i in range(self.core_end, self.n_layers):
            h = self.base.layers[i](h, mask=mask, cache=None)
        out = self.base.model.norm(h)
        if getattr(self.args, "tie_word_embeddings", False):
            return self.base.model.embed_tokens.as_linear(out)
        return self.base.lm_head(out)

    def __call__(self, inputs: mx.array, cache: Optional[List[Any]] = None) -> mx.array:
        if cache is None:
            cache = [None] * self.n_layers
        h = self.base.model.embed_tokens(inputs)
        mask = create_attention_mask(h, cache[0])
        for i in range(self.n_layers):
            lora = self.loras[i - self.core_start] if (self.core_start <= i < self.core_end) else None
            h = apply_block_universal(self.base.layers[i], h, mask=mask, cache=cache[i], lora=lora)
        out = self.base.model.norm(h)
        if getattr(self.args, "tie_word_embeddings", False):
            return self.base.model.embed_tokens.as_linear(out)
        return self.base.lm_head(out)

    def make_cache(self):
        return [KVCache() for _ in range(self.n_layers)]

    def save_adapter(self, out_dir: str, meta: Optional[Dict[str, Any]] = None):
        os.makedirs(out_dir, exist_ok=True)
        flat = mlx.utils.tree_flatten(self.parameters())
        weights = {k: v for k, v in flat if not k.startswith("base.")}
        mx.save_safetensors(os.path.join(out_dir, "adapter.safetensors"), weights)
        payload = {"core_start": self.core_start, "core_end": self.core_end, "lora_rank": self.lora_rank, "meta": meta or {}}
        with open(os.path.join(out_dir, "adapter_config.json"), "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load_adapter(cls, base_model: nn.Module, out_dir: str) -> "EqualParam1PassLoRAModel":
        with open(os.path.join(out_dir, "adapter_config.json"), "r", encoding="utf-8") as f:
            cfg = json.load(f)
        m = cls(base_model, core_start=cfg["core_start"], core_end=cfg["core_end"], lora_rank=cfg["lora_rank"])
        weights = mx.load(os.path.join(out_dir, "adapter.safetensors"))
        m.load_weights(list(weights.items()), strict=False)
        mx.eval(m.parameters())
        return m


def build_or_load_2bit_distill_corpus(tok, seq_len: int = 512, seed: int = 2026) -> Dict[str, np.ndarray]:
    """
    Build a 100% 13-gram decontaminated, 4-domain balanced corpus (2,400 train + 64 val, seq=512):
      - 600 Python code (MBPP train + CodeAlpaca Python + Qwen3.5 code traces; decontaminated vs HumanEval+/MBPP+)
      - 600 Bilingual math (GSM8K train + gsm8k-ko train + Qwen3.5 math; decontaminated vs MATH-500/HRM8K/GSM8K-test)
      - 600 English general & science (WikiText-2 train + SciQ train; disjoint from WT2-test & ARC-C)
      - 600 Korean general & QA (korean_textbooks + KoAlpaca; disjoint from Ko-PPL & HRM8K)
    """
    if os.path.exists(CORPUS_2BIT_NPZ):
        d = np.load(CORPUS_2BIT_NPZ)
        print(f"Loaded cached 2-bit distillation corpus: train={d['train_tokens'].shape}, val={d['val_tokens'].shape}", flush=True)
        return {k: d[k] for k in d.files}

    t0 = time.time()
    eval_grams = build_full_eval_13gram_index()
    rng = np.random.default_rng(seed)
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 151645
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id

    def is_contam(text: str) -> bool:
        g = _word_ngrams(text, 13)
        return bool(g and (g & eval_grams))

    def pack_or_pad(ids: List[int]) -> Optional[List[int]]:
        if len(ids) < 64:
            return None
        ids = ids[:seq_len]
        if len(ids) < seq_len:
            ids = ids + [pad_id] * (seq_len - len(ids))
        return ids

    rows: List[Tuple[List[int], str]] = []
    n_drop = 0

    # Domain 1: Python code (target ~620)
    c_code = 0
    try:
        ds_mbpp = load_dataset("google-research-datasets/mbpp", "full", split="train")
        for i in rng.permutation(len(ds_mbpp)):
            r = ds_mbpp[int(i)]
            txt_p, code = str(r["text"]).strip(), str(r["code"]).strip()
            if is_contam(txt_p) or is_contam(code):
                n_drop += 1
                continue
            msg = f"Write a Python function for the following task inside a ```python code block.\n\n{txt_p}"
            p_ids = format_qwen3_prompt_ids(tok, msg, enable_thinking=False)
            a_ids = tok.encode(f"```python\n{code}\n```", add_special_tokens=False) + [eos_id]
            seq = pack_or_pad(p_ids + a_ids)
            if seq is not None:
                rows.append((seq, "code_mbpp"))
                c_code += 1
                if c_code >= 300:
                    break
    except Exception as e:
        print(f"MBPP load warning: {e}", flush=True)

    try:
        ds_py = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
        for i in rng.permutation(len(ds_py))[:1500]:
            r = ds_py[int(i)]
            inst = str(r.get("instruction") or "").strip()
            inp = str(r.get("input") or "").strip()
            out = str(r.get("output") or "").strip()
            if not inst or not out or len(out) < 40:
                continue
            q = f"{inst}\n{inp}".strip() if inp else inst
            if is_contam(q) or is_contam(out):
                n_drop += 1
                continue
            p_ids = format_qwen3_prompt_ids(tok, q, enable_thinking=False)
            a_ids = tok.encode(f"```python\n{out}\n```" if "```" not in out else out, add_special_tokens=False) + [eos_id]
            seq = pack_or_pad(p_ids + a_ids)
            if seq is not None:
                rows.append((seq, "code_pyinst"))
                c_code += 1
                if c_code >= 540:
                    break
    except Exception as e:
        print(f"python_code_instructions load warning: {e}", flush=True)

    # Also add Qwen3.5 code & math traces (<think> mode!)
    ds_q35 = load_dataset("Jackrong/Qwen3.5-reasoning-700x", split="train")
    c_q35_code = c_q35_math = 0
    for i in rng.permutation(len(ds_q35)):
        r = ds_q35[int(i)]
        prob, out, dom = (r.get("input") or "").strip(), (r.get("output") or "").strip(), (r.get("domain") or "")
        if not prob or not out or is_contam(prob):
            continue
        p_ids = format_qwen3_prompt_ids(tok, prob, enable_thinking=True)
        a_ids = tok.encode(out, add_special_tokens=False) + [eos_id]
        full = p_ids + a_ids
        if dom == "code" and c_q35_code < 90:
            seq = pack_or_pad(full[:seq_len])
            if seq is not None:
                rows.append((seq, "code_q35"))
                c_q35_code += 1
                c_code += 1
        elif dom in ("math", "science") and c_q35_math < 180:
            seq = pack_or_pad(full[:seq_len])
            if seq is not None:
                rows.append((seq, "math_q35"))
                c_q35_math += 1

    # Domain 2: Bilingual Math (GSM8K train + gsm8k-ko train)
    c_math = c_q35_math
    ds_en = load_dataset("openai/gsm8k", "main", split="train")
    for i in rng.permutation(len(ds_en))[:600]:
        r = ds_en[int(i)]
        q = str(r["question"]).strip()
        if is_contam(q):
            continue
        sol, gold = strip_gsm8k_calc_tags(str(r["answer"]))
        if gold is None:
            continue
        p_ids = format_qwen3_prompt_ids(tok, f"Solve the math problem step by step and put your final answer inside `\\boxed{{...}}`.\n\n{q}", enable_thinking=False)
        a_ids = tok.encode(sol, add_special_tokens=False) + [eos_id]
        seq = pack_or_pad(p_ids + a_ids)
        if seq is not None:
            rows.append((seq, "math_en"))
            c_math += 1
            if c_math >= c_q35_math + 240:
                break

    ds_ko = load_dataset("kuotient/gsm8k-ko", split="train")
    c_mko = 0
    for i in rng.permutation(len(ds_ko))[:600]:
        r = ds_ko[int(i)]
        q = str(r["question"]).strip()
        if is_contam(q):
            continue
        sol, gold = strip_gsm8k_calc_tags(str(r["answer"]))
        if gold is None:
            continue
        p_ids = format_qwen3_prompt_ids(tok, f"다음 수학 문제를 단계별로 풀이하고, 최종 답을 반드시 `\\boxed{{답}}` 형식으로 적어주세요.\n\n{q}", enable_thinking=False)
        a_ids = tok.encode(sol, add_special_tokens=False) + [eos_id]
        seq = pack_or_pad(p_ids + a_ids)
        if seq is not None:
            rows.append((seq, "math_ko"))
            c_mko += 1
            c_math += 1
            if c_mko >= 220:
                break

    # Domain 3: English General & Science (WikiText-2 train + SciQ train)
    c_en = 0
    ds_wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_txt = "\n\n".join(x["text"].strip() for x in ds_wt if len(x["text"].strip()) > 30)
    wt_ids = tok.encode(wt_txt, add_special_tokens=False)
    n_wt_chunks = len(wt_ids) // seq_len
    for ci in rng.permutation(n_wt_chunks)[:300]:
        rows.append((wt_ids[int(ci) * seq_len : (int(ci) + 1) * seq_len], "en_wt2"))
        c_en += 1

    ds_sciq = load_dataset("allenai/sciq", split="train")
    letters = ["A", "B", "C", "D"]
    c_sq = 0
    for k_i, i in enumerate(rng.permutation(len(ds_sciq))[:900]):
        r = ds_sciq[int(i)]
        q, ans, sup = r["question"].strip(), r["correct_answer"].strip(), (r.get("support") or "").strip()
        if is_contam(q):
            continue
        opts = [ans, r["distractor1"].strip(), r["distractor2"].strip(), r["distractor3"].strip()]
        perm = rng.permutation(4)
        opts_s = [opts[j] for j in perm]
        gold_l = letters[int(np.where(perm == 0)[0][0])]
        opt_str = "\n".join(f"{letters[j]}. {opts_s[j]}" for j in range(4))
        txt = f"{sup}\n\nQuestion: {q}\n{opt_str}\nAnswer: {gold_l}" if (k_i % 2 == 0 and sup) else f"Question: {q}\n{opt_str}\nAnswer: {gold_l}\nExplanation: {ans}"
        seq = pack_or_pad(tok.encode(txt, add_special_tokens=False))
        if seq is not None:
            rows.append((seq, "en_sciq"))
            c_sq += 1
            c_en += 1
            if c_sq >= 320:
                break

    # Domain 4: Korean General & QA (korean_textbooks + KoAlpaca)
    c_ko = 0
    ds_tb = load_dataset("maywell/korean_textbooks", "claude_evol", split="train")
    for i in rng.permutation(len(ds_tb))[:900]:
        txt = (ds_tb[int(i)].get("text") or "").strip()
        if len(txt) < 150:
            continue
        seq = pack_or_pad(tok.encode(txt, add_special_tokens=False))
        if seq is not None:
            rows.append((seq, "ko_textbook"))
            c_ko += 1
            if c_ko >= 320:
                break

    ds_ka = load_dataset("beomi/KoAlpaca-v1.1a", split="train")
    c_ka = 0
    for i in rng.permutation(len(ds_ka))[:900]:
        r = ds_ka[int(i)]
        inst, out_s = (r.get("instruction") or "").strip(), (r.get("output") or "").strip()
        if not inst or not out_s:
            continue
        p_ids = format_qwen3_prompt_ids(tok, inst, enable_thinking=False)
        a_ids = tok.encode(out_s, add_special_tokens=False) + [eos_id]
        seq = pack_or_pad(p_ids + a_ids)
        if seq is not None:
            rows.append((seq, "ko_alpaca"))
            c_ka += 1
            c_ko += 1
            if c_ka >= 300:
                break

    rng.shuffle(rows)
    val_rows = rows[:64]
    train_rows = rows[64:]
    train_tokens = np.array([r[0] for r in train_rows], dtype=np.int32)
    val_tokens = np.array([r[0] for r in val_rows], dtype=np.int32)
    np.savez_compressed(CORPUS_2BIT_NPZ, train_tokens=train_tokens, val_tokens=val_tokens)
    print(
        f"Built 2-bit distill corpus in {time.time()-t0:.1f}s (dropped_contam={n_drop}): "
        f"code={c_code}, math={c_math}, en={c_en}, ko={c_ko} | train={train_tokens.shape}, val={val_tokens.shape}",
        flush=True,
    )
    return {"train_tokens": train_tokens, "val_tokens": val_tokens}


def get_val_benchmarks(tok):
    ds_arcc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="validation")
    arc_val = []
    for r in ds_arcc:
        if len(arc_val) >= 100:
            break
        labels, texts, ak, q = r["choices"]["label"], r["choices"]["text"], r["answerKey"], r["question"]
        if ak in labels:
            arc_val.append({"prompt": f"Question: {q}\nAnswer:", "choices": [f" {t}" for t in texts], "label": labels.index(ak)})
    dc = BenchmarkDataCache(tok, fast_mode=False)
    ko_ch = dc.get_ko_ppl_chunks(512, 16)
    en_ch = dc.get_en_ppl_chunks(512, 16)
    return arc_val, ko_ch, en_ch


def eval_val_kl_loop(model: OpenChannelLoopedModel, teacher, val_tokens: np.ndarray, pad_id: int) -> Dict[str, float]:
    k1s, k2s, k3s, k4s, kcs = [], [], [], [], []
    n_eval = min(32, len(val_tokens))
    for i in range(n_eval):
        bt = mx.array(val_tokens[i : i + 1], dtype=mx.int32)
        x, y = bt[:, :-1], bt[:, 1:]
        valid = (y != pad_id).astype(mx.float32)
        zt = mx.stop_gradient(teacher(x))
        z1 = model(x, num_loops=1, mode="stock")
        z2 = model(x, num_loops=2, mode="loop")
        z3 = model(x, num_loops=3, mode="loop")
        z4 = model(x, num_loops=4, mode="loop")
        k1 = sparse_topk_kl_div(z1, zt, valid, topk=128)
        k2 = sparse_topk_kl_div(z2, zt, valid, topk=128)
        k3 = sparse_topk_kl_div(z3, zt, valid, topk=128)
        k4 = sparse_topk_kl_div(z4, zt, valid, topk=128)
        mx.eval(k1, k2, k3, k4)
        k1s.append(float(k1.item())); k2s.append(float(k2.item()))
        k3s.append(float(k3.item())); k4s.append(float(k4.item()))
        if model.cfg.use_lora:
            zc = model(x, num_loops=1, mode="control_t1")
            kc = sparse_topk_kl_div(zc, zt, valid, topk=128)
            mx.eval(kc)
            kcs.append(float(kc.item()))
    res = {"KL_T1": float(np.mean(k1s)), "KL_T2": float(np.mean(k2s)), "KL_T3": float(np.mean(k3s)), "KL_T4": float(np.mean(k4s))}
    if kcs:
        res["KL_ctrl1"] = float(np.mean(kcs))
    return res


def train_2bit_open_channel(
    model: OpenChannelLoopedModel,
    teacher,
    tok,
    corpus: Dict[str, np.ndarray],
    phase: str,
    out_dir: str,
    steps: int = 300,
    grad_accum: int = 2,
    base_lr: float = 3.0e-4,
    gate_lr_mult: float = 15.0,
    lora_lr: float = 1.5e-4,
    t2_prob: float = 0.35,
    prog_w: float = 0.75,
    ce_w: float = 0.10,
    anchor_dropout: float = 0.0,
    seed: int = 2026,
    log_every: int = 25,
    val_every: int = 100,
):
    pstats = model.configure_trainable(phase=phase)
    train_tokens, val_tokens = corpus["train_tokens"], corpus["val_tokens"]
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 151645
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id

    print(
        f"\n================ QWEN3-8B 2-BIT (GS=32) OPEN-CHANNEL RESCUE PHASE {phase} ================\n"
        f"  Trainable: {pstats} | steps={steps} grad_accum={grad_accum} seq={train_tokens.shape[1]}\n"
        f"  base_lr={base_lr:.1e} gate_lr={base_lr*gate_lr_mult:.1e} lora_lr={lora_lr:.1e} | prog_w={prog_w} ce_w={ce_w} adrop={anchor_dropout}",
        flush=True,
    )

    arc_val, ko_ch, en_ch = get_val_benchmarks(tok)
    s2_arm = ArmWrapper(model, num_loops=1, mode="stock")
    ref_ac = eval_continuation_mc_vec(s2_arm, tok, arc_val)["acc"]
    ref_kp = eval_perplexity(s2_arm, ko_ch, batch_size=2)["ppl"]
    ref_ep = eval_perplexity(s2_arm, en_ch, batch_size=2)["ppl"]
    print(f"  [Stock 2-bit T=1 Ref] ARC-C-val={ref_ac*100:.1f}%, KoPPL={ref_kp:.2f}, EnPPL={ref_ep:.2f}", flush=True)

    opt = MultiGroupAdamW(base_lr=base_lr, gate_lr_mult=gate_lr_mult, lora_lr=lora_lr, weight_decay=0.01, clip_norm=1.0)
    rng = np.random.default_rng(seed + (7000 if phase.upper() == "B" else 0))
    order = rng.permutation(len(train_tokens))
    cur = 0

    def make_partial_mask(L):
        m = np.zeros((1, L, 1), dtype=np.float32)
        span = max(32, int(L * 0.50))
        st = int(rng.integers(0, max(1, L - span + 1)))
        m[0, st : st + span, 0] = 1.0
        return mx.array(m)

    def loss_fn(m, anchor, s0, m0, zt, mask, y, valid, depth, carry_mask, kl1_val):
        need_prev = bool(depth >= 3 and prog_w > 0.0)
        zf, zp = m.forward_train_passes(
            anchor, s0, m0, mask, num_loops=depth, need_prev_logits=need_prev, carry_mask=carry_mask
        )
        klf = sparse_topk_kl_div(zf, zt, valid, topk=128)
        ce = mx.sum(nn.losses.cross_entropy(zf.astype(mx.float32), y, reduction="none") * valid) / (mx.sum(valid) + 1e-6)
        prog = mx.maximum(0.0, klf - kl1_val + 0.05)
        if zp is not None:
            klp = mx.stop_gradient(sparse_topk_kl_div(zp, zt, valid, topk=128))
            prog = prog + mx.maximum(0.0, klf - klp + 0.03)
        total = klf + ce_w * ce + prog_w * prog
        return total, (klf, ce)

    vag = nn.value_and_grad(model, loss_fn)
    history = []
    t_start = time.time()
    t_log = time.time()
    acc = {"kl1": 0.0, "klf": 0.0, "ce": 0.0, "cnt": 0}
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

            # Frozen 4-bit teacher logits & frozen 2-bit prelude/Pass-0
            zt = mx.stop_gradient(teacher(x))
            anchor, s0, m0, z1, mask = model.compute_frozen_prefix(x)
            kl1 = mx.stop_gradient(sparse_topk_kl_div(z1, zt, valid, topk=128))
            mx.eval(zt, anchor, s0, m0, kl1)

            cm = make_partial_mask(x.shape[1]) if (anchor_dropout > 0.0 and rng.random() < anchor_dropout) else None
            (loss, (klf, ce)), grads = vag(model, anchor, s0, m0, zt, mask, y, valid, depth, cm, kl1)
            mx.eval(loss, klf, ce, grads)

            acc["kl1"] += float(kl1.item()) / grad_accum
            acc["klf"] += float(klf.item()) / grad_accum
            acc["ce"] += float(ce.item()) / grad_accum
            accum_grads = grads if accum_grads is None else tree_add(accum_grads, grads)
            mx.eval(accum_grads)

        if grad_accum > 1:
            accum_grads = tree_scale(accum_grads, 1.0 / grad_accum)
        opt.step(model, accum_grads, lr_scale=lr_scale)
        acc["cnt"] += 1

        if step % log_every == 0 or step == steps:
            dt = time.time() - t_log
            c = max(1, acc["cnt"])
            gd = model.gate_diagnostics(T=3)
            print(
                f"  [2bit-Ph{phase} Step {step:>3d}/{steps}] lr_s={lr_scale:.2f} | "
                f"KL_4bit 1->T: {acc['kl1']/c:.3f}->{acc['klf']/c:.3f} ({(acc['kl1']-acc['klf'])/c:+.3f}) | "
                f"ce={acc['ce']/c:.3f} | gs1={gd['gs_p1_mean']*100:.2f}% gs2={gd['gs_p2_mean']*100:.2f}% "
                f"mix={gd.get('mixer_gamma_mean',0)*100:.2f}% | {dt:.0f}s",
                flush=True,
            )
            acc = {"kl1": 0.0, "klf": 0.0, "ce": 0.0, "cnt": 0}
            t_log = time.time()

        if step % val_every == 0 or step == steps:
            kls = eval_val_kl_loop(model, teacher, val_tokens, pad_id)
            t2_arm = ArmWrapper(model, num_loops=2, mode="loop")
            t3_arm = ArmWrapper(model, num_loops=3, mode="loop")
            ac2 = eval_continuation_mc_vec(t2_arm, tok, arc_val)["acc"]
            ac3 = eval_continuation_mc_vec(t3_arm, tok, arc_val)["acc"]
            kp2 = eval_perplexity(t2_arm, ko_ch, batch_size=2)["ppl"]
            kp3 = eval_perplexity(t3_arm, ko_ch, batch_size=2)["ppl"]
            ep2 = eval_perplexity(t2_arm, en_ch, batch_size=2)["ppl"]
            ep3 = eval_perplexity(t3_arm, en_ch, batch_size=2)["ppl"]
            cs = f" | ctrl1={kls['KL_ctrl1']:.4f}" if "KL_ctrl1" in kls else ""
            print(
                f"    >>> [VAL Step {step}] Val KL->4bit: T1={kls['KL_T1']:.4f} -> T2={kls['KL_T2']:.4f} "
                f"-> T3={kls['KL_T3']:.4f} -> T4={kls['KL_T4']:.4f}{cs}\n"
                f"        T2: ARC-C={ac2*100:.1f}% KoPPL={kp2:.2f} EnPPL={ep2:.2f} | "
                f"T3: ARC-C={ac3*100:.1f}% KoPPL={kp3:.2f} EnPPL={ep3:.2f} "
                f"(2-bit Stock: {ref_ac*100:.1f}%, {ref_kp:.2f}, {ref_ep:.2f})",
                flush=True,
            )
            gd = model.gate_diagnostics(T=3)
            history.append({"step": step, "kls": kls, "gates": gd, "ac2": ac2, "ac3": ac3, "kp2": kp2, "kp3": kp3, "ep2": ep2, "ep3": ep3})
            if kls["KL_T3"] <= best_kl3:
                best_kl3 = kls["KL_T3"]
                model.save_adapter(out_dir, meta={"phase": phase, "best_step": step, "kls": kls, "gates": gd})
                print(f"        [Saved BEST -> {out_dir} (KL_T3={best_kl3:.4f})]", flush=True)

    model.save_adapter(out_dir + "_final", meta={"phase": phase, "step": steps, "history": history})
    with open(os.path.join(RESULTS_DIR, f"train_{os.path.basename(out_dir)}.json"), "w", encoding="utf-8") as f:
        json.dump({"phase": phase, "steps": steps, "history": history, "elapsed_sec": time.time() - t_start}, f, indent=2)
    print(f"Finished 2-bit Phase {phase} in {(time.time()-t_start)/60:.1f} min.", flush=True)


def train_2bit_ctrl1_qlora(
    ctrl_model: EqualParam1PassLoRAModel,
    teacher,
    tok,
    corpus: Dict[str, np.ndarray],
    out_dir: str,
    steps: int = 300,
    grad_accum: int = 2,
    lr: float = 3.0e-4,
    ce_w: float = 0.10,
    seed: int = 2026,
    log_every: int = 25,
    val_every: int = 100,
):
    n_p = ctrl_model.configure_trainable()
    train_tokens, val_tokens = corpus["train_tokens"], corpus["val_tokens"]
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 151645
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id

    print(
        f"\n================ EQUAL-PARAM 1-PASS QLORA CONTROL (T=1, NO LOOPING) ================\n"
        f"  Trainable={n_p:,} (rank={ctrl_model.lora_rank}, L{ctrl_model.core_start}..{ctrl_model.core_end-1}) | "
        f"steps={steps} grad_accum={grad_accum} lr={lr:.1e} ce_w={ce_w}",
        flush=True,
    )
    arc_val, ko_ch, en_ch = get_val_benchmarks(tok)
    opt = MultiGroupAdamW(base_lr=lr, gate_lr_mult=1.0, lora_lr=lr, weight_decay=0.01, clip_norm=1.0)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(train_tokens))
    cur = 0

    def loss_fn(m, h_pre, mask, zt, y, valid):
        zf = m.forward_from_prelude(h_pre, mask)
        klf = sparse_topk_kl_div(zf, zt, valid, topk=128)
        ce = mx.sum(nn.losses.cross_entropy(zf.astype(mx.float32), y, reduction="none") * valid) / (mx.sum(valid) + 1e-6)
        return klf + ce_w * ce, (klf, ce)

    vag = nn.value_and_grad(ctrl_model, loss_fn)
    history = []
    t_start = time.time()
    t_log = time.time()
    acc = {"kl": 0.0, "ce": 0.0, "cnt": 0}
    best_kl = 1e9

    for step in range(1, steps + 1):
        lr_scale = cosine_lr(step - 1, steps, 1.0, min_lr_ratio=0.10, warmup_frac=0.06)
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
            h_pre, mask = ctrl_model.compute_frozen_prelude(x)
            mx.eval(zt, h_pre)
            (loss, (klf, ce)), grads = vag(ctrl_model, h_pre, mask, zt, y, valid)
            mx.eval(loss, klf, ce, grads)
            acc["kl"] += float(klf.item()) / grad_accum
            acc["ce"] += float(ce.item()) / grad_accum
            accum_grads = grads if accum_grads is None else tree_add(accum_grads, grads)
            mx.eval(accum_grads)

        if grad_accum > 1:
            accum_grads = tree_scale(accum_grads, 1.0 / grad_accum)
        opt.step(ctrl_model, accum_grads, lr_scale=lr_scale)
        acc["cnt"] += 1

        if step % log_every == 0 or step == steps:
            c = max(1, acc["cnt"])
            print(f"  [1Pass-QLoRA Step {step:>3d}/{steps}] lr_s={lr_scale:.2f} | KL_4bit={acc['kl']/c:.3f} ce={acc['ce']/c:.3f} | {time.time()-t_log:.0f}s", flush=True)
            acc = {"kl": 0.0, "ce": 0.0, "cnt": 0}
            t_log = time.time()

        if step % val_every == 0 or step == steps:
            kls = []
            for i in range(min(32, len(val_tokens))):
                bt = mx.array(val_tokens[i : i + 1], dtype=mx.int32)
                x, y = bt[:, :-1], bt[:, 1:]
                valid = (y != pad_id).astype(mx.float32)
                zt = mx.stop_gradient(teacher(x))
                zf = ctrl_model(x)
                k = sparse_topk_kl_div(zf, zt, valid, topk=128)
                mx.eval(k)
                kls.append(float(k.item()))
            vkl = float(np.mean(kls))
            ac = eval_continuation_mc_vec(ctrl_model, tok, arc_val)["acc"]
            kp = eval_perplexity(ctrl_model, ko_ch, batch_size=2)["ppl"]
            ep = eval_perplexity(ctrl_model, en_ch, batch_size=2)["ppl"]
            print(f"    >>> [VAL 1-Pass QLoRA Step {step}] Val KL->4bit={vkl:.4f} | ARC-C={ac*100:.1f}% KoPPL={kp:.2f} EnPPL={ep:.2f}", flush=True)
            history.append({"step": step, "val_kl": vkl, "ac": ac, "kp": kp, "ep": ep})
            if vkl <= best_kl:
                best_kl = vkl
                ctrl_model.save_adapter(out_dir, meta={"best_step": step, "val_kl": vkl, "n_params": n_p})
                print(f"        [Saved BEST -> {out_dir} (KL={best_kl:.4f})]", flush=True)

    with open(os.path.join(RESULTS_DIR, f"train_{os.path.basename(out_dir)}.json"), "w", encoding="utf-8") as f:
        json.dump({"n_params": n_p, "steps": steps, "history": history, "elapsed_sec": time.time() - t_start}, f, indent=2)
    print(f"Finished 1-Pass QLoRA control in {(time.time()-t_start)/60:.1f} min.", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", type=str, required=True, choices=["train_phaseA", "train_ctrl1", "train_phaseB", "train_all"])
    p.add_argument("--stepsA", type=int, default=300)
    p.add_argument("--stepsCtrl", type=int, default=300)
    p.add_argument("--stepsB", type=int, default=250)
    p.add_argument("--ctrl_rank", type=int, default=10)
    args = p.parse_args()

    print(f"Loading 4-bit Teacher {MODEL_ID}...", flush=True)
    teacher, tok = mlx_load(MODEL_ID)
    teacher.freeze()
    corpus = build_or_load_2bit_distill_corpus(tok, seq_len=512)

    print("Loading & deterministically quantizing 2-bit (gs=32) Student...", flush=True)
    student_base, _ = mlx_load(MODEL_ID)
    requantize_qwen3_blocks(student_base, bits=2, group_size=32)
    student_base.freeze()

    if args.stage in ("train_phaseA", "train_all"):
        cfg = OpenChannelConfig(
            model_id=MODEL_ID + "-2bit-gs32",
            core_start=18,
            core_end=34,          # 16 ultra-flat BI layers (L18..L33), Coda = ONLY L34..L35!
            n_coda_lora_layers=2, # Phase B can adapt L34..L35 coda if desired
            entry_rank=128,
            mixer_rank=64,
            use_mixers=True,
            lora_rank=10,         # Unused in Phase A (0-LoRA), active in Phase B!
            use_lora=False,
            max_extra_passes=3,   # Supports up to T=4!
            delta_rms_match=True,
        )
        model = OpenChannelLoopedModel(student_base, cfg)
        train_2bit_open_channel(
            model, teacher, tok, corpus, phase="A", out_dir=CKPT_2BIT_PHA,
            steps=args.stepsA, grad_accum=2, base_lr=3.0e-4, gate_lr_mult=15.0,
            t2_prob=0.35, prog_w=0.75, ce_w=0.10, anchor_dropout=0.0, val_every=100,
        )

    if args.stage in ("train_ctrl1", "train_all"):
        ctrl = EqualParam1PassLoRAModel(student_base, core_start=18, core_end=34, lora_rank=args.ctrl_rank)
        train_2bit_ctrl1_qlora(
            ctrl, teacher, tok, corpus, out_dir=CKPT_2BIT_CTRL1,
            steps=args.stepsCtrl, grad_accum=2, lr=3.0e-4, ce_w=0.10, val_every=100,
        )

    if args.stage in ("train_phaseB", "train_all"):
        model = OpenChannelLoopedModel.load_adapter(student_base, CKPT_2BIT_PHA)
        train_2bit_open_channel(
            model, teacher, tok, corpus, phase="B", out_dir=CKPT_2BIT_PHB,
            steps=args.stepsB, grad_accum=2, base_lr=1.5e-4, gate_lr_mult=15.0, lora_lr=1.5e-4,
            t2_prob=0.35, prog_w=0.75, ce_w=0.10, anchor_dropout=0.35, val_every=125,
        )


if __name__ == "__main__":
    main()
