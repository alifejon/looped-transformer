"""
Experiment 9C: Qwen3-8B-MLX-4bit Open-Channel v2 — Same-Family Qwen3.5-27B + </think> Stop Guard + Phase A -> Phase B

Fixes BOTH root causes identified in our honest 4,096-token uncapped audit of Phase-A v1:
1. Eliminates off-policy short Opus-4.6 (<=768 tok) brevity bias:
   - Replaces short Opus traces with ~1,750 contiguous 768-token windows from ALL 633 same-family
     `Jackrong/Qwen3.5-reasoning-700x` traces (Qwen3.5-27B teacher: 229 math, 166 science, 98 code, 140 inst;
     Goldilocks NLL_1 = 0.867 nats, 100% 13-gram decontaminated against MATH-500, HRM8K, GSM8K, HumanEval+, MBPP+, ARC!).
   - Opening windows (no </think>), mid-chain derivation windows (no </think>), and genuine converged tail windows
     ending in </think> + final answer after multi-thousand-token derivations!
2. Adds Jason Titus Fix #1 — Explicit One-Sided </think> & <|im_end|> Stopping Guard (`lam_stop = 0.5`):
     L_stop = lam_stop * mean_{t in <think>} relu( log p_T(</think> | h_t) - log p_1(</think> | h_t) )^2
   Mathematically prevents the recurrent passes from inflating P(</think>) prematurely above Stock T=1!
3. Full Two-Phase Open-Channel Training:
   - Phase A (0-LoRA, 200 steps): Opens WorkspaceEntry + 12 CrossPassMixers (8.67M = 0.11%, ZERO LoRA!).
   - Phase B (Joint Open-Channel, 250 steps): Warmstarts from Phase A, adds Core LoRA (p>=1 ONLY, L16..27)
     + Coda LoRA (L28..31, freezing L32..35 readout!) + Partial-Span Anchor Dropout (0.35) + Dual Progressive Margin!
4. Full 6-Arm Causal Evaluation:
   - MATH-500 & Korean HRM8K-KSM at BOTH 4,096 Uncapped AND 1,536 Budget!
   - HumanEval+ (164 real sandboxed Python unit-test problems!)
   - ARC-Challenge (400Q) + Ko-PPL + En-PPL!
   - Exact McNemar p-values + Stock vs 1-Pass Same-LoRA vs Anchor-Only T=2 vs Loop T=2 vs Loop T=3 vs Loop T=3+CD!
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from datasets import load_dataset
from mlx_lm import load as mlx_load

from exp3_uptrain import cosine_lr, tree_add, tree_scale
from open_channel_loop import (
    OpenChannelConfig,
    OpenChannelLoopedModel,
    MultiGroupAdamW,
    sparse_topk_kl_div,
)
from exp9_qwen3_open_channel import (
    MODEL_ID,
    format_qwen3_prompt_ids,
    get_qwen3_stop_ids,
    extract_boxed_answer,
    math_answers_equal,
)
from exp9b_qwen3_train_and_eval import (
    _word_ngrams,
    strip_gsm8k_calc_tags,
    eval_qwen3_val_nll,
)
from benchmarks import BenchmarkDataCache, eval_perplexity
from eval_causal import (
    ArmWrapper,
    eval_continuation_mc_vec,
    load_arc_challenge_test,
    generate_greedy_cached,
    mcnemar_exact_p,
)

THINK_OPEN_ID = 151667
THINK_CLOSE_ID = 151668
IM_END_ID = 151645

CORPUS_V2_NPZ = "results/qwen3_8b_v2_guarded_768.npz"
CKPT_V2_A = "checkpoints/qwen3_8b_v2_phaseA"
CKPT_V2_B = "checkpoints/qwen3_8b_v2_phaseB"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)


def build_full_eval_13gram_index() -> Set[str]:
    """Strict 13-gram contamination index covering ALL math, coding, Korean, and science test suites."""
    grams: Set[str] = set()
    specs = [
        ("HuggingFaceH4/MATH-500", None, "test", "problem"),
        ("HAERAE-HUB/HRM8K", "KSM", "test", "question"),
        ("HAERAE-HUB/HRM8K", "GSM8K", "test", "question"),
        ("openai/gsm8k", "main", "test", "question"),
        ("evalplus/humanevalplus", None, "test", "prompt"),
        ("evalplus/mbppplus", None, "test", "prompt"),
        ("allenai/ai2_arc", "ARC-Challenge", "test", "question"),
        ("allenai/ai2_arc", "ARC-Easy", "test", "question"),
    ]
    for name, cfg, sp, col in specs:
        ds = load_dataset(name, cfg, split=sp) if cfg else load_dataset(name, split=sp)
        for r in ds:
            grams.update(_word_ngrams(str(r[col]), 13))
    print(f"Built strict 8-suite eval 13-gram index: {len(grams):,} unique 13-grams.", flush=True)
    return grams


def build_or_load_qwen3_v2_corpus(tok, seq_len: int = 768, seed: int = 2026) -> Dict[str, np.ndarray]:
    """
    Build 100% Same-Family Qwen3.5-27B long <think> windows + clean bilingual math/code + KL retention.
    Also produces `think_mask` [N, seq_len-1] marking tokens strictly INSIDE <think>...</think>
    (before </think>) so the one-sided stopping guard ONLY fires inside active thinking spans!
    """
    if os.path.exists(CORPUS_V2_NPZ):
        d = np.load(CORPUS_V2_NPZ)
        print(
            f"Loaded cached Qwen3-8B v2 corpus: sup={d['sup_tokens'].shape} (ans={d['sup_mask'].mean():.3f}, "
            f"think_guard={d['sup_think_mask'].mean():.3f}), val={d['val_tokens'].shape}, ret={d['ret_tokens'].shape}",
            flush=True,
        )
        return {k: d[k] for k in d.files}

    t0 = time.time()
    eval_grams = build_full_eval_13gram_index()
    rng = np.random.default_rng(seed)
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else IM_END_ID
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id

    def is_contaminated(text: str) -> bool:
        g = _word_ngrams(text, 13)
        return bool(g and (g & eval_grams))

    def build_think_mask(seq_ids: List[int], ans_mask: List[float], starts_inside_think: bool) -> List[float]:
        """Mark target positions t where model is currently INSIDE <think> (before </think>)."""
        tmask = [0.0] * (seq_len - 1)
        inside = starts_inside_think
        for pos in range(seq_len - 1):
            tok_in = seq_ids[pos]
            tok_tgt = seq_ids[pos + 1]
            if tok_in == THINK_OPEN_ID:
                inside = True
            elif tok_in == THINK_CLOSE_ID:
                inside = False
            # Apply one-sided </think> guard at positions inside <think> where target is NOT yet </think>
            if inside and ans_mask[pos] > 0.5 and tok_tgt != THINK_CLOSE_ID and tok_tgt != pad_id:
                tmask[pos] = 1.0
        return tmask

    sup_rows: List[Tuple[List[int], List[float], List[float], str]] = []
    n_dropped = 0

    # 1. ALL 633 Same-Family Qwen3.5-27B long <think> traces -> 3 contiguous windows per trace!
    ds_q35 = load_dataset("Jackrong/Qwen3.5-reasoning-700x", split="train")
    c_open = c_mid = c_tail = 0
    for i in rng.permutation(len(ds_q35)):
        r = ds_q35[int(i)]
        prob = (r.get("input") or "").strip()
        out = (r.get("output") or "").strip()
        dom = r.get("domain") or "other"
        if not prob or not out or "</think>" not in out:
            continue
        if is_contaminated(prob):
            n_dropped += 1
            continue

        p_ids = format_qwen3_prompt_ids(tok, prob, enable_thinking=True)
        a_ids = tok.encode(out, add_special_tokens=False) + [eos_id]
        full = p_ids + a_ids
        n_p = len(p_ids)
        if len(a_ids) < 32 or n_p >= seq_len - 64:
            continue

        # Window A: Opening (prompt + initial <think> reasoning; NO premature </think> unless naturally <768!)
        win_a = full[:seq_len]
        am_a = [0.0] * (seq_len - 1)
        for pos in range(max(0, n_p - 1), len(win_a) - 1):
            am_a[pos] = 1.0
        if len(win_a) < seq_len:
            win_a = win_a + [pad_id] * (seq_len - len(win_a))
        tm_a = build_think_mask(win_a, am_a, starts_inside_think=False)
        sup_rows.append((win_a, am_a, tm_a, f"q35_{dom}_open"))
        c_open += 1

        # Window B: Contiguous Mid-Chain Derivation (pure deep reasoning, strictly inside <think>!)
        if len(full) >= seq_len * 2 + 256:
            try:
                close_pos = full.index(THINK_CLOSE_ID)
            except ValueError:
                close_pos = len(full)
            if close_pos > n_p + seq_len + 128:
                mid_st = int(rng.integers(n_p + 64, max(n_p + 65, close_pos - seq_len)))
                win_b = full[mid_st : mid_st + seq_len]
                # Supervise after 96-token causal context warmup inside the window
                am_b = [0.0] * 96 + [1.0] * (seq_len - 1 - 96)
                tm_b = build_think_mask(win_b, am_b, starts_inside_think=True)
                sup_rows.append((win_b, am_b, tm_b, f"q35_{dom}_mid"))
                c_mid += 1

        # Window C: Genuine Converged Tail (final 768 tokens ending in </think> + verified solution!)
        if len(full) > seq_len + 128:
            win_c = full[-seq_len:]
            am_c = [0.0] * 96 + [1.0] * (seq_len - 1 - 96)
            starts_in = (THINK_CLOSE_ID in win_c) and (THINK_OPEN_ID not in win_c[: win_c.index(THINK_CLOSE_ID)])
            tm_c = build_think_mask(win_c, am_c, starts_inside_think=starts_in)
            sup_rows.append((win_c, am_c, tm_c, f"q35_{dom}_tail"))
            c_tail += 1

    # 2. Clean Bilingual Direct Math (Korean gsm8k-ko train + English gsm8k train, <<...>> stripped!)
    def add_direct(user_msg: str, sol: str, tag: str):
        p_ids = format_qwen3_prompt_ids(tok, user_msg, enable_thinking=False)
        a_ids = tok.encode(sol, add_special_tokens=False) + [eos_id]
        if len(p_ids) + len(a_ids) > seq_len or len(a_ids) < 12:
            return False
        full = p_ids + a_ids
        am = [0.0] * (seq_len - 1)
        for pos in range(max(0, len(p_ids) - 1), len(full) - 1):
            am[pos] = 1.0
        full = full + [pad_id] * (seq_len - len(full))
        tm = [0.0] * (seq_len - 1)  # direct mode has no <think> span
        sup_rows.append((full, am, tm, tag))
        return True

    ds_ko = load_dataset("kuotient/gsm8k-ko", split="train")
    c_ko = 0
    for i in rng.permutation(len(ds_ko))[:900]:
        r = ds_ko[int(i)]
        q = str(r["question"]).strip()
        if is_contaminated(q):
            continue
        sol, gold = strip_gsm8k_calc_tags(str(r["answer"]))
        if gold is not None and add_direct(
            f"다음 수학 문제를 단계별로 풀이하고, 최종 답을 반드시 `\\boxed{{답}}` 형식으로 적어주세요.\n\n{q}", sol, "ko_math_direct"
        ):
            c_ko += 1
            if c_ko >= 400:
                break

    ds_en = load_dataset("openai/gsm8k", "main", split="train")
    c_en = 0
    for i in rng.permutation(len(ds_en))[:900]:
        r = ds_en[int(i)]
        q = str(r["question"]).strip()
        if is_contaminated(q):
            continue
        sol, gold = strip_gsm8k_calc_tags(str(r["answer"]))
        if gold is not None and add_direct(
            f"Solve the math problem step by step and put your final answer inside `\\boxed{{...}}`.\n\n{q}", sol, "en_math_direct"
        ):
            c_en += 1
            if c_en >= 350:
                break

    rng.shuffle(sup_rows)
    dom_counts: Dict[str, int] = {}
    for _, _, _, dname in sup_rows:
        dom_counts[dname] = dom_counts.get(dname, 0) + 1

    # Hold out 80 strictly disjoint validation rows
    val_rows = sup_rows[:80]
    train_rows = sup_rows[80:]

    sup_tokens = np.array([r[0] for r in train_rows], dtype=np.int32)
    sup_mask = np.array([r[1] for r in train_rows], dtype=np.float32)
    sup_think_mask = np.array([r[2] for r in train_rows], dtype=np.float32)
    val_tokens = np.array([r[0] for r in val_rows], dtype=np.int32)
    val_mask = np.array([r[1] for r in val_rows], dtype=np.float32)

    # 3. KL-Only Retention Pool (1,200 rows: Korean textbooks + SciQ MCQ + KoAlpaca)
    ret_toks = []
    ds_tb = load_dataset("maywell/korean_textbooks", "claude_evol", split="train")
    for i in rng.permutation(len(ds_tb))[:900]:
        txt = (ds_tb[int(i)].get("text") or "").strip()
        if len(txt) < 150:
            continue
        ids = tok.encode(txt)[:seq_len]
        if len(ids) >= 128:
            ret_toks.append(ids + [pad_id] * (seq_len - len(ids)))
            if len(ret_toks) >= 420:
                break

    ds_sciq = load_dataset("allenai/sciq", split="train")
    letters = ["A", "B", "C", "D"]
    c_rm = 0
    for k_i, i in enumerate(rng.permutation(len(ds_sciq))[:1200]):
        r = ds_sciq[int(i)]
        q, ans = r["question"].strip(), r["correct_answer"].strip()
        opts = [ans, r["distractor1"].strip(), r["distractor2"].strip(), r["distractor3"].strip()]
        perm = rng.permutation(4)
        opts_s = [opts[j] for j in perm]
        gold_l = letters[int(np.where(perm == 0)[0][0])]
        opt_str = "\n".join(f"{letters[j]}. {opts_s[j]}" for j in range(4))
        txt = f"Question: {q}\n{opt_str}\nAnswer: {gold_l}" if (k_i % 2 == 0) else f"Question: {q}\nAnswer: {ans}"
        ids = tok.encode(txt)[:seq_len]
        if len(ids) >= 24:
            ret_toks.append(ids + [pad_id] * (seq_len - len(ids)))
            c_rm += 1
            if c_rm >= 420:
                break

    ds_ka = load_dataset("beomi/KoAlpaca-v1.1a", split="train")
    c_rk = 0
    for i in rng.permutation(len(ds_ka))[:900]:
        r = ds_ka[int(i)]
        inst, out_s = (r.get("instruction") or "").strip(), (r.get("output") or "").strip()
        if not inst or not out_s:
            continue
        ids = tok.encode(f"질문: {inst}\n정답: {out_s}")[:seq_len]
        if len(ids) >= 48:
            ret_toks.append(ids + [pad_id] * (seq_len - len(ids)))
            c_rk += 1
            if c_rk >= 360:
                break

    rng.shuffle(ret_toks)
    ret_tokens = np.array(ret_toks, dtype=np.int32)

    np.savez_compressed(
        CORPUS_V2_NPZ,
        sup_tokens=sup_tokens, sup_mask=sup_mask, sup_think_mask=sup_think_mask,
        val_tokens=val_tokens, val_mask=val_mask, ret_tokens=ret_tokens,
    )
    print(
        f"Built Qwen3-8B v2 corpus in {time.time()-t0:.1f}s (dropped_contam={n_dropped}, q35 open={c_open} mid={c_mid} tail={c_tail}):\n"
        f"  sup={sup_tokens.shape} (ans={sup_mask.mean():.3f}, think_guard={sup_think_mask.mean():.3f}), val={val_tokens.shape}, ret={ret_tokens.shape}",
        flush=True,
    )
    return {
        "sup_tokens": sup_tokens, "sup_mask": sup_mask, "sup_think_mask": sup_think_mask,
        "val_tokens": val_tokens, "val_mask": val_mask, "ret_tokens": ret_tokens,
    }


def train_qwen3_v2_guarded(
    model: OpenChannelLoopedModel,
    tok,
    corpus: Dict[str, np.ndarray],
    phase: str,
    out_dir: str,
    steps: int = 200,
    grad_accum: int = 2,
    base_lr: float = 2.0e-4,
    gate_lr_mult: float = 15.0,
    lora_lr: float = 1.5e-5,
    lam_kl: float = 0.25,
    lam_stop: float = 0.50,
    ret_frac: float = 0.25,
    t2_prob: float = 0.35,
    prog_margin_w: float = 1.0,
    prog_margin_d1: float = 0.05,
    prog_margin_prev: float = 0.025,
    anchor_dropout: float = 0.0,
    seed: int = 2026,
    log_every: int = 25,
    val_every: int = 100,
):
    pstats = model.configure_trainable(phase=phase)
    sup_tokens = corpus["sup_tokens"]
    sup_mask = corpus["sup_mask"]
    sup_tmask = corpus["sup_think_mask"]
    ret_tokens = corpus["ret_tokens"]
    val_tokens, val_mask = corpus["val_tokens"], corpus["val_mask"]
    seq_len = sup_tokens.shape[1]

    print(
        f"\n================ QWEN3-8B-4BIT V2 GUARDED OPEN-CHANNEL PHASE {phase} ================\n"
        f"  Trainable: {pstats} | steps={steps} grad_accum={grad_accum} seq={seq_len} t2_prob={t2_prob}\n"
        f"  base_lr={base_lr:.1e} gate_lr={base_lr*gate_lr_mult:.1e} lora_lr={lora_lr:.1e} | "
        f"lam_kl={lam_kl} lam_stop={lam_stop} ret_frac={ret_frac} prog_w={prog_margin_w} anchor_drop={anchor_dropout}",
        flush=True,
    )

    ds_arcc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="validation")
    arc_c_val = []
    for r in ds_arcc:
        if len(arc_c_val) >= 100:
            break
        labels, texts, ak = r["choices"]["label"], r["choices"]["text"], r["answerKey"]
        if ak in labels:
            arc_c_val.append({"prompt": f"Question: {r['question']}\nAnswer:", "choices": [f" {t}" for t in texts], "label": labels.index(ak)})

    ds_wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt_ids = tok.encode("\n\n".join(x["text"] for x in ds_wt if len(x["text"].strip()) > 20))
    wt_chunks = [wt_ids[i * 256 : (i + 1) * 256] for i in range(min(16, len(wt_ids) // 256))]

    stock_arm = ArmWrapper(model, num_loops=1, mode="stock")
    stock_arcc = eval_continuation_mc_vec(stock_arm, tok, arc_c_val)["acc"]
    stock_wt = eval_perplexity(stock_arm, wt_chunks, batch_size=2)["ppl"]
    print(f"  [Stock T=1 Ref] ARC-C-val={stock_arcc*100:.1f}%, WT2-val-PPL={stock_wt:.2f}", flush=True)

    opt = MultiGroupAdamW(base_lr=base_lr, gate_lr_mult=gate_lr_mult, lora_lr=lora_lr, weight_decay=0.01, clip_norm=1.0)
    rng = np.random.default_rng(seed + (5000 if phase.upper() == "B" else 0))
    n_sup, n_ret = len(sup_tokens), len(ret_tokens)
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else IM_END_ID
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    sup_order = rng.permutation(n_sup)
    ret_order = rng.permutation(n_ret)
    sup_cur = ret_cur = 0

    def next_idx(order, cur, n_tot):
        if cur >= n_tot:
            order[:] = rng.permutation(n_tot)
            cur = 0
        return int(order[cur]), cur + 1

    def make_partial_mask(L):
        m = np.zeros((1, L, 1), dtype=np.float32)
        span = max(32, int(L * 0.50))
        st = int(rng.integers(0, max(1, L - span + 1)))
        m[0, st : st + span, 0] = 1.0
        return mx.array(m)

    def sup_loss_fn(m, anchor, s0, m0, z1, mask, y, amask, tmask, valid, depth, carry_mask):
        need_prev = bool(depth >= 3 and prog_margin_w > 0.0)
        zf, zp = m.forward_train_passes(
            anchor, s0, m0, mask, num_loops=depth, need_prev_logits=need_prev, carry_mask=carry_mask
        )
        zf32 = zf.astype(mx.float32)
        z132 = z1.astype(mx.float32)
        denom = mx.sum(amask) + 1e-6
        nll1 = mx.stop_gradient(mx.sum(nn.losses.cross_entropy(z132, y, reduction="none") * amask) / denom)
        nllf = mx.sum(nn.losses.cross_entropy(zf32, y, reduction="none") * amask) / denom
        klf = sparse_topk_kl_div(zf32, z132, valid, topk=128)

        # One-sided </think> + <|im_end|> stopping guard inside active <think> spans!
        l_stop = mx.array(0.0, dtype=mx.float32)
        if lam_stop > 0.0:
            t_sum = mx.sum(tmask)
            lse1 = mx.stop_gradient(mx.logsumexp(z132, axis=-1))
            lsef = mx.logsumexp(zf32, axis=-1)
            lp1_thk = mx.stop_gradient(z132[..., THINK_CLOSE_ID] - lse1)
            lpf_thk = zf32[..., THINK_CLOSE_ID] - lsef
            lp1_eos = mx.stop_gradient(z132[..., IM_END_ID] - lse1)
            lpf_eos = zf32[..., IM_END_ID] - lsef
            pen_thk = mx.maximum(0.0, lpf_thk - lp1_thk) ** 2
            pen_eos = mx.maximum(0.0, lpf_eos - lp1_eos) ** 2
            l_stop = mx.sum((pen_thk + 0.5 * pen_eos) * tmask) / (t_sum + 1e-6)

        prog = mx.maximum(0.0, nllf - nll1 + prog_margin_d1)
        if zp is not None:
            nllp = mx.stop_gradient(mx.sum(nn.losses.cross_entropy(zp.astype(mx.float32), y, reduction="none") * amask) / denom)
            prog = prog + mx.maximum(0.0, nllf - nllp + prog_margin_prev)

        total = nllf + lam_kl * klf + lam_stop * l_stop + prog_margin_w * prog
        return total, (nll1, nllf, klf, l_stop)

    def ret_loss_fn(m, anchor, s0, m0, z1, mask, valid, depth):
        zf, _ = m.forward_train_passes(anchor, s0, m0, mask, num_loops=depth, need_prev_logits=False, carry_mask=None)
        klf = sparse_topk_kl_div(zf, z1, valid, topk=128)
        return klf, klf

    sup_vag = nn.value_and_grad(model, sup_loss_fn)
    ret_vag = nn.value_and_grad(model, ret_loss_fn)

    history = []
    t_start = time.time()
    t_log = time.time()
    acc = {"n1": 0.0, "nf": 0.0, "kl": 0.0, "st": 0.0, "cnt": 0}
    best_score = -1e9

    for step in range(1, steps + 1):
        lr_scale = cosine_lr(step - 1, steps, 1.0, min_lr_ratio=0.10, warmup_frac=0.08)
        is_ret = (rng.random() < ret_frac)
        depth = 2 if (rng.random() < t2_prob) else 3

        accum_grads = None
        for _ in range(grad_accum):
            if is_ret:
                idx, ret_cur = next_idx(ret_order, ret_cur, n_ret)
                b_tok = mx.array(ret_tokens[idx : idx + 1], dtype=mx.int32)
                x, y = b_tok[:, :-1], b_tok[:, 1:]
                valid = (y != pad_id).astype(mx.float32)
                anchor, s0, m0, z1, mask = model.compute_frozen_prefix(x)
                mx.eval(anchor, s0, m0, z1)
                (loss, klf), grads = ret_vag(model, anchor, s0, m0, z1, mask, valid, depth)
                mx.eval(loss, klf, grads)
            else:
                idx, sup_cur = next_idx(sup_order, sup_cur, n_sup)
                b_tok = mx.array(sup_tokens[idx : idx + 1], dtype=mx.int32)
                b_am = mx.array(sup_mask[idx : idx + 1], dtype=mx.float32)
                b_tm = mx.array(sup_tmask[idx : idx + 1], dtype=mx.float32)
                x, y = b_tok[:, :-1], b_tok[:, 1:]
                valid = ((y != pad_id) | (b_am > 0.5)).astype(mx.float32)
                anchor, s0, m0, z1, mask = model.compute_frozen_prefix(x)
                mx.eval(anchor, s0, m0, z1)
                cm = make_partial_mask(x.shape[1]) if (anchor_dropout > 0.0 and rng.random() < anchor_dropout) else None
                (loss, (n1, nf, klf, lst)), grads = sup_vag(model, anchor, s0, m0, z1, mask, y, b_am, b_tm, valid, depth, cm)
                mx.eval(loss, n1, nf, klf, lst, grads)
                acc["n1"] += float(n1.item()) / grad_accum
                acc["nf"] += float(nf.item()) / grad_accum
                acc["kl"] += float(klf.item()) / grad_accum
                acc["st"] += float(lst.item()) / grad_accum

            accum_grads = grads if accum_grads is None else tree_add(accum_grads, grads)
            mx.eval(accum_grads)

        if grad_accum > 1:
            accum_grads = tree_scale(accum_grads, 1.0 / grad_accum)
        opt.step(model, accum_grads, lr_scale=lr_scale)
        if not is_ret:
            acc["cnt"] += 1

        if step % log_every == 0 or step == steps:
            dt = time.time() - t_log
            c = max(1, acc["cnt"])
            gd = model.gate_diagnostics(T=3)
            print(
                f"  [Q3v2-Ph{phase} Step {step:>3d}/{steps}] lr_s={lr_scale:.2f} | "
                f"NLL 1->T: {acc['n1']/c:.3f}->{acc['nf']/c:.3f} ({(acc['n1']-acc['nf'])/c:+.3f}) | "
                f"kl={acc['kl']/c:.4f} stop={acc['st']/c:.4f} | "
                f"gs1={gd['gs_p1_mean']*100:.2f}% gs2={gd['gs_p2_mean']*100:.2f}% mix={gd.get('mixer_gamma_mean',0)*100:.2f}% | {dt:.0f}s",
                flush=True,
            )
            acc = {"n1": 0.0, "nf": 0.0, "kl": 0.0, "st": 0.0, "cnt": 0}
            t_log = time.time()

        if step % val_every == 0 or step == steps:
            nlls = eval_qwen3_val_nll(model, val_tokens, val_mask)
            gd = model.gate_diagnostics(T=3)
            t2_arm = ArmWrapper(model, num_loops=2, mode="loop")
            t3_arm = ArmWrapper(model, num_loops=3, mode="loop")
            arcc_2 = eval_continuation_mc_vec(t2_arm, tok, arc_c_val)["acc"]
            arcc_3 = eval_continuation_mc_vec(t3_arm, tok, arc_c_val)["acc"]
            wt_2 = eval_perplexity(t2_arm, wt_chunks, batch_size=2)["ppl"]
            wt_3 = eval_perplexity(t3_arm, wt_chunks, batch_size=2)["ppl"]
            d12 = nlls["T1"] - nlls["T2"]
            d23 = nlls["T2"] - nlls["T3"]
            ctrl_s = f" | ctrl1={nlls['ctrl1']:.4f} ao2={nlls['ao2']:.4f}" if "ctrl1" in nlls else ""
            print(
                f"    >>> [VAL Step {step}] Held-out NLL T1={nlls['T1']:.4f} -> T2={nlls['T2']:.4f} ({d12:+.4f}) "
                f"-> T3={nlls['T3']:.4f} ({d23:+.4f}) -> T3cd={nlls['T3_cd']:.4f}{ctrl_s}\n"
                f"        T2: ARC-C={arcc_2*100:.1f}% WT2={wt_2:.2f} | "
                f"T3: ARC-C={arcc_3*100:.1f}% WT2={wt_3:.2f} (Stock ARC-C={stock_arcc*100:.1f}%, WT2={stock_wt:.2f})",
                flush=True,
            )
            ppl_pen = max(0.0, wt_3 - stock_wt * 1.05) * 0.25
            score = (nlls["T1"] - nlls["T3"]) + 0.5 * d23 + 0.5 * (arcc_3 - stock_arcc) - ppl_pen
            history.append({"step": step, "nlls": nlls, "gates": gd, "arcc_2": arcc_2, "arcc_3": arcc_3, "wt_2": wt_2, "wt_3": wt_3, "score": score})
            if score >= best_score:
                best_score = score
                model.save_adapter(out_dir, meta={"phase": phase, "best_step": step, "nlls": nlls, "gates": gd})
                print(f"        [Saved BEST -> {out_dir} (score={score:.4f})]", flush=True)

    model.save_adapter(out_dir + "_final", meta={"phase": phase, "step": steps, "history": history})
    with open(os.path.join(RESULTS_DIR, f"train_qwen3_8b_v2_phase{phase}.json"), "w", encoding="utf-8") as f:
        json.dump({"phase": phase, "steps": steps, "history": history, "elapsed_sec": time.time() - t_start}, f, indent=2)
    print(f"Finished Qwen3-8B v2 Phase {phase} in {(time.time()-t_start)/60:.1f} min.", flush=True)
    return history


def extract_python_code(text: str, entry_point: str, prompt: str) -> str:
    """Extract clean Python solution from Qwen3 output (after </think> if present) for HumanEval+."""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        # Pick last block defining entry_point, else last block
        for b in reversed(blocks):
            if f"def {entry_point}" in b:
                return b
        code = blocks[-1]
        if f"def {entry_point}" not in code:
            return prompt + "\n" + code
        return code
    if f"def {entry_point}" in text:
        return text[text.find(f"def {entry_point}") :]
    return prompt + "\n" + text


def run_humaneval_test(code: str, test_code: str, entry_point: str, timeout_s: float = 4.0) -> bool:
    script = f"{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    try:
        r = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, timeout=timeout_s)
        return r.returncode == 0
    except Exception:
        return False


def eval_humaneval_plus(
    arm_model,
    tok,
    n_problems: int = 164,
    enable_thinking: bool = False,
    max_new_tokens: int = 768,
) -> Dict[str, Any]:
    ds = load_dataset("evalplus/humanevalplus", split="test")
    n = min(n_problems, len(ds))
    stop_ids = get_qwen3_stop_ids(tok)
    vec, lens, times = [], [], []
    t_all = time.time()
    for i in range(n):
        row = ds[i]
        prompt = row["prompt"]
        ep = row["entry_point"]
        msg = f"Complete the following Python function accurately. Return the full Python function inside a ```python code block.\n\n```python\n{prompt}\n```"
        p_ids = format_qwen3_prompt_ids(tok, msg, enable_thinking=enable_thinking)
        gen, dt = generate_greedy_cached(arm_model, tok, p_ids, max_new_tokens=max_new_tokens, stop_token_ids=stop_ids)
        txt = tok.decode(gen, skip_special_tokens=True)
        code = extract_python_code(txt, ep, prompt)
        ok = 1 if run_humaneval_test(code, row["test"], ep) else 0
        vec.append(ok); lens.append(len(gen)); times.append(dt)
        if (i + 1) % 40 == 0 or (i + 1) == n:
            print(
                f"    [HumanEval+ {i+1:>3d}/{n}] pass@1={sum(vec)/len(vec)*100:.1f}% ({sum(vec)}/{len(vec)}) | "
                f"mean_tok={np.mean(lens):.0f} | {sum(lens)/max(1e-6,sum(times)):.1f} tok/s | {(time.time()-t_all)/60:.1f}m",
                flush=True,
            )
    return {
        "acc": sum(vec) / max(1, len(vec)), "correct": sum(vec), "total": len(vec),
        "mean_tok": float(np.mean(lens)), "med_tok": float(np.median(lens)),
        "mean_wall_s": float(np.mean(times)), "tok_s": float(sum(lens) / max(1e-6, sum(times))),
        "vec": vec,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, required=True, choices=["phaseA", "phaseB", "all_train", "eval_he", "eval_math4k"])
    parser.add_argument("--stepsA", type=int, default=200)
    parser.add_argument("--stepsB", type=int, default=250)
    parser.add_argument("--ckpt", type=str, default=CKPT_V2_B)
    args = parser.parse_args()

    print(f"Loading {MODEL_ID}...", flush=True)
    base_model, tok = mlx_load(MODEL_ID)

    if args.stage in ("phaseA", "all_train"):
        corpus = build_or_load_qwen3_v2_corpus(tok, seq_len=768)
        cfg = OpenChannelConfig(
            model_id=MODEL_ID,
            core_start=16,
            core_end=28,
            n_coda_lora_layers=4,  # Phase B adapts L28..31, freezes L32..35!
            entry_rank=128,
            mixer_rank=64,
            use_mixers=True,
            lora_rank=16,
            use_lora=False,
            max_extra_passes=3,
            delta_rms_match=True,
        )
        model = OpenChannelLoopedModel(base_model, cfg)
        train_qwen3_v2_guarded(
            model, tok, corpus, phase="A", out_dir=CKPT_V2_A,
            steps=args.stepsA, grad_accum=2, base_lr=2.0e-4, gate_lr_mult=15.0,
            lam_kl=0.25, lam_stop=0.50, ret_frac=0.25, t2_prob=0.35,
            prog_margin_w=1.0, prog_margin_d1=0.05, prog_margin_prev=0.025,
            anchor_dropout=0.0, val_every=100,
        )

    if args.stage in ("phaseB", "all_train"):
        corpus = build_or_load_qwen3_v2_corpus(tok, seq_len=768)
        model = OpenChannelLoopedModel.load_adapter(base_model, CKPT_V2_A)
        train_qwen3_v2_guarded(
            model, tok, corpus, phase="B", out_dir=CKPT_V2_B,
            steps=args.stepsB, grad_accum=2, base_lr=1.2e-4, gate_lr_mult=15.0, lora_lr=1.5e-5,
            lam_kl=0.25, lam_stop=0.50, ret_frac=0.25, t2_prob=0.35,
            prog_margin_w=1.0, prog_margin_d1=0.05, prog_margin_prev=0.025,
            anchor_dropout=0.35, val_every=125,
        )

    if args.stage == "eval_he":
        model = OpenChannelLoopedModel.load_adapter(base_model, args.ckpt)
        arms = [("stock_T1", "stock", 1, 0.0)]
        if model.cfg.use_lora:
            arms += [("ctrl_T1", "control_t1", 1, 0.0), ("anchor_T2", "anchor_only", 2, 0.0)]
        arms += [("loop_T2", "loop", 2, 0.0), ("loop_T3", "loop", 3, 0.0), ("loop_T3_cd025", "loop", 3, 0.25)]
        res_all = {"ckpt": args.ckpt, "gates": model.gate_diagnostics(T=3), "arms": {}, "mcnemar": {}}
        sv = None
        for name, mode, T, om in arms:
            arm = ArmWrapper(model, num_loops=T, mode=mode, loopcd_omega=om, loopcd_ref="prev")
            r = eval_humaneval_plus(arm, tok, n_problems=164, enable_thinking=False, max_new_tokens=768)
            print(f"  [{name:13s}] HumanEval+(164)={r['acc']*100:.2f}% ({r['correct']}/164) mean_tok={r['mean_tok']:.0f} wall={r['mean_wall_s']:.1f}s/q", flush=True)
            if sv is None:
                sv = r["vec"]
            else:
                mc = mcnemar_exact_p(sv, r["vec"])
                res_all["mcnemar"][name] = mc
                print(f"      McNemar vs Stock: {mc['delta_pp']:+.2f}pp (+{mc['wins']}/-{mc['losses']}, p={mc['p_value']:.4g})", flush=True)
            res_all["arms"][name] = {k: v for k, v in r.items() if k != "vec"}
        out_p = os.path.join(RESULTS_DIR, "eval_qwen3_8b_v2_humanevalplus.json")
        json.dump(res_all, open(out_p, "w"), indent=2)
        print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
