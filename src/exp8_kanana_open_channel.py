"""
Experiment 8: Kakao Kanana-1.5-2.1B-Instruct — Open-Channel Recurrent-Depth Looped Transformer (v3)

Fixes ALL FIVE structural bottlenecks found in v2 (where |alpha| stalled at 0.3% and pure k=2->3 was +0.06%p):
1. delta_rms_match=True in WorkspaceEntry & per-layer CrossPassMixers (eliminates 55x Pre-Norm RMS suppression).
2. MultiGroupAdamW with gate_lr_mult=20x & wd=0 on gates (eliminates Adam's zero-init sum(lr_t) ceiling).
3. Two-Phase Open-Channel Training:
   - Phase A (0-LoRA Scaffold Warmup): ZERO LoRA weights! Only WorkspaceEntry + 8 CrossPassMixers (2.77M = 0.13%).
     Every single gain over T=1 is mathematically 100% pure recurrent depth.
   - Phase B (Joint Open-Channel): Warmstart from Phase A, unfreeze Core LoRA (p>=1 ONLY) + Coda LoRA (L23..28,
     freezing final 3 readout layers L29..31!), enable Partial-Span Anchor Dropout (35% steps, 50% span force_carry).
4. Dual Progressive Margin Loss (NLL(T=2) < NLL(T=1) - m1, NLL(T=3) < stop_grad(NLL(T=2)) - m2)
   + light KL anchor (lam_kl=0.15) on supervised rows + 20% KL-only Retention rows (no suffocating 0.75 KL!).
5. Strictly OOD seq_len=384 bilingual reasoning corpus (GSM8K train, SciQ train, KOpen-platypus,
   Alpaca-GPT4-Korean, Korean Textbooks retention) + full 6-Arm Causal Evaluation + Exact McNemar p-values!
"""

import argparse
import json
import os
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.utils
from datasets import load_dataset

from looped_llama import load_base_llama
from exp3_uptrain import cosine_lr, tree_add, tree_scale
from open_channel_loop import (
    OpenChannelConfig,
    OpenChannelLoopedModel,
    MultiGroupAdamW,
    sparse_topk_kl_div,
)
from benchmarks import BenchmarkDataCache, eval_perplexity
from eval_causal import (
    ArmWrapper,
    eval_continuation_mc_vec,
    load_arc_challenge_test,
    eval_suite_vectors,
    eval_gsm8k_generative,
    mcnemar_exact_p,
)

MODEL_ID = "kakaocorp/kanana-1.5-2.1b-instruct-2505"
CORPUS_CACHE = "results/kanana_open_v3_corpus_384.npz"
RESULTS_DIR = "results"
CKPT_PHASE_A = "checkpoints/kanana_open_v3_phaseA"
CKPT_PHASE_B = "checkpoints/kanana_open_v3_phaseB"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)


def build_or_load_open_corpus(
    tokenizer,
    seq_len: int = 384,
    n_sup: int = 24000,
    n_ret: int = 4000,
    seed: int = 2026,
) -> Dict[str, np.ndarray]:
    """
    Build strictly 100% OOD bilingual reasoning corpus + KL-only retention corpus.
    Zero overlap with KMMLU, KoBEST, HAE-RAE, AI2-ARC (Easy/Challenge), GSM8K test, ko_wikidata, WikiText-2.
    """
    if os.path.exists(CORPUS_CACHE):
        d = np.load(CORPUS_CACHE)
        print(
            f"Loaded cached v3 corpus: sup={d['sup_tokens'].shape} (ans_frac={d['sup_mask'].mean():.3f}), "
            f"ret={d['ret_tokens'].shape}, val={d['val_tokens'].shape}",
            flush=True,
        )
        return {k: d[k] for k in d.files}

    t0 = time.time()
    print(f"Building 100% OOD seq_len={seq_len} reasoning + retention corpus...", flush=True)
    rng = np.random.default_rng(seed)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    def encode_pair(prompt_str: str, answer_str: str):
        p_ids = tokenizer.encode(prompt_str)
        a_ids = tokenizer.encode(answer_str, add_special_tokens=False)
        if eos_id is not None:
            a_ids = a_ids + [eos_id]
        if len(a_ids) == 0:
            return None, None
        max_p = max(48, seq_len - min(len(a_ids), seq_len - 48))
        if len(p_ids) > max_p:
            p_ids = p_ids[:max_p]
        full = (p_ids + a_ids)[:seq_len]
        n_p = len(p_ids)
        mask = [0.0] * (seq_len - 1)
        for pos in range(max(0, n_p - 1), len(full) - 1):
            mask[pos] = 1.0
        if sum(mask) < 2:
            return None, None
        if len(full) < seq_len:
            full = full + [pad_id] * (seq_len - len(full))
        return full, mask

    sup_pairs: List[Tuple[str, str]] = []

    # 1. GSM8K train ONLY (all ~7,400 multi-step math CoT — eval is on test split!)
    ds_gsm = load_dataset("openai/gsm8k", "main", split="train")
    for i in rng.permutation(len(ds_gsm))[:6500]:
        r = ds_gsm[int(i)]
        q = r["question"].strip()
        a = r["answer"].strip()
        sup_pairs.append((
            f"Solve the math problem step by step and write the final numeric answer after ####.\nQuestion: {q}\nSolution: ",
            a,
        ))

    # 2. SciQ train ONLY (6,500 science reasoning — both MCQ & explanation; eval is on ai2_arc!)
    ds_sciq = load_dataset("allenai/sciq", split="train")
    letters = ["A", "B", "C", "D"]
    for k_i, i in enumerate(rng.permutation(len(ds_sciq))[:6500]):
        r = ds_sciq[int(i)]
        q = r["question"].strip()
        ans = r["correct_answer"].strip()
        sup = (r.get("support") or "").strip()
        if k_i % 3 == 0:
            p = f"Question: {q}\nAnswer: "
            a = f"{ans}\nExplanation: {sup}" if sup else ans
        elif k_i % 3 == 1:
            # Direct completion style (matches ARC-style completion reasoning)
            p = f"Question: {q}\nAnswer:"
            a = f" {ans}"
        else:
            opts = [ans, r["distractor1"].strip(), r["distractor2"].strip(), r["distractor3"].strip()]
            perm = rng.permutation(4)
            opts_shuf = [opts[j] for j in perm]
            gold_letter = letters[int(np.where(perm == 0)[0][0])]
            opt_str = "\n".join(f"{letters[j]}. {opts_shuf[j]}" for j in range(4))
            p = f"Question: {q}\n{opt_str}\nAnswer: "
            a = f"{gold_letter}. {ans}" + (f"\nReasoning: {sup}" if sup else "")
        sup_pairs.append((p, a))

    # 3. KOpen-platypus (Korean STEM / logic / math reasoning — 6,500)
    ds_pl = load_dataset("kyujinpy/KOpen-platypus", split="train")
    c_pl = 0
    for i in rng.permutation(len(ds_pl))[:7500]:
        r = ds_pl[int(i)]
        inst = (r.get("instruction") or "").strip()
        inp = (r.get("input") or "").strip()
        out = (r.get("output") or "").strip()
        if not inst or not out:
            continue
        p = f"질문: {inst}\n입력: {inp}\n답변: " if inp else f"질문: {inst}\n답변: "
        sup_pairs.append((p, out))
        c_pl += 1
        if c_pl >= 6500:
            break

    # 4. Alpaca-GPT4-Korean (Korean general reasoning & instruction — 5,000)
    ds_ag4 = load_dataset("FreedomIntelligence/alpaca-gpt4-korean", split="train")
    c_ag4 = 0
    for i in rng.permutation(len(ds_ag4))[:5600]:
        conv = ds_ag4[int(i)]["conversations"]
        if len(conv) >= 2 and conv[0]["value"].strip() and conv[1]["value"].strip():
            sup_pairs.append((f"질문: {conv[0]['value'].strip()}\n답변: ", conv[1]["value"].strip()))
            c_ag4 += 1
            if c_ag4 >= 5000:
                break

    rng.shuffle(sup_pairs)
    sup_toks, sup_masks = [], []
    for p, a in sup_pairs:
        tk, mk = encode_pair(p, a)
        if tk is not None:
            sup_toks.append(tk)
            sup_masks.append(mk)
            if len(sup_toks) >= n_sup + 256:
                break

    # Hold out 256 strictly disjoint sequences for fast NLL / progressive-depth validation
    val_tokens = np.array(sup_toks[:256], dtype=np.int32)
    val_mask = np.array(sup_masks[:256], dtype=np.float32)
    sup_tokens = np.array(sup_toks[256 : 256 + n_sup], dtype=np.int32)
    sup_mask = np.array(sup_masks[256 : 256 + n_sup], dtype=np.float32)

    # 5. KL-only Retention rows (Korean textbooks + KoAlpaca — protects Ko/En PPL & general knowledge)
    ret_toks = []
    ds_tb = load_dataset("maywell/korean_textbooks", "claude_evol", split="train")
    for i in rng.permutation(len(ds_tb))[: n_ret // 2 + 500]:
        txt = (ds_tb[int(i)].get("text") or "").strip()
        if len(txt) < 100:
            continue
        ids = tokenizer.encode(txt)[:seq_len]
        if len(ids) >= 96:
            if len(ids) < seq_len:
                ids = ids + [pad_id] * (seq_len - len(ids))
            ret_toks.append(ids)
            if len(ret_toks) >= n_ret // 2:
                break

    ds_ka = load_dataset("beomi/KoAlpaca-v1.1a", split="train")
    for i in rng.permutation(len(ds_ka))[: n_ret]:
        r = ds_ka[int(i)]
        inst = (r.get("instruction") or "").strip()
        out = (r.get("output") or "").strip()
        if not inst or not out:
            continue
        ids = tokenizer.encode(f"질문: {inst}\n답변: {out}")[:seq_len]
        if len(ids) >= 64:
            if len(ids) < seq_len:
                ids = ids + [pad_id] * (seq_len - len(ids))
            ret_toks.append(ids)
            if len(ret_toks) >= n_ret:
                break

    rng.shuffle(ret_toks)
    ret_tokens = np.array(ret_toks[:n_ret], dtype=np.int32)

    np.savez_compressed(
        CORPUS_CACHE,
        sup_tokens=sup_tokens,
        sup_mask=sup_mask,
        val_tokens=val_tokens,
        val_mask=val_mask,
        ret_tokens=ret_tokens,
    )
    print(
        f"Built v3 corpus in {time.time()-t0:.1f}s: sup={sup_tokens.shape} (ans_frac={sup_mask.mean():.3f}), "
        f"val={val_tokens.shape}, ret={ret_tokens.shape}",
        flush=True,
    )
    return {
        "sup_tokens": sup_tokens,
        "sup_mask": sup_mask,
        "val_tokens": val_tokens,
        "val_mask": val_mask,
        "ret_tokens": ret_tokens,
    }


def make_partial_carry_mask(B: int, L: int, rng: np.random.Generator, frac: float = 0.50) -> mx.array:
    """Partial-Span Anchor Dropout mask [B, L, 1]: drops anchor on a contiguous 50% span per row."""
    m = np.zeros((B, L, 1), dtype=np.float32)
    span_len = max(16, int(L * frac))
    for b in range(B):
        start = int(rng.integers(0, max(1, L - span_len + 1)))
        m[b, start : start + span_len, 0] = 1.0
    return mx.array(m)


def eval_fast_monitors(
    model: OpenChannelLoopedModel,
    tokenizer,
    val_tokens: np.ndarray,
    val_mask: np.ndarray,
    arc_c_val: List[Dict],
    sciq_val: List[Dict],
    wt_val_tokens: List[int],
    include_controls: bool = False,
) -> Dict[str, Dict[str, float]]:
    """Fast held-out monitor: progressive NLL(T=1,2,3) + ARC-C(100) + SciQ-val(100) + WT2-val PPL."""
    res: Dict[str, Dict[str, float]] = {}

    # 1. Exact progressive NLL on 48 held-out reasoning rows (fast: ~4s)
    n_nll = min(48, len(val_tokens))
    nll_sums = {1: 0.0, 2: 0.0, 3: 0.0, "3cd": 0.0, "ctrl1": 0.0, "ao2": 0.0}
    tok_cnt = 0.0
    for i in range(0, n_nll, 4):
        bx = mx.array(val_tokens[i : i + 4, :-1], dtype=mx.int32)
        by = mx.array(val_tokens[i : i + 4, 1:], dtype=mx.int32)
        bm = mx.array(val_mask[i : i + 4], dtype=mx.float32)
        cnt = float(mx.sum(bm).item())
        if cnt < 1.0:
            continue
        tok_cnt += cnt

        anchor, s0, m0, z1, mask = model.compute_frozen_prefix(bx)
        nll_sums[1] += float(mx.sum(nn.losses.cross_entropy(z1.astype(mx.float32), by, reduction="none") * bm).item())

        outs = model.forward_train_passes(anchor, s0, m0, mask, num_loops=3, return_all_passes=True)
        nll_sums[2] += float(mx.sum(nn.losses.cross_entropy(outs[2].astype(mx.float32), by, reduction="none") * bm).item())
        nll_sums[3] += float(mx.sum(nn.losses.cross_entropy(outs[3].astype(mx.float32), by, reduction="none") * bm).item())

        z3cd = model(bx, num_loops=3, mode="loop", loopcd_omega=0.25, loopcd_ref="prev")
        nll_sums["3cd"] += float(mx.sum(nn.losses.cross_entropy(z3cd.astype(mx.float32), by, reduction="none") * bm).item())

        if include_controls:
            zc1 = model(bx, num_loops=1, mode="control_t1")
            zao = model(bx, num_loops=2, mode="anchor_only")
            nll_sums["ctrl1"] += float(mx.sum(nn.losses.cross_entropy(zc1.astype(mx.float32), by, reduction="none") * bm).item())
            nll_sums["ao2"] += float(mx.sum(nn.losses.cross_entropy(zao.astype(mx.float32), by, reduction="none") * bm).item())
        mx.eval()

    nlls = {str(k): v / max(1.0, tok_cnt) for k, v in nll_sums.items() if v > 0}
    res["val_nll"] = nlls

    # 2. Fast MCQ accuracy + WT2 PPL on key arms
    arms = [
        ("T2", ArmWrapper(model, num_loops=2, mode="loop", loopcd_omega=0.0)),
        ("T3", ArmWrapper(model, num_loops=3, mode="loop", loopcd_omega=0.0)),
        ("T3_cd", ArmWrapper(model, num_loops=3, mode="loop", loopcd_omega=0.25, loopcd_ref="prev")),
    ]
    if include_controls:
        arms = [
            ("ctrl_T1", ArmWrapper(model, num_loops=1, mode="control_t1")),
            ("anchor_T2", ArmWrapper(model, num_loops=2, mode="anchor_only")),
        ] + arms

    for aname, arm in arms:
        c_arcc = eval_continuation_mc_vec(arm, tokenizer, arc_c_val)["acc"]
        c_sciq = eval_continuation_mc_vec(arm, tokenizer, sciq_val)["acc"]
        ppl_wt = eval_perplexity(arm, wt_val_tokens, batch_size=4)["ppl"]
        res[aname] = {
            "arcc_val": c_arcc,
            "sciq_val": c_sciq,
            "wt2_ppl": ppl_wt,
        }
    return res


def build_monitor_sets(tokenizer):
    """Build strictly held-out val monitors: ARC-Challenge validation (100Q), SciQ validation (100Q), WT2 validation."""
    ds_arcc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="validation")
    arc_c_val = []
    for r in ds_arcc:
        if len(arc_c_val) >= 100:
            break
        labels, texts, ak = r["choices"]["label"], r["choices"]["text"], r["answerKey"]
        if ak not in labels:
            continue
        arc_c_val.append({"prompt": f"Question: {r['question']}\nAnswer:", "choices": [f" {t}" for t in texts], "label": labels.index(ak)})

    ds_sciq = load_dataset("allenai/sciq", split="validation")
    rng = np.random.default_rng(77)
    sciq_val = []
    for i in range(100):
        r = ds_sciq[i]
        opts = [r["correct_answer"].strip(), r["distractor1"].strip(), r["distractor2"].strip(), r["distractor3"].strip()]
        perm = rng.permutation(4)
        sciq_val.append({
            "prompt": f"Question: {r['question'].strip()}\nAnswer:",
            "choices": [f" {opts[j]}" for j in perm],
            "label": int(np.where(perm == 0)[0][0]),
        })

    ds_wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt_txt = "\n\n".join(x["text"] for x in ds_wt if len(x["text"].strip()) > 20)
    wt_ids = tokenizer.encode(wt_txt)
    wt_chunks = [wt_ids[i * 256 : (i + 1) * 256] for i in range(min(16, len(wt_ids) // 256))]
    return arc_c_val, sciq_val, wt_chunks


def train_open_channel(
    model: OpenChannelLoopedModel,
    tokenizer,
    corpus: Dict[str, np.ndarray],
    phase: str,
    out_dir: str,
    steps: int = 500,
    micro_batch: int = 2,
    grad_accum: int = 2,
    base_lr: float = 2.5e-4,
    gate_lr_mult: float = 20.0,
    lora_lr: float = 2.5e-5,
    lam_kl: float = 0.15,
    ret_frac: float = 0.20,
    prog_margin_w: float = 1.0,
    prog_margin_d1: float = 0.05,
    prog_margin_prev: float = 0.025,
    anchor_dropout: float = 0.0,
    seed: int = 2026,
    log_every: int = 25,
    val_every: int = 100,
):
    pstats = model.configure_trainable(phase=phase)
    print(
        f"\n================ KANANA-2.1B OPEN-CHANNEL PHASE {phase} ================\n"
        f"  Trainable: {pstats} | steps={steps} batch={micro_batch*grad_accum} seq={corpus['sup_tokens'].shape[1]}\n"
        f"  base_lr={base_lr:.1e} gate_lr={base_lr*gate_lr_mult:.1e} lora_lr={lora_lr:.1e} | "
        f"lam_kl={lam_kl} ret_frac={ret_frac} prog_w={prog_margin_w} (m1={prog_margin_d1}, m2={prog_margin_prev}) | "
        f"anchor_drop={anchor_dropout}",
        flush=True,
    )

    arc_c_val, sciq_val, wt_val = build_monitor_sets(tokenizer)
    # Stock reference monitor once
    stock_arm = ArmWrapper(model, num_loops=1, mode="stock")
    stock_arcc = eval_continuation_mc_vec(stock_arm, tokenizer, arc_c_val)["acc"]
    stock_sciq = eval_continuation_mc_vec(stock_arm, tokenizer, sciq_val)["acc"]
    stock_wt = eval_perplexity(stock_arm, wt_val, batch_size=4)["ppl"]
    print(
        f"  [Stock T=1 Ref] ARC-C-val={stock_arcc*100:.1f}%, SciQ-val={stock_sciq*100:.1f}%, WT2-val-PPL={stock_wt:.2f}",
        flush=True,
    )

    opt = MultiGroupAdamW(
        base_lr=base_lr,
        gate_lr_mult=gate_lr_mult,
        lora_lr=lora_lr,
        weight_decay=0.01,
        clip_norm=1.0,
    )

    sup_tokens, sup_mask = corpus["sup_tokens"], corpus["sup_mask"]
    ret_tokens = corpus["ret_tokens"]
    val_tokens, val_mask = corpus["val_tokens"], corpus["val_mask"]
    n_sup, n_ret = len(sup_tokens), len(ret_tokens)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    seq_len = sup_tokens.shape[1]

    rng = np.random.default_rng(seed + (1000 if phase.upper() == "B" else 0))
    sup_order = rng.permutation(n_sup)
    ret_order = rng.permutation(n_ret)
    sup_cur = 0
    ret_cur = 0

    def next_indices(order, cur, n_total, k):
        idxs = []
        for _ in range(k):
            if cur >= n_total:
                order[:] = rng.permutation(n_total)
                cur = 0
            idxs.append(int(order[cur]))
            cur += 1
        return idxs, cur

    def sup_loss_fn(m, anchor, s0, m0, z1, mask, y, amask, valid, carry_mask):
        outs = m.forward_train_passes(
            anchor, s0, m0, mask, num_loops=3, return_all_passes=True, carry_mask=carry_mask
        )
        denom = mx.sum(amask) + 1e-6
        nll1 = mx.stop_gradient(mx.sum(nn.losses.cross_entropy(z1.astype(mx.float32), y, reduction="none") * amask) / denom)
        nll2 = mx.sum(nn.losses.cross_entropy(outs[2].astype(mx.float32), y, reduction="none") * amask) / denom
        nll3 = mx.sum(nn.losses.cross_entropy(outs[3].astype(mx.float32), y, reduction="none") * amask) / denom

        kl2 = sparse_topk_kl_div(outs[2], z1, valid, topk=128)
        kl3 = sparse_topk_kl_div(outs[3], z1, valid, topk=128)

        # Dual Progressive Margin: T=2 strictly beats T=1, and T=3 strictly beats stop_grad(T=2)!
        prog12 = mx.maximum(0.0, nll2 - nll1 + prog_margin_d1)
        prog23 = mx.maximum(0.0, nll3 - mx.stop_gradient(nll2) + prog_margin_prev)

        total = (
            0.40 * nll2
            + 0.60 * nll3
            + lam_kl * (0.40 * kl2 + 0.60 * kl3)
            + prog_margin_w * (prog12 + prog23)
        )
        return total, (nll1, nll2, nll3, kl2, kl3, prog12, prog23)

    def ret_loss_fn(m, anchor, s0, m0, z1, mask, valid):
        outs = m.forward_train_passes(anchor, s0, m0, mask, num_loops=3, return_all_passes=True, carry_mask=None)
        kl2 = sparse_topk_kl_div(outs[2], z1, valid, topk=128)
        kl3 = sparse_topk_kl_div(outs[3], z1, valid, topk=128)
        return 0.45 * kl2 + 0.55 * kl3, (kl2, kl3)

    sup_vag = nn.value_and_grad(model, sup_loss_fn)
    ret_vag = nn.value_and_grad(model, ret_loss_fn)

    history = []
    t_start = time.time()
    t_log = time.time()
    acc_stats = {"n1": 0.0, "n2": 0.0, "n3": 0.0, "kl3": 0.0, "cnt": 0, "ret_kl": 0.0, "ret_cnt": 0}
    best_score = -1e9

    for step in range(1, steps + 1):
        lr_scale = cosine_lr(step - 1, steps, 1.0, min_lr_ratio=0.10, warmup_frac=0.06)
        is_ret = (rng.random() < ret_frac)

        accum_grads = None
        for _ in range(grad_accum):
            if is_ret:
                idxs, ret_cur = next_indices(ret_order, ret_cur, n_ret, micro_batch)
                b_tok = mx.array(ret_tokens[idxs], dtype=mx.int32)
                x, y = b_tok[:, :-1], b_tok[:, 1:]
                valid = (y != pad_id).astype(mx.float32)
                anchor, s0, m0, z1, mask = model.compute_frozen_prefix(x)
                mx.eval(anchor, s0, m0, z1)
                (loss, (kl2, kl3)), grads = ret_vag(model, anchor, s0, m0, z1, mask, valid)
                mx.eval(loss, kl2, kl3, grads)
                acc_stats["ret_kl"] += float(kl3.item()) / grad_accum
            else:
                idxs, sup_cur = next_indices(sup_order, sup_cur, n_sup, micro_batch)
                b_tok = mx.array(sup_tokens[idxs], dtype=mx.int32)
                b_amask = mx.array(sup_mask[idxs], dtype=mx.float32)
                x, y = b_tok[:, :-1], b_tok[:, 1:]
                valid = ((y != pad_id) | (b_amask > 0.5)).astype(mx.float32)
                anchor, s0, m0, z1, mask = model.compute_frozen_prefix(x)
                mx.eval(anchor, s0, m0, z1)

                cm = None
                if anchor_dropout > 0.0 and rng.random() < anchor_dropout:
                    cm = make_partial_carry_mask(x.shape[0], x.shape[1], rng, frac=0.50)

                (loss, (n1, n2, n3, kl2, kl3, p12, p23)), grads = sup_vag(
                    model, anchor, s0, m0, z1, mask, y, b_amask, valid, cm
                )
                mx.eval(loss, n1, n2, n3, kl3, grads)
                acc_stats["n1"] += float(n1.item()) / grad_accum
                acc_stats["n2"] += float(n2.item()) / grad_accum
                acc_stats["n3"] += float(n3.item()) / grad_accum
                acc_stats["kl3"] += float(kl3.item()) / grad_accum

            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = tree_add(accum_grads, grads)
                mx.eval(accum_grads)

        if grad_accum > 1:
            accum_grads = tree_scale(accum_grads, 1.0 / grad_accum)

        gnorms = opt.step(model, accum_grads, lr_scale=lr_scale)
        if is_ret:
            acc_stats["ret_cnt"] += 1
        else:
            acc_stats["cnt"] += 1

        if step % log_every == 0 or step == steps:
            dt = time.time() - t_log
            tok_s = (log_every * micro_batch * grad_accum * (seq_len - 1)) / max(1e-6, dt)
            c = max(1, acc_stats["cnt"])
            n1_m, n2_m, n3_m = acc_stats["n1"] / c, acc_stats["n2"] / c, acc_stats["n3"] / c
            kl_m = acc_stats["kl3"] / c
            gd = model.gate_diagnostics(T=3)
            print(
                f"  [Ph{phase} Step {step:>4d}/{steps}] lr_s={lr_scale:.2f} | "
                f"NLL 1->2->3: {n1_m:.3f}->{n2_m:.3f}->{n3_m:.3f} (d12={n1_m-n2_m:+.3f}, d23={n2_m-n3_m:+.3f}) | "
                f"kl3={kl_m:.3f} | gs1={gd['gs_p1_mean']*100:.2f}% gs2={gd['gs_p2_mean']*100:.2f}% "
                f"mix={gd.get('mixer_gamma_mean',0)*100:.2f}% | {tok_s:.0f} tok/s",
                flush=True,
            )
            acc_stats = {"n1": 0.0, "n2": 0.0, "n3": 0.0, "kl3": 0.0, "cnt": 0, "ret_kl": 0.0, "ret_cnt": 0}
            t_log = time.time()

        if step % val_every == 0 or step == steps:
            vr = eval_fast_monitors(
                model, tokenizer, val_tokens, val_mask, arc_c_val, sciq_val, wt_val,
                include_controls=(phase.upper() == "B"),
            )
            gd = model.gate_diagnostics(T=3)
            vn = vr["val_nll"]
            n1v, n2v, n3v = vn["1"], vn["2"], vn["3"]
            print(
                f"    >>> [VAL Step {step}] Held-out NLL 1->2->3->3cd: "
                f"{n1v:.4f} -> {n2v:.4f} ({n1v-n2v:+.4f}) -> {n3v:.4f} ({n2v-n3v:+.4f}) -> {vn['3cd']:.4f}",
                flush=True,
            )
            for k_arm in ("ctrl_T1", "anchor_T2", "T2", "T3", "T3_cd"):
                if k_arm in vr:
                    a = vr[k_arm]
                    print(
                        f"        {k_arm:10s}: ARC-C={a['arcc_val']*100:.1f}% | SciQ={a['sciq_val']*100:.1f}% | WT2-PPL={a['wt2_ppl']:.2f}",
                        flush=True,
                    )
            # Composite score favoring genuine T=3 accuracy + NLL drop without PPL blowup
            ppl_pen = max(0.0, vr["T3"]["wt2_ppl"] - stock_wt * 1.05) * 0.1
            score = 0.5 * (vr["T3"]["arcc_val"] + vr["T3"]["sciq_val"]) + 0.15 * (n1v - n3v) - ppl_pen
            history.append({"step": step, "val": vr, "gates": gd, "score": score, "elapsed_sec": time.time() - t_start})
            if score >= best_score:
                best_score = score
                model.save_adapter(out_dir, meta={"phase": phase, "best_step": step, "val": vr, "gates": gd})
                print(f"        [Saved BEST -> {out_dir} (score={score:.4f})]", flush=True)

    # Also save final checkpoint separately for inspection
    final_dir = out_dir + "_final"
    model.save_adapter(final_dir, meta={"phase": phase, "step": steps, "history": history, "elapsed_sec": time.time() - t_start})
    with open(os.path.join(RESULTS_DIR, f"train_kanana_open_v3_phase{phase}.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "phase": phase,
                "steps": steps,
                "tokens_seen": steps * micro_batch * grad_accum * seq_len,
                "stock_val_ref": {"arcc_val": stock_arcc, "sciq_val": stock_sciq, "wt2_ppl": stock_wt},
                "history": history,
                "elapsed_sec": time.time() - t_start,
            },
            f,
            indent=2,
        )
    print(f"Finished Phase {phase} in {(time.time()-t_start)/60:.1f} min.", flush=True)
    return history


def run_full_causal_eval(base_model, tokenizer, adapter_dir: str, tag: str, gsm8k_n: int = 120):
    print(f"\n================ FULL 6-ARM CAUSAL EVALUATION: {tag} ================", flush=True)
    model = OpenChannelLoopedModel.load_adapter(base_model, adapter_dir)
    gd = model.gate_diagnostics(T=3)
    print(f"  Loaded adapter from {adapter_dir} | use_lora={model.cfg.use_lora} | gates={gd}", flush=True)

    data_cache = BenchmarkDataCache(tokenizer, fast_mode=False)
    arc_c_items = load_arc_challenge_test(n_limit=400)

    arms = [
        ("stock_T1", ArmWrapper(model, num_loops=1, mode="stock")),
    ]
    if model.cfg.use_lora:
        arms.append(("control_T1_same_lora", ArmWrapper(model, num_loops=1, mode="control_t1")))
        arms.append(("anchor_only_T2", ArmWrapper(model, num_loops=2, mode="anchor_only")))
    arms.extend([
        ("loop_T2", ArmWrapper(model, num_loops=2, mode="loop", loopcd_omega=0.0)),
        ("loop_T3", ArmWrapper(model, num_loops=3, mode="loop", loopcd_omega=0.0)),
        ("loop_T3_cd025", ArmWrapper(model, num_loops=3, mode="loop", loopcd_omega=0.25, loopcd_ref="prev")),
    ])

    all_res: Dict[str, Any] = {"tag": tag, "adapter_dir": adapter_dir, "gates": gd, "arms": {}, "mcnemar_vs_stock": {}}
    stock_vec_4 = None
    stock_vec_5 = None
    stock_gsm_vec = None

    for aname, arm in arms:
        print(f"\n--- Evaluating Arm: {aname} ---", flush=True)
        suite = eval_suite_vectors(arm, tokenizer, data_cache, arc_c_items=arc_c_items, include_ppl=True)
        gsm = eval_gsm8k_generative(arm, tokenizer, n_problems=gsm8k_n, max_new_tokens=384, use_chat_template=False, verbose_every=30)

        print(
            f"  [{aname}] KoPPL={suite['ko_ppl']['ppl']:.2f} EnPPL={suite['en_ppl']['ppl']:.2f} | "
            f"KMMLU={suite['kmmlu']['acc']*100:.2f}% KoBEST={suite['kobest']['avg']*100:.2f}% "
            f"HAERAE={suite['haerae']['acc']*100:.2f}% ARC-E={suite['arc_easy']['acc']*100:.2f}% "
            f"ARC-C={suite['arc_challenge']['acc']*100:.2f}% | "
            f"Mean4={suite['mean_4suite']*100:.2f}% Mean5={suite['mean_5suite']*100:.2f}% | "
            f"GSM8K={gsm['acc']*100:.2f}% ({gsm['correct']}/{gsm['total']}, {gsm['mean_tokens']:.0f} tok)",
            flush=True,
        )

        if aname == "stock_T1":
            stock_vec_4 = suite["all_4suite_vec"]
            stock_vec_5 = suite["all_5suite_vec"]
            stock_gsm_vec = gsm["vec"]
        else:
            mc4 = mcnemar_exact_p(stock_vec_4, suite["all_4suite_vec"])
            mc5 = mcnemar_exact_p(stock_vec_5, suite["all_5suite_vec"])
            mcg = mcnemar_exact_p(stock_gsm_vec, gsm["vec"])
            all_res["mcnemar_vs_stock"][aname] = {"4suite_3050": mc4, "5suite_3450": mc5, "gsm8k": mcg}
            print(
                f"    McNemar vs Stock: 4-suite(+{mc4['wins']}/-{mc4['losses']}, net={mc4['net']:+d}, p={mc4['p_value']:.4g}) | "
                f"5-suite(+{mc5['wins']}/-{mc5['losses']}, net={mc5['net']:+d}, p={mc5['p_value']:.4g}) | "
                f"GSM8K(+{mcg['wins']}/-{mcg['losses']}, net={mcg['net']:+d}, p={mcg['p_value']:.4g})",
                flush=True,
            )

        # Strip large per-item vectors before compact JSON dump (keep summary + gsm samples)
        compact = {
            "ko_ppl": suite["ko_ppl"],
            "en_ppl": suite["en_ppl"],
            "kmmlu": {k: v for k, v in suite["kmmlu"].items() if k != "vec"},
            "kobest": {k: v for k, v in suite["kobest"].items() if k != "vec"},
            "haerae": {k: v for k, v in suite["haerae"].items() if k != "vec"},
            "arc_easy": {k: v for k, v in suite["arc_easy"].items() if k != "vec"},
            "arc_challenge": {k: v for k, v in suite["arc_challenge"].items() if k != "vec"},
            "mean_4suite": suite["mean_4suite"],
            "mean_5suite": suite["mean_5suite"],
            "gsm8k": {k: v for k, v in gsm.items() if k != "vec"},
        }
        all_res["arms"][aname] = compact

    out_path = os.path.join(RESULTS_DIR, f"causal_eval_{tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2, ensure_ascii=False)
    print(f"\nSaved full causal evaluation -> {out_path}", flush=True)
    return all_res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, required=True, choices=["phaseA", "phaseB", "evalA", "evalB"])
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--gsm8k_n", type=int, default=120)
    args = parser.parse_args()

    print(f"Loading {MODEL_ID}...", flush=True)
    base_model, tokenizer = load_base_llama(MODEL_ID)

    if args.stage == "phaseA":
        corpus = build_or_load_open_corpus(tokenizer, seq_len=384)
        cfg = OpenChannelConfig(
            model_id=MODEL_ID,
            core_start=15,
            core_end=23,          # lowest-BI 8 middle layers from exp6 diagnostics
            n_coda_lora_layers=6, # adapt L23..28 in Phase B, freeze final 3 readout layers L29..31!
            entry_rank=128,
            mixer_rank=64,
            use_mixers=True,
            lora_rank=16,
            use_lora=False,       # Phase A: ZERO LoRA!
            max_extra_passes=3,
            delta_rms_match=True,
        )
        model = OpenChannelLoopedModel(base_model, cfg)
        train_open_channel(
            model,
            tokenizer,
            corpus,
            phase="A",
            out_dir=CKPT_PHASE_A,
            steps=args.steps,
            micro_batch=2,
            grad_accum=2,
            base_lr=3.0e-4,
            gate_lr_mult=20.0,
            lam_kl=0.15,
            ret_frac=0.20,
            prog_margin_w=1.0,
            prog_margin_d1=0.05,
            prog_margin_prev=0.025,
            anchor_dropout=0.0,
            val_every=100,
        )
    elif args.stage == "phaseB":
        corpus = build_or_load_open_corpus(tokenizer, seq_len=384)
        model = OpenChannelLoopedModel.load_adapter(base_model, CKPT_PHASE_A)
        train_open_channel(
            model,
            tokenizer,
            corpus,
            phase="B",
            out_dir=CKPT_PHASE_B,
            steps=args.steps,
            micro_batch=2,
            grad_accum=2,
            base_lr=2.0e-4,
            gate_lr_mult=20.0,
            lora_lr=2.5e-5,
            lam_kl=0.15,
            ret_frac=0.20,
            prog_margin_w=1.0,
            prog_margin_d1=0.05,
            prog_margin_prev=0.025,
            anchor_dropout=0.35,  # Partial-Span Anchor Dropout blocks static LoRA shortcuts!
            val_every=100,
        )
    elif args.stage == "evalA":
        run_full_causal_eval(base_model, tokenizer, CKPT_PHASE_A, tag="kanana_open_v3_phaseA", gsm8k_n=args.gsm8k_n)
    elif args.stage == "evalB":
        run_full_causal_eval(base_model, tokenizer, CKPT_PHASE_B, tag="kanana_open_v3_phaseB", gsm8k_n=args.gsm8k_n)


if __name__ == "__main__":
    main()
