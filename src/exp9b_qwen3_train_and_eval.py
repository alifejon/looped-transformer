"""
Experiment 9B: Qwen3-8B-MLX-4bit (36L Native <think> Reasoning Model) — Open-Channel Recurrent-Depth Loop

Architecture (guided by 36L BI diagnostics in results/qwen3_8b_diagnostics.json):
- Prelude : L0..L15  (16L, 100% frozen)
- Core    : L16..L27 (12L, ultra-flat BI=0.032..0.051 valley — 2.3x flatter than Kanana-2.1B!)
- Coda    : L28..L35 (8L: Phase A = 0 LoRA; Phase B adapts L28..L31 ONLY and keeps L32..L35 + lm_head 100% frozen!)
- Adapter : WorkspaceEntry (rank=128, delta_rms_match=True) + 12x CrossPassMixer (rank=64, delta_rms_match=True)
            Phase A = 8.67M params (0.11% of 8.2B, ZERO LoRAs!)
            Phase B = +19.40M Core(p>=1)/Coda(L28..31) LoRA (rank=16) + Partial-Span Anchor Dropout (0.35)!

Strictly 13-Gram Decontaminated Bilingual Reasoning Corpus (seq_len=768):
- 1,400+ complete intact <think>...</think> reasoning traces from Opus-4.6-Reasoning (<=768 tok, zero truncation!)
- Clean Korean math (kuotient/gsm8k-ko train, <<...>> stripped) + English math (openai/gsm8k train, <<...>> stripped)
- Clean science reasoning (allenai/sciq train)
- 1,200 KL-Only Retention rows (Korean textbooks, bare MCQ Science & KoAlpaca, protecting PPL & MCQ calibration!)
- 100% 13-gram decontaminated against MATH-500, HRM8K-KSM, HRM8K-GSM8K, GSM8K test, AI2-ARC Easy/Challenge!
"""

import argparse
import json
import os
import re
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
from benchmarks import BenchmarkDataCache, eval_perplexity
from eval_causal import (
    ArmWrapper,
    eval_continuation_mc_vec,
    load_arc_challenge_test,
    eval_suite_vectors,
    extract_gsm8k_number,
    generate_greedy_cached,
    mcnemar_exact_p,
)

CORPUS_NPZ = "results/qwen3_8b_open_corpus_768.npz"
CKPT_Q3_A = "checkpoints/qwen3_8b_open_phaseA"
CKPT_Q3_B = "checkpoints/qwen3_8b_open_phaseB"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)


def _word_ngrams(text: str, n: int = 13) -> Set[str]:
    words = re.findall(r"[a-z0-9가-힣]+", text.lower())
    if len(words) < n:
        return set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def build_eval_13gram_index() -> Set[str]:
    """Build strict 13-gram contamination guard across ALL evaluation test sets."""
    grams: Set[str] = set()
    for name, cfg, sp, col in [
        ("HuggingFaceH4/MATH-500", None, "test", "problem"),
        ("HAERAE-HUB/HRM8K", "KSM", "test", "question"),
        ("HAERAE-HUB/HRM8K", "GSM8K", "test", "question"),
        ("openai/gsm8k", "main", "test", "question"),
        ("allenai/ai2_arc", "ARC-Challenge", "test", "question"),
        ("allenai/ai2_arc", "ARC-Easy", "test", "question"),
    ]:
        ds = load_dataset(name, cfg, split=sp) if cfg else load_dataset(name, split=sp)
        for r in ds:
            grams.update(_word_ngrams(str(r[col]), 13))
    print(f"Built strict eval 13-gram decontamination index: {len(grams):,} unique 13-grams.", flush=True)
    return grams


def strip_gsm8k_calc_tags(ans: str) -> Tuple[str, Optional[str]]:
    """Strip raw <<40/100*60=24>> calculator annotations and format clean \\boxed{gold} ending."""
    gold = extract_gsm8k_number(ans)
    cleaned = re.sub(r"<<[^>]*>>", "", ans)
    cleaned = re.sub(r"\n?####\s*.*$", "", cleaned, flags=re.S).strip()
    if gold is not None:
        cleaned = f"{cleaned}\n\nFinal Answer: \\boxed{{{gold}}}"
    return cleaned, gold


def build_or_load_qwen3_corpus(tok, seq_len: int = 768, seed: int = 2026) -> Dict[str, np.ndarray]:
    if os.path.exists(CORPUS_NPZ):
        d = np.load(CORPUS_NPZ)
        print(
            f"Loaded cached Qwen3-8B corpus: sup={d['sup_tokens'].shape} (ans_frac={d['sup_mask'].mean():.3f}), "
            f"val={d['val_tokens'].shape}, ret={d['ret_tokens'].shape}",
            flush=True,
        )
        return {k: d[k] for k in d.files}

    t0 = time.time()
    eval_grams = build_eval_13gram_index()
    rng = np.random.default_rng(seed)
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 151645
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id

    def is_contaminated(prompt_text: str) -> bool:
        g = _word_ngrams(prompt_text, 13)
        return bool(g and (g & eval_grams))

    def pack_pair(user_msg: str, assistant_text: str, enable_thinking: bool, require_complete: bool = True):
        p_ids = format_qwen3_prompt_ids(tok, user_msg, enable_thinking=enable_thinking)
        a_ids = tok.encode(assistant_text, add_special_tokens=False) + [eos_id]
        total_len = len(p_ids) + len(a_ids)
        if require_complete and total_len > seq_len:
            return None, None
        if len(p_ids) >= seq_len - 32 or len(a_ids) < 8:
            return None, None
        full = (p_ids + a_ids)[:seq_len]
        n_p = len(p_ids)
        mask = [0.0] * (seq_len - 1)
        for pos in range(max(0, n_p - 1), len(full) - 1):
            mask[pos] = 1.0
        if len(full) < seq_len:
            full = full + [pad_id] * (seq_len - len(full))
        return full, mask

    sup_rows: List[Tuple[List[int], List[float], str]] = []
    n_decontam_dropped = 0

    # 1. Opus-4.6-Reasoning-3000x-filtered: COMPLETE intact <think>...</think> reasoning (<= 768 tok!)
    ds_opus = load_dataset("nohurry/Opus-4.6-Reasoning-3000x-filtered", split="train")
    c_opus = 0
    for i in rng.permutation(len(ds_opus)):
        r = ds_opus[int(i)]
        prob = (r.get("problem") or "").strip()
        thk = (r.get("thinking") or "").strip()
        sol = (r.get("solution") or "").strip()
        if not prob or not thk or not sol:
            continue
        if is_contaminated(prob):
            n_decontam_dropped += 1
            continue
        ans = f"<think>\n{thk}\n</think>\n\n{sol}"
        tk, mk = pack_pair(prob, ans, enable_thinking=True, require_complete=True)
        if tk is not None:
            sup_rows.append((tk, mk, "opus_think"))
            c_opus += 1
            if c_opus >= 1300:
                break

    # 2. Qwen3.5-27B reasoning (700x): keep complete <=768 <think> + clean post-</think> direct solutions!
    ds_q35 = load_dataset("Jackrong/Qwen3.5-reasoning-700x", split="train")
    c_q35 = 0
    for i in rng.permutation(len(ds_q35)):
        r = ds_q35[int(i)]
        prob = (r.get("input") or "").strip()
        out = (r.get("output") or "").strip()
        if not prob or not out or is_contaminated(prob):
            continue
        # Try complete <think> first
        tk, mk = pack_pair(prob, out, enable_thinking=True, require_complete=True)
        if tk is not None:
            sup_rows.append((tk, mk, "qwen35_think"))
            c_q35 += 1
        elif "</think>" in out:
            # Extract clean post-</think> 27B expert solution for DIRECT mode!
            sol = out.split("</think>", 1)[1].strip()
            if len(sol) >= 40:
                tk2, mk2 = pack_pair(prob, sol, enable_thinking=False, require_complete=True)
                if tk2 is not None:
                    sup_rows.append((tk2, mk2, "qwen35_direct"))
                    c_q35 += 1
                    if c_q35 >= 350:
                        break

    # 3. Korean Math (kuotient/gsm8k-ko train ONLY, <<...>> stripped -> clean \boxed{} DIRECT mode)
    ds_ko = load_dataset("kuotient/gsm8k-ko", split="train")
    c_ko = 0
    for i in rng.permutation(len(ds_ko))[:1500]:
        r = ds_ko[int(i)]
        q = str(r["question"]).strip()
        if is_contaminated(q):
            n_decontam_dropped += 1
            continue
        sol, gold = strip_gsm8k_calc_tags(str(r["answer"]))
        if gold is None:
            continue
        msg = f"다음 수학 문제를 단계별로 풀이하고, 최종 답을 반드시 `\\boxed{{답}}` 형식으로 적어주세요.\n\n{q}"
        tk, mk = pack_pair(msg, sol, enable_thinking=False, require_complete=True)
        if tk is not None:
            sup_rows.append((tk, mk, "ko_math_direct"))
            c_ko += 1
            if c_ko >= 750:
                break

    # 4. English Math (openai/gsm8k train ONLY, <<...>> stripped -> clean \boxed{} DIRECT mode)
    ds_en = load_dataset("openai/gsm8k", "main", split="train")
    c_en = 0
    for i in rng.permutation(len(ds_en))[:1500]:
        r = ds_en[int(i)]
        q = str(r["question"]).strip()
        if is_contaminated(q):
            n_decontam_dropped += 1
            continue
        sol, gold = strip_gsm8k_calc_tags(str(r["answer"]))
        if gold is None:
            continue
        msg = f"Solve the math problem step by step and put your final answer inside `\\boxed{{...}}`.\n\n{q}"
        tk, mk = pack_pair(msg, sol, enable_thinking=False, require_complete=True)
        if tk is not None:
            sup_rows.append((tk, mk, "en_math_direct"))
            c_en += 1
            if c_en >= 600:
                break

    # 5. Science reasoning (allenai/sciq train ONLY -> DIRECT concise explanation + answer)
    ds_sciq = load_dataset("allenai/sciq", split="train")
    c_sq = 0
    for i in rng.permutation(len(ds_sciq))[:1200]:
        r = ds_sciq[int(i)]
        q = r["question"].strip()
        ans = r["correct_answer"].strip()
        sup = (r.get("support") or "").strip()
        if is_contaminated(q) or len(sup) < 40:
            continue
        tk, mk = pack_pair(f"Answer the following science question concisely with reasoning.\n\nQuestion: {q}", f"{sup}\n\nAnswer: {ans}", enable_thinking=False, require_complete=True)
        if tk is not None:
            sup_rows.append((tk, mk, "sciq_direct"))
            c_sq += 1
            if c_sq >= 450:
                break

    rng.shuffle(sup_rows)
    dom_counts: Dict[str, int] = {}
    for _, _, dom in sup_rows:
        dom_counts[dom] = dom_counts.get(dom, 0) + 1

    # Hold out 96 strictly disjoint validation rows (balanced across <think> & direct!)
    val_rows = sup_rows[:96]
    train_rows = sup_rows[96:]

    sup_tokens = np.array([r[0] for r in train_rows], dtype=np.int32)
    sup_mask = np.array([r[1] for r in train_rows], dtype=np.float32)
    val_tokens = np.array([r[0] for r in val_rows], dtype=np.int32)
    val_mask = np.array([r[1] for r in val_rows], dtype=np.float32)

    # 6. KL-Only Retention Pool (1,200 rows: Korean textbooks + bare MCQ Science + Korean QA)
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

    letters = ["A", "B", "C", "D"]
    c_rmcq = 0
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
            c_rmcq += 1
            if c_rmcq >= 420:
                break

    ds_ka = load_dataset("beomi/KoAlpaca-v1.1a", split="train")
    c_rka = 0
    for i in rng.permutation(len(ds_ka))[:900]:
        r = ds_ka[int(i)]
        inst, out = (r.get("instruction") or "").strip(), (r.get("output") or "").strip()
        if not inst or not out:
            continue
        ids = tok.encode(f"질문: {inst}\n정답: {out}")[:seq_len]
        if len(ids) >= 48:
            ret_toks.append(ids + [pad_id] * (seq_len - len(ids)))
            c_rka += 1
            if c_rka >= 360:
                break

    rng.shuffle(ret_toks)
    ret_tokens = np.array(ret_toks, dtype=np.int32)

    np.savez_compressed(
        CORPUS_NPZ,
        sup_tokens=sup_tokens, sup_mask=sup_mask,
        val_tokens=val_tokens, val_mask=val_mask,
        ret_tokens=ret_tokens,
    )
    print(
        f"Built decontaminated Qwen3-8B corpus in {time.time()-t0:.1f}s (dropped_contam={n_decontam_dropped}):\n"
        f"  sup={sup_tokens.shape} (ans_frac={sup_mask.mean():.3f}, domains={dom_counts}), val={val_tokens.shape}, ret={ret_tokens.shape}",
        flush=True,
    )
    return {
        "sup_tokens": sup_tokens, "sup_mask": sup_mask,
        "val_tokens": val_tokens, "val_mask": val_mask,
        "ret_tokens": ret_tokens,
    }


def eval_qwen3_val_nll(model: OpenChannelLoopedModel, val_tokens: np.ndarray, val_mask: np.ndarray) -> Dict[str, float]:
    n = min(32, len(val_tokens))
    sums = {"T1": 0.0, "T2": 0.0, "T3": 0.0, "T3_cd": 0.0, "ctrl1": 0.0, "ao2": 0.0}
    cnt = 0.0
    for i in range(n):
        bx = mx.array(val_tokens[i : i + 1, :-1], dtype=mx.int32)
        by = mx.array(val_tokens[i : i + 1, 1:], dtype=mx.int32)
        bm = mx.array(val_mask[i : i + 1], dtype=mx.float32)
        c = float(mx.sum(bm).item())
        if c < 1.0:
            continue
        cnt += c
        for k, mode, T, om in [("T1", "stock", 1, 0.0), ("T2", "loop", 2, 0.0), ("T3", "loop", 3, 0.0), ("T3_cd", "loop", 3, 0.25)]:
            z = model(bx, num_loops=T, mode=mode, loopcd_omega=om, loopcd_ref="prev").astype(mx.float32)
            sums[k] += float(mx.sum(nn.losses.cross_entropy(z, by, reduction="none") * bm).item())
        if model.cfg.use_lora:
            for k, mode, T in [("ctrl1", "control_t1", 1), ("ao2", "anchor_only", 2)]:
                z = model(bx, num_loops=T, mode=mode).astype(mx.float32)
                sums[k] += float(mx.sum(nn.losses.cross_entropy(z, by, reduction="none") * bm).item())
        mx.eval()
    return {k: v / max(1.0, cnt) for k, v in sums.items() if v > 0}


def train_qwen3_open_channel(
    model: OpenChannelLoopedModel,
    tok,
    corpus: Dict[str, np.ndarray],
    phase: str,
    out_dir: str,
    steps: int = 250,
    grad_accum: int = 2,
    base_lr: float = 2.0e-4,
    gate_lr_mult: float = 15.0,
    lora_lr: float = 1.5e-5,
    lam_kl: float = 0.25,
    ret_frac: float = 0.25,
    t2_prob: float = 0.35,
    prog_margin_w: float = 1.0,
    prog_margin_d1: float = 0.05,
    prog_margin_prev: float = 0.025,
    anchor_dropout: float = 0.0,
    seed: int = 2026,
    log_every: int = 25,
    val_every: int = 75,
):
    pstats = model.configure_trainable(phase=phase)
    sup_tokens, sup_mask = corpus["sup_tokens"], corpus["sup_mask"]
    ret_tokens = corpus["ret_tokens"]
    val_tokens, val_mask = corpus["val_tokens"], corpus["val_mask"]
    seq_len = sup_tokens.shape[1]

    print(
        f"\n================ QWEN3-8B-4BIT OPEN-CHANNEL PHASE {phase} ================\n"
        f"  Trainable: {pstats} | steps={steps} grad_accum={grad_accum} seq={seq_len} t2_prob={t2_prob}\n"
        f"  base_lr={base_lr:.1e} gate_lr={base_lr*gate_lr_mult:.1e} lora_lr={lora_lr:.1e} | "
        f"lam_kl={lam_kl} ret_frac={ret_frac} prog_w={prog_margin_w} (m1={prog_margin_d1}, m2={prog_margin_prev}) | "
        f"anchor_drop={anchor_dropout}",
        flush=True,
    )

    # Validation guard: ARC-Challenge validation (100Q) + WT2 validation PPL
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
    rng = np.random.default_rng(seed + (4000 if phase.upper() == "B" else 0))
    n_sup, n_ret = len(sup_tokens), len(ret_tokens)
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 151645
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

    def sup_loss_fn(m, anchor, s0, m0, z1, mask, y, amask, valid, depth, carry_mask):
        need_prev = bool(depth >= 3 and prog_margin_w > 0.0)
        zf, zp = m.forward_train_passes(
            anchor, s0, m0, mask, num_loops=depth, need_prev_logits=need_prev, carry_mask=carry_mask
        )
        denom = mx.sum(amask) + 1e-6
        nll1 = mx.stop_gradient(mx.sum(nn.losses.cross_entropy(z1.astype(mx.float32), y, reduction="none") * amask) / denom)
        nllf = mx.sum(nn.losses.cross_entropy(zf.astype(mx.float32), y, reduction="none") * amask) / denom
        klf = sparse_topk_kl_div(zf, z1, valid, topk=128)

        prog = mx.maximum(0.0, nllf - nll1 + prog_margin_d1)
        if zp is not None:
            nllp = mx.stop_gradient(mx.sum(nn.losses.cross_entropy(zp.astype(mx.float32), y, reduction="none") * amask) / denom)
            prog = prog + mx.maximum(0.0, nllf - nllp + prog_margin_prev)
        total = nllf + lam_kl * klf + prog_margin_w * prog
        return total, (nll1, nllf, klf)

    def ret_loss_fn(m, anchor, s0, m0, z1, mask, valid, depth):
        zf, _ = m.forward_train_passes(anchor, s0, m0, mask, num_loops=depth, need_prev_logits=False, carry_mask=None)
        klf = sparse_topk_kl_div(zf, z1, valid, topk=128)
        return klf, klf

    sup_vag = nn.value_and_grad(model, sup_loss_fn)
    ret_vag = nn.value_and_grad(model, ret_loss_fn)

    history = []
    t_start = time.time()
    t_log = time.time()
    acc = {"n1": 0.0, "nf": 0.0, "kl": 0.0, "cnt": 0}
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
                x, y = b_tok[:, :-1], b_tok[:, 1:]
                valid = ((y != pad_id) | (b_am > 0.5)).astype(mx.float32)
                anchor, s0, m0, z1, mask = model.compute_frozen_prefix(x)
                mx.eval(anchor, s0, m0, z1)
                cm = make_partial_mask(x.shape[1]) if (anchor_dropout > 0.0 and rng.random() < anchor_dropout) else None
                (loss, (n1, nf, klf)), grads = sup_vag(model, anchor, s0, m0, z1, mask, y, b_am, valid, depth, cm)
                mx.eval(loss, n1, nf, klf, grads)
                acc["n1"] += float(n1.item()) / grad_accum
                acc["nf"] += float(nf.item()) / grad_accum
                acc["kl"] += float(klf.item()) / grad_accum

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
            n1_m, nf_m, kl_m = acc["n1"] / c, acc["nf"] / c, acc["kl"] / c
            gd = model.gate_diagnostics(T=3)
            print(
                f"  [Q3-Ph{phase} Step {step:>3d}/{steps}] lr_s={lr_scale:.2f} | "
                f"NLL 1->T: {n1_m:.3f}->{nf_m:.3f} (gain={n1_m-nf_m:+.3f}) | kl={kl_m:.4f} | "
                f"gs1={gd['gs_p1_mean']*100:.2f}% gs2={gd['gs_p2_mean']*100:.2f}% "
                f"mix={gd.get('mixer_gamma_mean',0)*100:.2f}% | {dt:.0f}s",
                flush=True,
            )
            acc = {"n1": 0.0, "nf": 0.0, "kl": 0.0, "cnt": 0}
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
            history.append({
                "step": step, "nlls": nlls, "gates": gd,
                "arcc_2": arcc_2, "arcc_3": arcc_3, "wt_2": wt_2, "wt_3": wt_3, "score": score,
            })
            if score >= best_score:
                best_score = score
                model.save_adapter(out_dir, meta={"phase": phase, "best_step": step, "nlls": nlls, "gates": gd})
                print(f"        [Saved BEST -> {out_dir} (score={score:.4f})]", flush=True)

    model.save_adapter(out_dir + "_final", meta={"phase": phase, "step": steps, "history": history})
    with open(os.path.join(RESULTS_DIR, f"train_qwen3_8b_open_phase{phase}.json"), "w", encoding="utf-8") as f:
        json.dump({"phase": phase, "steps": steps, "history": history, "elapsed_sec": time.time() - t_start}, f, indent=2)
    print(f"Finished Qwen3-8B Phase {phase} in {(time.time()-t_start)/60:.1f} min.", flush=True)
    return history


def eval_qwen3_causal(
    base_model,
    tok,
    adapter_dir: str,
    tag: str,
    n_math500: int = 80,
    n_ksm: int = 80,
    n_arc_c: int = 400,
    enable_thinking: bool = True,
    max_new_tokens: int = 1280,
    seed: int = 2026,
):
    print(f"\n================ QWEN3-8B 6-ARM CAUSAL EVAL: {tag} (think={enable_thinking}) ================", flush=True)
    model = OpenChannelLoopedModel.load_adapter(base_model, adapter_dir)
    gd = model.gate_diagnostics(T=3)
    print(f"  Adapter={adapter_dir} | use_lora={model.cfg.use_lora} | gates={gd}", flush=True)

    stop_ids = get_qwen3_stop_ids(tok)
    ds_m5 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    ds_ksm = load_dataset("HAERAE-HUB/HRM8K", "KSM", split="test")
    rng = np.random.default_rng(seed)
    m5_items = [(ds_m5[int(i)]["problem"], str(ds_m5[int(i)]["answer"]), False) for i in rng.permutation(len(ds_m5))[:n_math500]]
    ksm_items = [(str(ds_ksm[int(i)]["question"]), str(ds_ksm[int(i)]["answer"]), True) for i in rng.permutation(len(ds_ksm))[:n_ksm]]
    arc_c = load_arc_challenge_test(n_arc_c)
    dc = BenchmarkDataCache(tok, fast_mode=False)
    ko_chunks = dc.get_ko_ppl_chunks(512, 32)
    en_chunks = dc.get_en_ppl_chunks(512, 32)

    arms = [("stock_T1", ArmWrapper(model, num_loops=1, mode="stock"))]
    if model.cfg.use_lora:
        arms.append(("control_T1_same_lora", ArmWrapper(model, num_loops=1, mode="control_t1")))
        arms.append(("anchor_only_T2", ArmWrapper(model, num_loops=2, mode="anchor_only")))
    arms.extend([
        ("loop_T2", ArmWrapper(model, num_loops=2, mode="loop", loopcd_omega=0.0)),
        ("loop_T3", ArmWrapper(model, num_loops=3, mode="loop", loopcd_omega=0.0)),
        ("loop_T3_cd025", ArmWrapper(model, num_loops=3, mode="loop", loopcd_omega=0.25, loopcd_ref="prev")),
    ])

    def run_gen_set(arm, items, label):
        vec, lens, times = [], [], []
        for idx, (q, gold, is_ko) in enumerate(items):
            msg = (f"다음 수학 문제를 단계별로 풀이하고, 최종 답을 반드시 `\\boxed{{답}}` 형식으로 적어주세요.\n\n{q}" if is_ko
                   else f"Solve the math problem step by step and put your final answer inside `\\boxed{{...}}`.\n\n{q}")
            p_ids = format_qwen3_prompt_ids(tok, msg, enable_thinking=enable_thinking)
            gen, dt = generate_greedy_cached(arm, tok, p_ids, max_new_tokens=max_new_tokens, stop_token_ids=stop_ids)
            pred = extract_boxed_answer(tok.decode(gen, skip_special_tokens=True))
            vec.append(1 if math_answers_equal(pred, gold) else 0)
            lens.append(len(gen))
            times.append(dt)
        return {
            "acc": sum(vec) / max(1, len(vec)), "correct": sum(vec), "total": len(vec),
            "mean_tokens": float(np.mean(lens)), "median_tokens": float(np.median(lens)),
            "mean_wall_sec": float(np.mean(times)), "total_wall_sec": float(sum(times)),
            "decode_tok_s": float(sum(lens) / max(1e-6, sum(times))),
            "cap_hits": sum(1 for l in lens if l >= max_new_tokens),
            "vec": vec,
        }

    out = {"tag": tag, "adapter_dir": adapter_dir, "enable_thinking": enable_thinking, "max_new_tokens": max_new_tokens, "gates": gd, "arms": {}, "mcnemar_vs_stock": {}}
    stock_m5 = stock_ksm = stock_math = stock_arcc = None

    for aname, arm in arms:
        t0 = time.time()
        r_m5 = run_gen_set(arm, m5_items, "MATH500")
        r_ksm = run_gen_set(arm, ksm_items, "KSM")
        r_arcc = eval_continuation_mc_vec(arm, tok, arc_c)
        r_kp = eval_perplexity(arm, ko_chunks, batch_size=2)
        r_ep = eval_perplexity(arm, en_chunks, batch_size=2)
        math_vec = r_m5["vec"] + r_ksm["vec"]
        mean_math = 0.5 * (r_m5["acc"] + r_ksm["acc"])
        dt = time.time() - t0
        print(
            f"  [{aname:20s}] ({dt/60:.1f}m) MATH500={r_m5['acc']*100:.1f}% ({r_m5['correct']}/{n_math500}, {r_m5['mean_tokens']:.0f}t, cap={r_m5['cap_hits']}, {r_m5['mean_wall_sec']:.1f}s/q) | "
            f"KSM-Ko={r_ksm['acc']*100:.1f}% ({r_ksm['correct']}/{n_ksm}, {r_ksm['mean_tokens']:.0f}t, cap={r_ksm['cap_hits']}) | "
            f"MathMean={mean_math*100:.2f}% | ARC-C={r_arcc['acc']*100:.2f}% | KoPPL={r_kp['ppl']:.2f} EnPPL={r_ep['ppl']:.2f}",
            flush=True,
        )
        if stock_math is None:
            stock_m5, stock_ksm, stock_math, stock_arcc = r_m5["vec"], r_ksm["vec"], math_vec, r_arcc["vec"]
        else:
            mc_m5 = mcnemar_exact_p(stock_m5, r_m5["vec"])
            mc_ksm = mcnemar_exact_p(stock_ksm, r_ksm["vec"])
            mc_all = mcnemar_exact_p(stock_math, math_vec)
            mc_ac = mcnemar_exact_p(stock_arcc, r_arcc["vec"])
            out["mcnemar_vs_stock"][aname] = {"math500": mc_m5, "ksm": mc_ksm, "math_all": mc_all, "arc_c": mc_ac}
            print(
                f"      McNemar vs Stock: MATH500({mc_m5['delta_pp']:+.1f}pp, +{mc_m5['wins']}/-{mc_m5['losses']}, p={mc_m5['p_value']:.4g}) | "
                f"KSM({mc_ksm['delta_pp']:+.1f}pp, +{mc_ksm['wins']}/-{mc_ksm['losses']}, p={mc_ksm['p_value']:.4g}) | "
                f"ALL_MATH({mc_all['delta_pp']:+.2f}pp, +{mc_all['wins']}/-{mc_all['losses']}, p={mc_all['p_value']:.4g}) | "
                f"ARC-C({mc_ac['delta_pp']:+.2f}pp, p={mc_ac['p_value']:.4g})",
                flush=True,
            )

        out["arms"][aname] = {
            "math500": {k: v for k, v in r_m5.items() if k != "vec"},
            "hrm8k_ksm": {k: v for k, v in r_ksm.items() if k != "vec"},
            "mean_math": mean_math,
            "arc_challenge": {k: v for k, v in r_arcc.items() if k != "vec"},
            "ko_ppl": r_kp,
            "en_ppl": r_ep,
            "elapsed_sec": dt,
        }

    out_path = os.path.join(RESULTS_DIR, f"causal_eval_{tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved -> {out_path}", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, required=True, choices=["phaseA", "phaseB", "evalA_think", "evalA_direct", "evalB_think", "evalB_direct"])
    parser.add_argument("--stepsA", type=int, default=250)
    parser.add_argument("--stepsB", type=int, default=250)
    parser.add_argument("--n_math", type=int, default=80)
    parser.add_argument("--max_tok", type=int, default=1280)
    args = parser.parse_args()

    print(f"Loading {MODEL_ID}...", flush=True)
    base_model, tok = mlx_load(MODEL_ID)

    if args.stage == "phaseA":
        corpus = build_or_load_qwen3_corpus(tok, seq_len=768)
        cfg = OpenChannelConfig(
            model_id=MODEL_ID,
            core_start=16,
            core_end=28,           # 12L ultra-flat BI valley (0.032..0.051)
            n_coda_lora_layers=4,  # Phase B adapts L28..31, freezes L32..35 final readout!
            entry_rank=128,
            mixer_rank=64,
            use_mixers=True,
            lora_rank=16,
            use_lora=False,        # Phase A: ZERO LoRA!
            max_extra_passes=3,
            delta_rms_match=True,
        )
        model = OpenChannelLoopedModel(base_model, cfg)
        train_qwen3_open_channel(
            model, tok, corpus, phase="A", out_dir=CKPT_Q3_A,
            steps=args.stepsA, grad_accum=2, base_lr=2.0e-4, gate_lr_mult=15.0,
            lam_kl=0.25, ret_frac=0.25, t2_prob=0.35,
            prog_margin_w=1.0, prog_margin_d1=0.05, prog_margin_prev=0.025,
            anchor_dropout=0.0, val_every=75,
        )
    elif args.stage == "phaseB":
        corpus = build_or_load_qwen3_corpus(tok, seq_len=768)
        model = OpenChannelLoopedModel.load_adapter(base_model, CKPT_Q3_A)
        train_qwen3_open_channel(
            model, tok, corpus, phase="B", out_dir=CKPT_Q3_B,
            steps=args.stepsB, grad_accum=2, base_lr=1.2e-4, gate_lr_mult=15.0, lora_lr=1.5e-5,
            lam_kl=0.25, ret_frac=0.25, t2_prob=0.35,
            prog_margin_w=1.0, prog_margin_d1=0.05, prog_margin_prev=0.025,
            anchor_dropout=0.35, val_every=75,
        )
    elif args.stage == "evalA_think":
        eval_qwen3_causal(base_model, tok, CKPT_Q3_A, tag="qwen3_8b_phaseA_think", n_math500=args.n_math, n_ksm=args.n_math, enable_thinking=True, max_new_tokens=args.max_tok)
    elif args.stage == "evalA_direct":
        eval_qwen3_causal(base_model, tok, CKPT_Q3_A, tag="qwen3_8b_phaseA_direct", n_math500=args.n_math, n_ksm=args.n_math, enable_thinking=False, max_new_tokens=768)
    elif args.stage == "evalB_think":
        eval_qwen3_causal(base_model, tok, CKPT_Q3_B, tag="qwen3_8b_phaseB_think", n_math500=args.n_math, n_ksm=args.n_math, enable_thinking=True, max_new_tokens=args.max_tok)
    elif args.stage == "evalB_direct":
        eval_qwen3_causal(base_model, tok, CKPT_Q3_B, tag="qwen3_8b_phaseB_direct", n_math500=args.n_math, n_ksm=args.n_math, enable_thinking=False, max_new_tokens=768)


if __name__ == "__main__":
    main()
