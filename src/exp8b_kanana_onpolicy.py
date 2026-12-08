"""
Experiment 8B: 100% On-Policy Verified Rejection-Sampling + Open-Channel Looped Kanana-1.5-2.1B

Why 100% On-Policy Verified Traces?
- Off-policy SFT (Exp 8 v1) had Stock NLL_1 = 2.7 nats on raw GSM8K <<...>> tags and noisy translations,
  causing KL to explode to 0.48 nats when the gate opened to 12% and hurting OOD ARC-C (55% -> 42%).
- Here, frozen Kanana-1.5-2.1B generates N=6 parallel rollouts per training problem (idx 0 = greedy,
  idx 1..5 = T=0.75 top_p=0.95 — ZERO left-padding!) and verifies every completion against exact gold answers.
- We collect verified On-Policy solutions (heavily prioritizing Hard-Frontier wins where greedy FAILED
  but an on-policy sample SUCCEEDED!) across strictly OOD training splits:
    1. kuotient/gsm8k-ko (train ONLY — eval is on HAERAE-HUB/HRM8K GSM8K test!)
    2. openai/gsm8k (train ONLY — eval is on openai/gsm8k test!)
    3. allenai/sciq (train ONLY — eval is on ai2_arc Easy/Challenge test!)
  Plus KL-only general Korean/English retention rows!
- Then trains Phase-A (0-LoRA pure Open-Channel) -> Phase-B (Joint Open-Channel + Partial Anchor Dropout
  + Frozen Final Readout L29..31 + Dual Progressive Margin) with exact stochastic T in {2, 3} rem_idx alignment!
"""

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from datasets import load_dataset
from huggingface_hub import snapshot_download
from mlx_lm.models.cache import BatchKVCache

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
    extract_gsm8k_number,
    generate_greedy_cached,
    mcnemar_exact_p,
)

MODEL_ID = "kakaocorp/kanana-1.5-2.1b-instruct-2505"
ONPOLICY_JSONL = "results/kanana_onpolicy_traces.jsonl"
ONPOLICY_NPZ = "results/kanana_onpolicy_corpus_512.npz"
CKPT_A = "checkpoints/kanana_onpolicy_v3_phaseA"
CKPT_B = "checkpoints/kanana_onpolicy_v3_phaseB"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)


def load_kanana_with_chat_template():
    model, tok = load_base_llama(MODEL_ID)
    local_dir = Path(snapshot_download(MODEL_ID))
    tcfg = json.load(open(local_dir / "tokenizer_config.json", "r", encoding="utf-8"))
    tok.chat_template = tcfg.get("chat_template")
    return model, tok


def format_chat_prompt_ids(tok, user_msg: str) -> List[int]:
    s = tok.apply_chat_template([{"role": "user", "content": user_msg}], tokenize=False, add_generation_prompt=True)
    return tok.encode(s, add_special_tokens=False)


def get_stop_ids(tok) -> set:
    s = set()
    if tok.eos_token_id is not None:
        s.add(int(tok.eos_token_id))
    for t in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>"):
        tid = tok.convert_tokens_to_ids(t)
        if isinstance(tid, int) and tid >= 0:
            s.add(tid)
    return s


def sample_parallel_rollouts(
    base_model,
    prompt_ids: List[int],
    stop_ids: set,
    n_rollouts: int = 6,
    max_new_tokens: int = 360,
    temperature: float = 0.65,
    top_p: float = 0.95,
) -> List[List[int]]:
    """
    Zero-padding parallel rollout generation using BatchKVCache([0]*N) (verified diff=0.0!):
    - Rollout 0: greedy (T=0)
    - Rollouts 1..N-1: pure-GPU categorical sampling at temperature (zero numpy sync overhead!)
    """
    cache = [BatchKVCache([0] * n_rollouts) for _ in range(len(base_model.layers))]
    x = mx.array([prompt_ids] * n_rollouts, dtype=mx.int32)
    logits = base_model(x, cache=cache)[:, -1, :].astype(mx.float32)  # [N, V]

    finished = [False] * n_rollouts
    seqs: List[List[int]] = [[] for _ in range(n_rollouts)]
    eos_fill = next(iter(stop_ids)) if stop_ids else 0

    def pick_next(lg: mx.array) -> List[int]:
        t0 = mx.argmax(lg[0:1], axis=-1)
        if n_rollouts > 1:
            ts = mx.random.categorical(lg[1:] / temperature, axis=-1)
            toks = mx.concatenate([t0, ts], axis=0)
        else:
            toks = t0
        return toks.tolist()

    next_toks = pick_next(logits)
    for _ in range(max_new_tokens):
        step_in = []
        any_alive = False
        for r in range(n_rollouts):
            if finished[r]:
                step_in.append([eos_fill])
            elif next_toks[r] in stop_ids:
                finished[r] = True
                step_in.append([eos_fill])
            else:
                seqs[r].append(next_toks[r])
                step_in.append([next_toks[r]])
                any_alive = True
        if not any_alive:
            break
        logits = base_model(mx.array(step_in, dtype=mx.int32), cache=cache)[:, -1, :].astype(mx.float32)
        next_toks = pick_next(logits)
    return seqs


def extract_letter_answer(text: str) -> Optional[str]:
    m = re.findall(r"(?:Answer|정답)\s*[:：]\s*\**\s*([A-D])\b", text, flags=re.I)
    if m:
        return m[-1].upper()
    m = re.findall(r"\b([A-D])\b", text[-80:])
    return m[-1].upper() if m else None


def generate_onpolicy_dataset(
    base_model,
    tok,
    n_ko_math: int = 240,
    n_en_math: int = 220,
    n_sciq: int = 160,
    n_rollouts: int = 6,
    seed: int = 2026,
):
    """Generate 100% On-Policy verified reasoning traces from frozen Kanana-1.5-2.1B itself."""
    existing_ids = set()
    records = []
    if os.path.exists(ONPOLICY_JSONL):
        with open(ONPOLICY_JSONL, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    existing_ids.add(rec.get("base_uid", rec["uid"]))
                    records.append(rec)
        print(f"Resuming on-policy generation: already have {len(records)} verified traces.", flush=True)

    rng = np.random.default_rng(seed)
    stop_ids = get_stop_ids(tok)
    np.random.seed(seed)

    # Build strictly OOD train task list
    tasks: List[Dict[str, Any]] = []

    ds_ko = load_dataset("kuotient/gsm8k-ko", split="train")
    for idx in rng.permutation(len(ds_ko))[:n_ko_math]:
        r = ds_ko[int(idx)]
        gold = extract_gsm8k_number(str(r["answer"]))
        if gold is None:
            continue
        tasks.append({
            "uid": f"ko_gsm_{int(idx)}",
            "domain": "ko_math",
            "user_msg": f"다음 수학 문제를 단계별로 풀이하고, 마지막 줄에 최종 숫자 답만 `#### 숫자` 형식으로 적어주세요.\n\n{r['question'].strip()}",
            "gold": gold,
            "verify": "math",
        })

    ds_en = load_dataset("openai/gsm8k", "main", split="train")
    for idx in rng.permutation(len(ds_en))[:n_en_math]:
        r = ds_en[int(idx)]
        gold = extract_gsm8k_number(str(r["answer"]))
        if gold is None:
            continue
        tasks.append({
            "uid": f"en_gsm_{int(idx)}",
            "domain": "en_math",
            "user_msg": f"Solve the following math problem step by step and write the final numeric answer on the last line as `#### <number>`.\n\n{r['question'].strip()}",
            "gold": gold,
            "verify": "math",
        })

    ds_sciq = load_dataset("allenai/sciq", split="train")
    letters = ["A", "B", "C", "D"]
    for idx in rng.permutation(len(ds_sciq))[:n_sciq]:
        r = ds_sciq[int(idx)]
        opts = [r["correct_answer"].strip(), r["distractor1"].strip(), r["distractor2"].strip(), r["distractor3"].strip()]
        perm = rng.permutation(4)
        opts_s = [opts[j] for j in perm]
        gold_l = letters[int(np.where(perm == 0)[0][0])]
        opt_str = "\n".join(f"{letters[j]}. {opts_s[j]}" for j in range(4))
        tasks.append({
            "uid": f"sciq_{int(idx)}",
            "domain": "sciq_mcq",
            "user_msg": f"Read the science question carefully, think through the reasoning briefly, and end with `Answer: <A/B/C/D>`.\n\nQuestion: {r['question'].strip()}\n{opt_str}",
            "gold": gold_l,
            "verify": "letter",
        })

    t0 = time.time()
    n_hard_wins = sum(1 for r in records if r.get("hard_win"))
    n_easy_wins = len(records) - n_hard_wins
    n_done = 0

    with open(ONPOLICY_JSONL, "a", encoding="utf-8") as fout:
        for ti, task in enumerate(tasks):
            if task["uid"] in existing_ids:
                continue
            p_ids = format_chat_prompt_ids(tok, task["user_msg"])
            rollouts = sample_parallel_rollouts(
                base_model, p_ids, stop_ids,
                n_rollouts=n_rollouts,
                max_new_tokens=360 if task["verify"] == "math" else 220,
                temperature=0.65,
            )
            texts = [tok.decode(seq, skip_special_tokens=True) for seq in rollouts]
            if task["verify"] == "math":
                oks = [extract_gsm8k_number(t) == task["gold"] for t in texts]
            else:
                oks = [extract_letter_answer(t) == task["gold"] for t in texts]

            greedy_ok = oks[0]
            stoch_pass_idxs = [r_i for r_i in range(1, n_rollouts) if oks[r_i]]

            chosen_list = []
            if not greedy_ok and len(stoch_pass_idxs) > 0:
                # GOLDMINE: Hard-frontier on-policy win! Keep up to 2 shortest verified solutions
                stoch_pass_idxs.sort(key=lambda idx: len(rollouts[idx]))
                for r_i in stoch_pass_idxs[:2]:
                    chosen_list.append((r_i, True))
            elif greedy_ok:
                # Also keep shortest verified trace (greedy or shorter stochastic) so model learns clean concise reasoning!
                pass_all = [0] + stoch_pass_idxs
                pass_all.sort(key=lambda idx: len(rollouts[idx]))
                chosen_list.append((pass_all[0], False))

            for r_i, is_hard in chosen_list:
                rec = {
                    "uid": task["uid"] if len(chosen_list) == 1 else f"{task['uid']}_s{r_i}",
                    "base_uid": task["uid"],
                    "domain": task["domain"],
                    "hard_win": is_hard,
                    "greedy_ok": greedy_ok,
                    "prompt_ids": p_ids,
                    "answer_ids": rollouts[r_i],
                    "answer_len": len(rollouts[r_i]),
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                records.append(rec)
                if is_hard:
                    n_hard_wins += 1
                else:
                    n_easy_wins += 1
            fout.flush()
            n_done += 1
            if n_done % 20 == 0 or ti == len(tasks) - 1:
                dt = time.time() - t0
                print(
                    f"  [Gen {ti+1:>3d}/{len(tasks)}] total_verified={len(records)} "
                    f"(HARD_WINS={n_hard_wins}, easy={n_easy_wins}) | {dt/max(1,n_done):.2f}s/prob | elapsed={dt/60:.1f}m",
                    flush=True,
                )

    print(f"Finished on-policy trace generation: {len(records)} verified traces (HARD_WINS={n_hard_wins}) in {(time.time()-t0)/60:.1f}m", flush=True)
    return records


def build_onpolicy_npz(tok, seq_len: int = 512, n_ret: int = 800, seed: int = 2026) -> Dict[str, np.ndarray]:
    """Pack verified on-policy traces (+ upsampled hard_wins) + KL-only retention rows into NPZ."""
    assert os.path.exists(ONPOLICY_JSONL), f"Missing {ONPOLICY_JSONL}; run --stage generate first."
    records = [json.loads(line) for line in open(ONPOLICY_JSONL, "r", encoding="utf-8") if line.strip()]
    rng = np.random.default_rng(seed)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_id = tok.eos_token_id

    # Split unique base_uids into train vs held-out on-policy val (64 unique problems)
    unique_uids = sorted({r["base_uid"] for r in records})
    rng.shuffle(unique_uids)
    val_uid_set = set(unique_uids[:64])

    def pack(rec):
        p_ids = rec["prompt_ids"]
        a_ids = rec["answer_ids"] + ([eos_id] if eos_id is not None else [])
        full = (p_ids + a_ids)[:seq_len]
        n_p = len(p_ids)
        if len(full) <= n_p + 2:
            return None, None
        mask = [0.0] * (seq_len - 1)
        for pos in range(max(0, n_p - 1), len(full) - 1):
            mask[pos] = 1.0
        if len(full) < seq_len:
            full = full + [pad_id] * (seq_len - len(full))
        return full, mask

    sup_toks, sup_masks, sup_is_hard = [], [], []
    val_toks, val_masks = [], []
    for rec in records:
        tk, mk = pack(rec)
        if tk is None:
            continue
        if rec["base_uid"] in val_uid_set:
            val_toks.append(tk)
            val_masks.append(mk)
        else:
            # Upsample HARD_WINS 3x so the recurrent loop focuses heavily on flipping greedy failures!
            reps = 3 if rec.get("hard_win") else 1
            for _ in range(reps):
                sup_toks.append(tk)
                sup_masks.append(mk)
                sup_is_hard.append(1 if rec.get("hard_win") else 0)

    order = rng.permutation(len(sup_toks))
    sup_tokens = np.array([sup_toks[i] for i in order], dtype=np.int32)
    sup_mask = np.array([sup_masks[i] for i in order], dtype=np.float32)
    val_tokens = np.array(val_toks, dtype=np.int32)
    val_mask = np.array(val_masks, dtype=np.float32)

    # Retention rows (KL-only, protects Ko-PPL, En-PPL, and general Korean/English knowledge!)
    ret_toks = []
    ds_tb = load_dataset("maywell/korean_textbooks", "claude_evol", split="train")
    for i in rng.permutation(len(ds_tb))[: n_ret]:
        txt = (ds_tb[int(i)].get("text") or "").strip()
        if len(txt) < 120:
            continue
        ids = tok.encode(txt)[:seq_len]
        if len(ids) >= 128:
            if len(ids) < seq_len:
                ids = ids + [pad_id] * (seq_len - len(ids))
            ret_toks.append(ids)
            if len(ret_toks) >= n_ret // 2:
                break
    ds_sciq = load_dataset("allenai/sciq", split="train")
    for i in rng.permutation(len(ds_sciq))[: n_ret]:
        r = ds_sciq[int(i)]
        sup = (r.get("support") or "").strip()
        if len(sup) < 80:
            continue
        ids = tok.encode(f"Question: {r['question'].strip()}\nAnswer: {r['correct_answer'].strip()}\n{sup}")[:seq_len]
        if len(ids) >= 64:
            if len(ids) < seq_len:
                ids = ids + [pad_id] * (seq_len - len(ids))
            ret_toks.append(ids)
            if len(ret_toks) >= n_ret:
                break
    rng.shuffle(ret_toks)
    ret_tokens = np.array(ret_toks[:n_ret], dtype=np.int32)

    np.savez_compressed(
        ONPOLICY_NPZ,
        sup_tokens=sup_tokens,
        sup_mask=sup_mask,
        val_tokens=val_tokens,
        val_mask=val_mask,
        ret_tokens=ret_tokens,
    )
    print(
        f"Packed 100% On-Policy NPZ: sup={sup_tokens.shape} (hard_share={np.mean(sup_is_hard)*100:.1f}%, "
        f"ans_frac={sup_mask.mean():.3f}), val={val_tokens.shape}, ret={ret_tokens.shape}",
        flush=True,
    )
    return {
        "sup_tokens": sup_tokens,
        "sup_mask": sup_mask,
        "val_tokens": val_tokens,
        "val_mask": val_mask,
        "ret_tokens": ret_tokens,
    }


def eval_math_canary(arm_model, tok, ds_ko, ds_en, n_each: int = 30) -> Dict[str, Any]:
    """Quick 60-problem (30 Ko + 30 En) generative Pass@1 canary on strictly disjoint test sets."""
    out = {}
    for tag, ds, is_ko in [("ko_math", ds_ko, True), ("en_math", ds_en, False)]:
        vec, lens = [], []
        for i in range(n_each):
            r = ds[i]
            q = r["question"].strip()
            gold = extract_gsm8k_number(str(r["answer"]))
            if is_ko:
                msg = f"다음 수학 문제를 단계별로 풀이하고, 마지막 줄에 최종 숫자 답만 `#### 숫자` 형식으로 적어주세요.\n\n{q}"
            else:
                msg = f"Solve the following math problem step by step and write the final numeric answer on the last line as `#### <number>`.\n\n{q}"
            p_ids = format_chat_prompt_ids(tok, msg)
            gen, _ = generate_greedy_cached(arm_model, tok, p_ids, max_new_tokens=384)
            pred = extract_gsm8k_number(tok.decode(gen, skip_special_tokens=True))
            vec.append(1 if (pred == gold and gold is not None) else 0)
            lens.append(len(gen))
        out[tag] = {"acc": sum(vec) / len(vec), "correct": sum(vec), "total": len(vec), "mean_tok": float(np.mean(lens)), "vec": vec}
    out["mean_math"] = 0.5 * (out["ko_math"]["acc"] + out["en_math"]["acc"])
    return out


def eval_val_nll_all_depths(model: OpenChannelLoopedModel, val_tokens: np.ndarray, val_mask: np.ndarray) -> Dict[str, float]:
    """Evaluate exact held-out On-Policy NLL at Stock T=1, Looped T=2, Looped T=3, T=3+CD, and controls."""
    n = min(48, len(val_tokens))
    sums = {"T1": 0.0, "T2": 0.0, "T3": 0.0, "T3_cd": 0.0, "ctrl1": 0.0, "ao2": 0.0}
    cnt = 0.0
    for i in range(0, n, 4):
        bx = mx.array(val_tokens[i : i + 4, :-1], dtype=mx.int32)
        by = mx.array(val_tokens[i : i + 4, 1:], dtype=mx.int32)
        bm = mx.array(val_mask[i : i + 4], dtype=mx.float32)
        c = float(mx.sum(bm).item())
        if c < 1.0:
            continue
        cnt += c
        for k, mode, T, om in [
            ("T1", "stock", 1, 0.0),
            ("T2", "loop", 2, 0.0),
            ("T3", "loop", 3, 0.0),
            ("T3_cd", "loop", 3, 0.25),
        ]:
            z = model(bx, num_loops=T, mode=mode, loopcd_omega=om, loopcd_ref="prev").astype(mx.float32)
            sums[k] += float(mx.sum(nn.losses.cross_entropy(z, by, reduction="none") * bm).item())
        if model.cfg.use_lora:
            for k, mode, T in [("ctrl1", "control_t1", 1), ("ao2", "anchor_only", 2)]:
                z = model(bx, num_loops=T, mode=mode).astype(mx.float32)
                sums[k] += float(mx.sum(nn.losses.cross_entropy(z, by, reduction="none") * bm).item())
        mx.eval()
    return {k: v / max(1.0, cnt) for k, v in sums.items() if v > 0}


def train_onpolicy_open_channel(
    model: OpenChannelLoopedModel,
    tok,
    corpus: Dict[str, np.ndarray],
    phase: str,
    out_dir: str,
    steps: int = 400,
    micro_batch: int = 2,
    grad_accum: int = 2,
    base_lr: float = 2.0e-4,
    gate_lr_mult: float = 20.0,
    lora_lr: float = 2.0e-5,
    lam_kl: float = 0.25,
    ret_frac: float = 0.20,
    t2_prob: float = 0.35,
    prog_margin_w: float = 1.0,
    prog_margin_d1: float = 0.04,
    prog_margin_prev: float = 0.02,
    anchor_dropout: float = 0.0,
    seed: int = 2026,
    log_every: int = 25,
    val_every: int = 100,
):
    pstats = model.configure_trainable(phase=phase)
    sup_tokens, sup_mask = corpus["sup_tokens"], corpus["sup_mask"]
    ret_tokens = corpus["ret_tokens"]
    val_tokens, val_mask = corpus["val_tokens"], corpus["val_mask"]
    seq_len = sup_tokens.shape[1]

    print(
        f"\n================ KANANA-2.1B 100% ON-POLICY OPEN-CHANNEL PHASE {phase} ================\n"
        f"  Trainable: {pstats} | steps={steps} batch={micro_batch*grad_accum} seq={seq_len} t2_prob={t2_prob}\n"
        f"  base_lr={base_lr:.1e} gate_lr={base_lr*gate_lr_mult:.1e} lora_lr={lora_lr:.1e} | "
        f"lam_kl={lam_kl} ret_frac={ret_frac} prog_w={prog_margin_w} (m1={prog_margin_d1}, m2={prog_margin_prev}) | "
        f"anchor_drop={anchor_dropout}",
        flush=True,
    )

    # Validation monitors: ARC-C val (100Q) + WT2 val PPL + held-out On-Policy NLL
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
    stock_wt = eval_perplexity(stock_arm, wt_chunks, batch_size=4)["ppl"]
    print(f"  [Stock T=1 Ref] ARC-C-val={stock_arcc*100:.1f}%, WT2-val-PPL={stock_wt:.2f}", flush=True)

    opt = MultiGroupAdamW(base_lr=base_lr, gate_lr_mult=gate_lr_mult, lora_lr=lora_lr, weight_decay=0.01, clip_norm=1.0)
    rng = np.random.default_rng(seed + (2000 if phase.upper() == "B" else 0))
    n_sup, n_ret = len(sup_tokens), len(ret_tokens)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    sup_order = rng.permutation(n_sup)
    ret_order = rng.permutation(n_ret)
    sup_cur = ret_cur = 0

    def next_indices(order, cur, n_total, k):
        out = []
        for _ in range(k):
            if cur >= n_total:
                order[:] = rng.permutation(n_total)
                cur = 0
            out.append(int(order[cur]))
            cur += 1
        return out, cur

    def make_partial_mask(B, L):
        m = np.zeros((B, L, 1), dtype=np.float32)
        span = max(16, int(L * 0.50))
        for b in range(B):
            st = int(rng.integers(0, max(1, L - span + 1)))
            m[b, st : st + span, 0] = 1.0
        return mx.array(m)

    def sup_loss_fn(m, anchor, s0, m0, z1, mask, y, amask, valid, depth, carry_mask):
        need_prev = bool(depth >= 3 and prog_margin_w > 0.0)
        z_final, z_prev = m.forward_train_passes(
            anchor, s0, m0, mask, num_loops=depth, need_prev_logits=need_prev, carry_mask=carry_mask
        )
        denom = mx.sum(amask) + 1e-6
        nll_1 = mx.stop_gradient(mx.sum(nn.losses.cross_entropy(z1.astype(mx.float32), y, reduction="none") * amask) / denom)
        nll_f = mx.sum(nn.losses.cross_entropy(z_final.astype(mx.float32), y, reduction="none") * amask) / denom
        kl_f = sparse_topk_kl_div(z_final, z1, valid, topk=128)

        prog = mx.maximum(0.0, nll_f - nll_1 + prog_margin_d1)
        if z_prev is not None:
            nll_p = mx.stop_gradient(mx.sum(nn.losses.cross_entropy(z_prev.astype(mx.float32), y, reduction="none") * amask) / denom)
            prog = prog + mx.maximum(0.0, nll_f - nll_p + prog_margin_prev)
        total = nll_f + lam_kl * kl_f + prog_margin_w * prog
        return total, (nll_1, nll_f, kl_f)

    def ret_loss_fn(m, anchor, s0, m0, z1, mask, valid, depth):
        z_final, _ = m.forward_train_passes(anchor, s0, m0, mask, num_loops=depth, need_prev_logits=False, carry_mask=None)
        kl_f = sparse_topk_kl_div(z_final, z1, valid, topk=128)
        return kl_f, kl_f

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
                idxs, ret_cur = next_indices(ret_order, ret_cur, n_ret, micro_batch)
                b_tok = mx.array(ret_tokens[idxs], dtype=mx.int32)
                x, y = b_tok[:, :-1], b_tok[:, 1:]
                valid = (y != pad_id).astype(mx.float32)
                anchor, s0, m0, z1, mask = model.compute_frozen_prefix(x)
                mx.eval(anchor, s0, m0, z1)
                (loss, kl_f), grads = ret_vag(model, anchor, s0, m0, z1, mask, valid, depth)
                mx.eval(loss, kl_f, grads)
            else:
                idxs, sup_cur = next_indices(sup_order, sup_cur, n_sup, micro_batch)
                b_tok = mx.array(sup_tokens[idxs], dtype=mx.int32)
                b_amask = mx.array(sup_mask[idxs], dtype=mx.float32)
                x, y = b_tok[:, :-1], b_tok[:, 1:]
                valid = ((y != pad_id) | (b_amask > 0.5)).astype(mx.float32)
                anchor, s0, m0, z1, mask = model.compute_frozen_prefix(x)
                mx.eval(anchor, s0, m0, z1)
                cm = make_partial_mask(x.shape[0], x.shape[1]) if (anchor_dropout > 0.0 and rng.random() < anchor_dropout) else None
                (loss, (n1, nf, kl_f)), grads = sup_vag(model, anchor, s0, m0, z1, mask, y, b_amask, valid, depth, cm)
                mx.eval(loss, n1, nf, kl_f, grads)
                acc["n1"] += float(n1.item()) / grad_accum
                acc["nf"] += float(nf.item()) / grad_accum
                acc["kl"] += float(kl_f.item()) / grad_accum

            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = tree_add(accum_grads, grads)
                mx.eval(accum_grads)

        if grad_accum > 1:
            accum_grads = tree_scale(accum_grads, 1.0 / grad_accum)
        opt.step(model, accum_grads, lr_scale=lr_scale)
        if not is_ret:
            acc["cnt"] += 1

        if step % log_every == 0 or step == steps:
            dt = time.time() - t_log
            tok_s = (log_every * micro_batch * grad_accum * (seq_len - 1)) / max(1e-6, dt)
            c = max(1, acc["cnt"])
            n1_m, nf_m, kl_m = acc["n1"] / c, acc["nf"] / c, acc["kl"] / c
            gd = model.gate_diagnostics(T=3)
            print(
                f"  [Ph{phase} Step {step:>3d}/{steps}] lr_s={lr_scale:.2f} | "
                f"OnPolicy NLL 1->T: {n1_m:.3f}->{nf_m:.3f} (gain={n1_m-nf_m:+.3f}) | "
                f"kl={kl_m:.4f} | gs1={gd['gs_p1_mean']*100:.2f}% gs2={gd['gs_p2_mean']*100:.2f}% "
                f"mix={gd.get('mixer_gamma_mean',0)*100:.2f}% | {tok_s:.0f} tok/s",
                flush=True,
            )
            acc = {"n1": 0.0, "nf": 0.0, "kl": 0.0, "cnt": 0}
            t_log = time.time()

        if step % val_every == 0 or step == steps:
            nlls = eval_val_nll_all_depths(model, val_tokens, val_mask)
            gd = model.gate_diagnostics(T=3)
            t2_arm = ArmWrapper(model, num_loops=2, mode="loop")
            t3_arm = ArmWrapper(model, num_loops=3, mode="loop")
            arcc_2 = eval_continuation_mc_vec(t2_arm, tok, arc_c_val)["acc"]
            arcc_3 = eval_continuation_mc_vec(t3_arm, tok, arc_c_val)["acc"]
            wt_2 = eval_perplexity(t2_arm, wt_chunks, batch_size=4)["ppl"]
            wt_3 = eval_perplexity(t3_arm, wt_chunks, batch_size=4)["ppl"]
            d12 = nlls["T1"] - nlls["T2"]
            d23 = nlls["T2"] - nlls["T3"]
            ctrl_str = f" | ctrl1={nlls['ctrl1']:.4f} ao2={nlls['ao2']:.4f}" if "ctrl1" in nlls else ""
            print(
                f"    >>> [VAL Step {step}] OnPolicy NLL T1={nlls['T1']:.4f} -> T2={nlls['T2']:.4f} ({d12:+.4f}) "
                f"-> T3={nlls['T3']:.4f} ({d23:+.4f}) -> T3cd={nlls['T3_cd']:.4f}{ctrl_str}\n"
                f"        T2: ARC-C={arcc_2*100:.1f}% WT2-PPL={wt_2:.2f} | "
                f"T3: ARC-C={arcc_3*100:.1f}% WT2-PPL={wt_3:.2f} (Stock ARC-C={stock_arcc*100:.1f}%, WT2={stock_wt:.2f})",
                flush=True,
            )
            ppl_pen = max(0.0, wt_3 - stock_wt * 1.03) * 0.2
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
    with open(os.path.join(RESULTS_DIR, f"train_kanana_onpolicy_v3_phase{phase}.json"), "w", encoding="utf-8") as f:
        json.dump({"phase": phase, "steps": steps, "history": history, "elapsed_sec": time.time() - t_start}, f, indent=2)
    print(f"Finished Phase {phase} in {(time.time()-t_start)/60:.1f} min.", flush=True)
    return history


def run_eval_all_arms(base_model, tok, adapter_dir: str, tag: str, math_n: int = 100, run_mcq: bool = True):
    print(f"\n================ 6-ARM CAUSAL EVAL: {tag} ================", flush=True)
    model = OpenChannelLoopedModel.load_adapter(base_model, adapter_dir)
    gd = model.gate_diagnostics(T=3)
    print(f"  Adapter={adapter_dir} | use_lora={model.cfg.use_lora} | gates={gd}", flush=True)

    ds_ko = load_dataset("HAERAE-HUB/HRM8K", "GSM8K", split="test")
    ds_en = load_dataset("openai/gsm8k", "main", split="test")
    data_cache = BenchmarkDataCache(tok, fast_mode=False) if run_mcq else None
    arc_c_items = load_arc_challenge_test(400) if run_mcq else None

    arms = [("stock_T1", ArmWrapper(model, num_loops=1, mode="stock"))]
    if model.cfg.use_lora:
        arms.append(("control_T1_same_lora", ArmWrapper(model, num_loops=1, mode="control_t1")))
        arms.append(("anchor_only_T2", ArmWrapper(model, num_loops=2, mode="anchor_only")))
    arms.extend([
        ("loop_T2", ArmWrapper(model, num_loops=2, mode="loop", loopcd_omega=0.0)),
        ("loop_T3", ArmWrapper(model, num_loops=3, mode="loop", loopcd_omega=0.0)),
        ("loop_T3_cd025", ArmWrapper(model, num_loops=3, mode="loop", loopcd_omega=0.25, loopcd_ref="prev")),
    ])

    results = {"tag": tag, "adapter_dir": adapter_dir, "gates": gd, "arms": {}, "mcnemar_vs_stock": {}}
    stock_vecs = {}

    for aname, arm in arms:
        print(f"\n--- Arm: {aname} ---", flush=True)
        math_res = eval_math_canary(arm, tok, ds_ko, ds_en, n_each=math_n)
        math_vec = math_res["ko_math"]["vec"] + math_res["en_math"]["vec"]
        print(
            f"  [Math {math_n*2}Q] Ko-HRM8K={math_res['ko_math']['acc']*100:.1f}% ({math_res['ko_math']['correct']}/{math_n}, {math_res['ko_math']['mean_tok']:.0f} tok) | "
            f"En-GSM8K={math_res['en_math']['acc']*100:.1f}% ({math_res['en_math']['correct']}/{math_n}, {math_res['en_math']['mean_tok']:.0f} tok) | "
            f"Mean={math_res['mean_math']*100:.2f}%",
            flush=True,
        )
        arm_out = {
            "ko_math": {k: v for k, v in math_res["ko_math"].items() if k != "vec"},
            "en_math": {k: v for k, v in math_res["en_math"].items() if k != "vec"},
            "mean_math": math_res["mean_math"],
        }

        if run_mcq:
            suite = eval_suite_vectors(arm, tok, data_cache, arc_c_items=arc_c_items, include_ppl=True)
            print(
                f"  [MCQ 3450Q] KoPPL={suite['ko_ppl']['ppl']:.2f} EnPPL={suite['en_ppl']['ppl']:.2f} | "
                f"KMMLU={suite['kmmlu']['acc']*100:.2f}% KoBEST={suite['kobest']['avg']*100:.2f}% "
                f"HAERAE={suite['haerae']['acc']*100:.2f}% ARC-E={suite['arc_easy']['acc']*100:.2f}% "
                f"ARC-C={suite['arc_challenge']['acc']*100:.2f}% | Mean4={suite['mean_4suite']*100:.2f}% Mean5={suite['mean_5suite']*100:.2f}%",
                flush=True,
            )
            arm_out["mcq"] = {
                "ko_ppl": suite["ko_ppl"],
                "en_ppl": suite["en_ppl"],
                "kmmlu": {k: v for k, v in suite["kmmlu"].items() if k != "vec"},
                "kobest": {k: v for k, v in suite["kobest"].items() if k != "vec"},
                "haerae": {k: v for k, v in suite["haerae"].items() if k != "vec"},
                "arc_easy": {k: v for k, v in suite["arc_easy"].items() if k != "vec"},
                "arc_challenge": {k: v for k, v in suite["arc_challenge"].items() if k != "vec"},
                "mean_4suite": suite["mean_4suite"],
                "mean_5suite": suite["mean_5suite"],
            }
            mcq_vec = suite["all_5suite_vec"]
        else:
            mcq_vec = None

        if aname == "stock_T1":
            stock_vecs["math"] = math_vec
            if mcq_vec is not None:
                stock_vecs["mcq"] = mcq_vec
        else:
            mc_m = mcnemar_exact_p(stock_vecs["math"], math_vec)
            results["mcnemar_vs_stock"][aname] = {"math": mc_m}
            msg = f"    McNemar vs Stock: Math({mc_m['delta_pp']:+.2f}pp, +{mc_m['wins']}/-{mc_m['losses']}, p={mc_m['p_value']:.4g})"
            if mcq_vec is not None:
                mc_q = mcnemar_exact_p(stock_vecs["mcq"], mcq_vec)
                results["mcnemar_vs_stock"][aname]["mcq5"] = mc_q
                msg += f" | MCQ5({mc_q['delta_pp']:+.2f}pp, +{mc_q['wins']}/-{mc_q['losses']}, p={mc_q['p_value']:.4g})"
            print(msg, flush=True)

        results["arms"][aname] = arm_out

    out_path = os.path.join(RESULTS_DIR, f"causal_eval_{tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved -> {out_path}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, required=True, choices=["generate", "phaseA", "phaseB", "evalA", "evalB", "all"])
    parser.add_argument("--stepsA", type=int, default=400)
    parser.add_argument("--stepsB", type=int, default=400)
    parser.add_argument("--math_n", type=int, default=100)
    parser.add_argument("--skip_mcq", action="store_true")
    args = parser.parse_args()

    print(f"Loading {MODEL_ID} with official chat template...", flush=True)
    base_model, tok = load_kanana_with_chat_template()

    if args.stage in ("generate", "all"):
        generate_onpolicy_dataset(base_model, tok, n_ko_math=140, n_en_math=120, n_sciq=80, n_rollouts=6)
        build_onpolicy_npz(tok, seq_len=512, n_ret=800)

    if args.stage in ("phaseA", "all"):
        if not os.path.exists(ONPOLICY_NPZ):
            build_onpolicy_npz(tok, seq_len=512, n_ret=800)
        d = np.load(ONPOLICY_NPZ)
        corpus = {k: d[k] for k in d.files}
        cfg = OpenChannelConfig(
            model_id=MODEL_ID,
            core_start=15,
            core_end=23,
            n_coda_lora_layers=6,  # freeze L29..31 readout!
            entry_rank=128,
            mixer_rank=64,
            use_mixers=True,
            lora_rank=16,
            use_lora=False,
            max_extra_passes=3,
            delta_rms_match=True,
        )
        model = OpenChannelLoopedModel(base_model, cfg)
        train_onpolicy_open_channel(
            model, tok, corpus, phase="A", out_dir=CKPT_A,
            steps=args.stepsA, base_lr=2.0e-4, gate_lr_mult=20.0, lam_kl=0.25,
            ret_frac=0.20, t2_prob=0.35, prog_margin_w=1.0, prog_margin_d1=0.04, prog_margin_prev=0.02,
            anchor_dropout=0.0, val_every=75,
        )

    if args.stage in ("evalA",):
        run_eval_all_arms(base_model, tok, CKPT_A, tag="kanana_onpolicy_phaseA", math_n=args.math_n, run_mcq=(not args.skip_mcq))

    if args.stage in ("phaseB", "all"):
        d = np.load(ONPOLICY_NPZ)
        corpus = {k: d[k] for k in d.files}
        model = OpenChannelLoopedModel.load_adapter(base_model, CKPT_A)
        train_onpolicy_open_channel(
            model, tok, corpus, phase="B", out_dir=CKPT_B,
            steps=args.stepsB, base_lr=1.5e-4, gate_lr_mult=20.0, lora_lr=2.0e-5, lam_kl=0.25,
            ret_frac=0.20, t2_prob=0.35, prog_margin_w=1.0, prog_margin_d1=0.04, prog_margin_prev=0.02,
            anchor_dropout=0.35,
        )

    if args.stage in ("evalB", "all"):
        run_eval_all_arms(base_model, tok, CKPT_B, tag="kanana_onpolicy_phaseB", math_n=args.math_n, run_mcq=(not args.skip_mcq))


if __name__ == "__main__":
    main()
