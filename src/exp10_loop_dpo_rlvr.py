"""
Experiment 10: Progressive Loop-DPO / Verifiable Contrastive RLVR for Open-Channel Looped Transformers

Why Progressive Loop-DPO instead of pure SFT?
- Pure SFT on 472 on-policy traces produced symmetric +13/-13 churn (0.00pp net on n=200), matching
  Jason Titus's own v2 SFT finding (+10/-9 churn before Stage-2 verifiable RLVR).
- SFT only pushes positive trajectories up and has ZERO negative signal against T=1's exact failure modes.
- Progressive Loop-DPO uses the frozen Stock T=1 pass (s_0 -> FrozenCoda) as the EXACT, FREE reference
  policy pi_ref = pi_1, and directly contrasts:
    - y_win  : verified on-policy CORRECT derivation (or gold MCQ choice)
    - y_lose : exact Stock T=1 greedy WRONG derivation (or wrong greedy MCQ choice)
  starting from the EXACT branching token where y_win and y_lose diverge!

Objective:
  r_T(y) = mean_{t >= div_pos} [ log pi_T(y_t | x, y_<t) - log pi_1(y_t | x, y_<t) ]
  L_dpo(T) = -log sigmoid( beta * (r_T(y_win) - r_T(y_lose)) )
           + rpo_w * CE(pi_T, y_win)
           + lam_kl * 0.5 * (KL(pi_1 || pi_T | x_win) + KL(pi_1 || pi_T | x_lose_prefix))
  + Progressive Margin on T=3:
      margin_T = r_T(y_win) - r_T(y_lose)
      L_prog   = relu( stop_grad(margin_prev) - margin_3 + prog_margin )
  + KL-only Retention steps (25%) on easy passing math + MCQ + Korean/English prose so Stock T=1 wins
    are NEVER broken!

Supports both Phase A (0-LoRA) and Phase B (Joint Open-Channel + Partial Anchor Dropout + Frozen Readout),
followed by strict 6-arm causal evaluation + exact two-sided McNemar p-values on n=200-400 unseen problems!
"""

import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from datasets import load_dataset

from exp3_uptrain import cosine_lr, tree_add, tree_scale
from open_channel_loop import (
    OpenChannelConfig,
    OpenChannelLoopedModel,
    MultiGroupAdamW,
    sparse_topk_kl_div,
)
from exp8b_kanana_onpolicy import (
    MODEL_ID,
    load_kanana_with_chat_template,
    format_chat_prompt_ids,
    get_stop_ids,
    eval_math_canary,
)
from exp8c_kanana_hard_frontier import HF_JSONL, HF_NPZ, CKPT_A2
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

DPO_PAIRS_JSONL = "results/kanana_loop_dpo_pairs.jsonl"
DPO_NPZ = "results/kanana_loop_dpo_512.npz"
CKPT_DPO_A = "checkpoints/kanana_loop_dpo_phaseA"
CKPT_DPO_B = "checkpoints/kanana_loop_dpo_phaseB"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)


def build_dpo_pairs(base_model, tok, max_sciq_scan: int = 1200, seed: int = 2026) -> List[Dict[str, Any]]:
    """
    Build exact (prompt, y_win, y_lose) contrastive pairs:
    1. Recover exact Stock T=1 greedy failure `y_lose` for EVERY Hard-Frontier Win already mined in HF_JSONL!
       (Takes only ~5 min for ~110 unique problems!)
    2. Scan allenai/sciq train (strictly OOD from ai2_arc/KMMLU/KoBEST/HAE-RAE) to collect ~200-300
       hard MCQ pairs where Stock T=1 greedily picks a WRONG choice (`y_lose`) vs gold (`y_win`)!
    """
    existing = []
    seen_uids = set()
    if os.path.exists(DPO_PAIRS_JSONL):
        for line in open(DPO_PAIRS_JSONL, "r", encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                existing.append(r)
                seen_uids.add(r["uid"])
        print(f"Resuming DPO pair builder: already have {len(existing)} pairs.", flush=True)

    stop_ids = get_stop_ids(tok)
    t0 = time.time()

    # 1. Recover greedy failures (y_lose) for all Hard-Frontier Wins in HF_JSONL
    hf_records = [json.loads(line) for line in open(HF_JSONL, "r", encoding="utf-8") if line.strip()]
    hard_by_base: Dict[str, List[Dict[str, Any]]] = {}
    for rec in hf_records:
        if rec.get("hard_win"):
            hard_by_base.setdefault(rec["base_uid"], []).append(rec)

    print(f"Recovering exact Stock T=1 greedy y_lose for {len(hard_by_base)} unique Hard-Frontier math/science problems...", flush=True)
    n_math_added = 0
    with open(DPO_PAIRS_JSONL, "a", encoding="utf-8") as fout:
        for i, (buid, recs) in enumerate(sorted(hard_by_base.items())):
            # Skip if already collected
            if any(r["uid"] in seen_uids for r in recs):
                continue
            p_ids = recs[0]["prompt_ids"]
            max_new = 340 if "gsm" in buid else 200
            y_lose, _ = generate_greedy_cached(base_model, tok, p_ids, max_new_tokens=max_new, stop_token_ids=stop_ids)
            if len(y_lose) < 4:
                continue
            for rec in recs:
                if rec["uid"] in seen_uids:
                    continue
                y_win = rec["answer_ids"]
                if y_win == y_lose:
                    continue
                pair = {
                    "uid": rec["uid"],
                    "base_uid": buid,
                    "domain": rec["domain"],
                    "kind": "generative",
                    "prompt_ids": p_ids,
                    "win_ids": y_win,
                    "lose_ids": y_lose,
                }
                fout.write(json.dumps(pair, ensure_ascii=False) + "\n")
                existing.append(pair)
                seen_uids.add(rec["uid"])
                n_math_added += 1
            fout.flush()
            if (i + 1) % 25 == 0 or (i + 1) == len(hard_by_base):
                print(f"  [Math y_lose {i+1:>3d}/{len(hard_by_base)}] added={n_math_added} pairs | elapsed={(time.time()-t0):.1f}s", flush=True)

    # 2. Scan allenai/sciq train for hard MCQ failures (continuation log-prob format — 100% OOD from ai2_arc!)
    n_sciq_existing = sum(1 for r in existing if r["kind"] == "mcq")
    if n_sciq_existing < 180:
        print(f"Scanning {max_sciq_scan} allenai/sciq train MCQ problems for Stock T=1 hard failures...", flush=True)
        ds_sciq = load_dataset("allenai/sciq", split="train")
        rng = np.random.default_rng(seed + 99)
        pad_id = tok.eos_token_id or 0
        t1 = time.time()
        n_mcq_added = 0
        with open(DPO_PAIRS_JSONL, "a", encoding="utf-8") as fout:
            for k_i, idx in enumerate(rng.permutation(len(ds_sciq))[:max_sciq_scan]):
                uid = f"sciq_mcq_dpo_{int(idx)}"
                if uid in seen_uids:
                    continue
                r = ds_sciq[int(idx)]
                q = r["question"].strip()
                ans = r["correct_answer"].strip()
                d1, d2, d3 = r["distractor1"].strip(), r["distractor2"].strip(), r["distractor3"].strip()
                choices = [f" {ans}", f" {d1}", f" {d2}", f" {d3}"]
                prompt = f"Question: {q}\nAnswer:"
                p_ids = tok.encode(prompt)
                p_len = len(p_ids)
                c_ids_list = [tok.encode(ch, add_special_tokens=False) or [pad_id] for ch in choices]
                c_seqs = [p_ids + c for c in c_ids_list]
                max_l = max(len(s) for s in c_seqs)
                padded = [s + [pad_id] * (max_l - len(s)) for s in c_seqs]
                x = mx.array([s[:-1] for s in padded], dtype=mx.int32)
                logits = base_model(x)[:, p_len - 1 :, :].astype(mx.float32)
                lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                mx.eval(lp)
                lp_np = np.array(lp)
                scores = []
                for ci, c_ids in enumerate(c_ids_list):
                    sc = sum(float(lp_np[ci, t, tid]) for t, tid in enumerate(c_ids))
                    scores.append(sc / max(1, len(choices[ci].encode("utf-8"))))
                pred = int(np.argmax(scores))
                if pred != 0:
                    # Stock T=1 got this science reasoning question WRONG!
                    pair = {
                        "uid": uid,
                        "base_uid": uid,
                        "domain": "sciq_hard_mcq",
                        "kind": "mcq",
                        "prompt_ids": p_ids,
                        "win_ids": c_ids_list[0],
                        "lose_ids": c_ids_list[pred],
                    }
                    fout.write(json.dumps(pair, ensure_ascii=False) + "\n")
                    existing.append(pair)
                    seen_uids.add(uid)
                    n_mcq_added += 1
                    if n_sciq_existing + n_mcq_added >= 220:
                        break
            fout.flush()
        print(f"  [SciQ Hard MCQ] added={n_mcq_added} pairs in {time.time()-t1:.1f}s (total pairs={len(existing)})", flush=True)

    return existing


def pack_dpo_npz(tok, seq_len: int = 512, seed: int = 2026) -> Dict[str, np.ndarray]:
    """
    Pack (win_tokens, win_mask, win_div_mask, lose_tokens, lose_mask, lose_div_mask)
    where `div_mask` starts at the EXACT first token where y_win and y_lose diverge!
    Also copies KL-only retention rows from HF_NPZ.
    """
    pairs = [json.loads(line) for line in open(DPO_PAIRS_JSONL, "r", encoding="utf-8") if line.strip()]
    rng = np.random.default_rng(seed)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_id = tok.eos_token_id

    # Hold out 30 unique base_uids for DPO margin validation
    unique_buids = sorted({p["base_uid"] for p in pairs})
    rng.shuffle(unique_buids)
    val_buids = set(unique_buids[:32])

    def encode_pair(p: Dict[str, Any]):
        p_ids = p["prompt_ids"]
        w_ids = p["win_ids"] + ([eos_id] if (eos_id is not None and p["kind"] == "generative") else [])
        l_ids = p["lose_ids"] + ([eos_id] if (eos_id is not None and p["kind"] == "generative") else [])

        # Find first divergence index in answer tokens
        div = 0
        min_len = min(len(w_ids), len(l_ids))
        while div < min_len and w_ids[div] == l_ids[div]:
            div += 1
        # Keep small 4-token context before divergence if deep inside answer, never exceed available length
        div_w = min(max(0, div - 2), max(0, len(w_ids) - 2))
        div_l = min(max(0, div - 2), max(0, len(l_ids) - 2))

        def make_seq(a_ids, div_off):
            full = (p_ids + a_ids)[:seq_len]
            n_p = len(p_ids)
            if len(full) <= n_p + 1:
                return None, None, None
            ans_m = [0.0] * (seq_len - 1)
            div_m = [0.0] * (seq_len - 1)
            for pos in range(max(0, n_p - 1), len(full) - 1):
                ans_m[pos] = 1.0
                if pos >= max(0, n_p - 1 + div_off):
                    div_m[pos] = 1.0
            if sum(div_m) < 1.0:
                div_m = list(ans_m)
            if len(full) < seq_len:
                full = full + [pad_id] * (seq_len - len(full))
            return full, ans_m, div_m

        wt, wam, wdm = make_seq(w_ids, div_w)
        lt, lam, ldm = make_seq(l_ids, div_l)
        if wt is None or lt is None:
            return None
        return wt, wam, wdm, lt, lam, ldm

    tr = {"wt": [], "wam": [], "wdm": [], "lt": [], "lam": [], "ldm": [], "is_gen": []}
    va = {"wt": [], "wam": [], "wdm": [], "lt": [], "lam": [], "ldm": []}
    dom_counts: Dict[str, int] = {}

    for p in pairs:
        enc = encode_pair(p)
        if enc is None:
            continue
        wt, wam, wdm, lt, lam, ldm = enc
        if p["base_uid"] in val_buids:
            va["wt"].append(wt); va["wam"].append(wam); va["wdm"].append(wdm)
            va["lt"].append(lt); va["lam"].append(lam); va["ldm"].append(ldm)
        else:
            # Balance generative math pairs 2x vs MCQ pairs so generative math gets strong signal
            reps = 2 if p["kind"] == "generative" else 1
            for _ in range(reps):
                tr["wt"].append(wt); tr["wam"].append(wam); tr["wdm"].append(wdm)
                tr["lt"].append(lt); tr["lam"].append(lam); tr["ldm"].append(ldm)
                tr["is_gen"].append(1 if p["kind"] == "generative" else 0)
                dom_counts[p["domain"]] = dom_counts.get(p["domain"], 0) + 1

    order = rng.permutation(len(tr["wt"]))
    out = {
        "tr_wt": np.array([tr["wt"][i] for i in order], dtype=np.int32),
        "tr_wam": np.array([tr["wam"][i] for i in order], dtype=np.float32),
        "tr_wdm": np.array([tr["wdm"][i] for i in order], dtype=np.float32),
        "tr_lt": np.array([tr["lt"][i] for i in order], dtype=np.int32),
        "tr_lam": np.array([tr["lam"][i] for i in order], dtype=np.float32),
        "tr_ldm": np.array([tr["ldm"][i] for i in order], dtype=np.float32),
        "va_wt": np.array(va["wt"], dtype=np.int32),
        "va_wam": np.array(va["wam"], dtype=np.float32),
        "va_wdm": np.array(va["wdm"], dtype=np.float32),
        "va_lt": np.array(va["lt"], dtype=np.int32),
        "va_lam": np.array(va["lam"], dtype=np.float32),
        "va_ldm": np.array(va["ldm"], dtype=np.float32),
    }

    # Include BOTH easy passing math traces AND general/MCQ KL-only retention rows!
    hf_d = np.load(HF_NPZ)
    ret_tokens = np.concatenate([hf_d["ret_tokens"], hf_d["sup_tokens"][:300]], axis=0)
    rng.shuffle(ret_tokens)
    out["ret_tokens"] = ret_tokens

    np.savez_compressed(DPO_NPZ, **out)
    print(
        f"Packed Loop-DPO NPZ: train_pairs={len(out['tr_wt'])} (gen_share={np.mean(tr['is_gen'])*100:.1f}%, "
        f"domains={dom_counts}), val_pairs={len(out['va_wt'])}, ret={ret_tokens.shape}",
        flush=True,
    )
    return out


def eval_dpo_val_margins(model: OpenChannelLoopedModel, data: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Compute held-out DPO preference accuracy & log-ratio margin at T=2, T=3, T=3+CD, and controls."""
    n = min(32, len(data["va_wt"]))
    arms = [("T2", "loop", 2, 0.0), ("T3", "loop", 3, 0.0), ("T3_cd", "loop", 3, 0.25)]
    if model.cfg.use_lora:
        arms = [("ctrl1", "control_t1", 1, 0.0), ("ao2", "anchor_only", 2, 0.0)] + arms

    margins = {a[0]: [] for a in arms}
    for i in range(n):
        bx = mx.array(np.stack([data["va_wt"][i, :-1], data["va_lt"][i, :-1]]), dtype=mx.int32)
        by = mx.array(np.stack([data["va_wt"][i, 1:], data["va_lt"][i, 1:]]), dtype=mx.int32)
        wdm = mx.array(data["va_wdm"][i], dtype=mx.float32)
        ldm = mx.array(data["va_ldm"][i], dtype=mx.float32)

        z1 = model(bx, num_loops=1, mode="stock").astype(mx.float32)
        ce1_w = mx.sum(nn.losses.cross_entropy(z1[0], by[0], reduction="none") * wdm) / (mx.sum(wdm) + 1e-6)
        ce1_l = mx.sum(nn.losses.cross_entropy(z1[1], by[1], reduction="none") * ldm) / (mx.sum(ldm) + 1e-6)
        mx.eval(ce1_w, ce1_l)
        lp1_w, lp1_l = -float(ce1_w.item()), -float(ce1_l.item())

        for aname, mode, T, om in arms:
            zT = model(bx, num_loops=T, mode=mode, loopcd_omega=om, loopcd_ref="prev").astype(mx.float32)
            ceT_w = mx.sum(nn.losses.cross_entropy(zT[0], by[0], reduction="none") * wdm) / (mx.sum(wdm) + 1e-6)
            ceT_l = mx.sum(nn.losses.cross_entropy(zT[1], by[1], reduction="none") * ldm) / (mx.sum(ldm) + 1e-6)
            mx.eval(ceT_w, ceT_l)
            r_w = (-float(ceT_w.item())) - lp1_w
            r_l = (-float(ceT_l.item())) - lp1_l
            margins[aname].append(r_w - r_l)

    out = {}
    for aname, vals in margins.items():
        out[f"{aname}_margin"] = float(np.mean(vals))
        out[f"{aname}_pref_acc"] = float(np.mean([1.0 if v > 0 else 0.0 for v in vals]))
    return out


def train_loop_dpo(
    model: OpenChannelLoopedModel,
    tok,
    data: Dict[str, np.ndarray],
    phase: str,
    out_dir: str,
    steps: int = 300,
    grad_accum: int = 2,
    base_lr: float = 1.5e-4,
    gate_lr_mult: float = 15.0,
    lora_lr: float = 2.0e-5,
    beta: float = 5.0,
    rpo_w: float = 0.15,
    lam_kl: float = 0.25,
    prog_w: float = 1.0,
    prog_margin: float = 0.05,
    ret_frac: float = 0.25,
    t2_prob: float = 0.35,
    anchor_dropout: float = 0.0,
    seed: int = 2026,
    log_every: int = 25,
    val_every: int = 75,
):
    pstats = model.configure_trainable(phase=phase)
    print(
        f"\n================ KANANA-2.1B PROGRESSIVE LOOP-DPO PHASE {phase} ================\n"
        f"  Trainable: {pstats} | steps={steps} grad_accum={grad_accum} beta={beta} rpo_w={rpo_w}\n"
        f"  base_lr={base_lr:.1e} gate_lr={base_lr*gate_lr_mult:.1e} lora_lr={lora_lr:.1e} | "
        f"lam_kl={lam_kl} ret_frac={ret_frac} prog_w={prog_w} anchor_drop={anchor_dropout}",
        flush=True,
    )

    # Validation guard: ARC-C val (100Q) + WT2 PPL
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
    rng = np.random.default_rng(seed + (3000 if phase.upper() == "B" else 0))
    n_tr = len(data["tr_wt"])
    n_ret = len(data["ret_tokens"])
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    tr_order = rng.permutation(n_tr)
    ret_order = rng.permutation(n_ret)
    tr_cur = ret_cur = 0

    def next_idx(order, cur, n_tot):
        if cur >= n_tot:
            order[:] = rng.permutation(n_tot)
            cur = 0
        return int(order[cur]), cur + 1

    def make_partial_mask(B, L):
        m = np.zeros((B, L, 1), dtype=np.float32)
        span = max(16, int(L * 0.50))
        for b in range(B):
            st = int(rng.integers(0, max(1, L - span + 1)))
            m[b, st : st + span, 0] = 1.0
        return mx.array(m)

    def dpo_loss_fn(m, anchor, s0, m0, z1, mask, y, wam, wdm, ldm, valid_win, depth, carry_mask):
        # Batch dimension is 2: [0] = win, [1] = lose!
        need_prev = bool(depth >= 3 and prog_w > 0.0)
        zT, z_prev = m.forward_train_passes(
            anchor, s0, m0, mask, num_loops=depth, need_prev_logits=need_prev, carry_mask=carry_mask
        )

        # Reference Stock T=1 log-probs on diverging spans (detached)
        ce1_w = mx.stop_gradient(mx.sum(nn.losses.cross_entropy(z1[0].astype(mx.float32), y[0], reduction="none") * wdm) / (mx.sum(wdm) + 1e-6))
        ce1_l = mx.stop_gradient(mx.sum(nn.losses.cross_entropy(z1[1].astype(mx.float32), y[1], reduction="none") * ldm) / (mx.sum(ldm) + 1e-6))

        # Looped T log-probs on diverging spans
        ceT_w = mx.sum(nn.losses.cross_entropy(zT[0].astype(mx.float32), y[0], reduction="none") * wdm) / (mx.sum(wdm) + 1e-6)
        ceT_l = mx.sum(nn.losses.cross_entropy(zT[1].astype(mx.float32), y[1], reduction="none") * ldm) / (mx.sum(ldm) + 1e-6)

        # Length-normalized log-ratio r_T = log(pi_T / pi_1) = ce1 - ceT
        r_w = ce1_w - ceT_w
        r_l = ce1_l - ceT_l
        margin_T = r_w - r_l

        # Stable log-sigmoid: -log(sigmoid(x)) = softplus(-x) = log(1 + exp(-x))
        scaled = beta * margin_T
        l_dpo = mx.logaddexp(mx.array(0.0, dtype=mx.float32), -scaled)

        # RPO positive anchor CE on full win answer tokens (prevents win prob from shrinking!)
        ceT_w_full = mx.sum(nn.losses.cross_entropy(zT[0].astype(mx.float32), y[0], reduction="none") * wam) / (mx.sum(wam) + 1e-6)

        # KL anchor on win sequence (keeps model calibrated to Stock manifold)
        kl_w = sparse_topk_kl_div(zT[0:1], z1[0:1], valid_win[None, :], topk=128)

        # Progressive DPO margin: on T=3, force margin_3 > stop_grad(margin_2) + prog_margin!
        l_prog = mx.array(0.0, dtype=mx.float32)
        if z_prev is not None:
            ceP_w = mx.stop_gradient(mx.sum(nn.losses.cross_entropy(z_prev[0].astype(mx.float32), y[0], reduction="none") * wdm) / (mx.sum(wdm) + 1e-6))
            ceP_l = mx.stop_gradient(mx.sum(nn.losses.cross_entropy(z_prev[1].astype(mx.float32), y[1], reduction="none") * ldm) / (mx.sum(ldm) + 1e-6))
            margin_prev = (ce1_w - ceP_w) - (ce1_l - ceP_l)
            l_prog = mx.maximum(0.0, margin_prev - margin_T + prog_margin)

        total = l_dpo + rpo_w * ceT_w_full + lam_kl * kl_w + prog_w * l_prog
        return total, (l_dpo, margin_T, r_w, r_l, kl_w)

    def ret_loss_fn(m, anchor, s0, m0, z1, mask, valid, depth):
        zT, _ = m.forward_train_passes(anchor, s0, m0, mask, num_loops=depth, need_prev_logits=False, carry_mask=None)
        kl = sparse_topk_kl_div(zT, z1, valid, topk=128)
        return kl, kl

    dpo_vag = nn.value_and_grad(model, dpo_loss_fn)
    ret_vag = nn.value_and_grad(model, ret_loss_fn)

    history = []
    t_start = time.time()
    t_log = time.time()
    acc = {"dpo": 0.0, "m": 0.0, "rw": 0.0, "rl": 0.0, "kl": 0.0, "cnt": 0}
    best_score = -1e9

    for step in range(1, steps + 1):
        lr_scale = cosine_lr(step - 1, steps, 1.0, min_lr_ratio=0.10, warmup_frac=0.08)
        is_ret = (rng.random() < ret_frac)
        depth = 2 if (rng.random() < t2_prob) else 3

        accum_grads = None
        for _ in range(grad_accum):
            if is_ret:
                i1, ret_cur = next_idx(ret_order, ret_cur, n_ret)
                i2, ret_cur = next_idx(ret_order, ret_cur, n_ret)
                b_tok = mx.array(data["ret_tokens"][[i1, i2]], dtype=mx.int32)
                x, y = b_tok[:, :-1], b_tok[:, 1:]
                valid = (y != pad_id).astype(mx.float32)
                anchor, s0, m0, z1, mask = model.compute_frozen_prefix(x)
                mx.eval(anchor, s0, m0, z1)
                (loss, kl_v), grads = ret_vag(model, anchor, s0, m0, z1, mask, valid, depth)
                mx.eval(loss, kl_v, grads)
            else:
                idx, tr_cur = next_idx(tr_order, tr_cur, n_tr)
                wt, lt = data["tr_wt"][idx], data["tr_lt"][idx]
                bx = mx.array(np.stack([wt[:-1], lt[:-1]]), dtype=mx.int32)
                by = mx.array(np.stack([wt[1:], lt[1:]]), dtype=mx.int32)
                wam = mx.array(data["tr_wam"][idx], dtype=mx.float32)
                wdm = mx.array(data["tr_wdm"][idx], dtype=mx.float32)
                ldm = mx.array(data["tr_ldm"][idx], dtype=mx.float32)
                valid_w = ((by[0] != pad_id) | (wam > 0.5)).astype(mx.float32)

                anchor, s0, m0, z1, mask = model.compute_frozen_prefix(bx)
                mx.eval(anchor, s0, m0, z1)
                cm = make_partial_mask(2, bx.shape[1]) if (anchor_dropout > 0.0 and rng.random() < anchor_dropout) else None
                (loss, (ldpo, mT, rw, rl, klw)), grads = dpo_vag(
                    model, anchor, s0, m0, z1, mask, by, wam, wdm, ldm, valid_w, depth, cm
                )
                mx.eval(loss, ldpo, mT, rw, rl, klw, grads)
                acc["dpo"] += float(ldpo.item()) / grad_accum
                acc["m"] += float(mT.item()) / grad_accum
                acc["rw"] += float(rw.item()) / grad_accum
                acc["rl"] += float(rl.item()) / grad_accum
                acc["kl"] += float(klw.item()) / grad_accum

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
                f"  [DPO-Ph{phase} Step {step:>3d}/{steps}] lr_s={lr_scale:.2f} | "
                f"dpo={acc['dpo']/c:.3f} margin={acc['m']/c:+.3f} (rw={acc['rw']/c:+.3f}, rl={acc['rl']/c:+.3f}) | "
                f"kl={acc['kl']/c:.4f} | gs1={gd['gs_p1_mean']*100:.2f}% gs2={gd['gs_p2_mean']*100:.2f}% "
                f"mix={gd.get('mixer_gamma_mean',0)*100:.2f}% | {dt:.1f}s",
                flush=True,
            )
            acc = {"dpo": 0.0, "m": 0.0, "rw": 0.0, "rl": 0.0, "kl": 0.0, "cnt": 0}
            t_log = time.time()

        if step % val_every == 0 or step == steps:
            vm = eval_dpo_val_margins(model, data)
            gd = model.gate_diagnostics(T=3)
            t2_arm = ArmWrapper(model, num_loops=2, mode="loop")
            t3_arm = ArmWrapper(model, num_loops=3, mode="loop")
            arcc_2 = eval_continuation_mc_vec(t2_arm, tok, arc_c_val)["acc"]
            arcc_3 = eval_continuation_mc_vec(t3_arm, tok, arc_c_val)["acc"]
            wt_2 = eval_perplexity(t2_arm, wt_chunks, batch_size=4)["ppl"]
            wt_3 = eval_perplexity(t3_arm, wt_chunks, batch_size=4)["ppl"]
            ctrl_s = f" | ctrl1={vm['ctrl1_pref_acc']*100:.0f}%({vm['ctrl1_margin']:+.3f}) ao2={vm['ao2_pref_acc']*100:.0f}%({vm['ao2_margin']:+.3f})" if "ctrl1_margin" in vm else ""
            print(
                f"    >>> [VAL Step {step}] Held-out DPO PrefAcc(Margin): "
                f"T2={vm['T2_pref_acc']*100:.1f}%({vm['T2_margin']:+.3f}) -> "
                f"T3={vm['T3_pref_acc']*100:.1f}%({vm['T3_margin']:+.3f}) -> "
                f"T3cd={vm['T3_cd_pref_acc']*100:.1f}%({vm['T3_cd_margin']:+.3f}){ctrl_s}\n"
                f"        T2: ARC-C={arcc_2*100:.1f}% WT2={wt_2:.2f} | "
                f"T3: ARC-C={arcc_3*100:.1f}% WT2={wt_3:.2f} (Stock ARC-C={stock_arcc*100:.1f}%, WT2={stock_wt:.2f})",
                flush=True,
            )
            ppl_pen = max(0.0, wt_3 - stock_wt * 1.03) * 0.2
            score = vm["T3_pref_acc"] + 0.5 * vm["T3_margin"] + 0.5 * (arcc_3 - stock_arcc) - ppl_pen
            history.append({"step": step, "vm": vm, "gates": gd, "arcc_2": arcc_2, "arcc_3": arcc_3, "wt_2": wt_2, "wt_3": wt_3, "score": score})
            if score >= best_score:
                best_score = score
                model.save_adapter(out_dir, meta={"phase": phase, "best_step": step, "vm": vm, "gates": gd})
                print(f"        [Saved BEST -> {out_dir} (score={score:.4f})]", flush=True)

    model.save_adapter(out_dir + "_final", meta={"phase": phase, "step": steps, "history": history})
    with open(os.path.join(RESULTS_DIR, f"train_kanana_loop_dpo_phase{phase}.json"), "w", encoding="utf-8") as f:
        json.dump({"phase": phase, "steps": steps, "history": history, "elapsed_sec": time.time() - t_start}, f, indent=2)
    print(f"Finished Loop-DPO Phase {phase} in {(time.time()-t_start)/60:.1f} min.", flush=True)
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, required=True, choices=["pairs", "phaseA", "phaseB", "all_train", "evalA", "evalB"])
    parser.add_argument("--stepsA", type=int, default=250)
    parser.add_argument("--stepsB", type=int, default=250)
    parser.add_argument("--math_n", type=int, default=100)
    parser.add_argument("--skip_mcq", action="store_true")
    args = parser.parse_args()

    base_model, tok = load_kanana_with_chat_template()

    if args.stage in ("pairs", "all_train"):
        build_dpo_pairs(base_model, tok, max_sciq_scan=1200)
        pack_dpo_npz(tok, seq_len=512)

    if args.stage in ("phaseA", "all_train"):
        if not os.path.exists(DPO_NPZ):
            pack_dpo_npz(tok, seq_len=512)
        d = np.load(DPO_NPZ)
        data = {k: d[k] for k in d.files}
        cfg = OpenChannelConfig(
            model_id=MODEL_ID,
            core_start=15,
            core_end=23,
            n_coda_lora_layers=6,  # freeze final 3 readout layers L29..31
            entry_rank=128,
            mixer_rank=64,
            use_mixers=True,
            lora_rank=16,
            use_lora=False,
            max_extra_passes=3,
            delta_rms_match=True,
        )
        model = OpenChannelLoopedModel(base_model, cfg)
        train_loop_dpo(
            model, tok, data, phase="A", out_dir=CKPT_DPO_A,
            steps=args.stepsA, base_lr=1.5e-4, gate_lr_mult=15.0, beta=5.0, rpo_w=0.15,
            lam_kl=0.25, prog_w=1.0, prog_margin=0.05, ret_frac=0.25, anchor_dropout=0.0,
        )

    if args.stage in ("phaseB", "all_train"):
        d = np.load(DPO_NPZ)
        data = {k: d[k] for k in d.files}
        model = OpenChannelLoopedModel.load_adapter(base_model, CKPT_DPO_A)
        train_loop_dpo(
            model, tok, data, phase="B", out_dir=CKPT_DPO_B,
            steps=args.stepsB, base_lr=1.0e-4, gate_lr_mult=15.0, lora_lr=2.0e-5, beta=5.0, rpo_w=0.15,
            lam_kl=0.25, prog_w=1.0, prog_margin=0.05, ret_frac=0.25, anchor_dropout=0.35,
        )

    if args.stage == "evalA":
        from exp8b_kanana_onpolicy import run_eval_all_arms
        run_eval_all_arms(base_model, tok, CKPT_DPO_A, tag="kanana_loop_dpo_phaseA", math_n=args.math_n, run_mcq=(not args.skip_mcq))

    if args.stage == "evalB":
        from exp8b_kanana_onpolicy import run_eval_all_arms
        run_eval_all_arms(base_model, tok, CKPT_DPO_B, tag="kanana_loop_dpo_phaseB", math_n=args.math_n, run_mcq=(not args.skip_mcq))


if __name__ == "__main__":
    main()
