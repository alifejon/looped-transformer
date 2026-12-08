"""
Experiment 8C: 2-Stage Hard-Frontier On-Policy Mining + Open-Channel v3.2 (Kanana-1.5-2.1B)

Builds on the Phase-A v1 breakthrough (0-LoRA +10.0pp T=2 / +12.5pp T=3 on unseen Korean HRM8K!):
1. Fast 2-Stage Targeted Hard-Frontier Mining (~3x faster per Hard Win!):
   - Stage 1: Fast B=1 greedy screen (~3.2s/prob) on strictly OOD train splits
     (kuotient/gsm8k-ko train, openai/gsm8k train, allenai/sciq train).
   - Stage 2: ONLY when greedy FAILS, launch N=5 BatchKVCache stochastic rollouts (T=0.70)
     to harvest PURE HARD-FRONTIER ON-POLICY WINS (greedy FAIL -> verified on-policy PASS!).
   - Merges with existing 322 verified traces from exp8b (zero wasted compute!).
2. Trains Phase-A v2 (0-LoRA, 2.77M = 0.13% params, gentle gate_lr_mult=12x, lam_kl=0.30, ret_frac=0.25)
   AND Phase-B v2 (Joint Open-Channel + Partial Anchor Dropout 0.35 + Frozen L29..31 Readout).
3. Runs large-sample statistical verification (n=300-400 unseen math test problems + full 3,450Q MCQ + PPL)
   across ALL 6 causal arms with exact two-sided McNemar p-values!
"""

import argparse
import json
import os
import time
from typing import Any, Dict, List
import numpy as np
import mlx.core as mx
from datasets import load_dataset
from mlx_lm.models.cache import BatchKVCache

from exp8b_kanana_onpolicy import (
    MODEL_ID,
    ONPOLICY_JSONL as V1_JSONL,
    load_kanana_with_chat_template,
    format_chat_prompt_ids,
    get_stop_ids,
    extract_letter_answer,
    train_onpolicy_open_channel,
    run_eval_all_arms,
)
from open_channel_loop import OpenChannelConfig, OpenChannelLoopedModel
from eval_causal import extract_gsm8k_number, generate_greedy_cached

HF_JSONL = "results/kanana_hard_frontier_v2.jsonl"
HF_NPZ = "results/kanana_hard_frontier_v2_512.npz"
CKPT_A2 = "checkpoints/kanana_hf_v2_phaseA"
CKPT_B2 = "checkpoints/kanana_hf_v2_phaseB"


def sample_stochastic_batch(
    base_model,
    prompt_ids: List[int],
    stop_ids: set,
    n_samples: int = 5,
    max_new_tokens: int = 340,
    temperature: float = 0.70,
) -> List[List[int]]:
    """Pure-GPU N-parallel stochastic rollouts with BatchKVCache([0]*N) (verified diff=0.0)."""
    cache = [BatchKVCache([0] * n_samples) for _ in range(len(base_model.layers))]
    x = mx.array([prompt_ids] * n_samples, dtype=mx.int32)
    lg = base_model(x, cache=cache)[:, -1, :].astype(mx.float32)

    finished = [False] * n_samples
    seqs: List[List[int]] = [[] for _ in range(n_samples)]
    eos_fill = next(iter(stop_ids)) if stop_ids else 0

    nxt = mx.random.categorical(lg / temperature, axis=-1).tolist()
    for _ in range(max_new_tokens):
        inp = []
        any_alive = False
        for r in range(n_samples):
            if finished[r]:
                inp.append([eos_fill])
            elif nxt[r] in stop_ids:
                finished[r] = True
                inp.append([eos_fill])
            else:
                seqs[r].append(nxt[r])
                inp.append([nxt[r]])
                any_alive = True
        if not any_alive:
            break
        lg = base_model(mx.array(inp, dtype=mx.int32), cache=cache)[:, -1, :].astype(mx.float32)
        nxt = mx.random.categorical(lg / temperature, axis=-1).tolist()
    return seqs


def mine_hard_frontier_traces(
    base_model,
    tok,
    n_ko_extra: int = 240,
    n_en_extra: int = 300,
    n_sciq_extra: int = 100,
    n_samples: int = 5,
    seed: int = 2026,
):
    """2-Stage fast Hard-Frontier mining: B=1 greedy screen -> N=5 rollouts ONLY on greedy failures."""
    # Seed output JSONL from exp8b if starting fresh
    if not os.path.exists(HF_JSONL) and os.path.exists(V1_JSONL):
        with open(V1_JSONL, "r", encoding="utf-8") as fin, open(HF_JSONL, "w", encoding="utf-8") as fout:
            fout.write(fin.read())

    seen_base_uids = set()
    records = []
    if os.path.exists(HF_JSONL):
        with open(HF_JSONL, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    seen_base_uids.add(rec.get("base_uid", rec["uid"]))
                    records.append(rec)

    # Also record greedy-pass skipped uids so resume never re-screens
    screened_path = HF_JSONL + ".screened"
    if os.path.exists(screened_path):
        for line in open(screened_path, "r", encoding="utf-8"):
            if line.strip():
                seen_base_uids.add(line.strip())

    rng = np.random.default_rng(seed)
    stop_ids = get_stop_ids(tok)

    # Use identical seed permutation as exp8b, slicing AFTER exp8b's range (140.., 120.., 80..)
    tasks: List[Dict[str, Any]] = []

    ds_ko = load_dataset("kuotient/gsm8k-ko", split="train")
    perm_ko = rng.permutation(len(ds_ko))
    for idx in perm_ko[140 : 140 + n_ko_extra]:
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
    perm_en = rng.permutation(len(ds_en))
    for idx in perm_en[120 : 120 + n_en_extra]:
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
    perm_sq = rng.permutation(len(ds_sciq))
    letters = ["A", "B", "C", "D"]
    for idx in perm_sq[80 : 80 + n_sciq_extra]:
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

    # Interleave domains cleanly so even partial progress is balanced across Ko/En/SciQ!
    rng_shuf = np.random.default_rng(seed + 7)
    rng_shuf.shuffle(tasks)

    n_hard = sum(1 for r in records if r.get("hard_win"))
    n_easy = len(records) - n_hard
    print(f"Starting 2-stage mining on {len(tasks)} new train problems (existing: total={len(records)}, HARD_WINS={n_hard})...", flush=True)

    t0 = time.time()
    n_screened = 0
    n_greedy_fail = 0
    n_new_hard = 0

    with open(HF_JSONL, "a", encoding="utf-8") as fout, open(screened_path, "a", encoding="utf-8") as fscr:
        for ti, task in enumerate(tasks):
            if task["uid"] in seen_base_uids:
                continue
            p_ids = format_chat_prompt_ids(tok, task["user_msg"])
            max_new = 340 if task["verify"] == "math" else 200

            # Stage 1: Fast B=1 greedy screen (~3.2s)
            g_seq, _ = generate_greedy_cached(base_model, tok, p_ids, max_new_tokens=max_new, stop_token_ids=stop_ids)
            g_txt = tok.decode(g_seq, skip_special_tokens=True)
            g_ok = (extract_gsm8k_number(g_txt) == task["gold"]) if task["verify"] == "math" else (extract_letter_answer(g_txt) == task["gold"])
            n_screened += 1

            if g_ok:
                # Keep 15% of easy greedy wins as concise anchors, skip stochastic rollouts!
                if rng_shuf.random() < 0.15:
                    rec = {
                        "uid": task["uid"], "base_uid": task["uid"], "domain": task["domain"],
                        "hard_win": False, "greedy_ok": True,
                        "prompt_ids": p_ids, "answer_ids": g_seq, "answer_len": len(g_seq),
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    records.append(rec)
                    n_easy += 1
            else:
                # Stage 2: Targeted N=5 stochastic rollouts ONLY on greedy failures!
                n_greedy_fail += 1
                s_seqs = sample_stochastic_batch(
                    base_model, p_ids, stop_ids, n_samples=n_samples, max_new_tokens=max_new, temperature=0.70
                )
                passing = []
                for s_i, seq in enumerate(s_seqs):
                    txt = tok.decode(seq, skip_special_tokens=True)
                    ok = (extract_gsm8k_number(txt) == task["gold"]) if task["verify"] == "math" else (extract_letter_answer(txt) == task["gold"])
                    if ok:
                        passing.append((s_i, seq))
                if passing:
                    passing.sort(key=lambda pair: len(pair[1]))
                    for s_i, seq in passing[:2]:
                        rec = {
                            "uid": f"{task['uid']}_hf{s_i}", "base_uid": task["uid"], "domain": task["domain"],
                            "hard_win": True, "greedy_ok": False,
                            "prompt_ids": p_ids, "answer_ids": seq, "answer_len": len(seq),
                        }
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        records.append(rec)
                        n_hard += 1
                        n_new_hard += 1
                    fout.flush()

            fscr.write(task["uid"] + "\n")
            fscr.flush()
            seen_base_uids.add(task["uid"])

            if n_screened % 25 == 0 or ti == len(tasks) - 1:
                dt = time.time() - t0
                print(
                    f"  [Mine {ti+1:>3d}/{len(tasks)}] screened={n_screened} greedy_fail={n_greedy_fail} | "
                    f"NEW_HARD={n_new_hard} | total={len(records)} (HARD_WINS={n_hard}, easy={n_easy}) | "
                    f"{dt/max(1,n_screened):.2f}s/prob | elapsed={dt/60:.1f}m",
                    flush=True,
                )

    print(f"Finished Hard-Frontier mining: total={len(records)} (HARD_WINS={n_hard}, NEW={n_new_hard}) in {(time.time()-t0)/60:.1f}m", flush=True)
    return records


def pack_hard_frontier_npz(tok, seq_len: int = 512, n_ret: int = 1200, seed: int = 2026) -> Dict[str, np.ndarray]:
    records = [json.loads(line) for line in open(HF_JSONL, "r", encoding="utf-8") if line.strip()]
    rng = np.random.default_rng(seed)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_id = tok.eos_token_id

    # Hold out 80 unique problems (including hard wins!) for val
    unique_uids = sorted({r["base_uid"] for r in records})
    rng.shuffle(unique_uids)
    val_uids = set(unique_uids[:80])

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

    sup_toks, sup_masks, is_hard = [], [], []
    val_toks, val_masks = [], []
    dom_counts: Dict[str, int] = {}
    for rec in records:
        tk, mk = pack(rec)
        if tk is None:
            continue
        if rec["base_uid"] in val_uids:
            val_toks.append(tk)
            val_masks.append(mk)
        else:
            # Upsample HARD_WINS 2x (balanced, less overfitting now that we have ~200+ unique hard wins!)
            reps = 2 if rec.get("hard_win") else 1
            for _ in range(reps):
                sup_toks.append(tk)
                sup_masks.append(mk)
                is_hard.append(1 if rec.get("hard_win") else 0)
                dom_counts[rec["domain"]] = dom_counts.get(rec["domain"], 0) + 1

    order = rng.permutation(len(sup_toks))
    sup_tokens = np.array([sup_toks[i] for i in order], dtype=np.int32)
    sup_mask = np.array([sup_masks[i] for i in order], dtype=np.float32)
    val_tokens = np.array(val_toks, dtype=np.int32)
    val_mask = np.array(val_masks, dtype=np.float32)

    # Richer KL-only retention set protecting BOTH PPL AND 1-token bare MCQ calibration (KMMLU/KoBEST/ARC):
    #   35% Korean textbooks, 35% direct & 4-choice MCQ format (En + Ko), 30% science/general prose
    ret_toks = []
    n_tb = int(n_ret * 0.35)
    n_mcq = int(n_ret * 0.35)
    n_prose = n_ret - n_tb - n_mcq

    ds_tb = load_dataset("maywell/korean_textbooks", "claude_evol", split="train")
    for i in rng.permutation(len(ds_tb))[: n_tb * 2]:
        txt = (ds_tb[int(i)].get("text") or "").strip()
        if len(txt) < 120:
            continue
        ids = tok.encode(txt)[:seq_len]
        if len(ids) >= 128:
            ret_toks.append(ids + [pad_id] * (seq_len - len(ids)))
            if len(ret_toks) >= n_tb:
                break

    ds_sciq = load_dataset("allenai/sciq", split="train")
    letters = ["A", "B", "C", "D"]
    c_mcq = 0
    for k_i, i in enumerate(rng.permutation(len(ds_sciq))[: n_mcq * 2]):
        r = ds_sciq[int(i)]
        q = r["question"].strip()
        ans = r["correct_answer"].strip()
        opts = [ans, r["distractor1"].strip(), r["distractor2"].strip(), r["distractor3"].strip()]
        perm = rng.permutation(4)
        opts_s = [opts[j] for j in perm]
        gold_l = letters[int(np.where(perm == 0)[0][0])]
        opt_str = "\n".join(f"{letters[j]}. {opts_s[j]}" for j in range(4))
        if k_i % 2 == 0:
            # Bare 4-choice MCQ format (protects KMMLU / HAE-RAE 1-token letter logits!)
            txt = f"Question: {q}\n{opt_str}\nAnswer: {gold_l}"
        else:
            # Direct completion format (protects ARC-E / ARC-C continuation logprobs!)
            txt = f"Question: {q}\nAnswer: {ans}"
        ids = tok.encode(txt)[:seq_len]
        if len(ids) >= 24:
            ret_toks.append(ids + [pad_id] * (seq_len - len(ids)))
            c_mcq += 1
            if c_mcq >= n_mcq // 2:
                break

    # Korean direct QA & MCQ-like format (protects KMMLU Korean + KoBEST + HAE-RAE!)
    ds_ka = load_dataset("beomi/KoAlpaca-v1.1a", split="train")
    for i in rng.permutation(len(ds_ka))[: n_mcq * 2]:
        r = ds_ka[int(i)]
        inst = (r.get("instruction") or "").strip()
        out = (r.get("output") or "").strip()
        if not inst or not out:
            continue
        ids = tok.encode(f"질문: {inst}\n정답: {out}")[:seq_len]
        if len(ids) >= 32:
            ret_toks.append(ids + [pad_id] * (seq_len - len(ids)))
            c_mcq += 1
            if c_mcq >= n_mcq:
                break

    c_prose = 0
    for i in rng.permutation(len(ds_sciq))[: n_prose * 3]:
        r = ds_sciq[int(i)]
        sup = (r.get("support") or "").strip()
        if len(sup) < 80:
            continue
        ids = tok.encode(f"Question: {r['question'].strip()}\nAnswer: {r['correct_answer'].strip()}\n{sup}")[:seq_len]
        if len(ids) >= 64:
            ret_toks.append(ids + [pad_id] * (seq_len - len(ids)))
            c_prose += 1
            if c_prose >= n_prose:
                break
    rng.shuffle(ret_toks)
    ret_tokens = np.array(ret_toks[:n_ret], dtype=np.int32)

    np.savez_compressed(
        HF_NPZ,
        sup_tokens=sup_tokens,
        sup_mask=sup_mask,
        val_tokens=val_tokens,
        val_mask=val_mask,
        ret_tokens=ret_tokens,
    )
    print(
        f"Packed Hard-Frontier v2 NPZ: sup={sup_tokens.shape} (hard_share={np.mean(is_hard)*100:.1f}%, "
        f"domains={dom_counts}), val={val_tokens.shape}, ret={ret_tokens.shape}",
        flush=True,
    )
    return {
        "sup_tokens": sup_tokens,
        "sup_mask": sup_mask,
        "val_tokens": val_tokens,
        "val_mask": val_mask,
        "ret_tokens": ret_tokens,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, required=True, choices=["mine", "phaseA", "mine_and_phaseA", "phaseB", "evalA", "evalB", "all"])
    parser.add_argument("--stepsA", type=int, default=400)
    parser.add_argument("--stepsB", type=int, default=350)
    parser.add_argument("--math_n", type=int, default=150)
    parser.add_argument("--skip_mcq", action="store_true")
    args = parser.parse_args()

    base_model, tok = load_kanana_with_chat_template()

    if args.stage in ("mine", "mine_and_phaseA", "all"):
        mine_hard_frontier_traces(base_model, tok, n_ko_extra=200, n_en_extra=280, n_sciq_extra=80, n_samples=5)
        pack_hard_frontier_npz(tok, seq_len=512, n_ret=1400)

    if args.stage in ("phaseA", "mine_and_phaseA", "all"):
        if not os.path.exists(HF_NPZ):
            pack_hard_frontier_npz(tok, seq_len=512, n_ret=1400)
        d = np.load(HF_NPZ)
        corpus = {k: d[k] for k in d.files}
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
        train_onpolicy_open_channel(
            model, tok, corpus, phase="A", out_dir=CKPT_A2,
            steps=args.stepsA, base_lr=2.0e-4, gate_lr_mult=12.0, lam_kl=0.30,
            ret_frac=0.28, t2_prob=0.35, prog_margin_w=1.0, prog_margin_d1=0.04, prog_margin_prev=0.02,
            anchor_dropout=0.0, val_every=100,
        )

    if args.stage in ("evalA",):
        run_eval_all_arms(base_model, tok, CKPT_A2 + "_final", tag="kanana_hf_v2_phaseA", math_n=args.math_n, run_mcq=(not args.skip_mcq))

    if args.stage in ("phaseB", "all"):
        d = np.load(HF_NPZ)
        corpus = {k: d[k] for k in d.files}
        model = OpenChannelLoopedModel.load_adapter(base_model, CKPT_A2 + "_final")
        train_onpolicy_open_channel(
            model, tok, corpus, phase="B", out_dir=CKPT_B2,
            steps=args.stepsB, base_lr=1.2e-4, gate_lr_mult=12.0, lora_lr=1.5e-5, lam_kl=0.30,
            ret_frac=0.25, t2_prob=0.35, prog_margin_w=1.0, prog_margin_d1=0.04, prog_margin_prev=0.02,
            anchor_dropout=0.35, val_every=75,
        )

    if args.stage in ("evalB", "all"):
        run_eval_all_arms(base_model, tok, CKPT_B2 + "_final", tag="kanana_hf_v2_phaseB", math_n=args.math_n, run_mcq=(not args.skip_mcq))


if __name__ == "__main__":
    main()
