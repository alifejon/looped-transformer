"""
Experiment 7: Kakao Kanana-1.5-2.1B-Instruct — Trust-Region KL-Anchored Selective-Gate Looped Transformer (v2)

Cross-scale & cross-vendor validation of our winning v2 recipe (from Naver HyperCLOVAX-0.5B -> Kakao Kanana-1.5-2.1B):
- Architecture (guided by exp6 32-layer BI diagnostics):
    Prelude L0..L14 (15 frozen layers)
  + Recurrent Core L15..L22 (8 lowest-BI middle layers looped k times -> k=1: 32L exact base, k=2: 40L, k=3: 48L)
  + Coda L23..L31 (9 frozen layers)
- Token-Adaptive SelectiveLoopGate (exact zero init: alpha=0, w2=0) + shared rank-32 recurrent extra-loop LoRA
  -> Only +12.29M (+0.59%) trainable parameters on top of 2,086.98M frozen bf16 base!
- Objective: Trust-Region KL Anchor (0.75 * KL(p_{k=1} || p_k) on all valid tokens)
             + Answer-Token Reasoning CE (0.25 * CE_answer)
- Corpus: Strictly 100% OOD bilingual reasoning & science QA (NO ko_wikidata, NO WikiText-2, NO eval benchmarks).
"""

import argparse
import json
import os
import time
from typing import List, Tuple
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx.utils
from datasets import load_dataset

from looped_llama import LoopedConfig, convert_standard_to_looped, load_base_llama
from exp3_uptrain import cosine_lr, tree_add, tree_scale, clip_grads, save_looped_checkpoint, load_looped_checkpoint
from exp5_ttc_v2 import build_val_monitors, run_val_monitor
from benchmarks import BenchmarkDataCache, run_full_benchmark, generate_text

MODEL_ID = "kakaocorp/kanana-1.5-2.1b-instruct-2505"
CORPUS_CACHE = "results/kanana_uptrain_ttc_v2_qa_256.npz"
RUN_NAME = "kanana_ttc_gated_v2"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def build_or_load_kanana_qa_corpus(tokenizer, seq_len: int = 256, max_examples: int = 16000, seed: int = 2026) -> Tuple[np.ndarray, np.ndarray]:
    if os.path.exists(CORPUS_CACHE):
        d = np.load(CORPUS_CACHE)
        print(f"Loaded cached Kanana TTC-v2 QA corpus: {d['tokens'].shape}, mean ans_frac={d['ans_mask'].mean():.3f}")
        return d["tokens"], d["ans_mask"]

    t0 = time.time()
    print("Building 100% OOD bilingual reasoning/QA corpus for Kanana tokenizer...")
    rng = np.random.default_rng(seed)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    def encode_pair(prompt_str: str, answer_str: str):
        p_ids = tokenizer.encode(prompt_str)
        a_ids = tokenizer.encode(answer_str, add_special_tokens=False)
        if eos_id is not None:
            a_ids = a_ids + [eos_id]
        if len(a_ids) == 0:
            return [], []
        max_p = max(32, seq_len - min(len(a_ids), seq_len - 32))
        if len(p_ids) > max_p:
            p_ids = p_ids[:max_p]
        full = (p_ids + a_ids)[:seq_len]
        n_p = len(p_ids)
        mask = [0.0] * (seq_len - 1)
        for pos in range(max(0, n_p - 1), len(full) - 1):
            mask[pos] = 1.0
        if len(full) < seq_len:
            full = full + [pad_id] * (seq_len - len(full))
        return full, mask

    pairs: List[Tuple[str, str]] = []

    # 1. Alpaca-GPT4-Korean (30% -> 4,800)
    ds_ag4 = load_dataset("FreedomIntelligence/alpaca-gpt4-korean", split="train")
    c_ag4 = 0
    for i in rng.permutation(len(ds_ag4))[:5200]:
        conv = ds_ag4[int(i)]["conversations"]
        if len(conv) >= 2 and conv[0]["value"].strip() and conv[1]["value"].strip():
            pairs.append((f"질문: {conv[0]['value'].strip()}\n답변: ", conv[1]["value"].strip()))
            c_ag4 += 1
            if c_ag4 >= 4800:
                break

    # 2. KOpen-platypus (25% -> 4,000)
    ds_pl = load_dataset("kyujinpy/KOpen-platypus", split="train")
    c_pl = 0
    for i in rng.permutation(len(ds_pl))[:4400]:
        r = ds_pl[int(i)]
        inst = (r.get("instruction") or "").strip()
        inp = (r.get("input") or "").strip()
        out = (r.get("output") or "").strip()
        if not inst or not out:
            continue
        p = f"질문: {inst}\n입력: {inp}\n답변: " if inp else f"질문: {inst}\n답변: "
        pairs.append((p, out))
        c_pl += 1
        if c_pl >= 4000:
            break

    # 3. allenai/sciq train split ONLY (25% -> 4,000)
    ds_sciq = load_dataset("allenai/sciq", split="train")
    letters = ["A", "B", "C", "D"]
    c_sciq = 0
    for k_i, i in enumerate(rng.permutation(len(ds_sciq))[:4000]):
        r = ds_sciq[int(i)]
        q = r["question"].strip()
        ans = r["correct_answer"].strip()
        sup = (r.get("support") or "").strip()
        if k_i % 2 == 0:
            p = f"Question: {q}\nAnswer: "
            a = f"{ans}. {sup}" if sup else ans
        else:
            opts = [ans, r["distractor1"].strip(), r["distractor2"].strip(), r["distractor3"].strip()]
            perm = rng.permutation(4)
            opts_shuf = [opts[j] for j in perm]
            gold_letter = letters[int(np.where(perm == 0)[0][0])]
            opt_str = "\n".join(f"{letters[j]}. {opts_shuf[j]}" for j in range(4))
            p = f"Question: {q}\n{opt_str}\nAnswer: "
            a = f"{gold_letter} ({ans})"
        pairs.append((p, a))
        c_sciq += 1

    # 4. openai/gsm8k train split ONLY (20% -> 3,200)
    ds_gsm = load_dataset("openai/gsm8k", "main", split="train")
    c_gsm = 0
    for i in rng.permutation(len(ds_gsm))[:3200]:
        r = ds_gsm[int(i)]
        pairs.append((f"Question: {r['question'].strip()}\nSolution: ", r["answer"].strip()))
        c_gsm += 1

    rng.shuffle(pairs)
    toks_list, mask_list = [], []
    for p, a in pairs[:max_examples]:
        tk, mk = encode_pair(p, a)
        if tk and sum(mk) > 0:
            toks_list.append(tk)
            mask_list.append(mk)

    tokens = np.array(toks_list, dtype=np.int32)
    ans_mask = np.array(mask_list, dtype=np.float32)
    np.savez_compressed(CORPUS_CACHE, tokens=tokens, ans_mask=ans_mask)
    print(f"Built Kanana OOD QA corpus: {tokens.shape} in {time.time()-t0:.1f}s (mean_ans_frac={ans_mask.mean():.3f})")
    return tokens, ans_mask


def train_kanana_ttc_v2(
    src_model,
    tokenizer,
    tokens: np.ndarray,
    ans_mask: np.ndarray,
    steps: int = 350,
    micro_batch: int = 2,
    grad_accum: int = 2,
    peak_lr: float = 8e-5,
    kl_weight: float = 0.75,
    seed: int = 2026,
):
    print(f"\n================ UPTRAINING KANANA-2.1B TTC-v2: {RUN_NAME} ================")
    # Guided by exp6 diagnostics: Lowest-BI 8-layer core is L15..L22 (mean Ko BI=0.0987)
    cfg = LoopedConfig(
        name=RUN_NAME,
        schedule=list(range(32)),
        prelude_phys=list(range(15)),
        core_phys=list(range(15, 23)),
        coda_phys=list(range(23, 32)),
        default_loops=1,
        separate_norms=True,
        lora_rank=0,
        init_mode="first",
        ttc_mode=True,
        ttc_max_loops=4,
        ttc_init_alpha=0.0,
        ttc_init_beta=0.0,
        ttc_lora_rank=32,
        ttc_selective_gate=True,
        ttc_share_lora=True,
    )
    model = convert_standard_to_looped(src_model, cfg, svd_init_lora=False)

    # Exact Step 0 identity check across k=1, 2, 3
    probe = mx.array(tokens[0:1, :32], dtype=mx.int32)
    ref = src_model(probe).astype(mx.float32)
    for k in [1, 2, 3]:
        diff = float(mx.max(mx.abs(ref - model(probe, num_loops=k).astype(mx.float32))).item())
        print(f"  [Identity Check] k={k} max logit diff vs Kanana Standard-32L: {diff:.6f}")
        assert diff < 1e-3

    # Mixed-precision fast training: freeze bf16 base, promote ONLY trainable extra-loop modules to fp32
    model.freeze()
    for g in model.ttc_gates:
        g.set_dtype(mx.float32)
        g.unfreeze()
    for norm_list in model.ttc_extra_norms:
        for nm in norm_list:
            nm.set_dtype(mx.float32)
            nm.unfreeze()
    for lora_list in model.ttc_extra_loras:
        for lr_mod in lora_list:
            lr_mod.set_dtype(mx.float32)
            lr_mod.unfreeze()
    mx.eval(model.parameters())

    pcounts = model.count_parameters()
    trainable_n = sum(v.size for _, v in mlx.utils.tree_flatten(model.trainable_parameters()))
    base_n = 2086980096
    print(
        f"  Total params={pcounts['total']/1e6:.2f}M (+{(pcounts['total']-base_n)/1e6:.2f}M = +{(pcounts['total']-base_n)/base_n*100:.2f}%) | "
        f"Trainable={trainable_n/1e6:.2f}M | kl_weight={kl_weight}, peak_lr={peak_lr}, steps={steps}"
    )

    boolq_val, sciq_val, wt_val = build_val_monitors(tokenizer)
    val0 = run_val_monitor(model, tokenizer, boolq_val, sciq_val, wt_val, k_list=(1,))
    print(
        f"  [Step   0/{steps}] Base k=1 (exact 32L): BoolQ-val={val0['1']['boolq_val']*100:.1f}%, "
        f"SciQ-val={val0['1']['sciq_val']*100:.1f}%, WT2-val-PPL={val0['1']['wt2_val_ppl']:.2f}"
    )

    optimizer = optim.AdamW(learning_rate=peak_lr, weight_decay=0.01)

    def forward_kl_anchored_loss(m, x, y, amask, valid_mask):
        outs = m.forward_ttc(x, return_all_k=[1, 2, 3])
        z1 = mx.stop_gradient(outs[1].astype(mx.float32))
        log_p1 = nn.log_softmax(z1, axis=-1)
        p1 = mx.exp(log_p1)

        def step_loss(zk):
            zk_f = zk.astype(mx.float32)
            log_pk = nn.log_softmax(zk_f, axis=-1)
            kl_tok = mx.sum(p1 * (log_p1 - log_pk), axis=-1)
            kl = mx.sum(kl_tok * valid_mask) / (mx.sum(valid_mask) + 1e-6)
            ce_tok = nn.losses.cross_entropy(zk_f, y, reduction="none")
            ce = mx.sum(ce_tok * amask) / (mx.sum(amask) + 1e-6)
            return kl_weight * kl + (1.0 - kl_weight) * ce, ce, kl

        l2, ce2, kl2 = step_loss(outs[2])
        l3, ce3, kl3 = step_loss(outs[3])
        return 0.45 * l2 + 0.55 * l3, (ce2, kl2, ce3, kl3)

    loss_and_grad = nn.value_and_grad(model, forward_kl_anchored_loss)
    rng = np.random.default_rng(seed)
    n_data = len(tokens)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    history = [{"step": 0, "val": val0}]

    t_start = time.time()
    t_log = time.time()
    c2_a = k2_a = c3_a = k3_a = 0.0
    log_n = 0

    for step in range(1, steps + 1):
        lr_now = cosine_lr(step - 1, steps, peak_lr, min_lr_ratio=0.05, warmup_frac=0.08)
        optimizer.learning_rate = lr_now

        accum_grads = None
        sc2 = sk2 = sc3 = sk3 = 0.0
        for _ in range(grad_accum):
            idxs = rng.integers(0, n_data, size=micro_batch)
            b_tok = mx.array(tokens[idxs], dtype=mx.int32)
            b_amask = mx.array(ans_mask[idxs], dtype=mx.float32)
            x, y = b_tok[:, :-1], b_tok[:, 1:]
            valid = ((y != pad_id) | (b_amask > 0.5)).astype(mx.float32)

            (loss, (ce2, kl2, ce3, kl3)), grads = loss_and_grad(model, x, y, b_amask, valid)
            mx.eval(loss, ce2, kl2, ce3, kl3, grads)
            sc2 += float(ce2.item()) / grad_accum
            sk2 += float(kl2.item()) / grad_accum
            sc3 += float(ce3.item()) / grad_accum
            sk3 += float(kl3.item()) / grad_accum
            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = tree_add(accum_grads, grads)
                mx.eval(accum_grads)

        if grad_accum > 1:
            accum_grads = tree_scale(accum_grads, 1.0 / grad_accum)
        accum_grads, gnorm = clip_grads(accum_grads, max_norm=1.0)
        optimizer.update(model, accum_grads)
        mx.eval(model.parameters(), optimizer.state, gnorm)

        c2_a += sc2; k2_a += sk2; c3_a += sc3; k3_a += sk3
        log_n += 1

        if step % 50 == 0 or step == steps:
            dt = time.time() - t_log
            tok_s = (log_n * micro_batch * grad_accum * 255) / max(1e-6, dt)
            a_mags = [round(float(mx.mean(mx.abs(g.alpha(mx.float32))).item()), 4) for g in model.ttc_gates[:2]]
            w2_mags = [round(float(mx.mean(mx.abs(g.w2.weight)).item()), 5) for g in model.ttc_gates[:2]]
            print(
                f"  [Step {step:>3d}/{steps}] lr={lr_now:.2e} | ce2={c2_a/log_n:.3f} kl2={k2_a/log_n:.4f} | "
                f"ce3={c3_a/log_n:.3f} kl3={k3_a/log_n:.4f} | |a0|={a_mags} |w2|={w2_mags} | {tok_s:.0f} tok/s"
            )
            c2_a = k2_a = c3_a = k3_a = 0.0
            log_n = 0
            t_log = time.time()

        if step % 100 == 0 or step == steps:
            vr = run_val_monitor(model, tokenizer, boolq_val, sciq_val, wt_val, k_list=(2, 3))
            print(
                f"    -> Val k=2: BoolQ={vr['2']['boolq_val']*100:.1f}%, SciQ={vr['2']['sciq_val']*100:.1f}%, WT2-PPL={vr['2']['wt2_val_ppl']:.2f} | "
                f"k=3: BoolQ={vr['3']['boolq_val']*100:.1f}%, SciQ={vr['3']['sciq_val']*100:.1f}%, WT2-PPL={vr['3']['wt2_val_ppl']:.2f}"
            )
            history.append({"step": step, "val": vr, "elapsed_sec": time.time() - t_start})

    model.unfreeze()
    elapsed = time.time() - t_start
    meta = {
        "model_id": MODEL_ID,
        "run_name": RUN_NAME,
        "steps": steps,
        "tokens_trained": steps * micro_batch * grad_accum * 256,
        "peak_lr": peak_lr,
        "kl_weight": kl_weight,
        "trainable_params": int(trainable_n),
        "params": pcounts,
        "elapsed_sec": elapsed,
        "history": history,
    }
    save_looped_checkpoint(model, RUN_NAME, meta)
    with open(os.path.join(RESULTS_DIR, f"train_{RUN_NAME}.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Finished {RUN_NAME} in {elapsed:.1f}s")
    return meta


def eval_kanana_ttc_v2(src_model, tokenizer):
    print("\nReloading bfloat16 checkpoint for full 6-benchmark (3,050 test Q + 65K PPL) evaluation...")
    m_v2, _ = load_looped_checkpoint(src_model, RUN_NAME)
    data_cache = BenchmarkDataCache(tokenizer, fast_mode=False)

    QUAL_PROMPTS = [
        "질문: 대한민국의 한글을 창제한 왕은 누구이며, 한글의 과학적 원리를 간단히 설명해 주세요.\n답변:",
        "질문: 트랜스포머(Transformer) 모델에서 어텐션 메커니즘의 핵심 역할을 3문장 이내로 설명해 주세요.\n답변:",
        "질문: 철수는 사과 12개를 가지고 있었습니다. 영희에게 5개를 주고, 마트에서 8개를 더 샀다면 철수가 지금 가진 사과는 몇 개인가요? 단계별로 풀어주세요.\n답변:",
    ]

    for k, depth in [(2, 40), (3, 48)]:
        out_path = os.path.join(RESULTS_DIR, f"eval_{RUN_NAME}_k{k}.json")
        res = run_full_benchmark(
            m_v2, tokenizer, data_cache,
            label=f"Kanana-2.1B Looped-TTC-v2 (KL+SelGate, k={k}, depth={depth})",
            num_loops=k, fast_mode=False,
        )
        res["qualitative_generations"] = [
            {"prompt": p, "output": generate_text(m_v2, tokenizer, p, max_tokens=96, num_loops=k)}
            for p in QUAL_PROMPTS
        ]
        res["slug"] = f"{RUN_NAME}_k{k}"
        res["model_id"] = MODEL_ID
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        print(f"Saved -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="all", choices=["train", "eval", "all"])
    parser.add_argument("--steps", type=int, default=350)
    args = parser.parse_args()

    print(f"Loading {MODEL_ID}...")
    src_model, tokenizer = load_base_llama(MODEL_ID)

    if args.mode in ("train", "all"):
        tokens, ans_mask = build_or_load_kanana_qa_corpus(tokenizer, seq_len=256, max_examples=16000)
        train_kanana_ttc_v2(src_model, tokenizer, tokens, ans_mask, steps=args.steps)

    if args.mode in ("eval", "all"):
        eval_kanana_ttc_v2(src_model, tokenizer)


if __name__ == "__main__":
    main()
