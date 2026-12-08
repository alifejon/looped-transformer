"""
Causal 5-Arm Benchmark & Statistical Significance Harness (McNemar Exact Test).

100% score-compatible with src/benchmarks.py (batched right-padded single-token MCQ,
byte-length normalized continuation MCQ, 512-token PPL chunks) while additionally
recording per-question correctness vectors for exact two-sided McNemar p-values,
plus ARC-Challenge (400Q OOD) and GSM8K greedy generative Pass@1!
"""

import math
import re
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from datasets import load_dataset

from benchmarks import BenchmarkDataCache, eval_perplexity, _choice_token_ids


def mcnemar_exact_p(base_correct: List[int], cand_correct: List[int]) -> Dict[str, Any]:
    """Two-sided exact binomial McNemar test between paired binary accuracy vectors."""
    assert len(base_correct) == len(cand_correct)
    n = len(base_correct)
    b = sum(1 for a, c in zip(base_correct, cand_correct) if a == 0 and c == 1)  # wins
    c = sum(1 for a, b_ in zip(base_correct, cand_correct) if a == 1 and b_ == 0)  # losses
    k = b + c
    if k == 0:
        p = 1.0
    else:
        m = min(b, c)
        tail = 0.0
        for i in range(m + 1):
            tail += math.comb(k, i) * (0.5 ** k)
        p = min(1.0, 2.0 * tail)
    return {
        "n": n,
        "base_acc": sum(base_correct) / max(1, n),
        "cand_acc": sum(cand_correct) / max(1, n),
        "delta_pp": (sum(cand_correct) - sum(base_correct)) / max(1, n) * 100.0,
        "wins": b,
        "losses": c,
        "net": b - c,
        "p_value": p,
    }


class ArmWrapper:
    """Thin callable adapter so evaluators work cleanly across any causal arm."""

    def __init__(
        self,
        model,
        num_loops: int = 2,
        mode: str = "loop",
        loopcd_omega: float = 0.0,
        loopcd_ref: str = "prev",
    ):
        self.model = model
        self.num_loops = num_loops
        self.mode = mode
        self.loopcd_omega = loopcd_omega
        self.loopcd_ref = loopcd_ref

    def __call__(self, inputs: mx.array, cache=None, num_loops=None):
        T = self.num_loops if num_loops is None else num_loops
        return self.model(
            inputs,
            cache=cache,
            num_loops=T,
            mode=self.mode,
            loopcd_omega=self.loopcd_omega,
            loopcd_ref=self.loopcd_ref,
        )

    def make_cache(self, num_loops=None):
        T = self.num_loops if num_loops is None else num_loops
        return self.model.make_cache(num_loops=T, mode=self.mode)


def eval_single_token_mc_vec(
    arm_model,
    tokenizer,
    items: List[Dict[str, Any]],
    choice_strs: List[str],
    group_key: Optional[str] = None,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Exact match to benchmarks.eval_single_token_mc, preserving item order in `vec`."""
    choice_id_lists = _choice_token_ids(tokenizer, choice_strs)
    all_single = all(len(c) == 1 for c in choice_id_lists)
    pad_id = tokenizer.eos_token_id or 0
    vec = [0] * len(items)
    by_group: Dict[str, List[int]] = {}

    if all_single:
        c_ids = mx.array([c[0] for c in choice_id_lists], dtype=mx.int32)
        indexed = sorted(enumerate(items), key=lambda t: len(t[1]["prompt_ids"]))
        for start in range(0, len(indexed), batch_size):
            batch_pairs = indexed[start : start + batch_size]
            seqs = [ex["prompt_ids"] for _, ex in batch_pairs]
            lens = [len(s) for s in seqs]
            max_l = max(lens)
            padded = [s + [pad_id] * (max_l - len(s)) for s in seqs]
            x = mx.array(padded, dtype=mx.int32)
            logits = arm_model(x).astype(mx.float32)
            b_idx = mx.arange(len(batch_pairs), dtype=mx.int32)
            pos_idx = mx.array([l - 1 for l in lens], dtype=mx.int32)
            scores = logits[b_idx, pos_idx, :][:, c_ids]
            preds = mx.argmax(scores, axis=-1)
            mx.eval(preds)
            for (orig_i, ex), pred in zip(batch_pairs, preds.tolist()):
                hit = int(pred == ex["label"])
                vec[orig_i] = hit
                if group_key:
                    by_group.setdefault(ex[group_key], []).append(hit)
    else:
        for orig_i, ex in enumerate(items):
            p_ids = ex["prompt_ids"]
            p_len = len(p_ids)
            c_seqs = [p_ids + c_ids for c_ids in choice_id_lists]
            max_l = max(len(s) for s in c_seqs)
            padded = [s + [pad_id] * (max_l - len(s)) for s in c_seqs]
            x = mx.array([s[:-1] for s in padded], dtype=mx.int32)
            logits = arm_model(x)[:, p_len - 1 :, :].astype(mx.float32)
            log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            mx.eval(log_probs)
            lp_np = np.array(log_probs)
            scores = [float(np.mean([lp_np[idx, t, tid] for t, tid in enumerate(c_ids)])) for idx, c_ids in enumerate(choice_id_lists)]
            hit = int(int(np.argmax(scores)) == ex["label"])
            vec[orig_i] = hit
            if group_key:
                by_group.setdefault(ex[group_key], []).append(hit)

    res: Dict[str, Any] = {"acc": sum(vec) / max(1, len(vec)), "correct": sum(vec), "total": len(vec), "vec": vec}
    if group_key:
        res["by_group"] = {k: float(np.mean(v)) for k, v in by_group.items()}
    return res


def eval_continuation_mc_vec(
    arm_model,
    tokenizer,
    items: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Exact match to benchmarks.eval_continuation_mc (byte-length normalized acc_norm) with `vec`."""
    pad_id = tokenizer.eos_token_id or 0
    vec: List[int] = []
    for ex in items:
        p_ids = tokenizer.encode(ex["prompt"])
        p_len = len(p_ids)
        c_seqs = []
        for ch in ex["choices"]:
            c_ids = tokenizer.encode(ch, add_special_tokens=False)
            if len(c_ids) == 0:
                c_ids = [pad_id]
            c_seqs.append(p_ids + c_ids)
        max_len = max(len(s) for s in c_seqs)
        padded = [s + [pad_id] * (max_len - len(s)) for s in c_seqs]
        x = mx.array([s[:-1] for s in padded], dtype=mx.int32)
        logits = arm_model(x).astype(mx.float32)
        cont_logits = logits[:, p_len - 1 :, :]
        log_probs = cont_logits - mx.logsumexp(cont_logits, axis=-1, keepdims=True)
        mx.eval(log_probs)
        lp_np = np.array(log_probs)

        scores = []
        for idx, seq in enumerate(c_seqs):
            c_ids = seq[p_len:]
            tok_scores = [lp_np[idx, t, tid] for t, tid in enumerate(c_ids)]
            byte_len = max(1, len(ex["choices"][idx].encode("utf-8")))
            scores.append(float(np.sum(tok_scores)) / byte_len)
        vec.append(int(int(np.argmax(scores)) == ex["label"]))
    return {"acc": sum(vec) / max(1, len(vec)), "correct": sum(vec), "total": len(vec), "vec": vec}


def load_arc_challenge_test(n_limit: int = 400) -> List[Dict[str, Any]]:
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    items = []
    for row in ds:
        if len(items) >= n_limit:
            break
        q = row["question"]
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        ak = row["answerKey"]
        if ak not in labels or len(texts) < 2:
            continue
        items.append({
            "prompt": f"Question: {q}\nAnswer:",
            "choices": [f" {t}" for t in texts],
            "label": labels.index(ak),
        })
    return items


def eval_suite_vectors(
    arm_model,
    tokenizer,
    data_cache: BenchmarkDataCache,
    arc_c_items: Optional[List[Dict[str, Any]]] = None,
    include_ppl: bool = True,
    fast_mode: bool = False,
) -> Dict[str, Any]:
    """Run full 6-benchmark (+ optional ARC-Challenge) suite matching benchmarks.py exactly + per-item vec."""
    t0 = time.time()
    out: Dict[str, Any] = {}

    ppl_chunks = 32 if fast_mode else 64
    kmmlu_n = 30 if fast_mode else 80
    kobest_n = 100 if fast_mode else 250
    haerae_n = 50 if fast_mode else 100
    arc_n = 150 if fast_mode else 400

    if include_ppl:
        out["ko_ppl"] = eval_perplexity(arm_model, data_cache.get_ko_ppl_chunks(512, ppl_chunks), batch_size=4)
        out["en_ppl"] = eval_perplexity(arm_model, data_cache.get_en_ppl_chunks(512, ppl_chunks), batch_size=4)

    out["kmmlu"] = eval_single_token_mc_vec(
        arm_model, tokenizer, data_cache.get_kmmlu(kmmlu_n, n_shots=5),
        choice_strs=[" A", " B", " C", " D"], group_key="subject",
    )

    kb_data = data_cache.get_kobest(kobest_n)
    kb_tasks = {}
    kb_vec: List[int] = []
    kb_tasks["boolq"] = eval_single_token_mc_vec(arm_model, tokenizer, kb_data["boolq"], [" 아니오", " 예"])
    kb_tasks["copa"] = eval_continuation_mc_vec(arm_model, tokenizer, kb_data["copa"])
    kb_tasks["hellaswag"] = eval_continuation_mc_vec(arm_model, tokenizer, kb_data["hellaswag"])
    kb_tasks["sentineg"] = eval_single_token_mc_vec(arm_model, tokenizer, kb_data["sentineg"], [" 부정", " 긍정"])
    kb_tasks["wic"] = eval_single_token_mc_vec(arm_model, tokenizer, kb_data["wic"], [" 아니오", " 예"])
    for tname in ("boolq", "copa", "hellaswag", "sentineg", "wic"):
        kb_vec.extend(kb_tasks[tname]["vec"])
    kb_avg = float(np.mean([kb_tasks[t]["acc"] for t in kb_tasks]))
    out["kobest"] = {
        "avg": kb_avg,
        "tasks": {t: {k: v for k, v in kb_tasks[t].items() if k != "vec"} for t in kb_tasks},
        "correct": sum(kb_vec),
        "total": len(kb_vec),
        "vec": kb_vec,
    }

    out["haerae"] = eval_single_token_mc_vec(
        arm_model, tokenizer, data_cache.get_haerae(haerae_n),
        choice_strs=["A", "B", "C", "D", "E"], group_key="subset",
    )

    out["arc_easy"] = eval_continuation_mc_vec(arm_model, tokenizer, data_cache.get_arc_easy(arc_n))

    out["mean_4suite"] = float(np.mean([
        out["kmmlu"]["acc"],
        out["kobest"]["avg"],
        out["haerae"]["acc"],
        out["arc_easy"]["acc"],
    ]))
    out["all_4suite_vec"] = (
        out["kmmlu"]["vec"] + out["kobest"]["vec"] + out["haerae"]["vec"] + out["arc_easy"]["vec"]
    )

    if arc_c_items is not None:
        out["arc_challenge"] = eval_continuation_mc_vec(arm_model, tokenizer, arc_c_items)
        out["mean_5suite"] = float(np.mean([
            out["kmmlu"]["acc"],
            out["kobest"]["avg"],
            out["haerae"]["acc"],
            out["arc_easy"]["acc"],
            out["arc_challenge"]["acc"],
        ]))
        out["all_5suite_vec"] = out["all_4suite_vec"] + out["arc_challenge"]["vec"]

    out["elapsed_sec"] = time.time() - t0
    return out


def extract_gsm8k_number(text: str) -> Optional[str]:
    """Robustly extract final numeric answer from GSM8K CoT / boxed / #### output."""
    m = re.findall(r"####\s*([-+]?\$?\s*[0-9,]+(?:\.[0-9]+)?)", text)
    if m:
        raw = m[-1].replace(",", "").replace("$", "").strip()
        try:
            v = float(raw)
            return str(int(v)) if v.is_integer() else f"{v:.6g}"
        except ValueError:
            pass
    m = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m:
        nums = re.findall(r"[-+]?[0-9,]+(?:\.[0-9]+)?", m[-1])
        if nums:
            raw = nums[-1].replace(",", "")
            try:
                v = float(raw)
                return str(int(v)) if v.is_integer() else f"{v:.6g}"
            except ValueError:
                pass
    tail = text[-250:]
    nums = re.findall(r"[-+]?[0-9,]+(?:\.[0-9]+)?", tail)
    if nums:
        raw = nums[-1].replace(",", "")
        try:
            v = float(raw)
            return str(int(v)) if v.is_integer() else f"{v:.6g}"
        except ValueError:
            pass
    return None


def generate_greedy_cached(
    arm_model,
    tokenizer,
    prompt_ids: List[int],
    max_new_tokens: int = 512,
    stop_token_ids: Optional[set] = None,
) -> Tuple[List[int], float]:
    """Fast KV-cached greedy decoding returning (generated_token_ids, wall_sec)."""
    t0 = time.time()
    cache = arm_model.make_cache()
    x = mx.array([prompt_ids], dtype=mx.int32)
    logits = arm_model(x, cache=cache)
    next_tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())

    if stop_token_ids is None:
        stop_token_ids = set()
        if tokenizer.eos_token_id is not None:
            stop_token_ids.add(int(tokenizer.eos_token_id))
        for tok_str in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>"):
            tid = tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0:
                stop_token_ids.add(tid)

    gen: List[int] = []
    for _ in range(max_new_tokens):
        if next_tok in stop_token_ids:
            break
        gen.append(next_tok)
        logits = arm_model(mx.array([[next_tok]], dtype=mx.int32), cache=cache)
        next_tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
    return gen, time.time() - t0


def eval_gsm8k_generative(
    arm_model,
    tokenizer,
    n_problems: int = 120,
    max_new_tokens: int = 512,
    use_chat_template: bool = True,
    enable_thinking: Optional[bool] = None,
    seed: int = 2026,
    verbose_every: int = 30,
) -> Dict[str, Any]:
    """Real greedy generative Pass@1 evaluation on openai/gsm8k test split."""
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rng = np.random.default_rng(seed)
    idxs = rng.permutation(len(ds))[:n_problems]

    vec: List[int] = []
    gen_lens: List[int] = []
    wall_times: List[float] = []
    samples = []

    t_all = time.time()
    for i, idx in enumerate(idxs):
        row = ds[int(idx)]
        q = row["question"].strip()
        gold = extract_gsm8k_number(row["answer"])

        if use_chat_template and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            msgs = [
                {"role": "user", "content": f"Solve the following math problem step by step and end with `#### <number>`.\n\n{q}"}
            ]
            kwargs = {"tokenize": True, "add_generation_prompt": True}
            if enable_thinking is not None:
                kwargs["enable_thinking"] = enable_thinking
            try:
                out_ct = tokenizer.apply_chat_template(msgs, **kwargs)
            except TypeError:
                kwargs.pop("enable_thinking", None)
                out_ct = tokenizer.apply_chat_template(msgs, **kwargs)
            p_ids = out_ct["input_ids"] if hasattr(out_ct, "keys") else list(out_ct)
        else:
            prompt = f"Solve the math problem step by step and write the final numeric answer after ####.\nQuestion: {q}\nSolution:"
            p_ids = tokenizer.encode(prompt)

        gen_ids, dt = generate_greedy_cached(arm_model, tokenizer, p_ids, max_new_tokens=max_new_tokens)
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        pred = extract_gsm8k_number(text)
        ok = 1 if (pred is not None and gold is not None and pred == gold) else 0
        vec.append(ok)
        gen_lens.append(len(gen_ids))
        wall_times.append(dt)
        if i < 5:
            samples.append({"q": q[:120], "gold": gold, "pred": pred, "ok": ok, "toks": len(gen_ids), "tail": text[-180:]})
        if verbose_every and ((i + 1) % verbose_every == 0 or (i + 1) == n_problems):
            print(
                f"    [GSM8K {i+1:>3d}/{n_problems}] acc={sum(vec)/len(vec)*100:.1f}% ({sum(vec)}/{len(vec)}) | "
                f"mean_tok={np.mean(gen_lens):.0f} med_tok={np.median(gen_lens):.0f} | "
                f"tok/s={sum(gen_lens)/max(1e-6, sum(wall_times)):.1f} | elapsed={time.time()-t_all:.1f}s",
                flush=True,
            )

    total_toks = sum(gen_lens)
    total_wall = sum(wall_times)
    return {
        "acc": sum(vec) / max(1, len(vec)),
        "correct": sum(vec),
        "total": len(vec),
        "mean_tokens": float(np.mean(gen_lens)),
        "median_tokens": float(np.median(gen_lens)),
        "mean_wall_sec": float(np.mean(wall_times)),
        "total_wall_sec": float(total_wall),
        "decode_tok_s": float(total_toks / max(1e-6, total_wall)),
        "vec": vec,
        "samples": samples,
    }
