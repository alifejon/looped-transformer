"""
Unified Benchmark Harness for Standard vs. Looped Transformer Evaluation (MLX).

Evaluates 6 core language/reasoning benchmarks + System Efficiency:
1. ko_ppl     : Korean Wikipedia held-out Perplexity (maywell/korean_textbooks ko_wikidata tail)
2. en_ppl     : English WikiText-2 test Perplexity (Salesforce/wikitext)
3. kmmlu      : KMMLU 5-shot accuracy across 10 diverse subjects (1,000 questions)
4. kobest     : KoBEST 5 tasks (BoolQ, COPA, HellaSwag, SentiNeg, WiC)
5. haerae     : HAE-RAE Bench 1.1 across 6 core Korean knowledge/reasoning tasks
6. arc_easy   : AI2 ARC-Easy English science reasoning (400 questions)
7. efficiency : Parameter counts, memory footprint (MB), prefill & decode tok/s

All evaluation splits are strictly disjoint from uptraining corpora.
"""

import gc
import json
import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.utils
from datasets import load_dataset


KMMLU_SUBJECTS = [
    "Korean-History",
    "Law",
    "Economics",
    "Computer-Science",
    "Biology",
    "Chemistry",
    "Psychology",
    "Political-Science-and-Sociology",
    "Education",
    "Math",
]

HAERAE_SUBSETS = [
    "general_knowledge",
    "history",
    "loan_words",
    "standard_nomenclature",
    "rare_words",
    "reading_comprehension",
]


class BenchmarkDataCache:
    """Loads and caches tokenized/formatted benchmark sets once across all model evaluations."""

    def __init__(self, tokenizer, fast_mode: bool = False):
        self.tok = tokenizer
        self.fast_mode = fast_mode
        self._cache: Dict[str, Any] = {}

    def get_ko_ppl_chunks(self, seq_len: int = 512, max_chunks: int = 64) -> List[List[int]]:
        key = f"ko_ppl_{seq_len}_{max_chunks}"
        if key not in self._cache:
            ds = load_dataset("maywell/korean_textbooks", "ko_wikidata", split="train")
            # Strictly held-out tail (indices >= 127000; training uses only indices < 60000)
            n = len(ds)
            texts = [ds[i]["text"] for i in range(n - 400, n) if len(ds[i]["text"].strip()) > 100]
            all_ids: List[int] = []
            eos = self.tok.eos_token_id
            for t in texts:
                all_ids.extend(self.tok.encode(t))
                if eos is not None:
                    all_ids.append(eos)
                if len(all_ids) >= (max_chunks + 2) * seq_len:
                    break
            chunks = [
                all_ids[i * seq_len : (i + 1) * seq_len]
                for i in range(min(max_chunks, len(all_ids) // seq_len))
            ]
            self._cache[key] = chunks
        return self._cache[key]

    def get_en_ppl_chunks(self, seq_len: int = 512, max_chunks: int = 64) -> List[List[int]]:
        key = f"en_ppl_{seq_len}_{max_chunks}"
        if key not in self._cache:
            ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
            full_text = "\n\n".join(x["text"] for x in ds if len(x["text"].strip()) > 0)
            all_ids = self.tok.encode(full_text)
            chunks = [
                all_ids[i * seq_len : (i + 1) * seq_len]
                for i in range(min(max_chunks, len(all_ids) // seq_len))
            ]
            self._cache[key] = chunks
        return self._cache[key]

    def get_kmmlu(self, max_per_subject: int = 100, n_shots: int = 5) -> List[Dict[str, Any]]:
        key = f"kmmlu_{max_per_subject}_{n_shots}"
        if key not in self._cache:
            letters = ["A", "B", "C", "D"]
            items = []
            for subj in KMMLU_SUBJECTS:
                dev = load_dataset("HAERAE-HUB/KMMLU", subj, split="dev")
                test = load_dataset("HAERAE-HUB/KMMLU", subj, split="test")
                # Build 5-shot header from official dev split
                shots = []
                for ex in list(dev)[:n_shots]:
                    ans_l = letters[int(ex["answer"]) - 1]
                    shots.append(
                        f"질문: {ex['question']}\n"
                        f"A. {ex['A']}\nB. {ex['B']}\nC. {ex['C']}\nD. {ex['D']}\n"
                        f"정답: {ans_l}"
                    )
                header = "\n\n".join(shots) + "\n\n" if shots else ""
                for ex in list(test)[:max_per_subject]:
                    prompt = (
                        header
                        + f"질문: {ex['question']}\n"
                        + f"A. {ex['A']}\nB. {ex['B']}\nC. {ex['C']}\nD. {ex['D']}\n"
                        + "정답:"
                    )
                    # Truncate from the left if overly long (> 1200 tokens)
                    ids = self.tok.encode(prompt)
                    if len(ids) > 1200:
                        # Fall back to 0-shot prompt if 5-shot is huge
                        prompt0 = (
                            f"질문: {ex['question']}\n"
                            f"A. {ex['A']}\nB. {ex['B']}\nC. {ex['C']}\nD. {ex['D']}\n정답:"
                        )
                        ids = self.tok.encode(prompt0)[-1200:]
                    items.append({
                        "subject": subj,
                        "prompt_ids": ids,
                        "label": int(ex["answer"]) - 1,  # 0..3
                    })
            self._cache[key] = items
        return self._cache[key]

    def get_kobest(self, max_per_task: int = 300) -> Dict[str, List[Dict[str, Any]]]:
        key = f"kobest_{max_per_task}"
        if key not in self._cache:
            data: Dict[str, List[Dict[str, Any]]] = {}

            # 1. BoolQ (5-shot binary: 예 / 아니오)
            tr = list(load_dataset("skt/kobest_v1", "boolq", split="train"))[:5]
            te = list(load_dataset("skt/kobest_v1", "boolq", split="test"))[:max_per_task]
            hdr = "\n\n".join(
                f"문단: {x['paragraph']}\n질문: {x['question']}\n정답: {'예' if x['label']==1 else '아니오'}"
                for x in tr
            ) + "\n\n"
            boolq_items = []
            for x in te:
                p = hdr + f"문단: {x['paragraph']}\n질문: {x['question']}\n정답:"
                ids = self.tok.encode(p)
                if len(ids) > 1024:
                    ids = self.tok.encode(f"문단: {x['paragraph']}\n질문: {x['question']}\n정답:")[-1024:]
                boolq_items.append({
                    "prompt_ids": ids,
                    "choices": [" 아니오", " 예"],  # label 0=False, 1=True
                    "label": int(x["label"]),
                })
            data["boolq"] = boolq_items

            # 2. COPA (0-shot causal continuation log-likelihood)
            te = list(load_dataset("skt/kobest_v1", "copa", split="test"))[:max_per_task]
            copa_items = []
            for x in te:
                conn = " 왜냐하면 " if x["question"] == "원인" else " 그래서 "
                p = f"{x['premise']}{conn}"
                copa_items.append({
                    "prompt": p,
                    "choices": [x["alternative_1"], x["alternative_2"]],
                    "label": int(x["label"]),
                })
            data["copa"] = copa_items

            # 3. HellaSwag (0-shot 4-way continuation log-likelihood)
            te = list(load_dataset("skt/kobest_v1", "hellaswag", split="test"))[:max_per_task]
            hs_items = []
            for x in te:
                hs_items.append({
                    "prompt": x["context"] + " ",
                    "choices": [x["ending_1"], x["ending_2"], x["ending_3"], x["ending_4"]],
                    "label": int(x["label"]),
                })
            data["hellaswag"] = hs_items

            # 4. SentiNeg (5-shot binary: 부정 / 긍정)
            tr = list(load_dataset("skt/kobest_v1", "sentineg", split="train"))[:5]
            te = list(load_dataset("skt/kobest_v1", "sentineg", split="test"))[:max_per_task]
            hdr = "\n\n".join(
                f"문장: {x['sentence']}\n감정: {'긍정' if x['label']==1 else '부정'}"
                for x in tr
            ) + "\n\n"
            sn_items = []
            for x in te:
                p = hdr + f"문장: {x['sentence']}\n감정:"
                sn_items.append({
                    "prompt_ids": self.tok.encode(p),
                    "choices": [" 부정", " 긍정"],  # 0=neg, 1=pos
                    "label": int(x["label"]),
                })
            data["sentineg"] = sn_items

            # 5. WiC (5-shot binary: 아니오 / 예)
            tr = list(load_dataset("skt/kobest_v1", "wic", split="train"))[:5]
            te = list(load_dataset("skt/kobest_v1", "wic", split="test"))[:max_per_task]
            hdr = "\n\n".join(
                f"문장1: {x['context_1']}\n문장2: {x['context_2']}\n단어 '{x['word']}'의 의미가 같은가요?\n정답: {'예' if x['label']==1 else '아니오'}"
                for x in tr
            ) + "\n\n"
            wic_items = []
            for x in te:
                p = hdr + f"문장1: {x['context_1']}\n문장2: {x['context_2']}\n단어 '{x['word']}'의 의미가 같은가요?\n정답:"
                wic_items.append({
                    "prompt_ids": self.tok.encode(p),
                    "choices": [" 아니오", " 예"],  # 0=diff, 1=same
                    "label": int(x["label"]),
                })
            data["wic"] = wic_items

            self._cache[key] = data
        return self._cache[key]

    def get_haerae(self, max_per_subset: int = 120) -> List[Dict[str, Any]]:
        key = f"haerae_{max_per_subset}"
        if key not in self._cache:
            letter_map = {"(A)": 0, "(B)": 1, "(C)": 2, "(D)": 3, "(E)": 4, "A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
            items = []
            for sub in HAERAE_SUBSETS:
                ds = load_dataset("HAERAE-HUB/HAE_RAE_BENCH_1.1", sub, split="test")
                for ex in list(ds)[:max_per_subset]:
                    ans = ex["answer"].strip()
                    if ans not in letter_map:
                        continue
                    ids = self.tok.encode(ex["query"] + " (")
                    if len(ids) > 1024:
                        ids = ids[-1024:]
                    items.append({
                        "subset": sub,
                        "prompt_ids": ids,
                        "label": letter_map[ans],
                    })
            self._cache[key] = items
        return self._cache[key]

    def get_arc_easy(self, max_items: int = 400) -> List[Dict[str, Any]]:
        key = f"arc_easy_{max_items}"
        if key not in self._cache:
            ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
            items = []
            for ex in list(ds)[:max_items]:
                labels = ex["choices"]["label"]
                texts = ex["choices"]["text"]
                if ex["answerKey"] not in labels:
                    continue
                gold = labels.index(ex["answerKey"])
                items.append({
                    "prompt": f"Question: {ex['question']}\nAnswer: ",
                    "choices": texts,
                    "label": gold,
                })
            self._cache[key] = items
        return self._cache[key]


def _call_model(model, x: mx.array, num_loops: Optional[int] = None, cache=None) -> mx.array:
    if num_loops is not None:
        return model(x, cache=cache, num_loops=num_loops)
    return model(x, cache=cache)


def eval_perplexity(
    model,
    chunks: List[List[int]],
    batch_size: int = 4,
    num_loops: Optional[int] = None,
) -> Dict[str, float]:
    total_nll = 0.0
    total_tokens = 0
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        arr = mx.array(batch, dtype=mx.int32)
        inputs = arr[:, :-1]
        targets = arr[:, 1:]
        logits = _call_model(model, inputs, num_loops=num_loops).astype(mx.float32)
        loss = nn.losses.cross_entropy(logits, targets, reduction="sum")
        mx.eval(loss)
        total_nll += float(loss.item())
        total_tokens += int(targets.size)
    mean_nll = total_nll / max(1, total_tokens)
    ppl = math.exp(min(mean_nll, 50.0))
    return {"nll": mean_nll, "ppl": ppl, "tokens": total_tokens}


def _choice_token_ids(tokenizer, choice_strs: List[str]) -> List[List[int]]:
    """Return token IDs for each candidate string (without adding BOS)."""
    out = []
    for s in choice_strs:
        ids = tokenizer.encode(s, add_special_tokens=False)
        out.append(ids)
    return out


def eval_single_token_mc(
    model,
    tokenizer,
    items: List[Dict[str, Any]],
    choice_strs: List[str],
    num_loops: Optional[int] = None,
    group_key: Optional[str] = None,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """
    Batched right-padded causal multiple-choice evaluation.
    Because causal attention is strictly left-to-right, right-padding tokens never affect
    logits at each sequence's true last position (true_len - 1), yielding exact results 5-8x faster.
    """
    choice_id_lists = _choice_token_ids(tokenizer, choice_strs)
    all_single = all(len(c) == 1 for c in choice_id_lists)
    pad_id = tokenizer.eos_token_id or 0

    correct = 0
    total = 0
    by_group: Dict[str, List[int]] = {}

    if all_single:
        c_ids = mx.array([c[0] for c in choice_id_lists], dtype=mx.int32)
        # Sort by prompt length to minimize padding waste
        indexed = sorted(enumerate(items), key=lambda t: len(t[1]["prompt_ids"]))
        for start in range(0, len(indexed), batch_size):
            batch_pairs = indexed[start : start + batch_size]
            seqs = [ex["prompt_ids"] for _, ex in batch_pairs]
            lens = [len(s) for s in seqs]
            max_l = max(lens)
            padded = [s + [pad_id] * (max_l - len(s)) for s in seqs]
            x = mx.array(padded, dtype=mx.int32)
            logits = _call_model(model, x, num_loops=num_loops).astype(mx.float32)
            b_idx = mx.arange(len(batch_pairs), dtype=mx.int32)
            pos_idx = mx.array([l - 1 for l in lens], dtype=mx.int32)
            last_logits = logits[b_idx, pos_idx, :]  # [B, V]
            scores = last_logits[:, c_ids]           # [B, C]
            preds = mx.argmax(scores, axis=-1)
            mx.eval(preds)
            pred_list = preds.tolist()
            for (_, ex), pred in zip(batch_pairs, pred_list):
                hit = int(pred == ex["label"])
                correct += hit
                total += 1
                if group_key:
                    by_group.setdefault(ex[group_key], []).append(hit)
    else:
        # Batched multi-token choice scoring (all choices of a question in one forward pass)
        for ex in items:
            p_ids = ex["prompt_ids"]
            p_len = len(p_ids)
            c_seqs = [p_ids + c_ids for c_ids in choice_id_lists]
            max_l = max(len(s) for s in c_seqs)
            padded = [s + [pad_id] * (max_l - len(s)) for s in c_seqs]
            x = mx.array([s[:-1] for s in padded], dtype=mx.int32)
            logits = _call_model(model, x, num_loops=num_loops)[:, p_len - 1 :, :].astype(mx.float32)
            log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            mx.eval(log_probs)
            lp_np = np.array(log_probs)
            scores = []
            for idx, c_ids in enumerate(choice_id_lists):
                tok_scores = [lp_np[idx, t, tid] for t, tid in enumerate(c_ids)]
                scores.append(float(np.mean(tok_scores)))
            pred = int(np.argmax(scores))
            hit = int(pred == ex["label"])
            correct += hit
            total += 1
            if group_key:
                by_group.setdefault(ex[group_key], []).append(hit)

    res: Dict[str, Any] = {
        "acc": correct / max(1, total),
        "correct": correct,
        "total": total,
    }
    if group_key:
        res["by_group"] = {k: float(np.mean(v)) for k, v in by_group.items()}
    return res


def eval_continuation_mc(
    model,
    tokenizer,
    items: List[Dict[str, Any]],
    num_loops: Optional[int] = None,
) -> Dict[str, Any]:
    """Length-normalized continuation log-likelihood scoring for COPA / HellaSwag / ARC."""
    correct = 0
    total = 0
    for ex in items:
        p_ids = tokenizer.encode(ex["prompt"])
        p_len = len(p_ids)
        # Score each choice (batched with right-padding for speed)
        c_seqs = []
        c_lens = []
        for ch in ex["choices"]:
            c_ids = tokenizer.encode(ch, add_special_tokens=False)
            if len(c_ids) == 0:
                c_ids = [tokenizer.eos_token_id or 0]
            c_seqs.append(p_ids + c_ids)
            c_lens.append(len(c_ids))

        # Run choices one by one if lengths vary widely or batch them tightly
        max_len = max(len(s) for s in c_seqs)
        pad_id = tokenizer.eos_token_id or 0
        padded = [s + [pad_id] * (max_len - len(s)) for s in c_seqs]
        x = mx.array([s[:-1] for s in padded], dtype=mx.int32)
        logits = _call_model(model, x, num_loops=num_loops).astype(mx.float32)
        # Only compute log_softmax on continuation slice [p_len - 1 :]
        cont_logits = logits[:, p_len - 1 :, :]
        log_probs = cont_logits - mx.logsumexp(cont_logits, axis=-1, keepdims=True)
        mx.eval(log_probs)
        lp_np = np.array(log_probs)

        scores = []
        for idx, (seq, clen) in enumerate(zip(c_seqs, c_lens)):
            c_ids = seq[p_len:]
            tok_scores = [lp_np[idx, t, tid] for t, tid in enumerate(c_ids)]
            # Byte-length normalized log-likelihood (standard acc_norm in lm-eval)
            byte_len = max(1, len(ex["choices"][idx].encode("utf-8")))
            scores.append(float(np.sum(tok_scores)) / byte_len)

        pred = int(np.argmax(scores))
        correct += int(pred == ex["label"])
        total += 1

    return {"acc": correct / max(1, total), "correct": correct, "total": total}


def eval_efficiency(
    model,
    tokenizer,
    num_loops: Optional[int] = None,
    prefill_len: int = 512,
    gen_tokens: int = 64,
) -> Dict[str, Any]:
    """Measure parameter counts, weight memory, prefill tok/s, decode tok/s, and peak GPU memory."""
    flat = mlx.utils.tree_flatten(model.parameters())
    total_params = int(sum(v.size for _, v in flat))
    weight_bytes = int(sum(v.nbytes for _, v in flat))
    embed_params = int(sum(v.size for k, v in flat if "embed_tokens" in k or "lm_head" in k))
    non_embed_params = total_params - embed_params

    # Warmup
    prompt = mx.array([[100] * prefill_len], dtype=mx.int32)
    out = _call_model(model, prompt, num_loops=num_loops)
    mx.eval(out)

    # Prefill timing (3 runs)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    for _ in range(3):
        out = _call_model(model, prompt, num_loops=num_loops)
        mx.eval(out)
    prefill_sec = (time.perf_counter() - t0) / 3.0
    prefill_tps = prefill_len / prefill_sec

    # Autoregressive decode with KV cache
    short_prompt = mx.array([tokenizer.encode("대한민국의 수도는 서울이며,")], dtype=mx.int32)
    cache = model.make_cache(num_loops=num_loops) if hasattr(model, "loop_cfg") else model.make_cache()
    logits = _call_model(model, short_prompt, num_loops=num_loops, cache=cache)
    next_tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
    mx.eval(next_tok)

    t1 = time.perf_counter()
    for _ in range(gen_tokens):
        logits = _call_model(model, next_tok, num_loops=num_loops, cache=cache)
        next_tok = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
        mx.eval(next_tok)
    decode_sec = time.perf_counter() - t1
    decode_tps = gen_tokens / decode_sec
    peak_mem_mb = mx.get_peak_memory() / (1024 ** 2)

    return {
        "total_params": total_params,
        "non_embed_params": non_embed_params,
        "weight_mb": weight_bytes / (1024 ** 2),
        "prefill_tok_s": prefill_tps,
        "decode_tok_s": decode_tps,
        "peak_gpu_mb": peak_mem_mb,
    }


def run_full_benchmark(
    model,
    tokenizer,
    data_cache: BenchmarkDataCache,
    label: str,
    num_loops: Optional[int] = None,
    fast_mode: bool = False,
) -> Dict[str, Any]:
    """Run the complete 6-benchmark + efficiency suite and return a structured result dict."""
    t_start = time.time()
    print(f"\n==================== BENCHMARK: {label} ====================")

    ppl_chunks = 32 if fast_mode else 64
    kmmlu_n = 30 if fast_mode else 80        # 300 vs 800 questions across 10 subjects
    kobest_n = 100 if fast_mode else 250     # 500 vs 1,250 questions across 5 tasks
    haerae_n = 50 if fast_mode else 100      # 300 vs 600 questions across 6 subsets
    arc_n = 150 if fast_mode else 400        # 150 vs 400 questions

    ko_ppl = eval_perplexity(model, data_cache.get_ko_ppl_chunks(512, ppl_chunks), batch_size=4, num_loops=num_loops)
    print(f"  [1/6] Ko-Wiki PPL : {ko_ppl['ppl']:.3f} (NLL={ko_ppl['nll']:.4f})")

    en_ppl = eval_perplexity(model, data_cache.get_en_ppl_chunks(512, ppl_chunks), batch_size=4, num_loops=num_loops)
    print(f"  [2/6] WikiText2 PPL: {en_ppl['ppl']:.3f} (NLL={en_ppl['nll']:.4f})")

    kmmlu = eval_single_token_mc(
        model, tokenizer, data_cache.get_kmmlu(kmmlu_n, n_shots=5),
        choice_strs=[" A", " B", " C", " D"],
        num_loops=num_loops, group_key="subject",
    )
    print(f"  [3/6] KMMLU (5-sh) : {kmmlu['acc']*100:.2f}% ({kmmlu['correct']}/{kmmlu['total']})")

    kb_data = data_cache.get_kobest(kobest_n)
    kb_res = {}
    kb_res["boolq"] = eval_single_token_mc(model, tokenizer, kb_data["boolq"], [" 아니오", " 예"], num_loops=num_loops)
    kb_res["copa"] = eval_continuation_mc(model, tokenizer, kb_data["copa"], num_loops=num_loops)
    kb_res["hellaswag"] = eval_continuation_mc(model, tokenizer, kb_data["hellaswag"], num_loops=num_loops)
    kb_res["sentineg"] = eval_single_token_mc(model, tokenizer, kb_data["sentineg"], [" 부정", " 긍정"], num_loops=num_loops)
    kb_res["wic"] = eval_single_token_mc(model, tokenizer, kb_data["wic"], [" 아니오", " 예"], num_loops=num_loops)
    kb_avg = float(np.mean([v["acc"] for v in kb_res.values()]))
    print(
        f"  [4/6] KoBEST Avg   : {kb_avg*100:.2f}% "
        f"(BoolQ={kb_res['boolq']['acc']*100:.1f}, COPA={kb_res['copa']['acc']*100:.1f}, "
        f"HS={kb_res['hellaswag']['acc']*100:.1f}, SN={kb_res['sentineg']['acc']*100:.1f}, WiC={kb_res['wic']['acc']*100:.1f})"
    )

    haerae = eval_single_token_mc(
        model, tokenizer, data_cache.get_haerae(haerae_n),
        choice_strs=["A", "B", "C", "D", "E"],
        num_loops=num_loops, group_key="subset",
    )
    # Also check bare letter choice formatting for HAE-RAE if needed
    print(f"  [5/6] HAE-RAE 1.1  : {haerae['acc']*100:.2f}% ({haerae['correct']}/{haerae['total']})")

    arc = eval_continuation_mc(model, tokenizer, data_cache.get_arc_easy(arc_n), num_loops=num_loops)
    print(f"  [6/6] ARC-Easy     : {arc['acc']*100:.2f}% ({arc['correct']}/{arc['total']})")

    eff = eval_efficiency(model, tokenizer, num_loops=num_loops)
    print(
        f"  [Eff] Params={eff['total_params']/1e6:.2f}M (non-emb={eff['non_embed_params']/1e6:.2f}M), "
        f"Weight={eff['weight_mb']:.1f}MB, Prefill={eff['prefill_tok_s']:.0f} tok/s, Decode={eff['decode_tok_s']:.1f} tok/s"
    )

    avg_acc = float(np.mean([kmmlu["acc"], kb_avg, haerae["acc"], arc["acc"]]))
    print(f"  ==> 4-Benchmark Mean Accuracy: {avg_acc*100:.2f}% | Elapsed: {time.time()-t_start:.1f}s")

    return {
        "label": label,
        "num_loops": num_loops,
        "ko_ppl": ko_ppl,
        "en_ppl": en_ppl,
        "kmmlu": kmmlu,
        "kobest": {"avg": kb_avg, "tasks": kb_res},
        "haerae": haerae,
        "arc_easy": arc,
        "mean_acc": avg_acc,
        "efficiency": eff,
        "elapsed_sec": time.time() - t_start,
    }


def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_tokens: int = 96,
    num_loops: Optional[int] = None,
) -> str:
    """Greedy deterministic generation for qualitative side-by-side comparison."""
    ids = tokenizer.encode(prompt)
    x = mx.array([ids], dtype=mx.int32)
    cache = model.make_cache(num_loops=num_loops) if hasattr(model, "loop_cfg") else model.make_cache()
    logits = _call_model(model, x, num_loops=num_loops, cache=cache)
    next_tok = int(mx.argmax(logits[0, -1, :]).item())
    gen = []
    eos_ids = {tokenizer.eos_token_id}
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        for special in ("<|endofturn|>", "<|stop|>", "<|endoftext|>"):
            tid = tokenizer.convert_tokens_to_ids(special)
            if isinstance(tid, int) and tid >= 0:
                eos_ids.add(tid)
    for _ in range(max_tokens):
        if next_tok in eos_ids:
            break
        gen.append(next_tok)
        logits = _call_model(model, mx.array([[next_tok]], dtype=mx.int32), num_loops=num_loops, cache=cache)
        next_tok = int(mx.argmax(logits[0, -1, :]).item())
    return tokenizer.decode(gen, skip_special_tokens=True)
