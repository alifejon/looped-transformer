"""
Comprehensive 6-Arm Causal Evaluation Suite for Qwen3-8B Open-Channel Looped Models.

Evaluates ALL 6 causal arms on identical weights:
  1. stock_T1             : Frozen stock Qwen3-8B-MLX-4bit (T=1, 0 adapters)
  2. control_T1_same_lora : Same Core+Coda LoRA weights active on Pass 0, NO looping (T=1)
  3. anchor_only_T2       : T=2 forward compute, but recurrent state carry zeroed (mode="anchor_only")
  4. loop_T2              : Open-Channel Looped T=2
  5. loop_T3              : Open-Channel Looped T=3
  6. loop_T3_cd025        : Open-Channel Looped T=3 + LoopCD-Hidden (omega=0.25, ref="prev")

Computes exact two-sided McNemar p-values vs:
  - stock_T1
  - control_T1_same_lora (isolates pure looping from LoRA capacity!)
  - anchor_only_T2       (isolates cross-pass state carry from static extra depth!)

Suites:
  - humaneval : 164 sandboxed Python unit-test problems (evalplus/humanevalplus)
  - math      : Unseen MATH-500 + Korean HRM8K-KSM (at 4,096 uncapped OR custom cap) + ARC-C 400Q + Ko/En PPL
  - ood       : Fast OOD safety check (ARC-Challenge 400Q + Ko-PPL + En-PPL)
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List
import numpy as np
import mlx.core as mx
from datasets import load_dataset
from mlx_lm import load as mlx_load

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from open_channel_loop import OpenChannelLoopedModel
from exp9_qwen3_open_channel import (
    MODEL_ID,
    format_qwen3_prompt_ids,
    get_qwen3_stop_ids,
    extract_boxed_answer,
    math_answers_equal,
)
from exp9c_qwen3_v2_guarded import eval_humaneval_plus
from benchmarks import BenchmarkDataCache, eval_perplexity
from eval_causal import (
    ArmWrapper,
    eval_continuation_mc_vec,
    load_arc_challenge_test,
    generate_greedy_cached,
    mcnemar_exact_p,
)

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def build_arms(model: OpenChannelLoopedModel, include_cd: bool = True, selected: str = "all"):
    arms = [("stock_T1", ArmWrapper(model, num_loops=1, mode="stock"))]
    if model.cfg.use_lora:
        arms.append(("control_T1_same_lora", ArmWrapper(model, num_loops=1, mode="control_t1")))
        arms.append(("anchor_only_T2", ArmWrapper(model, num_loops=2, mode="anchor_only")))
    arms.extend([
        ("loop_T2", ArmWrapper(model, num_loops=2, mode="loop", loopcd_omega=0.0)),
        ("loop_T3", ArmWrapper(model, num_loops=3, mode="loop", loopcd_omega=0.0)),
    ])
    if include_cd:
        arms.append(("loop_T3_cd025", ArmWrapper(model, num_loops=3, mode="loop", loopcd_omega=0.25, loopcd_ref="prev")))
    if selected != "all":
        keep = set(selected.split(","))
        arms = [(n, a) for n, a in arms if n in keep]
    return arms


def compute_pairwise_mcnemar(vecs: Dict[str, List[int]]) -> Dict[str, Any]:
    out = {}
    baselines = [b for b in ("stock_T1", "control_T1_same_lora", "anchor_only_T2") if b in vecs]
    for arm_name, v in vecs.items():
        if arm_name == "stock_T1":
            continue
        out[arm_name] = {}
        for b in baselines:
            if b != arm_name:
                out[arm_name][f"vs_{b}"] = mcnemar_exact_p(vecs[b], v)
    return out


def run_ood_suite(model, tok, arms, tag: str, n_arc_c: int = 400):
    print(f"\n================ OOD SUITE ({tag}): ARC-C({n_arc_c}) + Ko/En PPL ================", flush=True)
    out_p = os.path.join(RESULTS_DIR, f"causal_ood_{tag}.json")
    arc_c = load_arc_challenge_test(n_arc_c)
    dc = BenchmarkDataCache(tok, fast_mode=False)
    ko_chunks = dc.get_ko_ppl_chunks(512, 32)
    en_chunks = dc.get_en_ppl_chunks(512, 32)

    if os.path.exists(out_p):
        with open(out_p, "r", encoding="utf-8") as f:
            res = json.load(f)
        print(f"Resuming OOD from {out_p} (already done: {list(res.get('arms', {}).keys())})", flush=True)
    else:
        res = {"tag": tag, "gates": model.gate_diagnostics(T=3), "use_lora": model.cfg.use_lora, "arms": {}}

    ac_vecs = {k: v["arc_c"]["vec"] for k, v in res["arms"].items() if "vec" in v.get("arc_c", {})}
    for name, arm in arms:
        if name in res["arms"] and "vec" in res["arms"][name].get("arc_c", {}):
            print(f"  [SKIP cached {name}]", flush=True)
            continue
        t0 = time.time()
        r_ac = eval_continuation_mc_vec(arm, tok, arc_c)
        r_kp = eval_perplexity(arm, ko_chunks, batch_size=2)
        r_ep = eval_perplexity(arm, en_chunks, batch_size=2)
        ac_vecs[name] = r_ac["vec"]
        res["arms"][name] = {
            "arc_c": r_ac,
            "ko_ppl": r_kp,
            "en_ppl": r_ep,
            "elapsed_sec": time.time() - t0,
        }
        print(
            f"  [{name:20s}] ARC-C({n_arc_c})={r_ac['acc']*100:.2f}% ({r_ac['correct']}/{n_arc_c}) | "
            f"KoPPL={r_kp['ppl']:.2f} | EnPPL={r_ep['ppl']:.2f} | {time.time()-t0:.0f}s",
            flush=True,
        )
        res["mcnemar_arc_c"] = compute_pairwise_mcnemar(ac_vecs)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    res["mcnemar_arc_c"] = compute_pairwise_mcnemar(ac_vecs)
    for arm_name, mp in res["mcnemar_arc_c"].items():
        s = " | ".join(f"{k}: {m['delta_pp']:+.2f}pp (+{m['wins']}/-{m['losses']}, p={m['p_value']:.4g})" for k, m in mp.items())
        print(f"    McNemar ARC-C [{arm_name}]: {s}", flush=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved -> {out_p}", flush=True)
    return res


def run_humaneval_suite(model, tok, arms, tag: str, n_problems: int = 164, enable_thinking: bool = False, max_tok: int = 768):
    print(f"\n================ HUMANEVAL+ SUITE ({tag}): n={n_problems} think={enable_thinking} max_tok={max_tok} ================", flush=True)
    out_p = os.path.join(RESULTS_DIR, f"causal_humaneval_{tag}.json")
    if os.path.exists(out_p):
        with open(out_p, "r", encoding="utf-8") as f:
            res = json.load(f)
        print(f"Resuming HumanEval+ from {out_p} (already done: {list(res.get('arms', {}).keys())})", flush=True)
    else:
        res = {
            "tag": tag, "n_problems": n_problems, "enable_thinking": enable_thinking,
            "max_tok": max_tok, "gates": model.gate_diagnostics(T=3), "use_lora": model.cfg.use_lora,
            "arms": {},
        }
    vecs = {k: v["vec"] for k, v in res["arms"].items() if "vec" in v}
    for name, arm in arms:
        if name in res["arms"] and "vec" in res["arms"][name]:
            print(f"  [SKIP cached {name}]", flush=True)
            continue
        t0 = time.time()
        r = eval_humaneval_plus(arm, tok, n_problems=n_problems, enable_thinking=enable_thinking, max_new_tokens=max_tok)
        vecs[name] = r["vec"]
        res["arms"][name] = {k: v for k, v in r.items() if k != "vec"}
        res["arms"][name]["vec"] = r["vec"]
        res["arms"][name]["elapsed_sec"] = time.time() - t0
        print(
            f"  [{name:20s}] HumanEval+({n_problems})={r['acc']*100:.2f}% ({r['correct']}/{n_problems}) | "
            f"mean_tok={r['mean_tok']:.0f} med_tok={r['med_tok']:.0f} | wall={r['mean_wall_s']:.2f}s/q ({r['tok_s']:.1f} tok/s)",
            flush=True,
        )
        res["mcnemar"] = compute_pairwise_mcnemar(vecs)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    res["mcnemar"] = compute_pairwise_mcnemar(vecs)
    for arm_name, mp in res["mcnemar"].items():
        s = " | ".join(f"{k}: {m['delta_pp']:+.2f}pp (+{m['wins']}/-{m['losses']}, p={m['p_value']:.4g})" for k, m in mp.items())
        print(f"    McNemar HumanEval+ [{arm_name}]: {s}", flush=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved -> {out_p}", flush=True)
    return res


def run_math_suite(model, tok, arms, tag: str, n_m5: int = 50, n_ksm: int = 50, enable_thinking: bool = True, max_tok: int = 4096, seed: int = 2026):
    print(
        f"\n================ MATH SUITE ({tag}): MATH500({n_m5}) + HRM8K-KSM({n_ksm}) "
        f"think={enable_thinking} max_tok={max_tok} ================",
        flush=True,
    )
    stop_ids = get_qwen3_stop_ids(tok)
    ds_m5 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    ds_ksm = load_dataset("HAERAE-HUB/HRM8K", "KSM", split="test")
    rng = np.random.default_rng(seed)
    m5_items = [(ds_m5[int(i)]["problem"], str(ds_m5[int(i)]["answer"]), False) for i in rng.permutation(len(ds_m5))[:n_m5]]
    ksm_items = [(str(ds_ksm[int(i)]["question"]), str(ds_ksm[int(i)]["answer"]), True) for i in rng.permutation(len(ds_ksm))[:n_ksm]]

    def eval_set(arm, items, label):
        vec, lens, times, closed_think = [], [], [], 0
        t_all = time.time()
        for idx, (q, gold, is_ko) in enumerate(items):
            msg = (
                f"다음 수학 문제를 단계별로 풀이하고, 최종 답을 반드시 `\\boxed{{답}}` 형식으로 적어주세요.\n\n{q}"
                if is_ko
                else f"Solve the math problem step by step and put your final answer inside `\\boxed{{...}}`.\n\n{q}"
            )
            p_ids = format_qwen3_prompt_ids(tok, msg, enable_thinking=enable_thinking)
            gen, dt = generate_greedy_cached(arm, tok, p_ids, max_new_tokens=max_tok, stop_token_ids=stop_ids)
            txt = tok.decode(gen, skip_special_tokens=True)
            if "</think>" in txt or 151668 in gen:
                closed_think += 1
            pred = extract_boxed_answer(txt)
            vec.append(1 if math_answers_equal(pred, gold) else 0)
            lens.append(len(gen))
            times.append(dt)
            if (idx + 1) % 25 == 0 or (idx + 1) == len(items):
                print(
                    f"      [{label} {idx+1:>3d}/{len(items)}] acc={sum(vec)/len(vec)*100:.1f}% ({sum(vec)}/{len(vec)}) "
                    f"mean_tok={np.mean(lens):.0f} cap={sum(1 for l in lens if l >= max_tok)} "
                    f"think_closed={closed_think}/{len(vec)} {(time.time()-t_all)/60:.1f}m",
                    flush=True,
                )
        return {
            "acc": sum(vec) / max(1, len(vec)), "correct": sum(vec), "total": len(vec),
            "mean_tokens": float(np.mean(lens)), "median_tokens": float(np.median(lens)),
            "mean_wall_sec": float(np.mean(times)), "total_wall_sec": float(sum(times)),
            "decode_tok_s": float(sum(lens) / max(1e-6, sum(times))),
            "cap_hits": sum(1 for l in lens if l >= max_tok),
            "think_closed": closed_think,
            "vec": vec,
        }

    out_p = os.path.join(RESULTS_DIR, f"causal_math_{tag}.json")
    if os.path.exists(out_p):
        with open(out_p, "r", encoding="utf-8") as f:
            res = json.load(f)
        print(f"Resuming Math from {out_p} (already done: {list(res.get('arms', {}).keys())})", flush=True)
    else:
        res = {
            "tag": tag, "n_m5": n_m5, "n_ksm": n_ksm, "enable_thinking": enable_thinking,
            "max_tok": max_tok, "gates": model.gate_diagnostics(T=3), "use_lora": model.cfg.use_lora,
            "arms": {},
        }
    m5_vecs, ksm_vecs, all_vecs = {}, {}, {}
    for k, v in res["arms"].items():
        if v.get("math500"):
            m5_vecs[k] = v["math500"]["vec"]
        if v.get("hrm8k_ksm"):
            ksm_vecs[k] = v["hrm8k_ksm"]["vec"]
        all_vecs[k] = (v["math500"]["vec"] if v.get("math500") else []) + (v["hrm8k_ksm"]["vec"] if v.get("hrm8k_ksm") else [])

    for name, arm in arms:
        if name in res["arms"]:
            print(f"  [SKIP cached {name}]", flush=True)
            continue
        t0 = time.time()
        r_m5 = eval_set(arm, m5_items, f"{name}:M5") if n_m5 > 0 else None
        r_ksm = eval_set(arm, ksm_items, f"{name}:KSM") if n_ksm > 0 else None
        v_all = (r_m5["vec"] if r_m5 else []) + (r_ksm["vec"] if r_ksm else [])
        if r_m5:
            m5_vecs[name] = r_m5["vec"]
        if r_ksm:
            ksm_vecs[name] = r_ksm["vec"]
        all_vecs[name] = v_all
        acc_all = sum(v_all) / max(1, len(v_all))
        res["arms"][name] = {
            "math500": r_m5, "hrm8k_ksm": r_ksm,
            "all_acc": acc_all, "all_correct": sum(v_all), "all_total": len(v_all),
            "elapsed_sec": time.time() - t0,
        }
        m5_s = f"M5={r_m5['acc']*100:.1f}%({r_m5['mean_tokens']:.0f}t,cap={r_m5['cap_hits']})" if r_m5 else ""
        ksm_s = f"KSM={r_ksm['acc']*100:.1f}%({r_ksm['mean_tokens']:.0f}t,cap={r_ksm['cap_hits']})" if r_ksm else ""
        print(f"  >>> [{name:20s}] ALL={acc_all*100:.2f}% ({sum(v_all)}/{len(v_all)}) | {m5_s} | {ksm_s} | {(time.time()-t0)/60:.1f}m", flush=True)
        res["mcnemar"] = {
            "all": compute_pairwise_mcnemar(all_vecs),
            "math500": compute_pairwise_mcnemar(m5_vecs) if n_m5 > 0 else {},
            "hrm8k_ksm": compute_pairwise_mcnemar(ksm_vecs) if n_ksm > 0 else {},
        }
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)

    res["mcnemar"] = {
        "all": compute_pairwise_mcnemar(all_vecs),
        "math500": compute_pairwise_mcnemar(m5_vecs) if n_m5 > 0 else {},
        "hrm8k_ksm": compute_pairwise_mcnemar(ksm_vecs) if n_ksm > 0 else {},
    }
    for arm_name, mp in res["mcnemar"]["all"].items():
        s = " | ".join(f"{k}: {m['delta_pp']:+.2f}pp (+{m['wins']}/-{m['losses']}, p={m['p_value']:.4g})" for k, m in mp.items())
        print(f"    McNemar ALL_MATH [{arm_name}]: {s}", flush=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved -> {out_p}", flush=True)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--suite", type=str, required=True, choices=["ood", "humaneval", "math"])
    p.add_argument("--arms", type=str, default="all")
    p.add_argument("--n_he", type=int, default=164)
    p.add_argument("--n_m5", type=int, default=50)
    p.add_argument("--n_ksm", type=int, default=50)
    p.add_argument("--n_arc_c", type=int, default=400)
    p.add_argument("--max_tok", type=int, default=4096)
    p.add_argument("--think", action="store_true")
    p.add_argument("--no_cd", action="store_true")
    args = p.parse_args()

    print(f"Loading {MODEL_ID} + adapter {args.ckpt}...", flush=True)
    base_model, tok = mlx_load(MODEL_ID)
    model = OpenChannelLoopedModel.load_adapter(base_model, args.ckpt)
    arms = build_arms(model, include_cd=not args.no_cd, selected=args.arms)
    print(f"Active arms ({len(arms)}): {[a[0] for a in arms]} | gates={model.gate_diagnostics(T=3)}", flush=True)

    if args.suite == "ood":
        run_ood_suite(model, tok, arms, tag=args.tag, n_arc_c=args.n_arc_c)
    elif args.suite == "humaneval":
        run_humaneval_suite(model, tok, arms, tag=args.tag, n_problems=args.n_he, enable_thinking=args.think, max_tok=args.max_tok)
    elif args.suite == "math":
        run_math_suite(model, tok, arms, tag=args.tag, n_m5=args.n_m5, n_ksm=args.n_ksm, enable_thinking=args.think, max_tok=args.max_tok)


if __name__ == "__main__":
    main()
