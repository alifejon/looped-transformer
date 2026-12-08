"""
Comprehensive Uncapped Causal Evaluation for Experiment 11 (Qwen3-8B 2-bit gs=32 Open-Channel Rescue).

Compares ALL models & causal arms on identical 2-bit weights & identical test suites with exact two-sided McNemar tests:
  - teacher_4bit          : Frozen 4-bit Teacher upper bound (~4.6 GB)
  - stock_2bit_T1         : Frozen 2-bit Student (gs=32, ~2.7 GB, 0 extra params)
  - ctrl1_qlora_12M_T1    : Strict Equal-Param 1-Pass QLoRA Control (rank=10 on L18..L33 = 12.12M params, NO looping!)
  - phA_0lora_loop_T2     : Phase A Open-Channel Looped (0-LoRA, 11.01M params = 22 MB!), T=2
  - phA_0lora_loop_T3     : Phase A Open-Channel Looped (0-LoRA, 11.01M params = 22 MB!), T=3
  - phA_0lora_loop_T4     : Phase A Open-Channel Looped (0-LoRA, 11.01M params = 22 MB!), T=4 (extrapolation!)
  - phB_ctrl1_same_lora   : Phase B Same-Weights 1-Pass Same-LoRA Control (T=1, NO looping)
  - phB_anchor_only_T2    : Phase B Same-Weights Anchor-Only Control (T=2, state carry zeroed)
  - phB_loop_T2           : Phase B Joint Open-Channel Looped, T=2
  - phB_loop_T3           : Phase B Joint Open-Channel Looped, T=3
  - phB_loop_T3_cd025     : Phase B Joint Open-Channel Looped, T=3 + LoopCD (omega=0.25)

Suites (all checkpoint/resume per-arm so zero work is ever lost!):
  1. ood       : ARC-Challenge (400Q test) + Ko-PPL (512x32) + En-PPL (512x32)
  2. humaneval : HumanEval+ (164Q sandboxed Python unit tests, max_tok=768)
  3. gsm8k     : Bilingual GSM8K (100 En + 100 Ko HRM8K-GSM8K = 200Q, max_tok=768)
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple
import numpy as np
import mlx.core as mx
from datasets import load_dataset
from mlx_lm import load as mlx_load
from mlx_lm.models.cache import make_prompt_cache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from open_channel_loop import OpenChannelLoopedModel
from exp11_qwen3_2bit_loop_rescue import (
    CKPT_2BIT_PHA,
    CKPT_2BIT_PHB,
    CKPT_2BIT_CTRL1,
    EqualParam1PassLoRAModel,
    requantize_qwen3_blocks,
)
from exp11b_stacked_qlora_loop import (
    CKPT_STACKED_LOOP,
    CKPT_CTRL1_24M,
    patch_student_with_frozen_qlora,
)
from exp12_coadapted_recurrent_qlora import (
    CKPT_COADAPT_22M,
    CoAdaptedRecurrentQLoRAModel,
)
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


class BaseTeacherWrapper:
    def __init__(self, m):
        self.m = m

    def __call__(self, x, cache=None):
        return self.m(x, cache=cache)

    def make_cache(self):
        return make_prompt_cache(self.m)


def build_all_arms(teacher_4bit, student_2bit, selected: str = "all") -> List[Tuple[str, Any]]:
    arms: List[Tuple[str, Any]] = []
    arms.append(("teacher_4bit", BaseTeacherWrapper(teacher_4bit)))
    arms.append(("stock_2bit_T1", BaseTeacherWrapper(student_2bit)))

    if os.path.exists(os.path.join(CKPT_2BIT_CTRL1, "adapter.safetensors")):
        ctrl1 = EqualParam1PassLoRAModel.load_adapter(student_2bit, CKPT_2BIT_CTRL1)
        arms.append(("ctrl1_qlora_12M_T1", ctrl1))

    if os.path.exists(os.path.join(CKPT_CTRL1_24M, "adapter.safetensors")):
        ctrl24 = EqualParam1PassLoRAModel.load_adapter(student_2bit, CKPT_CTRL1_24M)
        arms.append(("ctrl1_qlora_24M_T1", ctrl24))

    if os.path.exists(os.path.join(CKPT_2BIT_PHA, "adapter.safetensors")):
        mA = OpenChannelLoopedModel.load_adapter(student_2bit, CKPT_2BIT_PHA)
        arms.append(("phA_0lora_loop_T2", ArmWrapper(mA, num_loops=2, mode="loop")))
        arms.append(("phA_0lora_loop_T3", ArmWrapper(mA, num_loops=3, mode="loop")))
        arms.append(("phA_0lora_loop_T4", ArmWrapper(mA, num_loops=4, mode="loop")))

    if os.path.exists(os.path.join(CKPT_2BIT_PHB, "adapter.safetensors")):
        mB = OpenChannelLoopedModel.load_adapter(student_2bit, CKPT_2BIT_PHB)
        arms.append(("phB_ctrl1_same_lora", ArmWrapper(mB, num_loops=1, mode="control_t1")))
        arms.append(("phB_anchor_only_T2", ArmWrapper(mB, num_loops=2, mode="anchor_only")))
        arms.append(("phB_loop_T2", ArmWrapper(mB, num_loops=2, mode="loop")))
        arms.append(("phB_loop_T3", ArmWrapper(mB, num_loops=3, mode="loop")))
        arms.append(("phB_loop_T3_cd025", ArmWrapper(mB, num_loops=3, mode="loop", loopcd_omega=0.25, loopcd_ref="prev")))

    if os.path.exists(os.path.join(CKPT_STACKED_LOOP, "adapter.safetensors")):
        # Load a separate 2-bit base patched with frozen 1-Pass QLoRA so original student_2bit stays untouched
        stacked_base, _ = mlx_load(MODEL_ID)
        requantize_qwen3_blocks(stacked_base, bits=2, group_size=32)
        patch_student_with_frozen_qlora(stacked_base, CKPT_2BIT_CTRL1)
        mS = OpenChannelLoopedModel.load_adapter(stacked_base, CKPT_STACKED_LOOP)
        arms.append(("stacked_anchor_T2", ArmWrapper(mS, num_loops=2, mode="anchor_only")))
        arms.append(("stacked_loop_T2", ArmWrapper(mS, num_loops=2, mode="loop")))
        arms.append(("stacked_loop_T3", ArmWrapper(mS, num_loops=3, mode="loop")))
        arms.append(("stacked_loop_T4", ArmWrapper(mS, num_loops=4, mode="loop")))
        arms.append(("stacked_loop_T3_cd025", ArmWrapper(mS, num_loops=3, mode="loop", loopcd_omega=0.25, loopcd_ref="prev")))

    if os.path.exists(os.path.join(CKPT_COADAPT_22M, "adapter.safetensors")):
        mC = CoAdaptedRecurrentQLoRAModel.load_adapter(student_2bit, CKPT_COADAPT_22M)
        arms.append(("coadapt_t1", ArmWrapper(mC, num_loops=1, mode="t1")))
        arms.append(("coadapt_anchor_T2", ArmWrapper(mC, num_loops=2, mode="anchor_only")))
        arms.append(("coadapt_loop_T2", ArmWrapper(mC, num_loops=2, mode="loop")))
        arms.append(("coadapt_loop_T3", ArmWrapper(mC, num_loops=3, mode="loop")))
        arms.append(("coadapt_loop_T4", ArmWrapper(mC, num_loops=4, mode="loop")))
        arms.append(("coadapt_loop_T3_cd025", ArmWrapper(mC, num_loops=3, mode="loop", loopcd_omega=0.25, loopcd_ref="prev")))

    if selected != "all":
        keep = set(selected.split(","))
        arms = [(n, a) for n, a in arms if n in keep]
    return arms


def pairwise_mcnemar(vecs: Dict[str, List[int]]) -> Dict[str, Any]:
    refs = [r for r in ("stock_2bit_T1", "ctrl1_qlora_12M_T1", "ctrl1_qlora_24M_T1", "coadapt_t1", "coadapt_anchor_T2", "stacked_anchor_T2") if r in vecs]
    out = {}
    for name, v in vecs.items():
        if name in ("teacher_4bit", "stock_2bit_T1"):
            continue
        out[name] = {}
        for r in refs:
            if r != name:
                out[name][f"vs_{r}"] = mcnemar_exact_p(vecs[r], v)
    return out


def eval_ood(arms, tok, tag: str, n_arc_c: int = 400):
    out_p = os.path.join(RESULTS_DIR, f"exp11_ood_{tag}.json")
    res = json.load(open(out_p)) if os.path.exists(out_p) else {"tag": tag, "n_arc_c": n_arc_c, "arms": {}}
    arc_c = load_arc_challenge_test(n_arc_c)
    dc = BenchmarkDataCache(tok, fast_mode=False)
    ko_ch = dc.get_ko_ppl_chunks(512, 32)
    en_ch = dc.get_en_ppl_chunks(512, 32)

    print(f"\n================ EXP11 OOD SUITE ({tag}): ARC-C({n_arc_c}) + Ko/En PPL ================", flush=True)
    vecs = {k: v["arc_c"]["vec"] for k, v in res["arms"].items() if "vec" in v.get("arc_c", {})}
    for name, arm in arms:
        if name in res["arms"] and "vec" in res["arms"][name].get("arc_c", {}):
            print(f"  [SKIP cached {name}]", flush=True)
            continue
        t0 = time.time()
        r_ac = eval_continuation_mc_vec(arm, tok, arc_c)
        r_kp = eval_perplexity(arm, ko_ch, batch_size=2)
        r_ep = eval_perplexity(arm, en_ch, batch_size=2)
        vecs[name] = r_ac["vec"]
        res["arms"][name] = {"arc_c": r_ac, "ko_ppl": r_kp, "en_ppl": r_ep, "elapsed_sec": time.time() - t0}
        res["mcnemar_arc_c"] = pairwise_mcnemar(vecs)
        json.dump(res, open(out_p, "w"), indent=2)
        print(
            f"  [{name:22s}] ARC-C({n_arc_c})={r_ac['acc']*100:5.2f}% ({r_ac['correct']}/{n_arc_c}) | "
            f"KoPPL={r_kp['ppl']:6.2f} | EnPPL={r_ep['ppl']:6.2f} | {time.time()-t0:.0f}s",
            flush=True,
        )
    for k, mp in res.get("mcnemar_arc_c", {}).items():
        s = " | ".join(f"{b}: {m['delta_pp']:+.2f}pp (+{m['wins']}/-{m['losses']}, p={m['p_value']:.3g})" for b, m in mp.items())
        print(f"    McNemar ARC-C [{k:22s}]: {s}", flush=True)
    print(f"Saved -> {out_p}", flush=True)


def eval_he(arms, tok, tag: str, n_he: int = 164, max_tok: int = 768):
    out_p = os.path.join(RESULTS_DIR, f"exp11_humaneval_{tag}.json")
    res = json.load(open(out_p)) if os.path.exists(out_p) else {"tag": tag, "n_he": n_he, "max_tok": max_tok, "arms": {}}
    print(f"\n================ EXP11 HUMANEVAL+ SUITE ({tag}): n={n_he} max_tok={max_tok} ================", flush=True)
    vecs = {k: v["vec"] for k, v in res["arms"].items() if "vec" in v}
    for name, arm in arms:
        if name in res["arms"] and "vec" in res["arms"][name]:
            print(f"  [SKIP cached {name}]", flush=True)
            continue
        t0 = time.time()
        r = eval_humaneval_plus(arm, tok, n_problems=n_he, enable_thinking=False, max_new_tokens=max_tok)
        vecs[name] = r["vec"]
        res["arms"][name] = r
        res["arms"][name]["elapsed_sec"] = time.time() - t0
        res["mcnemar"] = pairwise_mcnemar(vecs)
        json.dump(res, open(out_p, "w"), indent=2)
        print(
            f"  [{name:22s}] HumanEval+({n_he})={r['acc']*100:5.2f}% ({r['correct']}/{n_he}) | "
            f"mean_tok={r['mean_tok']:.0f} wall={r['mean_wall_s']:.2f}s/q ({r['tok_s']:.1f} tok/s)",
            flush=True,
        )
    for k, mp in res.get("mcnemar", {}).items():
        s = " | ".join(f"{b}: {m['delta_pp']:+.2f}pp (+{m['wins']}/-{m['losses']}, p={m['p_value']:.3g})" for b, m in mp.items())
        print(f"    McNemar HE+   [{k:22s}]: {s}", flush=True)
    print(f"Saved -> {out_p}", flush=True)


def eval_gsm8k_bilingual(arms, tok, tag: str, n_en: int = 100, n_ko: int = 100, max_tok: int = 768, seed: int = 2026):
    out_p = os.path.join(RESULTS_DIR, f"exp11_gsm8k_{tag}.json")
    res = json.load(open(out_p)) if os.path.exists(out_p) else {"tag": tag, "n_en": n_en, "n_ko": n_ko, "max_tok": max_tok, "arms": {}}
    print(f"\n================ EXP11 BILINGUAL GSM8K ({tag}): En({n_en}) + Ko({n_ko}) max_tok={max_tok} ================", flush=True)

    stop_ids = get_qwen3_stop_ids(tok)
    ds_en = load_dataset("openai/gsm8k", "main", split="test")
    ds_ko = load_dataset("HAERAE-HUB/HRM8K", "GSM8K", split="test")
    rng = np.random.default_rng(seed)
    en_items = []
    for i in rng.permutation(len(ds_en))[:n_en]:
        r = ds_en[int(i)]
        gold = str(r["answer"]).split("####")[-1].strip()
        en_items.append((str(r["question"]).strip(), gold, False))
    ko_items = []
    for i in rng.permutation(len(ds_ko))[:n_ko]:
        r = ds_ko[int(i)]
        ko_items.append((str(r["question"]).strip(), str(r["answer"]).strip(), True))

    def run_set(arm, items, lbl):
        vec, lens, times = [], [], []
        t_all = time.time()
        for idx, (q, gold, is_ko) in enumerate(items):
            msg = (
                f"다음 수학 문제를 단계별로 풀이하고, 최종 답을 반드시 `\\boxed{{답}}` 형식으로 적어주세요.\n\n{q}"
                if is_ko
                else f"Solve the math problem step by step and put your final answer inside `\\boxed{{...}}`.\n\n{q}"
            )
            p_ids = format_qwen3_prompt_ids(tok, msg, enable_thinking=False)
            gen, dt = generate_greedy_cached(arm, tok, p_ids, max_new_tokens=max_tok, stop_token_ids=stop_ids)
            pred = extract_boxed_answer(tok.decode(gen, skip_special_tokens=True))
            vec.append(1 if math_answers_equal(pred, gold) else 0)
            lens.append(len(gen)); times.append(dt)
            if (idx + 1) % 50 == 0 or (idx + 1) == len(items):
                print(
                    f"      [{lbl} {idx+1:>3d}/{len(items)}] acc={sum(vec)/len(vec)*100:.1f}% ({sum(vec)}/{len(vec)}) "
                    f"mean_tok={np.mean(lens):.0f} cap={sum(1 for l in lens if l >= max_tok)} {(time.time()-t_all)/60:.1f}m",
                    flush=True,
                )
        return {
            "acc": sum(vec) / max(1, len(vec)), "correct": sum(vec), "total": len(vec),
            "mean_tok": float(np.mean(lens)), "mean_wall_s": float(np.mean(times)),
            "tok_s": float(sum(lens) / max(1e-6, sum(times))),
            "cap_hits": sum(1 for l in lens if l >= max_tok), "vec": vec,
        }

    all_vecs = {k: v["en"]["vec"] + v["ko"]["vec"] for k, v in res["arms"].items() if "en" in v and "ko" in v}
    en_vecs = {k: v["en"]["vec"] for k, v in res["arms"].items() if "en" in v}
    ko_vecs = {k: v["ko"]["vec"] for k, v in res["arms"].items() if "ko" in v}

    for name, arm in arms:
        if name in res["arms"]:
            print(f"  [SKIP cached {name}]", flush=True)
            continue
        t0 = time.time()
        r_en = run_set(arm, en_items, f"{name}:En")
        r_ko = run_set(arm, ko_items, f"{name}:Ko")
        v_all = r_en["vec"] + r_ko["vec"]
        all_vecs[name], en_vecs[name], ko_vecs[name] = v_all, r_en["vec"], r_ko["vec"]
        res["arms"][name] = {
            "en": r_en, "ko": r_ko,
            "all_acc": sum(v_all) / len(v_all), "all_correct": sum(v_all), "all_total": len(v_all),
            "elapsed_sec": time.time() - t0,
        }
        res["mcnemar"] = {"all": pairwise_mcnemar(all_vecs), "en": pairwise_mcnemar(en_vecs), "ko": pairwise_mcnemar(ko_vecs)}
        json.dump(res, open(out_p, "w"), indent=2)
        print(
            f"  >>> [{name:22s}] ALL200={sum(v_all)/len(v_all)*100:5.2f}% ({sum(v_all)}/200) | "
            f"En={r_en['acc']*100:.1f}% ({r_en['mean_tok']:.0f}t) | Ko={r_ko['acc']*100:.1f}% ({r_ko['mean_tok']:.0f}t)",
            flush=True,
        )
    for k, mp in res.get("mcnemar", {}).get("all", {}).items():
        s = " | ".join(f"{b}: {m['delta_pp']:+.2f}pp (+{m['wins']}/-{m['losses']}, p={m['p_value']:.3g})" for b, m in mp.items())
        print(f"    McNemar GSM8K [{k:22s}]: {s}", flush=True)
    print(f"Saved -> {out_p}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", type=str, required=True, choices=["ood", "humaneval", "gsm8k", "all"])
    p.add_argument("--tag", type=str, default="v1")
    p.add_argument("--arms", type=str, default="all")
    p.add_argument("--n_arc_c", type=int, default=400)
    p.add_argument("--n_he", type=int, default=164)
    p.add_argument("--n_en", type=int, default=100)
    p.add_argument("--n_ko", type=int, default=100)
    args = p.parse_args()

    print("Loading 4-bit Teacher & 2-bit (gs=32) Student...", flush=True)
    teacher_4bit, tok = mlx_load(MODEL_ID)
    student_2bit, _ = mlx_load(MODEL_ID)
    requantize_qwen3_blocks(student_2bit, bits=2, group_size=32)
    arms = build_all_arms(teacher_4bit, student_2bit, selected=args.arms)
    print(f"Loaded {len(arms)} arms: {[a[0] for a in arms]}", flush=True)

    if args.suite in ("ood", "all"):
        eval_ood(arms, tok, tag=args.tag, n_arc_c=args.n_arc_c)
    if args.suite in ("humaneval", "all"):
        eval_he(arms, tok, tag=args.tag, n_he=args.n_he)
    if args.suite in ("gsm8k", "all"):
        eval_gsm8k_bilingual(arms, tok, tag=args.tag, n_en=args.n_en, n_ko=args.n_ko)


if __name__ == "__main__":
    main()
