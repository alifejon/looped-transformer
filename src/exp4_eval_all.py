"""
Experiment 4: Unified Head-to-Head Benchmark Comparison Across All Converted Models

Evaluates every variant on the EXACT same 6-benchmark + efficiency suite as Standard-24L
(3,050 questions + 65,536 PPL tokens + M2 Max throughput/memory), checkpointing each model's
results immediately to results/eval_<slug>.json and aggregating results/all_benchmarks.json.
"""

import argparse
import json
import os
import time
from mlx_lm import load

from looped_llama import (
    LoopedConfig,
    convert_standard_to_looped,
)
from exp3_uptrain import load_looped_checkpoint
from benchmarks import BenchmarkDataCache, run_full_benchmark, generate_text

MODEL_ID = "naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

QUAL_PROMPTS = [
    "질문: 대한민국의 한글을 창제한 왕은 누구이며, 한글의 과학적 원리를 간단히 설명해 주세요.\n답변:",
    "질문: 트랜스포머(Transformer) 모델에서 어텐션 메커니즘의 핵심 역할을 3문장 이내로 설명해 주세요.\n답변:",
    "질문: 철수는 사과 12개를 가지고 있었습니다. 영희에게 5개를 주고, 마트에서 8개를 더 샀다면 철수가 지금 가진 사과는 몇 개인가요? 단계별로 풀어주세요.\n답변:",
]


def run_qual(model, tokenizer, num_loops=None):
    return [
        {"prompt": p, "output": generate_text(model, tokenizer, p, max_tokens=96, num_loops=num_loops)}
        for p in QUAL_PROMPTS
    ]


def eval_or_load(slug: str, label: str, model_fn, tokenizer, data_cache, num_loops=None, do_qual: bool = True, train_meta=None):
    out_path = os.path.join(RESULTS_DIR, f"eval_{slug}.json")
    if os.path.exists(out_path):
        print(f"[SKIP/LOAD] {label} already evaluated -> {out_path}")
        with open(out_path, "r", encoding="utf-8") as f:
            return json.load(f)

    model = model_fn()
    res = run_full_benchmark(model, tokenizer, data_cache, label=label, num_loops=num_loops, fast_mode=False)
    if do_qual:
        res["qualitative_generations"] = run_qual(model, tokenizer, num_loops=num_loops)
    if train_meta is not None:
        res["train_meta"] = {k: v for k, v in train_meta.items() if k != "history"}
    res["slug"] = slug
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"Saved -> {out_path}")
    del model
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", type=str, default="all", choices=["batch1", "batch2", "all"])
    args = parser.parse_args()

    t0 = time.time()
    print(f"Loading base model {MODEL_ID}...")
    src_model, tokenizer = load(MODEL_ID)
    data_cache = BenchmarkDataCache(tokenizer, fast_mode=False)

    # Always include Baseline Standard-24L
    with open(os.path.join(RESULTS_DIR, "baseline_standard.json"), "r", encoding="utf-8") as f:
        base_res = json.load(f)
    base_res["slug"] = "baseline_standard"

    all_results = [base_res]

    if args.group in ("batch1", "all"):
        # 1. ZeroShot-Strict-2x (P2+C10x2+D2, last, aligned norms)
        with open("checkpoints/looped_strict_2x/loop_config.json") as f:
            zs_s_cfg = LoopedConfig(**json.load(f)["loop_cfg"])
        all_results.append(eval_or_load(
            "zeroshot_strict_2x", "ZeroShot-Strict-2x (P2+C10x2+D2, last)",
            lambda: convert_standard_to_looped(src_model, zs_s_cfg, svd_init_lora=False, align_norms_to_source=True),
            tokenizer, data_cache, do_qual=True,
        ))

        # 2. ZeroShot-Relaxed-SVD64 (P2+C10x2+D2, avg+SVD r=64)
        with open("checkpoints/looped_relaxed_svd_2x/loop_config.json") as f:
            zs_r_cfg = LoopedConfig(**json.load(f)["loop_cfg"])
        all_results.append(eval_or_load(
            "zeroshot_relaxed_svd64", "ZeroShot-Relaxed-SVD64 (avg+SVD r=64)",
            lambda: convert_standard_to_looped(src_model, zs_r_cfg, align_norms_to_source=False, lora_init="svd"),
            tokenizer, data_cache, do_qual=True,
        ))

        # 3. Uptrained Looped-Strict-2x
        def _load_s():
            m, _ = load_looped_checkpoint(src_model, "looped_strict_2x")
            return m
        with open("checkpoints/looped_strict_2x/loop_config.json") as f:
            meta_s = json.load(f).get("meta", {})
        all_results.append(eval_or_load(
            "looped_strict_2x", "Looped-Strict-2x (14u, No LoRA)",
            _load_s, tokenizer, data_cache, do_qual=True, train_meta=meta_s,
        ))

        # 4. Uptrained Looped-Relaxed-Zero-2x
        def _load_rz():
            m, _ = load_looped_checkpoint(src_model, "looped_relaxed_zero_2x")
            return m
        with open("checkpoints/looped_relaxed_zero_2x/loop_config.json") as f:
            meta_rz = json.load(f).get("meta", {})
        all_results.append(eval_or_load(
            "looped_relaxed_zero_2x", "Looped-Relaxed-Zero-2x (14u, last+ZeroLoRA64)",
            _load_rz, tokenizer, data_cache, do_qual=True, train_meta=meta_rz,
        ))

        # 5. Uptrained Looped-Relaxed-SVD-2x
        def _load_rs():
            m, _ = load_looped_checkpoint(src_model, "looped_relaxed_svd_2x")
            return m
        with open("checkpoints/looped_relaxed_svd_2x/loop_config.json") as f:
            meta_rs = json.load(f).get("meta", {})
        all_results.append(eval_or_load(
            "looped_relaxed_svd_2x", "Looped-Relaxed-SVD-2x (14u, avg+SVDLoRA64)",
            _load_rs, tokenizer, data_cache, do_qual=True, train_meta=meta_rs,
        ))

    if args.group in ("batch2", "all"):
        # 6. Uptrained Looped-Adaptive-3x (12u, 50% core layer comp) at k=1, 2, 3
        with open("checkpoints/looped_adaptive_3x/loop_config.json") as f:
            meta_a = json.load(f).get("meta", {})
        for k, depth in [(1, 12), (2, 18), (3, 24)]:
            def _load_a():
                m, _ = load_looped_checkpoint(src_model, "looped_adaptive_3x")
                return m
            all_results.append(eval_or_load(
                f"looped_adaptive_3x_k{k}", f"Looped-Adaptive-3x (12u, k={k}, depth={depth})",
                _load_a, tokenizer, data_cache, num_loops=k, do_qual=(k == 3), train_meta=meta_a,
            ))

        # 7. Uptrained Looped-TTC-Gated (depth upscaling: k=2 depth=28, k=3 depth=32; k=1 == exact Standard-24L!)
        with open("checkpoints/looped_ttc_gated/loop_config.json") as f:
            meta_t = json.load(f).get("meta", {})
        for k, depth in [(2, 28), (3, 32)]:
            def _load_t():
                m, _ = load_looped_checkpoint(src_model, "looped_ttc_gated")
                return m
            all_results.append(eval_or_load(
                f"looped_ttc_gated_k{k}", f"Looped-TTC-Gated (k={k}, depth={depth})",
                _load_t, tokenizer, data_cache, num_loops=k, do_qual=(k == 3), train_meta=meta_t,
            ))

    # Aggregate ALL available eval JSONs in canonical display order
    order = [
        "baseline_standard",
        "zeroshot_strict_2x",
        "zeroshot_relaxed_svd64",
        "looped_strict_2x",
        "looped_relaxed_zero_2x",
        "looped_relaxed_svd_2x",
        "looped_adaptive_3x_k1",
        "looped_adaptive_3x_k2",
        "looped_adaptive_3x_k3",
        "looped_ttc_gated_k2",
        "looped_ttc_gated_k3",
    ]
    agg = []
    for slug in order:
        p = os.path.join(RESULTS_DIR, "baseline_standard.json" if slug == "baseline_standard" else f"eval_{slug}.json")
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                agg.append(json.load(f))

    out_path = os.path.join(RESULTS_DIR, "all_benchmarks.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 124)
    print(f"{'Model':<48s} | {'Params':>7s} | {'KoPPL':>7s} | {'EnPPL':>7s} | {'KMMLU':>6s} | {'KoBEST':>6s} | {'HAERAE':>6s} | {'ARC-E':>6s} | {'Mean':>6s} | {'Dec/s':>5s}")
    print("-" * 124)
    for r in agg:
        eff = r["efficiency"]
        print(
            f"{r['label']:<48s} | {eff['total_params']/1e6:>6.1f}M | "
            f"{r['ko_ppl']['ppl']:>7.2f} | {r['en_ppl']['ppl']:>7.1f} | "
            f"{r['kmmlu']['acc']*100:>5.1f}% | {r['kobest']['avg']*100:>5.1f}% | "
            f"{r['haerae']['acc']*100:>5.1f}% | {r['arc_easy']['acc']*100:>5.1f}% | "
            f"{r['mean_acc']*100:>5.1f}% | {eff['decode_tok_s']:>5.1f}"
        )
    print("=" * 124)
    print(f"Saved aggregated benchmarks ({len(agg)} models) to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
