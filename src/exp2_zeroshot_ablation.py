"""
Experiment 2: Training-Free (Zero-Shot) Standard -> Looped Conversion Ablations

Tests Hypotheses H2-H6 before ANY gradient-based uptraining:
- H2: Sharing Topology (FullCycle vs BlockRepeat vs Symmetric PCC vs Diagnostic-Guided Asymmetric PCC)
- H3: Weight Initialization (average vs first vs middle vs last — testing orthogonal weight interference!)
- H4: Loop-Specific RMSNorms (separate_norms=True vs False, 0.009% param cost)
- H5: Zero-Shot SVD-Initialized Depth-Wise LoRA (ranks r = 0, 32, 64, 128, 256)
- H6: Naive Test-Time Depth Upscaling (k = 1, 2, 3, 4 loops) vs Gated Residual Loop
"""

import json
import os
import time
import numpy as np
import mlx.core as mx
from mlx_lm import load

from looped_llama import (
    PROJ_SPECS,
    LoopedConfig,
    build_pcc_config,
    build_block_repeat_config,
    convert_standard_to_looped,
)
from benchmarks import BenchmarkDataCache, eval_perplexity, eval_single_token_mc

MODEL_ID = "naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B"
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)


def quick_eval(model, tokenizer, data_cache: BenchmarkDataCache, num_loops=None, eval_kmmlu_always: bool = False):
    ko = eval_perplexity(model, data_cache.get_ko_ppl_chunks(512, 24), batch_size=4, num_loops=num_loops)
    en = eval_perplexity(model, data_cache.get_en_ppl_chunks(512, 24), batch_size=4, num_loops=num_loops)
    res = {
        "ko_ppl": ko["ppl"],
        "ko_nll": ko["nll"],
        "en_ppl": en["ppl"],
        "en_nll": en["nll"],
    }
    # Run fast 100-question KMMLU slice (10/subject) when PPL is meaningful (< 500) or requested
    if eval_kmmlu_always or ko["ppl"] < 500.0:
        kmmlu = eval_single_token_mc(
            model, tokenizer, data_cache.get_kmmlu(10, n_shots=5),
            choice_strs=[" A", " B", " C", " D"], num_loops=num_loops,
        )
        res["kmmlu_100_acc"] = kmmlu["acc"]
    else:
        res["kmmlu_100_acc"] = None
    return res


def apply_cached_svd(looped, svd_cache, r: int):
    for (d, name), (U, S, Vt) in svd_cache.items():
        if d not in looped.step_lora_map:
            continue
        lora_mod = looped.step_loras[looped.step_lora_map[d]]
        r_eff = min(r, len(S))
        sqrt_s = np.sqrt(np.maximum(S[:r_eff], 0.0))
        B = U[:, :r_eff] * sqrt_s[None, :]
        A = sqrt_s[:, None] * Vt[:r_eff, :]
        pair = getattr(lora_mod, name)
        if r_eff < r:
            B_pad = np.zeros((B.shape[0], r), dtype=np.float32)
            A_pad = np.zeros((r, A.shape[1]), dtype=np.float32)
            B_pad[:, :r_eff] = B
            A_pad[:r_eff, :] = A
            B, A = B_pad, A_pad
        pair.a = mx.array(A).astype(mx.bfloat16)
        pair.b = mx.array(B).astype(mx.bfloat16)
    mx.eval(looped.parameters())


def precompute_svd_cache(src_model, base_looped):
    cache = {}
    for d, p in enumerate(base_looped.schedule):
        if p not in base_looped.shared_phys:
            continue
        src_layer = src_model.layers[d]
        shared_layer = base_looped.layers[p]
        for sub, name in PROJ_SPECS:
            w_orig = np.array(getattr(getattr(src_layer, sub), name).weight.astype(mx.float32))
            w_base = np.array(getattr(getattr(shared_layer, sub), name).weight.astype(mx.float32))
            U, S, Vt = np.linalg.svd(w_orig - w_base, full_matrices=False)
            cache[(d, name)] = (U, S, Vt)
    return cache


def fmt_kmmlu(val):
    return f"{val*100:5.1f}%" if val is not None else "  n/a "


def main():
    t0 = time.time()
    print(f"Loading {MODEL_ID}...")
    src_model, tokenizer = load(MODEL_ID)
    data_cache = BenchmarkDataCache(tokenizer, fast_mode=True)

    print("\n--- Baseline (Standard 24L) on Ablation Slice ---")
    base_metrics = quick_eval(src_model, tokenizer, data_cache, eval_kmmlu_always=True)
    print(f"  Standard-24L: Ko-PPL={base_metrics['ko_ppl']:.3f}, En-PPL={base_metrics['en_ppl']:.3f}, KMMLU-100={fmt_kmmlu(base_metrics['kmmlu_100_acc'])}")

    results = {"baseline": base_metrics, "h2_h3_topology_init": [], "h4_norms": [], "h5_svd_lora": [], "h6_ttc_naive": []}

    # ------------------------------------------------------------------
    # H2 & H3: Topology x Initialization
    # ------------------------------------------------------------------
    print("\n=== H2 & H3: Topology x Initialization Mode (Zero-Shot) ===")

    def build_pcc_adj(init):
        sched = [0, 1] + [p for p in range(2, 12) for _ in range(2)] + [12, 13]
        return LoopedConfig(
            name="p2_adj10x2_d2", schedule=sched, prelude_phys=[0, 1],
            core_phys=list(range(2, 12)), coda_phys=[12, 13], default_loops=2,
            separate_norms=True, lora_rank=0, init_mode=init,
        )

    def build_pcc_adj_diag(init):
        # P=3 (0,1,2), 10 adj pairs covering 3..22 (phys 3..12), Coda=1 (phys 13 -> layer 23) -> 14u
        sched = [0, 1, 2] + [p for p in range(3, 13) for _ in range(2)] + [13]
        return LoopedConfig(
            name="p3_adj10x2_d1", schedule=sched, prelude_phys=[0, 1, 2],
            core_phys=list(range(3, 13)), coda_phys=[13], default_loops=2,
            separate_norms=True, lora_rank=0, init_mode=init,
        )

    topo_builders = [
        ("FullCycle-12x2 (12u, 50%comp)", lambda init: build_pcc_config("fc12x2", 0, 12, 2, 0, True, 0, init)),
        ("BlockRepeat-12x2 (12u, 50%comp)", lambda init: build_block_repeat_config("br12x2", 12, 2, True, 0, init)),
        ("PCC-Sym P3+C6x3+D3 (12u, 50%comp)", lambda init: build_pcc_config("p3c6x3d3", 3, 6, 3, 3, True, 0, init)),
        ("PCC-Diag P5+C6x3+D1 (12u, 50%comp)", lambda init: build_pcc_config("p5c6x3d1", 5, 6, 3, 1, True, 0, init)),
        ("PCC-Sym P2+C10x2+D2 (14u, 42%comp)", lambda init: build_pcc_config("p2c10x2d2", 2, 10, 2, 2, True, 0, init)),
        ("PCC-Diag P3+C10x2+D1 (14u, 42%comp)", lambda init: build_pcc_config("p3c10x2d1", 3, 10, 2, 1, True, 0, init)),
        ("PCC-Diag P7+C8x2+D1 (16u, 33%comp)", lambda init: build_pcc_config("p7c8x2d1", 7, 8, 2, 1, True, 0, init)),
        ("PCC-AdjRep P2+Adj10x2+D2 (14u, 42%)", build_pcc_adj),
        ("PCC-AdjDiag P3+Adj10x2+D1 (14u, 42%)", build_pcc_adj_diag),
    ]

    for topo_name, builder in topo_builders:
        for init_mode in ["average", "first", "middle", "last"]:
            cfg = builder(init_mode)
            if cfg.default_loops == 2 and init_mode == "middle":
                continue
            looped = convert_standard_to_looped(src_model, cfg, svd_init_lora=False)
            m = quick_eval(looped, tokenizer, data_cache)
            pcounts = looped.count_parameters()
            entry = {
                "topology": topo_name,
                "init_mode": init_mode,
                "unique_layers": looped.num_unique_layers,
                "total_params": pcounts["total"],
                "non_embed_params": pcounts["non_embed"],
                **m,
            }
            results["h2_h3_topology_init"].append(entry)
            print(
                f"  {topo_name:<40s} | init={init_mode:<7s} | "
                f"Ko-PPL={m['ko_ppl']:>10.2f} | En-PPL={m['en_ppl']:>10.2f} | KMMLU={fmt_kmmlu(m['kmmlu_100_acc'])}"
            )
            del looped

    # ------------------------------------------------------------------
    # H4: Loop-Specific RMSNorm Preservation (separate_norms=True vs False)
    # ------------------------------------------------------------------
    print("\n=== H4: Separate vs. Shared RMSNorms (0.009% params) ===")
    for topo_name, cfg_fn in [
        ("PCC-Diag P5+C6x3+D1 (first)", lambda sep: build_pcc_config("p5c6x3d1", 5, 6, 3, 1, sep, 0, "first")),
        ("PCC-Diag P3+C10x2+D1 (first)", lambda sep: build_pcc_config("p3c10x2d1", 3, 10, 2, 1, sep, 0, "first")),
        ("PCC-Diag P7+C8x2+D1 (first)", lambda sep: build_pcc_config("p7c8x2d1", 7, 8, 2, 1, sep, 0, "first")),
        ("PCC-AdjDiag P3+Adj10x2+D1 (first)", lambda sep: LoopedConfig(
            name="p3adj", schedule=[0, 1, 2] + [p for p in range(3, 13) for _ in range(2)] + [13],
            prelude_phys=[0, 1, 2], core_phys=list(range(3, 13)), coda_phys=[13],
            default_loops=2, separate_norms=sep, lora_rank=0, init_mode="first")),
    ]:
        for sep in [True, False]:
            looped = convert_standard_to_looped(src_model, cfg_fn(sep), svd_init_lora=False)
            m = quick_eval(looped, tokenizer, data_cache)
            results["h4_norms"].append({"topology": topo_name, "separate_norms": sep, **m})
            print(f"  {topo_name:<35s} | sep_norm={str(sep):<5s} | Ko-PPL={m['ko_ppl']:>10.2f} | En-PPL={m['en_ppl']:>10.2f} | KMMLU={fmt_kmmlu(m['kmmlu_100_acc'])}")
            del looped

    # ------------------------------------------------------------------
    # H5: Zero-Shot Truncated SVD Depth-Wise LoRA (cached SVD -> fast!)
    # ------------------------------------------------------------------
    print("\n=== H5: Zero-Shot SVD-Initialized Depth-Wise LoRA (init=first vs average) ===")
    svd_specs = [
        ("PCC-Diag P5+C6x3+D1 (12u, init=first)", lambda r: build_pcc_config("p5c6x3d1", 5, 6, 3, 1, True, r, "first")),
        ("PCC-Diag P3+C10x2+D1 (14u, init=first)", lambda r: build_pcc_config("p3c10x2d1", 3, 10, 2, 1, True, r, "first")),
        ("PCC-Diag P3+C10x2+D1 (14u, init=avg)", lambda r: build_pcc_config("p3c10x2d1", 3, 10, 2, 1, True, r, "average")),
        ("PCC-AdjDiag P3+Adj10x2+D1 (14u, first)", lambda r: LoopedConfig(
            name="p3adj", schedule=[0, 1, 2] + [p for p in range(3, 13) for _ in range(2)] + [13],
            prelude_phys=[0, 1, 2], core_phys=list(range(3, 13)), coda_phys=[13],
            default_loops=2, separate_norms=True, lora_rank=r, init_mode="first")),
    ]
    for topo_name, cfg_fn in svd_specs:
        base_r0 = convert_standard_to_looped(src_model, cfg_fn(0), svd_init_lora=False)
        svd_cache = precompute_svd_cache(src_model, base_r0)
        del base_r0
        for r in [0, 32, 64, 128, 256]:
            cfg = cfg_fn(r)
            looped = convert_standard_to_looped(src_model, cfg, svd_init_lora=False)
            if r > 0:
                apply_cached_svd(looped, svd_cache, r)
            m = quick_eval(looped, tokenizer, data_cache)
            pcounts = looped.count_parameters()
            ratio = pcounts["non_embed"] / 453033984.0
            results["h5_svd_lora"].append({
                "topology": topo_name,
                "rank": r,
                "total_params": pcounts["total"],
                "non_embed_params": pcounts["non_embed"],
                "layer_param_ratio": ratio,
                "lora_params": pcounts["lora"],
                **m,
            })
            print(
                f"  {topo_name:<40s} | r={r:>3d} | LayerRatio={ratio*100:5.1f}% | "
                f"Ko-PPL={m['ko_ppl']:>10.2f} | En-PPL={m['en_ppl']:>10.2f} | KMMLU={fmt_kmmlu(m['kmmlu_100_acc'])}"
            )
            del looped
        del svd_cache

    # ------------------------------------------------------------------
    # H6: Naive Test-Time Extra Looping (k = 1, 2, 3, 4) vs Gated TTC Init
    # ------------------------------------------------------------------
    print("\n=== H6: Naive Extra Test-Time Looping (k=1..4) vs Gated TTC Start ===")
    ko_sample = mx.array([data_cache.get_ko_ppl_chunks(512, 1)[0]], dtype=mx.int32)
    for split_name, n_p, n_c, n_d in [
        ("Full24 Naive (P10+C4xk+D10)", 10, 4, 10),
        ("Full24 Naive (P6+C12xk+D6)", 6, 12, 6),
    ]:
        cfg = build_pcc_config(split_name, n_p, n_c, 1, n_d, True, 0, "first")
        looped = convert_standard_to_looped(src_model, cfg, svd_init_lora=False)
        for k in [1, 2, 3, 4]:
            _, h_norms = looped.forward_variable_loops(ko_sample, num_loops=k, return_hidden_stats=True)
            ko = eval_perplexity(looped, data_cache.get_ko_ppl_chunks(512, 24), batch_size=4, num_loops=k)
            en = eval_perplexity(looped, data_cache.get_en_ppl_chunks(512, 24), batch_size=4, num_loops=k)
            entry = {
                "split": split_name,
                "mode": "naive",
                "k": k,
                "eff_depth": n_p + n_c * k + n_d,
                "loop_hidden_norms": h_norms,
                "ko_ppl": ko["ppl"],
                "en_ppl": en["ppl"],
            }
            results["h6_ttc_naive"].append(entry)
            print(
                f"  {split_name:<30s} | k={k} (depth={entry['eff_depth']:>2d}) | "
                f"||h||={[round(x,1) for x in h_norms]} | Ko-PPL={ko['ppl']:>10.2f} | En-PPL={en['ppl']:>10.2f}"
            )
        del looped

    cfg_ttc = LoopedConfig(
        name="ttc_p10_c4_d10", schedule=list(range(24)),
        prelude_phys=list(range(10)), core_phys=list(range(10, 14)), coda_phys=list(range(14, 24)),
        default_loops=1, separate_norms=True, lora_rank=0, init_mode="first",
        ttc_mode=True, ttc_max_loops=4, ttc_init_alpha=0.05, ttc_init_beta=0.0,
    )
    looped_ttc = convert_standard_to_looped(src_model, cfg_ttc, svd_init_lora=False)
    for k in [1, 2, 3, 4]:
        ko = eval_perplexity(looped_ttc, data_cache.get_ko_ppl_chunks(512, 24), batch_size=4, num_loops=k)
        en = eval_perplexity(looped_ttc, data_cache.get_en_ppl_chunks(512, 24), batch_size=4, num_loops=k)
        entry = {
            "split": "Full24 Gated-TTC (P10+C4xk+D10, a=0.05)",
            "mode": "gated_init",
            "k": k,
            "eff_depth": 10 + 4 * k + 10,
            "ko_ppl": ko["ppl"],
            "en_ppl": en["ppl"],
        }
        results["h6_ttc_naive"].append(entry)
        print(f"  Gated-TTC (a=0.05)             | k={k} (depth={entry['eff_depth']:>2d}) | Ko-PPL={ko['ppl']:>10.2f} | En-PPL={en['ppl']:>10.2f}")

    out_path = os.path.join(OUT_DIR, "exp2_zeroshot_ablation.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved zero-shot ablation results to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
