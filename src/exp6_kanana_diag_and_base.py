"""
Experiment 6a: Kakao Kanana-1.5-2.1B-Instruct — 32-Layer Structural Diagnostics & Standard Baseline

1. Measures Block Influence BI(l) = 1 - cos(h_l, h_{l+1}), relative updates, hidden-state norms,
   and adjacent layer weight cosine similarity across all 32 layers (comparing Naver 0.5B vs Kakao 2.1B).
2. Evaluates the exact same 6-benchmark suite (3,050 test Q + 65K PPL tokens + M2 Max throughput)
   on Standard-32L Kanana-1.5-2.1B and saves results/kanana_baseline_standard.json.
"""

import json
import os
import time
import numpy as np
import mlx.core as mx
from datasets import load_dataset
from mlx_lm.models.base import create_attention_mask

from looped_llama import load_base_llama
from benchmarks import BenchmarkDataCache, run_full_benchmark, generate_text

MODEL_ID = "kakaocorp/kanana-1.5-2.1b-instruct-2505"
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)

QUAL_PROMPTS = [
    "질문: 대한민국의 한글을 창제한 왕은 누구이며, 한글의 과학적 원리를 간단히 설명해 주세요.\n답변:",
    "질문: 트랜스포머(Transformer) 모델에서 어텐션 메커니즘의 핵심 역할을 3문장 이내로 설명해 주세요.\n답변:",
    "질문: 철수는 사과 12개를 가지고 있었습니다. 영희에게 5개를 주고, 마트에서 8개를 더 샀다면 철수가 지금 가진 사과는 몇 개인가요? 단계별로 풀어주세요.\n답변:",
]


def cosine_sim_batch(a: np.ndarray, b: np.ndarray) -> float:
    num = np.sum(a * b, axis=-1)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12
    return float(np.mean(num / den))


def run_diagnostics(model, tokenizer):
    t0 = time.time()
    n_layers = len(model.layers)
    ko_ds = load_dataset("maywell/korean_textbooks", "ko_wikidata", split="train")
    ko_texts = [ko_ds[i]["text"] for i in range(0, 64, 4) if len(ko_ds[i]["text"]) > 200][:12]
    en_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    en_texts = [x["text"] for x in en_ds if len(x["text"].strip()) > 300][:12]

    def get_states(texts):
        all_h = [[] for _ in range(n_layers + 1)]
        for txt in texts:
            ids = tokenizer.encode(txt)[:256]
            x = mx.array([ids], dtype=mx.int32)
            h = model.model.embed_tokens(x)
            mask = create_attention_mask(h, None)
            mx.eval(h)
            all_h[0].append(np.array(h[0].astype(mx.float32)))
            for idx, layer in enumerate(model.layers):
                h = layer(h, mask=mask, cache=None)
                mx.eval(h)
                all_h[idx + 1].append(np.array(h[0].astype(mx.float32)))
        return [np.concatenate(hs, axis=0) for hs in all_h]

    def calc_metrics(states):
        out = []
        for l in range(n_layers):
            hi, ho = states[l], states[l + 1]
            delta = ho - hi
            cs = cosine_sim_batch(hi, ho)
            out.append({
                "layer": l,
                "cosine_sim": cs,
                "block_influence": 1.0 - cs,
                "out_norm": float(np.mean(np.linalg.norm(ho, axis=-1))),
                "rel_update": float(np.mean(np.linalg.norm(delta, axis=-1) / (np.linalg.norm(hi, axis=-1) + 1e-12))),
            })
        return out

    print(f"Running 32-layer hidden-state diagnostics on {MODEL_ID}...")
    ko_m = calc_metrics(get_states(ko_texts))
    en_m = calc_metrics(get_states(en_texts))

    # Adjacent weight cosine similarity
    proj_specs = [("self_attn", "q_proj"), ("self_attn", "k_proj"), ("self_attn", "v_proj"), ("self_attn", "o_proj"),
                  ("mlp", "gate_proj"), ("mlp", "up_proj"), ("mlp", "down_proj")]
    adj_sim = []
    prev_v = None
    for l in range(n_layers):
        layer = model.layers[l]
        vec = np.concatenate([np.array(getattr(getattr(layer, s), n).weight.astype(mx.float32)).ravel() for s, n in proj_specs])
        if prev_v is not None:
            cs = float(np.dot(prev_v, vec) / (np.linalg.norm(prev_v) * np.linalg.norm(vec) + 1e-12))
            adj_sim.append(cs)
        prev_v = vec
    adj_sim.append(float("nan"))

    print("\n=== Kanana-1.5-2.1B 32-Layer Block Influence Profile ===")
    print(f"{'Layer':>5} | {'Ko BI':>8} | {'En BI':>8} | {'Ko RelUpd':>9} | {'Ko ||h||':>8} | {'AdjWSim':>8}")
    print("-" * 62)
    for l in range(n_layers):
        print(f"{l:>5d} | {ko_m[l]['block_influence']:>8.4f} | {en_m[l]['block_influence']:>8.4f} | {ko_m[l]['rel_update']:>9.4f} | {ko_m[l]['out_norm']:>8.2f} | {adj_sim[l]:>8.4f}")

    # Find best contiguous 8-layer window with lowest mean BI (excluding first 4 & last 4 layers)
    best_win = None
    for start in range(6, n_layers - 12):
        mean_bi = float(np.mean([ko_m[l]["block_influence"] for l in range(start, start + 8)]))
        if best_win is None or mean_bi < best_win[1]:
            best_win = (start, mean_bi)
    print(f"\nLowest-BI 8-layer middle core window: L{best_win[0]}..L{best_win[0]+7} (mean Ko BI={best_win[1]:.4f})")
    print(f"Mean adjacent weight cosine sim: {float(np.nanmean(adj_sim)):.5f}")

    diag = {
        "model_id": MODEL_ID,
        "num_layers": n_layers,
        "ko_metrics": ko_m,
        "en_metrics": en_m,
        "adj_weight_sim": [None if np.isnan(x) else x for x in adj_sim],
        "recommended_8layer_core": {"start": best_win[0], "end": best_win[0] + 7, "mean_ko_bi": best_win[1]},
        "elapsed_sec": time.time() - t0,
    }
    with open(os.path.join(OUT_DIR, "kanana_diagnostics.json"), "w") as f:
        json.dump(diag, f, indent=2)
    print(f"Saved diagnostics -> results/kanana_diagnostics.json ({time.time()-t0:.1f}s)")
    return diag


def main():
    t0 = time.time()
    print(f"Loading {MODEL_ID}...")
    model, tokenizer = load_base_llama(MODEL_ID)

    # 1. Diagnostics
    run_diagnostics(model, tokenizer)

    # 2. Full 6-benchmark baseline (exact same 3,050 test Q + 65K PPL tokens)
    data_cache = BenchmarkDataCache(tokenizer, fast_mode=False)
    res = run_full_benchmark(
        model, tokenizer, data_cache,
        label="Kanana-1.5-2.1B Standard-32L (Original)",
        fast_mode=False,
    )

    gens = []
    print("\n=== Kanana-1.5-2.1B Baseline Qualitative Generations ===")
    for p in QUAL_PROMPTS:
        g = generate_text(model, tokenizer, p, max_tokens=96)
        gens.append({"prompt": p, "output": g})
        print(f"PROMPT: {p.splitlines()[0]}")
        print(f"OUTPUT: {g}\n")

    res["qualitative_generations"] = gens
    res["model_id"] = MODEL_ID
    res["slug"] = "kanana_baseline_standard"
    out_path = os.path.join(OUT_DIR, "kanana_baseline_standard.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"Saved Kanana baseline -> {out_path} (total {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
