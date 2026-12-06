"""
Experiment 0: Baseline Evaluation of Standard 24-Layer Korean Transformer
Model: naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B

Runs the complete 6-benchmark + efficiency suite and qualitative generation checks,
saving results/baseline_standard.json for apples-to-apples comparison after conversion.
"""

import json
import os
import time
from mlx_lm import load
from benchmarks import BenchmarkDataCache, run_full_benchmark, generate_text

MODEL_ID = "naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B"
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)

QUAL_PROMPTS = [
    "질문: 대한민국의 한글을 창제한 왕은 누구이며, 한글의 과학적 원리를 간단히 설명해 주세요.\n답변:",
    "질문: 트랜스포머(Transformer) 모델에서 어텐션 메커니즘의 핵심 역할을 3문장 이내로 설명해 주세요.\n답변:",
    "질문: 철수는 사과 12개를 가지고 있었습니다. 영희에게 5개를 주고, 마트에서 8개를 더 샀다면 철수가 지금 가진 사과는 몇 개인가요? 단계별로 풀어주세요.\n답변:",
]


def main():
    t0 = time.time()
    print(f"Loading baseline standard Transformer: {MODEL_ID}")
    model, tokenizer = load(MODEL_ID)

    # Verify choice tokenization
    for label, choices in [
        ("KMMLU", [" A", " B", " C", " D"]),
        ("HAE-RAE", [" (A)", " (B)", " (C)", " (D)", " (E)"]),
        ("KoBEST-BoolQ", [" 아니오", " 예"]),
        ("KoBEST-SentiNeg", [" 부정", " 긍정"]),
    ]:
        toks = [tokenizer.encode(c, add_special_tokens=False) for c in choices]
        print(f"  Tokenization {label}: {list(zip(choices, toks))}")

    data_cache = BenchmarkDataCache(tokenizer, fast_mode=False)
    res = run_full_benchmark(
        model, tokenizer, data_cache, label="Standard-24L (Original HyperCLOVAX-0.5B)", fast_mode=False
    )

    # Qualitative generations
    gens = []
    print("\n=== Baseline Qualitative Korean Generations ===")
    for p in QUAL_PROMPTS:
        g = generate_text(model, tokenizer, p, max_tokens=96)
        gens.append({"prompt": p, "output": g})
        print(f"PROMPT: {p.splitlines()[0]}")
        print(f"OUTPUT: {g}\n")

    res["qualitative_generations"] = gens
    res["model_id"] = MODEL_ID

    out_path = os.path.join(OUT_DIR, "baseline_standard.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"Saved baseline results to {out_path} (total {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
