# Standard Transformer → Looped Transformer Conversion Lab (Korean LLM / Apple Silicon MLX)

로컬 PC(Apple M2 Max, 64GB)에서 국산 표준 Transformer LLM(`naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B`)을 **Looped(Recursive) Transformer**로 변환하고, 가설 검증(H1–H9) 및 6대 벤치마크 비교를 수행한 실험 저장소입니다.

자세한 실험 가설, 분석 및 벤치마크 결과는 [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md)를 참고하세요.

- **대상 모델**:
  - [`naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B`](https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B) (24L, 566.3M — Powered by HyperCLOVA X)
  - [`kakaocorp/kanana-1.5-2.1b-instruct-2505`](https://huggingface.co/kakaocorp/kanana-1.5-2.1b-instruct-2505) (32L, 2.09B — Apache-2.0)
  - [`Qwen/Qwen3-8B-MLX-4bit`](https://huggingface.co/Qwen/Qwen3-8B-MLX-4bit) → **2-bit (`gs=32`, ~2.7 GB) Open-Channel Looped 복구 검증** (36L, 8.2B — Apache-2.0)
- **성능 개선 Looped 모델 (Hugging Face)**:
  - [`alifejon/HyperCLOVA-X-SEED-0.5B-Looped-TTC-Gated`](https://huggingface.co/alifejon/HyperCLOVA-X-SEED-0.5B-Looped-TTC-Gated) (v2: `Mean 54.46% → 55.25%`)
  - [`alifejon/kanana-1.5-2.1b-looped-ttc-v2`](https://huggingface.co/alifejon/kanana-1.5-2.1b-looped-ttc-v2) (v2: `Mean 64.02% → 66.36%`, `ARC-E +10.0%p`, `KoBEST 80.1%`)
  - [`alifejon/Qwen3-8B-2bit-Looped-OpenChannel-MLX`](https://huggingface.co/alifejon/Qwen3-8B-2bit-Looped-OpenChannel-MLX) (Exp 11 `0-LoRA 11M` + Exp 12 `Co-Adapted Recurrent QLoRA 22.6M`: 2-bit `GSM8K 6.5% → 42.0%`, `HumanEval+ 10.4% → 32.3%`, `ARC-C 33.0% → 43.5%`, `Ko/En PPL -39%`)

![Benchmark Table](assets/benchmark_table.png)

## Quick Reproduction

```bash
# 0. 단위 동등성 검증 (원본 24L vs LoopedLlama 로짓 오차 0.000000)
python3 -u src/test_looped_equivalence.py

# 1. 레이어별 Block Influence / 가중치 직교성 / 잔차 SVD 진단 (H1)
python3 -u src/exp1_diagnostics.py

# 2. 변환 전 원본 Standard-24L 기준 벤치마크 측정
python3 -u src/exp0_baseline.py

# 3. 학습 없는(Zero-Shot) 변환 어블레이션 (H2-H6)
python3 -u src/exp2_zeroshot_ablation.py

# 4. 평가셋 비겹침 업트레이닝 코퍼스 구축 (6.14M tokens)
python3 -u src/data_uptrain.py

# 5. Looped Transformer 업트레이닝 (M2 Max MLX, fp32 master weights)
python3 -u src/exp3_uptrain.py --variant strict_2x --steps 600
python3 -u src/exp3_uptrain.py --variant relaxed_zero_2x --steps 600
python3 -u src/exp3_uptrain.py --variant relaxed_svd_2x --steps 600
python3 -u src/exp3_uptrain.py --variant adaptive_3x --steps 600
python3 -u src/exp3_uptrain.py --variant ttc_gated --steps 350

# 6. Trust-Region KL-Anchored Selective-Gate TTC v2 (원본 돌파 모델!)
python3 -u src/exp5_ttc_v2.py

# 7. Kakao Kanana-1.5-2.1B 스케일업 검증 (32L -> 40L/48L)
python3 -u src/exp6_kanana_diag_and_base.py
python3 -u src/exp7_kanana_ttc_v2.py --mode all --steps 350

# 8. 전체 모델 6대 벤치마크 & 효율성 일괄 평가
python3 -u src/exp4_eval_all.py --group all

# 9. Qwen3-8B 2-bit (gs=32, ~2.7 GB) Open-Channel 0-LoRA & Co-Adapted Recurrent QLoRA 인과 검증 (Exp 11-12)
python3 -u src/exp11_qwen3_2bit_loop_rescue.py --stage train_all --stepsA 300 --stepsCtrl 300 --stepsB 250
python3 -u src/exp11b_stacked_qlora_loop.py --stage train_ctrl24m --steps_ctrl24m 400
python3 -u src/exp12_coadapted_recurrent_qlora.py --steps 400 --lr 3e-4
python3 -u src/eval_exp11_2bit_causal.py --suite all --tag v1
```

## Key Headline Results

### A. Naver `HyperCLOVAX-SEED-Text-Instruct-0.5B` (24L, 566.3M)
| Model | Params | Depth | Ko-PPL ↓ | En-PPL ↓ | KMMLU | KoBEST | HAE-RAE | ARC-E | Mean ↑ | Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Standard-24L (Original)** | 566.3M | 24L | 6.98 | 59.4 | 30.1% | 66.6% | **56.7%** | 64.5% | 54.46% | 139.0 |
| `ZeroShot-Strict-2x` | 377.6M (-33%) | 24L | 251.34 | 4142.3 | 20.5% | 46.7% | 16.7% | 32.0% | 28.97% | 179.3 |
| `Looped-Strict-2x` | 377.6M (-33%) | 24L | 7.78 | 71.8 | 25.8% | 53.9% | 18.8% | 39.2% | 34.44% | **180.5 (+30%)** |
| `Looped-Relaxed-Zero-2x` | 410.3M (-28%) | 24L | 7.62 | 71.1 | 24.2% | 51.0% | 18.7% | 38.5% | 33.09% | 135.9 |
| `Looped-Relaxed-SVD-2x` | 410.3M (-28%) | 24L | 10.49 | 109.7 | 20.5% | 48.9% | 18.5% | 34.2% | 30.53% | 135.4 |
| `Looped-Adaptive-3x (k=1)` | **369.3M (-35%)** | 12L | 10.14 | 111.9 | 29.6% | 54.9% | 22.5% | 34.2% | 35.31% | **261.0 (+88%)** |
| `Looped-Adaptive-3x (k=3)` | **369.3M (-35%)** | 24L | 9.29 | 99.5 | 30.2% | 55.8% | 21.8% | 34.5% | 35.59% | 139.7 |
| `Looped-TTC v1 (k=3, pure CE)` | 576.2M (+1.7%) | 32L | 4.31† | 40.4† | 30.1% | 64.6% | 54.5% | 61.0% | 52.55% | 127.6 |
| **`Looped-TTC v2 (KL+SelGate, k=2)`** | **571.7M (+0.95%)** | **30L** | **5.47 (-22%)** | **54.4 (-8%)** | **31.0%** | **67.4%** | 56.3% | **65.5%** | **55.05%** | 129.2 |
| **`Looped-TTC v2 (KL+SelGate, k=3)`** | **571.7M (+0.95%)** | **36L** | **5.44 (-22%)** | **54.1 (-9%)** | **31.6%** | **67.2%** | 55.7% | **66.5%** | **55.25% (+0.79%p)** | 112.6 |

### B. Kakao `Kanana-1.5-2.1B-Instruct` (32L, 2.09B, Apache-2.0)
| Model | Params | Depth | Ko-PPL ↓ | En-PPL ↓ | KMMLU | KoBEST | HAE-RAE | ARC-E | Mean ↑ | Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Standard-32L (Original)** | 2,087.0M | 32L | 4.37 | 17.98 | **43.3%** | 79.8% | **68.8%** | 64.3% | 64.02% | 66.3 |
| **`Looped-TTC v2 (KL+SelGate, k=2)`** | **2,099.4M (+0.59%)** | **40L** | **3.80 (-13%)** | **17.15 (-5%)** | 43.1% | **80.1%** | 68.0% | **74.0% (+9.8)** | **66.30% (+2.28%p)** | 51.5 |
| **`Looped-TTC v2 (KL+SelGate, k=3)`** | **2,099.4M (+0.59%)** | **48L** | **3.79 (-13%)** | **17.14 (-5%)** | 43.1% | **80.1%** | 68.0% | **74.3% (+10.0)** | **66.36% (+2.34%p)** | 41.7 |

*(v2는 위키 미학습 100% OOD 추론·QA 코퍼스로 학습. †v1은 위키 코퍼스 포함 학습)*

### C. `Qwen3-8B` 2-bit (`gs=32`, ~2.7 GB) Open-Channel 반복 복구 및 엄격한 인과 검증 (Exp 11–12)
36개 블록 전체를 2-bit로 압축한 모델에 4-bit Teacher KL 증류(13-gram 오염 제거)를 적용하고, **0-LoRA 순수 루프**, **동일 가중치 `T=1`/`Anchor-Only`**, **더 큰 파라미터의 `1-Pass QLoRA(24.25M)`**와 비제한(uncapped) 3대 벤치마크(`764문항`) + 한/영 PPL로 대조했다.

| 모델 / Arm | 추가 파라미터 | ARC-C (400Q) | HumanEval+ (164Q) | En-GSM8K (100Q) | GSM8K 합계 (200Q) | Ko-PPL ↓ | En-PPL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Stock 4-bit Teacher (~4.6 GB)` | — | `54.75%` | `75.61%` | `87.0%` | `85.00%` | `3.73` | `12.85` |
| **Stock 2-bit (`T=1`, ~2.7 GB)** | `0` | `33.00%` | `10.37%` | `12.0%` | `6.50%` | `8.54` | `29.14` |
| **`Exp 11 Phase A 0-LoRA (T=2)`** *(가중치 수정 0)* | `11.01M` | `37.25%` | `22.56%` (`+12.2pp`) | — | — | `5.91` | `20.12` |
| **`Exp 11 Phase A 0-LoRA (T=3)`** *(가중치 수정 0)* | **`11.01M`** | **`42.00%`** (`+9.0pp, p=8.7e-5`) | **`28.66%`** (`+18.3pp, p=6.9e-8`) | **`48.0%`** | **`36.50%`** (`+30.0pp, p=2.2e-14`) | `5.73` | `20.24` |
| `1-Pass QLoRA 12M (rank=10, T=1)` | `12.12M` | `41.50%` | `34.76%` | — | — | `5.41` | `18.99` |
| `Double-Budget 1-Pass QLoRA 24M (T=1)` | `24.25M` | `42.25%` | `34.15%` | `53.0%` | **`42.50%`** | `5.25` | `18.28` |
| `Exp 12 Same-Weights T=1 / Anchor-Only T=2` | *(동일 가중치)* | `41.00%` | `32.93%` | `51.0%` | `40.50%` | `5.43` | `19.64` |
| **`Exp 12 Co-Adapted Loop (T=3)`** | **`22.59M`** | **`43.50%`** (`+10.5pp, p=8.5e-6`) | `32.32%` (`+22.0pp, p=1.5e-9`) | **`57.0%`** (`+45.0pp`) | `42.00%` (`+35.5pp, p=1.0e-18`) | **`5.19`** | **`18.03`** (`T=2: 18.01`) |
