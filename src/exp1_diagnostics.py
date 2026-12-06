"""
Experiment 1: Layer-wise Structural & Representational Diagnostics
Target: naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B (24-layer Llama Transformer)

Tests Hypothesis H1 (Prelude-Core-Coda & Low-Rank Residual Hypothesis):
1. Block Influence BI(l) = 1 - cos(h_l, h_{l+1}) across Korean & English inputs
2. Relative residual update ||h_{l+1} - h_l|| / ||h_l|| and hidden-state norm growth ||h_l||
3. Layer-to-layer weight cosine similarity matrix (24 x 24)
4. Singular value energy concentration of inter-layer weight residuals (W_i - W_j),
   testing how well low-rank adapters (SVD-LoRA) can bridge tied layers.
"""

import json
import os
import time
import numpy as np
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask
from datasets import load_dataset

MODEL_ID = "naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B"
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)


def cosine_sim_batch(a: np.ndarray, b: np.ndarray) -> float:
    # a, b: [N, D]
    num = np.sum(a * b, axis=-1)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12
    return float(np.mean(num / den))


def get_layer_hidden_states(model, token_ids_list):
    """Run forward pass and capture hidden state before each layer and after final layer."""
    n_layers = len(model.layers)
    all_h = [[] for _ in range(n_layers + 1)]

    for ids in token_ids_list:
        x = mx.array([ids], dtype=mx.int32)
        h = model.model.embed_tokens(x)
        mask = create_attention_mask(h, None)
        mx.eval(h)
        all_h[0].append(np.array(h[0].astype(mx.float32)))
        for idx, layer in enumerate(model.layers):
            h = layer(h, mask=mask, cache=None)
            mx.eval(h)
            all_h[idx + 1].append(np.array(h[0].astype(mx.float32)))

    # Concatenate across samples -> [TotalTokens, D]
    return [np.concatenate(hs, axis=0) for hs in all_h]


def compute_layer_diagnostics(states):
    n_layers = len(states) - 1
    metrics = []
    for l in range(n_layers):
        h_in = states[l]
        h_out = states[l + 1]
        delta = h_out - h_in
        cos_sim = cosine_sim_batch(h_in, h_out)
        bi = 1.0 - cos_sim
        in_norm = float(np.mean(np.linalg.norm(h_in, axis=-1)))
        out_norm = float(np.mean(np.linalg.norm(h_out, axis=-1)))
        delta_norm = float(np.mean(np.linalg.norm(delta, axis=-1)))
        rel_update = float(np.mean(np.linalg.norm(delta, axis=-1) / (np.linalg.norm(h_in, axis=-1) + 1e-12)))
        metrics.append({
            "layer": l,
            "cosine_sim": cos_sim,
            "block_influence": bi,
            "in_norm": in_norm,
            "out_norm": out_norm,
            "delta_norm": delta_norm,
            "rel_update": rel_update,
        })
    return metrics


def compute_weight_similarity_and_svd(model):
    n_layers = len(model.layers)
    proj_names = [
        ("self_attn", "q_proj"),
        ("self_attn", "k_proj"),
        ("self_attn", "v_proj"),
        ("self_attn", "o_proj"),
        ("mlp", "gate_proj"),
        ("mlp", "up_proj"),
        ("mlp", "down_proj"),
    ]

    # Collect flattened weight vectors per layer
    layer_vecs = []
    attn_vecs = []
    mlp_vecs = []
    for l in range(n_layers):
        layer = model.layers[l]
        a_parts, m_parts = [], []
        for sub, name in proj_names:
            w = np.array(getattr(getattr(layer, sub), name).weight.astype(mx.float32)).ravel()
            if sub == "self_attn":
                a_parts.append(w)
            else:
                m_parts.append(w)
        av = np.concatenate(a_parts)
        mv = np.concatenate(m_parts)
        attn_vecs.append(av)
        mlp_vecs.append(mv)
        layer_vecs.append(np.concatenate([av, mv]))

    def cos_matrix(vecs):
        mat = np.zeros((n_layers, n_layers), dtype=np.float32)
        norms = [np.linalg.norm(v) + 1e-12 for v in vecs]
        for i in range(n_layers):
            for j in range(n_layers):
                mat[i, j] = float(np.dot(vecs[i], vecs[j]) / (norms[i] * norms[j]))
        return mat

    sim_all = cos_matrix(layer_vecs)
    sim_attn = cos_matrix(attn_vecs)
    sim_mlp = cos_matrix(mlp_vecs)

    # Check SVD energy concentration for residuals in two candidate sharing schemes:
    # 1) P2+C10x2+D2: pair (l, l+10) for l in 2..11
    # 2) P3+C6x3+D3: triplet (l, l+6, l+12) for l in 3..8
    # 3) Adjacent pair (2k, 2k+1) for k in 0..11
    svd_stats = {}
    ranks = [16, 32, 64, 128, 256]

    def eval_svd_energy(pairs, label):
        energy_by_rank = {r: [] for r in ranks}
        for i, j in pairs:
            li, lj = model.layers[i], model.layers[j]
            for sub, name in proj_names:
                wi = np.array(getattr(getattr(li, sub), name).weight.astype(mx.float32))
                wj = np.array(getattr(getattr(lj, sub), name).weight.astype(mx.float32))
                # Residual from average (wi + wj)/2 is (wi - wj)/2 -> same relative spectrum as wi - wj
                diff = wi - wj
                s = np.linalg.svd(diff, compute_uv=False)
                s2 = s ** 2
                total = float(np.sum(s2)) + 1e-12
                for r in ranks:
                    energy_by_rank[r].append(float(np.sum(s2[:r]) / total))
        svd_stats[label] = {str(r): float(np.mean(energy_by_rank[r])) for r in ranks}

    eval_svd_energy([(l, l + 10) for l in range(2, 12)], "middle_cycle_stride10_P2C10x2D2")
    eval_svd_energy([(l, l + 6) for l in range(3, 9)] + [(l + 6, l + 12) for l in range(3, 9)], "middle_cycle_stride6_P3C6x3D3")
    eval_svd_energy([(2 * k, 2 * k + 1) for k in range(12)], "adjacent_pairs_12x2")
    eval_svd_energy([(l, l + 12) for l in range(12)], "full_cycle_stride12_12x2")

    # Also check single-layer weight SVD energy (baseline comparison: how low-rank are weights themselves vs diffs)
    raw_energy = {r: [] for r in ranks}
    for l in [4, 10, 16]:
        layer = model.layers[l]
        for sub, name in proj_names:
            w = np.array(getattr(getattr(layer, sub), name).weight.astype(mx.float32))
            s = np.linalg.svd(w, compute_uv=False)
            s2 = s ** 2
            tot = float(np.sum(s2)) + 1e-12
            for r in ranks:
                raw_energy[r].append(float(np.sum(s2[:r]) / tot))
    svd_stats["raw_single_weight_baseline"] = {str(r): float(np.mean(raw_energy[r])) for r in ranks}

    return sim_all, sim_attn, sim_mlp, svd_stats


def main():
    t0 = time.time()
    print(f"Loading {MODEL_ID}...")
    model, tokenizer = load(MODEL_ID)

    # Load 16 Korean texts (from ko_wikidata) and 16 English texts (from wikitext-2 validation)
    print("Loading diagnostic texts (Korean & English)...")
    ko_ds = load_dataset("maywell/korean_textbooks", "ko_wikidata", split="train")
    ko_texts = [ko_ds[i]["text"] for i in range(0, 64, 4) if len(ko_ds[i]["text"]) > 200][:16]

    en_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    en_texts = [x["text"] for x in en_ds if len(x["text"].strip()) > 300][:16]

    ko_ids = [tokenizer.encode(t)[:256] for t in ko_texts]
    en_ids = [tokenizer.encode(t)[:256] for t in en_texts]

    print(f"Running forward pass on {len(ko_ids)} Korean samples ({sum(len(x) for x in ko_ids)} tokens)...")
    ko_states = get_layer_hidden_states(model, ko_ids)
    ko_metrics = compute_layer_diagnostics(ko_states)

    print(f"Running forward pass on {len(en_ids)} English samples ({sum(len(x) for x in en_ids)} tokens)...")
    en_states = get_layer_hidden_states(model, en_ids)
    en_metrics = compute_layer_diagnostics(en_states)

    # Also compute hidden-state similarity between non-adjacent layers (l -> l+k) on Korean
    n_layers = len(model.layers)
    hidden_sim_mat = np.zeros((n_layers + 1, n_layers + 1), dtype=np.float32)
    for i in range(n_layers + 1):
        for j in range(n_layers + 1):
            hidden_sim_mat[i, j] = cosine_sim_batch(ko_states[i], ko_states[j])

    print("Computing 24x24 weight cosine similarity and residual SVD energy...")
    sim_all, sim_attn, sim_mlp, svd_stats = compute_weight_similarity_and_svd(model)

    print("\n=== Layer-wise Block Influence (BI = 1 - cos(h_l, h_{l+1})) ===")
    print(f"{'Layer':>5} | {'Ko BI':>8} | {'En BI':>8} | {'Ko RelUpd':>9} | {'Ko ||h||':>8} | {'AdjWSim':>8}")
    print("-" * 62)
    for l in range(n_layers):
        adj_w = sim_all[l, l + 1] if l + 1 < n_layers else float("nan")
        print(
            f"{l:>5d} | {ko_metrics[l]['block_influence']:>8.4f} | "
            f"{en_metrics[l]['block_influence']:>8.4f} | "
            f"{ko_metrics[l]['rel_update']:>9.4f} | "
            f"{ko_metrics[l]['out_norm']:>8.2f} | "
            f"{adj_w:>8.4f}"
        )

    print("\n=== Residual SVD Captured Frobenius Energy (%) ===")
    for k, v in svd_stats.items():
        row = " | ".join(f"r={r}: {val*100:5.1f}%" for r, val in v.items())
        print(f"  {k:<32s}: {row}")

    # Summarize layer regions
    early_bi = np.mean([ko_metrics[l]["block_influence"] for l in range(0, 3)])
    mid_bi = np.mean([ko_metrics[l]["block_influence"] for l in range(3, 21)])
    late_bi = np.mean([ko_metrics[l]["block_influence"] for l in range(21, 24)])
    print(f"\nMean Ko Block Influence: Early(0-2)={early_bi:.4f}, Mid(3-20)={mid_bi:.4f}, Late(21-23)={late_bi:.4f}")

    # Find top-6 lowest BI (most redundant/incremental) and highest BI (most critical) layers
    sorted_by_bi = sorted(ko_metrics, key=lambda x: x["block_influence"])
    print("Lowest-BI (most incremental) layers:", [(m["layer"], round(m["block_influence"], 4)) for m in sorted_by_bi[:8]])
    print("Highest-BI (most critical)   layers:", [(m["layer"], round(m["block_influence"], 4)) for m in sorted_by_bi[-6:][::-1]])

    out = {
        "model_id": MODEL_ID,
        "num_layers": n_layers,
        "ko_metrics": ko_metrics,
        "en_metrics": en_metrics,
        "weight_sim_all": sim_all.tolist(),
        "weight_sim_attn": sim_attn.tolist(),
        "weight_sim_mlp": sim_mlp.tolist(),
        "hidden_sim_ko": hidden_sim_mat.tolist(),
        "svd_residual_energy": svd_stats,
        "region_summary": {
            "early_0_2_bi": float(early_bi),
            "mid_3_20_bi": float(mid_bi),
            "late_21_23_bi": float(late_bi),
        },
        "elapsed_sec": time.time() - t0,
    }
    out_path = os.path.join(OUT_DIR, "exp1_diagnostics.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved diagnostics to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
