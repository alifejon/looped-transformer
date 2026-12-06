"""
Uptraining Corpus Preparation for Standard -> Looped Transformer Conversion.

Creates a deterministic, disk-cached token chunk dataset (seq_len=512) strictly
disjoint from ALL evaluation benchmarks:
- 50% Korean Encyclopedic/Textbook prose : maywell/korean_textbooks (ko_wikidata, indices 0..40000; eval uses last 400!)
- 20% Korean Instruction & QA            : beomi/KoAlpaca-v1.1a
- 15% Korean STEM / Logical Reasoning    : kyujinpy/KOpen-platypus
- 15% English General Prose              : Salesforce/wikitext (wikitext-2-raw-v1, train split; eval uses test!)
"""

import os
import time
import numpy as np
from datasets import load_dataset

CACHE_PATH = "results/uptrain_chunks_512.npy"


def build_or_load_uptrain_chunks(tokenizer, seq_len: int = 512, max_chunks: int = 12000, seed: int = 42) -> np.ndarray:
    """Return int32 numpy array of shape [N_chunks, seq_len] (~6.1M tokens)."""
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    if os.path.exists(CACHE_PATH):
        arr = np.load(CACHE_PATH)
        if arr.shape[1] == seq_len and arr.shape[0] >= min(max_chunks, 1000):
            print(f"Loaded cached uptraining chunks from {CACHE_PATH}: {arr.shape} ({arr.size/1e6:.2f}M tokens)")
            return arr[:max_chunks]

    t0 = time.time()
    print(f"Building disjoint uptraining token corpus (target {max_chunks} x {seq_len} = {max_chunks*seq_len/1e6:.2f}M tokens)...")
    eos = tokenizer.eos_token_id
    rng = np.random.default_rng(seed)

    def pack_texts(texts, target_chunks):
        buf = []
        chunks = []
        for txt in texts:
            if not txt or len(txt.strip()) < 20:
                continue
            ids = tokenizer.encode(txt)
            buf.extend(ids)
            if eos is not None:
                buf.append(eos)
            while len(buf) >= seq_len:
                chunks.append(buf[:seq_len])
                buf = buf[seq_len:]
                if len(chunks) >= target_chunks:
                    return chunks
        return chunks

    n_wiki_ko = int(max_chunks * 0.50)
    n_alpaca = int(max_chunks * 0.20)
    n_platypus = int(max_chunks * 0.15)
    n_wiki_en = max_chunks - n_wiki_ko - n_alpaca - n_platypus

    # 1. Korean Wiki/Textbooks (strictly head slice 0..40000; eval uses last 400 of 127614)
    print(f"  Packing Korean Wiki/Textbooks ({n_wiki_ko} chunks)...")
    ds_ko = load_dataset("maywell/korean_textbooks", "ko_wikidata", split="train")
    ko_indices = rng.permutation(40000)
    ko_texts = (ds_ko[int(i)]["text"] for i in ko_indices)
    ch_ko = pack_texts(ko_texts, n_wiki_ko)

    # 2. KoAlpaca-v1.1a
    print(f"  Packing KoAlpaca-v1.1a ({n_alpaca} chunks)...")
    ds_alp = load_dataset("beomi/KoAlpaca-v1.1a", split="train")
    alp_idx = rng.permutation(len(ds_alp))
    alp_texts = (
        f"질문: {ds_alp[int(i)]['instruction']}\n답변: {ds_alp[int(i)]['output']}"
        for i in alp_idx
    )
    ch_alp = pack_texts(alp_texts, n_alpaca)

    # 3. KOpen-platypus (Korean STEM & Reasoning)
    print(f"  Packing KOpen-platypus ({n_platypus} chunks)...")
    ds_pl = load_dataset("kyujinpy/KOpen-platypus", split="train")
    pl_idx = rng.permutation(len(ds_pl))
    def fmt_pl(row):
        inp = (row.get("input") or "").strip()
        if inp:
            return f"질문: {row['instruction']}\n입력: {inp}\n답변: {row['output']}"
        return f"질문: {row['instruction']}\n답변: {row['output']}"
    pl_texts = (fmt_pl(ds_pl[int(i)]) for i in pl_idx)
    ch_pl = pack_texts(pl_texts, n_platypus)

    # 4. English WikiText-2 train (strictly train split; eval uses test split)
    print(f"  Packing English WikiText-2 train ({n_wiki_en} chunks)...")
    ds_en = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    en_texts = [x["text"] for x in ds_en if len(x["text"].strip()) > 30]
    rng.shuffle(en_texts)
    ch_en = pack_texts(en_texts, n_wiki_en)

    all_chunks = ch_ko + ch_alp + ch_pl + ch_en
    arr = np.array(all_chunks, dtype=np.int32)
    perm = rng.permutation(len(arr))
    arr = arr[perm]
    np.save(CACHE_PATH, arr)
    print(
        f"Built & saved {arr.shape[0]} chunks ({arr.size/1e6:.2f}M tokens) in {time.time()-t0:.1f}s: "
        f"KoWiki={len(ch_ko)}, KoAlpaca={len(ch_alp)}, KOpenPlatypus={len(ch_pl)}, EnWiki={len(ch_en)}"
    )
    return arr


if __name__ == "__main__":
    from mlx_lm import load
    _, tok = load("naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B")
    build_or_load_uptrain_chunks(tok)
