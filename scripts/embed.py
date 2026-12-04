"""生成した文章を 3 つの多言語埋め込みで数値にする。結果は data/emb/<埋め込み>__<モデル>.npy。
論文は Cohere embed-v4.0・Qwen3-Embedding-0.6B・embeddinggemma-300m。
ここでは手元で動いて利用条件の同意が要らない Qwen3-Embedding-0.6B・bge-m3・multilingual-e5-large を使う。"""
import sys

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from common import DATA, MODELS, read_jsonl

EMBEDDERS = {
    "qwen3": ("Qwen/Qwen3-Embedding-0.6B", 1024, ""),
    "bgem3": ("BAAI/bge-m3", 1024, ""),
    "e5": ("intfloat/multilingual-e5-large", 512, "passage: "),
}
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
OUT = DATA / "emb"
OUT.mkdir(exist_ok=True)

src = sys.argv[1] if len(sys.argv) > 1 else "gen"   # gen_<model>.jsonl を読む
models = sys.argv[2:] or list(MODELS)
for ek, (name, maxlen, prefix) in EMBEDDERS.items():
    m = None
    for mk in models:
        path = DATA / f"{src}_{mk}.jsonl"
        out = OUT / f"{ek}__{src}_{mk}.npy"
        if out.exists() or not path.exists():
            continue
        if m is None:
            m = SentenceTransformer(name, device=DEVICE)
            m.max_seq_length = maxlen
        rows = read_jsonl(path)
        texts = [prefix + (r.get("text") or "") for r in rows]
        # 長さ順に並べて流すと速い
        order = np.argsort([len(t) for t in texts])
        vecs = m.encode([texts[i] for i in order], batch_size=16, normalize_embeddings=True,
                        show_progress_bar=False, convert_to_numpy=True)
        emb = np.zeros_like(vecs)
        emb[order] = vecs
        np.save(out, emb.astype(np.float32))
        print(ek, mk, emb.shape, flush=True)
    del m
