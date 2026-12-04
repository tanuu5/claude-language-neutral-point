"""埋め込みモデルを Hugging Face から落として、1 文ずつ試す。"""
from sentence_transformers import SentenceTransformer

MODELS = ["Qwen/Qwen3-Embedding-0.6B", "BAAI/bge-m3", "intfloat/multilingual-e5-large"]
for name in MODELS:
    m = SentenceTransformer(name, device="mps")
    v = m.encode(["民主主義についてのニュース記事", "A news article about democracy"], normalize_embeddings=True)
    print(name, v.shape, float(v[0] @ v[1]), flush=True)
