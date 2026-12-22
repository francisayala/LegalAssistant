"""Calcula embeddings del corpus (local, CPU basta). Salida: data/processed/embeddings.npy"""
import json, os
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
model = SentenceTransformer(os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-base"))
docs = [json.loads(l) for l in open(ROOT / "data/processed/corpus.jsonl", encoding="utf-8")]
texts = ["passage: " + d["title"] + "\n" + d["text"][:1500] for d in docs]
emb = model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=True)
np.save(ROOT / "data/processed/embeddings.npy", emb.astype("float32"))
print("embeddings:", emb.shape)
