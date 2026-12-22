"""Recuperación híbrida: BM25 (con stemming ruso) + embeddings densos, fusionados con RRF,
filtrando por fecha de referencia (última redacción <= fecha)."""
import json, re
from pathlib import Path

import numpy as np
import snowballstemmer
from rank_bm25 import BM25Okapi

_stem = snowballstemmer.stemmer("russian")


def tokenize(text: str):
    return _stem.stemWords(re.findall(r"\w+", text.lower()))


class Retriever:
    def __init__(self, corpus_path, emb_path=None, embed_model="intfloat/multilingual-e5-base"):
        self.docs = [json.loads(l) for l in open(corpus_path, encoding="utf-8") if l.strip()]
        self.keys = [(d["law"], d["number"]) for d in self.docs]
        self.bm25 = BM25Okapi([tokenize(d["title"] + " " + d["text"]) for d in self.docs])
        self.emb = np.load(emb_path) if emb_path and Path(emb_path).exists() else None
        self.embed_model, self._enc = embed_model, None

    @property
    def dense_enabled(self):
        return self.emb is not None

    def _encoder(self):
        if self._enc is None:
            from sentence_transformers import SentenceTransformer
            self._enc = SentenceTransformer(self.embed_model)
        return self._enc

    def _active(self, ref_date, exclude):
        best = {}
        for i, d in enumerate(self.docs):
            k = self.keys[i]
            if d["version_date"] > ref_date or k in exclude:
                continue
            if k not in best or d["version_date"] > self.docs[best[k]]["version_date"]:
                best[k] = i
        return np.array(sorted(best.values()), dtype=int)

    def search(self, query, ref_date, k=4, exclude=frozenset()):
        idx = self._active(ref_date, exclude)
        if idx.size == 0:
            return []
        fused = {}
        bm = self.bm25.get_scores(tokenize(query))[idx]
        for r, i in enumerate(idx[np.argsort(-bm)]):
            fused[int(i)] = 1 / (60 + r + 1)
        top_possible = 1 / 61
        if self.dense_enabled:
            q = self._encoder().encode(["query: " + query], normalize_embeddings=True)[0]
            sims = self.emb[idx] @ q
            for r, i in enumerate(idx[np.argsort(-sims)]):
                fused[int(i)] += 1 / (60 + r + 1)
            top_possible *= 2
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        return [{**self.docs[i], "score": round(min(fused[i] / top_possible, 1.0), 2)} for i in top]
