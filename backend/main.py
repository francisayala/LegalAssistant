"""Arranque (desde la raíz del proyecto):  uvicorn backend.main:app --reload --port 8000"""
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from . import llm
from .pipeline import run_query
from .rag import Retriever
from .schemas import QueryRequest, QueryResponse

ROOT = Path(__file__).resolve().parents[1]
state: dict = {}


@asynccontextmanager
async def lifespan(app):
    corpus = Path(os.getenv("CORPUS_PATH", ROOT / "data/processed/corpus.jsonl"))
    if not corpus.exists():
        raise RuntimeError(f"Falta {corpus}. Ejecuta data/scripts/build_corpus.py primero.")
    state["retriever"] = Retriever(
        corpus, ROOT / "data/processed/embeddings.npy", os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-base")
    )
    yield


app = FastAPI(title="Russian Legal Assistant API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"], allow_headers=["*"],
)


@app.get("/api/health")
def health():
    r = state["retriever"]
    return {"ok": True, "articles": len(r.docs), "dense": r.dense_enabled, "llm_mode": llm.LLM_MODE, "llm_url_set": bool(llm.LLM_URL)}


@app.post("/api/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    try:
        return await run_query(req, state["retriever"])
    except llm.LLMUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))
