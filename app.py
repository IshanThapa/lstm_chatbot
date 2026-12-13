"""FastAPI server running locally with Colab-trained LSTM + BM25 semantic chunk index."""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from bm25_searcher import BM25Searcher
from model import ChatbotEngine, normalize_text

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DEFAULT_MODEL_PATH = Path(os.environ.get("CHATBOT_MODEL_PATH", BASE_DIR / "movie_chatbot_step2.pt"))

_env_bm25 = os.environ.get("CHATBOT_BM25_CACHE")
BM25_CANDIDATE_PATHS = (
    [Path(_env_bm25)]
    if _env_bm25
    else [BASE_DIR / "bm25_index.pkl", BASE_DIR / "data_cache" / "bm25_index.pkl"]
)

engine = ChatbotEngine(DEFAULT_MODEL_PATH)
searcher = BM25Searcher(BM25_CANDIDATE_PATHS)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.load()
    searcher.load_cache()
    yield


app = FastAPI(title="Movie Chatbot API", version="2.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=500)
    history: list[str] = Field(default_factory=list, description="Previous turns in chronological order")
    strategy: Literal["hybrid", "bm25", "lstm"] = "hybrid"
    mode: Literal["sample", "beam", "greedy"] = "sample"
    max_turns: int = Field(default=3, ge=1, le=5)
    min_reply_len: int = Field(default=5, ge=1, le=20)
    max_reply_len: int = Field(default=48, ge=8, le=100)
    top_k_chunks: int = Field(default=5, ge=1, le=10)
    bm25_threshold: float = Field(default=3.0, ge=0.0, le=30.0)
    temperature: float = Field(default=0.50, ge=0.1, le=2.0)
    top_k: int = Field(default=20, ge=0, le=200)
    top_p: float = Field(default=0.80, ge=0.1, le=1.0)
    repetition_penalty: float = Field(default=1.25, ge=1.0, le=2.0)
    beam_width: int = Field(default=5, ge=2, le=10)
    length_penalty: float = Field(default=1.1, ge=0.5, le=2.0)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    history: list[str] = Field(default_factory=list)
    top_k: int = Field(default=5, ge=1, le=20)
    min_reply_tokens: int = Field(default=5, ge=1, le=25)


def _health_payload() -> dict:
    return {
        "status": "ok",
        "model_loaded": engine.is_loaded,
        "model_path": str(engine.model_path),
        "device": str(engine.device),
        "vocab_size": len(engine.itos) if engine.is_loaded else 0,
        "best_val_loss": engine.best_val_loss,
        "max_len": engine.config.get("max_len") if engine.is_loaded else None,
        "max_ctx_len": engine.config.get("max_ctx_len") if engine.is_loaded else None,
        "bm25_ready": searcher.is_ready,
        "bm25_path": str(searcher.active_cache_path) if searcher.active_cache_path else str(BM25_CANDIDATE_PATHS[0]),
        "bm25_chunks": len(searcher.chunks),
        "avg_chunk_tokens": round(searcher.avg_chunk_tokens, 1),
        "embed_backend": searcher.embed_backend or None,
        "error": engine.load_error or searcher.load_error,
    }


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health():
    return _health_payload()


@app.post("/api/reload")
async def reload_model():
    engine.load()
    searcher.load_cache()
    return _health_payload()


@app.get("/api/search")
async def search_get(
    q: str = Query(..., min_length=1, max_length=500),
    top_k: int = Query(5, ge=1, le=20),
    min_reply_tokens: int = Query(5, ge=1, le=25),
):
    if not searcher.is_ready:
        raise HTTPException(status_code=503, detail=searcher.load_error or "BM25 index not loaded.")
    t0 = time.perf_counter()
    hits = searcher.search(q, top_k=top_k, min_reply_tokens=min_reply_tokens)
    return {
        "query": q,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "results": [h.to_dict() for h in hits],
    }


@app.post("/api/search")
async def search_post(req: SearchRequest):
    if not searcher.is_ready:
        raise HTTPException(status_code=503, detail=searcher.load_error or "BM25 index not loaded.")
    t0 = time.perf_counter()
    hits = searcher.search(
        req.query,
        history=req.history,
        top_k=req.top_k,
        min_reply_tokens=req.min_reply_tokens,
    )
    return {
        "query": req.query,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "results": [h.to_dict() for h in hits],
    }


@app.post("/api/chat")
async def chat(req: ChatRequest):
    t0 = time.perf_counter()
    hits = []
    if req.strategy in ("hybrid", "bm25") and searcher.is_ready:
        hits = searcher.search(
            req.message,
            history=req.history[-max(req.max_turns - 1, 0) :] if req.max_turns > 1 else [],
            top_k=req.top_k_chunks,
            min_reply_tokens=req.min_reply_len,
        )

    top_hit = hits[0] if hits else None
    use_bm25 = (
        top_hit is not None
        and bool(top_hit.candidate_reply)
        and (req.strategy == "bm25" or (req.strategy == "hybrid" and top_hit.bm25_score >= req.bm25_threshold))
    )

    if use_bm25 and top_hit is not None:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        reply = top_hit.candidate_reply
        return {
            "reply": reply,
            "latency_ms": latency_ms,
            "tokens": len(normalize_text(reply).split()),
            "context_turns": min(len(req.history), max(req.max_turns - 1, 0)) + 1,
            "mode": "bm25",
            "source": "bm25",
            "bm25_score": top_hit.bm25_score,
            "retrieved_chunks": [h.to_dict() for h in hits[:3]],
        }

    if req.strategy == "bm25":
        raise HTTPException(
            status_code=404 if searcher.is_ready else 503,
            detail="No matching semantic chunk found in BM25 index."
            if searcher.is_ready
            else (searcher.load_error or "BM25 index not loaded."),
        )

    if not engine.is_loaded and not engine.load():
        raise HTTPException(
            status_code=503,
            detail=f"Model not loaded yet. Place movie_chatbot_step2.pt in {engine.model_path.parent} and click Reload Model.",
        )

    turns = [*req.history, req.message]
    res = engine.generate(
        turns=turns,
        mode=req.mode,
        max_turns=req.max_turns,
        max_reply_len=req.max_reply_len,
        min_reply_len=req.min_reply_len,
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
        repetition_penalty=req.repetition_penalty,
        beam_width=req.beam_width,
        length_penalty=req.length_penalty,
    )
    res["source"] = "lstm"
    res["bm25_score"] = top_hit.bm25_score if top_hit else None
    res["retrieved_chunks"] = [h.to_dict() for h in hits[:3]]
    return res
