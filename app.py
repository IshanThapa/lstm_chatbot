"""FastAPI server for the Langfuse-versioned Movie Critic + BM25 + BiLSTM Chatbot."""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from artifact_loader import ArtifactDownloader
from bm25_searcher import BM25Searcher
from critic_engine import CriticEngine
from model import ChatbotEngine, normalize_text
from prompt_manager import PromptManager

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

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
prompt_manager = PromptManager()
critic_engine = CriticEngine(prompt_manager=prompt_manager, chatbot_engine=engine)
downloader = ArtifactDownloader()


def _load_local_artifacts() -> None:
    engine.load()
    searcher.load_cache()


def _trigger_remote_downloads() -> bool:
    return downloader.start_background(
        model_url=os.environ.get("MODEL_DOWNLOAD_URL"),
        model_dest=DEFAULT_MODEL_PATH,
        bm25_url=os.environ.get("BM25_DOWNLOAD_URL"),
        bm25_dest=BM25_CANDIDATE_PATHS[0],
        on_complete=_load_local_artifacts,
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_dotenv(BASE_DIR / ".env", override=False)
    _load_local_artifacts()
    _trigger_remote_downloads()
    prompt_manager.inspect_prompt()
    yield


app = FastAPI(title="CineCritique Movie Chatbot API", version="3.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=500)
    history: list[str] = Field(default_factory=list, description="Previous turns in chronological order")
    strategy: Literal["critic", "hybrid", "bm25", "lstm"] = "critic"
    mode: Literal["sample", "beam", "greedy"] = "sample"
    prompt_label: str = Field(default="production", min_length=1, max_length=64)
    prompt_version: int | None = Field(default=None, ge=1)
    colab_llm_url: str | None = Field(default=None, max_length=300)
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
    resolved = prompt_manager.last_resolved or prompt_manager.resolve_prompt()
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
        "langfuse_connected": prompt_manager.is_connected,
        "active_prompt_name": resolved.name,
        "active_prompt_version": resolved.version,
        "active_prompt_label": resolved.label,
        "active_prompt_source": resolved.source,
        "llm_configured": critic_engine.llm_configured,
        "colab_llm_url": critic_engine.colab_llm_url,
        "llm_model": os.environ.get("COLAB_LLM_MODEL", resolved.config.get("colab_model"))
        if critic_engine.colab_llm_url
        else resolved.config.get("model"),
        "artifact_download_status": downloader.status,
        "artifact_download_error": downloader.error,
        "model_download_configured": bool((os.environ.get("MODEL_DOWNLOAD_URL") or "").strip()),
        "bm25_download_configured": bool((os.environ.get("BM25_DOWNLOAD_URL") or "").strip()),
        "error": downloader.error or engine.load_error or searcher.load_error or prompt_manager.init_error,
    }


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health():
    return _health_payload()


@app.post("/api/reload")
async def reload_model():
    load_dotenv(BASE_DIR / ".env", override=True)
    _load_local_artifacts()
    _trigger_remote_downloads()
    prompt_manager.reset_client()
    prompt_manager.inspect_prompt()
    return _health_payload()


@app.get("/api/prompts")
async def inspect_prompts(
    label: str = Query("production", min_length=1, max_length=64),
    version: int | None = Query(None, ge=1),
):
    return prompt_manager.inspect_prompt(label=label, version=version)


@app.post("/api/prompts/seed")
async def seed_prompts():
    try:
        return prompt_manager.seed_versions()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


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
    if req.strategy in ("critic", "hybrid", "bm25") and searcher.is_ready:
        hits = searcher.search(
            req.message,
            history=req.history[-max(req.max_turns - 1, 0) :] if req.max_turns > 1 else [],
            top_k=req.top_k_chunks,
            min_reply_tokens=req.min_reply_len,
        )

    if req.strategy == "critic":
        if not engine.is_loaded:
            engine.load()
        if req.colab_llm_url:
            critic_engine.runtime_colab_url = req.colab_llm_url.strip()
        return critic_engine.generate(
            message=req.message,
            history=req.history,
            hits=hits,
            prompt_label=req.prompt_label,
            prompt_version=req.prompt_version,
            colab_llm_url=req.colab_llm_url,
            max_turns=req.max_turns,
            min_reply_len=req.min_reply_len,
            max_reply_len=req.max_reply_len,
            mode=req.mode,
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
        if downloader.status == "downloading":
            detail = "Model checkpoint is downloading in the background. Please wait a few seconds and retry."
        elif (os.environ.get("MODEL_DOWNLOAD_URL") or "").strip():
            detail = f"Model not loaded yet ({downloader.error or engine.load_error}). Click Reload Model to retry download."
        else:
            detail = (
                "LSTM checkpoint (movie_chatbot_step2.pt) is not available on this server. "
                "Use Critic mode with a Colab LLM URL or API key, or set MODEL_DOWNLOAD_URL in environment variables."
            )
        raise HTTPException(status_code=503, detail=detail)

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
