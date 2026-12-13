"""Okapi BM25 similarity searcher over Colab-built semantic chunks."""

from __future__ import annotations

import pickle
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from rank_bm25 import BM25Okapi

from model import normalize_text

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "had", "has", "have", "he", "her", "hers", "him", "his", "i", "if", "in",
    "into", "is", "it", "its", "me", "my", "no", "not", "of", "on", "or",
    "our", "ours", "she", "so", "that", "the", "their", "them", "they", "this",
    "to", "us", "was", "we", "were", "what", "when", "where", "which", "who",
    "why", "will", "with", "you", "your", "yours",
}
PUNCT_RE = re.compile(r"^[.!?,/'()]+$")


def bm25_tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    """Normalize and tokenize text for Okapi BM25 scoring."""
    raw = [t for t in normalize_text(text).split() if not PUNCT_RE.match(t)]
    if not drop_stopwords:
        return raw
    filtered = [t for t in raw if t not in STOPWORDS]
    return filtered if filtered else raw


@dataclass
class SearchHit:
    chunk_id: int
    movie_id: str
    bm25_score: float
    token_count: int
    speakers: list[str]
    matched_prompt: str
    candidate_reply: str
    chunk_text: str

    def to_dict(self) -> dict:
        return asdict(self)


class BM25Searcher:
    """Loads a Colab-exported semantic-chunk BM25 index and runs two-stage retrieval."""

    def __init__(self, cache_paths: Sequence[str | Path]):
        self.cache_paths = [Path(p) for p in cache_paths]
        self.active_cache_path: Path | None = None
        self.chunks: list[dict] = []
        self.tokenized_chunks: list[list[str]] = []
        self.bm25: BM25Okapi | None = None
        self.embed_backend: str = ""
        self.load_error: str | None = None

    @property
    def is_ready(self) -> bool:
        return self.bm25 is not None and len(self.chunks) > 0

    @property
    def avg_chunk_tokens(self) -> float:
        if not self.chunks:
            return 0.0
        return sum(int(c.get("token_count", 0)) for c in self.chunks) / len(self.chunks)

    def load_cache(self) -> bool:
        target = next((p for p in self.cache_paths if p.exists()), None)
        if target is None:
            self.bm25 = None
            self.active_cache_path = None
            expected = " or ".join(str(p) for p in self.cache_paths)
            self.load_error = f"BM25 index not found. Place bm25_index.pkl from Colab at {expected}"
            return False
        try:
            with target.open("rb") as f:
                payload = pickle.load(f)
            self.chunks = [dict(c) for c in payload["chunks"]]
            self.tokenized_chunks = payload["tokenized_chunks"]
            self.bm25 = BM25Okapi(self.tokenized_chunks)
            self.embed_backend = str(payload.get("embed_backend", "colab"))
            self.active_cache_path = target
            self.load_error = None
            return True
        except Exception as exc:
            self.bm25 = None
            self.active_cache_path = None
            self.load_error = str(exc)
            return False

    def search(
        self,
        query: str,
        history: Sequence[str] = (),
        top_k: int = 5,
        min_reply_tokens: int = 5,
    ) -> list[SearchHit]:
        if not self.is_ready or self.bm25 is None:
            return []

        q_tokens = bm25_tokenize(query)
        hist_tokens: list[str] = []
        for h in history[-4:]:
            hist_tokens.extend(bm25_tokenize(h))
        combined_query = q_tokens * 2 + hist_tokens
        if not combined_query:
            combined_query = bm25_tokenize(query, drop_stopwords=False)
        if not combined_query:
            return []

        scores = self.bm25.get_scores(combined_query)
        pool_size = min(len(self.chunks), max(top_k * 4, 20))
        top_indices = scores.argpartition(-pool_size)[-pool_size:]
        top_indices = top_indices[scores[top_indices].argsort()[::-1]]

        # Stage 2: align the query against turn pairs inside the top semantic chunks
        turn_docs: list[list[str]] = []
        turn_meta: list[tuple[int, str, str, int]] = []

        for c_idx in top_indices:
            c_idx_int = int(c_idx)
            chunk = self.chunks[c_idx_int]
            turns = chunk.get("turns", [])
            for j in range(len(turns) - 1):
                prompt_text = turns[j]["text"]
                reply_parts = [turns[j + 1]["text"]]
                responder = turns[j + 1]["speaker"]
                k = j + 2
                while k < len(turns) and turns[k]["speaker"] == responder and len(reply_parts) < 3:
                    reply_parts.append(turns[k]["text"])
                    k += 1
                reply_text = " ".join(reply_parts)
                reply_tok_len = len(normalize_text(reply_text).split())
                t_toks = bm25_tokenize(prompt_text) or bm25_tokenize(prompt_text, drop_stopwords=False)
                if t_toks:
                    turn_docs.append(t_toks)
                    turn_meta.append((c_idx_int, prompt_text, reply_text, reply_tok_len))

        best_per_chunk: dict[int, tuple[float, str, str]] = {}
        if turn_docs:
            turn_bm25 = BM25Okapi(turn_docs)
            t_query = q_tokens if q_tokens else combined_query
            t_scores = turn_bm25.get_scores(t_query)
            for idx, (c_idx_int, prompt_text, reply_text, reply_tok_len) in enumerate(turn_meta):
                length_bonus = 1.0 if reply_tok_len >= min_reply_tokens else 0.45
                if reply_tok_len > 60:
                    length_bonus *= 0.9
                combined_score = (float(t_scores[idx]) * 1.5 + float(scores[c_idx_int]) * 0.35) * length_bonus
                prev = best_per_chunk.get(c_idx_int)
                if prev is None or combined_score > prev[0]:
                    best_per_chunk[c_idx_int] = (combined_score, prompt_text, reply_text)

        hits: list[SearchHit] = []
        for c_idx in top_indices:
            c_idx_int = int(c_idx)
            chunk_score = float(scores[c_idx_int])
            if len(self.chunks) > 3 and chunk_score <= 0.0:
                continue
            chunk = self.chunks[c_idx_int]
            turns = chunk.get("turns", [])
            matched_prompt, candidate_reply = "", ""
            if c_idx_int in best_per_chunk:
                _, matched_prompt, candidate_reply = best_per_chunk[c_idx_int]
            elif len(turns) >= 2:
                matched_prompt = turns[-2]["text"]
                candidate_reply = turns[-1]["text"]

            hits.append(
                SearchHit(
                    chunk_id=int(chunk.get("chunk_id", c_idx_int)),
                    movie_id=str(chunk.get("movie_id", "")),
                    bm25_score=round(chunk_score, 3),
                    token_count=int(chunk.get("token_count", 0)),
                    speakers=list(chunk.get("speakers", [])),
                    matched_prompt=matched_prompt,
                    candidate_reply=candidate_reply,
                    chunk_text=str(chunk.get("text", "")),
                )
            )

        hits.sort(
            key=lambda h: (
                h.bm25_score * (1.0 if len(normalize_text(h.candidate_reply).split()) >= min_reply_tokens else 0.6)
            ),
            reverse=True,
        )
        return hits[:top_k]
