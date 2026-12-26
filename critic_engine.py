"""Movie Critic persona engine combining Langfuse versioned prompts, BM25 grounding, and Colab LLM / API / LSTM."""

from __future__ import annotations

import os
import time
from typing import Any, Sequence

import httpx

from bm25_searcher import SearchHit
from model import ChatbotEngine, normalize_text
from prompt_manager import PromptManager, ResolvedPrompt


def _format_history(history: Sequence[str]) -> str:
    clean = [h.strip() for h in history if h and h.strip()]
    if not clean:
        return "None"
    lines = []
    for idx, text in enumerate(clean):
        role = "User" if idx % 2 == 0 else "Critic"
        lines.append(f"{role}: {text}")
    return "\n".join(lines)


def _format_chunks(hits: Sequence[SearchHit]) -> str:
    if not hits:
        return "None"
    blocks = []
    for idx, h in enumerate(hits[:3], start=1):
        speakers = ", ".join(h.speakers) if h.speakers else "Unknown"
        blocks.append(
            f"[Scene {idx} | Movie {h.movie_id} | Speakers: {speakers} | BM25={h.bm25_score}]\n{h.chunk_text}"
        )
    return "\n\n".join(blocks)


class CriticEngine:
    """Executes the Langfuse-versioned Movie Critic persona with Colab small-LLM, API, or local fallback."""

    def __init__(self, prompt_manager: PromptManager, chatbot_engine: ChatbotEngine):
        self.prompt_manager = prompt_manager
        self.chatbot_engine = chatbot_engine
        self.runtime_colab_url: str | None = None

    @property
    def colab_llm_url(self) -> str | None:
        url = (self.runtime_colab_url or os.environ.get("COLAB_LLM_URL") or "").strip()
        return url.rstrip("/") if url else None

    @property
    def has_gemini_key(self) -> bool:
        return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))

    @property
    def has_openai_key(self) -> bool:
        return bool(os.environ.get("OPENAI_API_KEY"))

    @property
    def llm_configured(self) -> bool:
        return bool(self.colab_llm_url) or self.has_gemini_key or self.has_openai_key

    def _call_openai_compatible(
        self,
        messages: list[dict[str, str]],
        config: dict[str, Any],
        base_url: str,
        api_key: str,
        default_model: str,
    ) -> tuple[str, dict[str, int], str]:
        model_name = str(config.get("model", default_model))
        temperature = float(config.get("temperature", 0.7))
        max_tokens = int(config.get("max_output_tokens", 512))

        endpoint = base_url.rstrip("/")
        if not endpoint.endswith("/chat/completions"):
            if not endpoint.endswith("/v1"):
                endpoint = f"{endpoint}/v1"
            endpoint = f"{endpoint}/chat/completions"

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        with httpx.Client(timeout=90.0) as client:
            resp = client.post(endpoint, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        choices = data.get("choices") or []
        text = ""
        if choices:
            text = (choices[0].get("message", {}).get("content") or "").strip()
        usage: dict[str, int] = {}
        raw_usage = data.get("usage") or {}
        if raw_usage.get("prompt_tokens") is not None:
            usage["input"] = int(raw_usage["prompt_tokens"])
        if raw_usage.get("completion_tokens") is not None:
            usage["output"] = int(raw_usage["completion_tokens"])
        returned_model = str(data.get("model") or model_name)
        return text, usage, returned_model

    def _call_gemini(self, messages: list[dict[str, str]], config: dict[str, Any]) -> tuple[str, dict[str, int]]:
        from google import genai
        from google.genai import types

        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY / GOOGLE_API_KEY is not set.")

        model_name = str(config.get("model", "gemini-2.5-flash"))
        temperature = float(config.get("temperature", 0.7))
        max_tokens = int(config.get("max_output_tokens", 512))

        system_parts = [m["content"] for m in messages if m.get("role") == "system"]
        user_parts = [m["content"] for m in messages if m.get("role") != "system"]

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents="\n\n".join(user_parts),
            config=types.GenerateContentConfig(
                system_instruction="\n\n".join(system_parts) if system_parts else None,
                temperature=temperature,
                max_output_tokens=max_tokens,
            ),
        )
        text = (getattr(response, "text", None) or "").strip()
        usage: dict[str, int] = {}
        meta = getattr(response, "usage_metadata", None)
        if meta is not None:
            if getattr(meta, "prompt_token_count", None) is not None:
                usage["input"] = int(meta.prompt_token_count)
            if getattr(meta, "candidates_token_count", None) is not None:
                usage["output"] = int(meta.candidates_token_count)
        return text, usage

    def _call_openai(self, messages: list[dict[str, str]], config: dict[str, Any]) -> tuple[str, dict[str, int]]:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set.")
        base_url = os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        text, usage, _ = self._call_openai_compatible(messages, config, base_url, api_key, "gpt-4o-mini")
        return text, usage

    def _invoke_llm(self, resolved: ResolvedPrompt, colab_url_override: str | None = None) -> tuple[str, dict[str, int], str]:
        provider = str(resolved.config.get("provider", "")).lower()
        explicit_override = bool(colab_url_override and colab_url_override.strip())
        effective_colab = (colab_url_override or "").strip().rstrip("/") or self.colab_llm_url

        use_colab = bool(effective_colab) and (
            explicit_override
            or provider in ("colab", "colab_llm", "auto", "")
            or (provider == "gemini" and not self.has_gemini_key)
            or (provider == "openai" and not self.has_openai_key)
        )
        if use_colab and effective_colab:
            colab_model = os.environ.get("COLAB_LLM_MODEL") or str(resolved.config.get("colab_model", "Qwen/Qwen2.5-3B-Instruct"))
            cfg = {**resolved.config, "model": colab_model}
            return self._call_openai_compatible(
                resolved.messages,
                cfg,
                base_url=effective_colab,
                api_key=os.environ.get("COLAB_LLM_API_KEY", "colab-local"),
                default_model=colab_model,
            )

        if provider == "openai" or (not self.has_gemini_key and self.has_openai_key):
            reply, usage = self._call_openai(resolved.messages, resolved.config)
            return reply, usage, str(resolved.config.get("model", "gpt-4o-mini"))

        if self.has_gemini_key:
            model_name = str(resolved.config.get("model", "gemini-2.5-flash"))
            reply, usage = self._call_gemini(resolved.messages, resolved.config)
            return reply, usage, model_name

        if effective_colab:
            colab_model = os.environ.get("COLAB_LLM_MODEL") or str(resolved.config.get("colab_model", "Qwen/Qwen2.5-3B-Instruct"))
            cfg = {**resolved.config, "model": colab_model}
            return self._call_openai_compatible(
                resolved.messages,
                cfg,
                base_url=effective_colab,
                api_key=os.environ.get("COLAB_LLM_API_KEY", "colab-local"),
                default_model=colab_model,
            )

        raise RuntimeError("No COLAB_LLM_URL, GEMINI_API_KEY, or OPENAI_API_KEY configured.")

    def generate(
        self,
        message: str,
        history: Sequence[str] = (),
        hits: Sequence[SearchHit] = (),
        prompt_label: str | None = None,
        prompt_version: int | None = None,
        colab_llm_url: str | None = None,
        max_turns: int = 3,
        min_reply_len: int = 5,
        max_reply_len: int = 48,
        mode: str = "sample",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        trimmed_hist = list(history[-max(max_turns - 1, 0) :] if max_turns > 1 else [])

        lstm_draft = "None"
        if self.chatbot_engine.is_loaded:
            try:
                draft_res = self.chatbot_engine.generate(
                    turns=[*trimmed_hist, message],
                    mode=mode,
                    max_turns=max_turns,
                    min_reply_len=min_reply_len,
                    max_reply_len=min(max_reply_len, 32),
                )
                lstm_draft = draft_res["reply"]
            except Exception:
                lstm_draft = "None"

        resolved = self.prompt_manager.resolve_prompt(
            variables={
                "history": _format_history(trimmed_hist),
                "retrieved_chunks": _format_chunks(hits),
                "lstm_draft": lstm_draft,
                "user_message": message,
            },
            label=prompt_label,
            version=prompt_version,
        )

        trace_id: str | None = None
        llm_error: str | None = None
        reply_text = ""
        effective_colab = (colab_llm_url or "").strip().rstrip("/") or self.colab_llm_url
        has_any_llm = bool(effective_colab) or self.llm_configured
        model_used = (
            (os.environ.get("COLAB_LLM_MODEL") or "Qwen/Qwen2.5-3B-Instruct")
            if effective_colab
            else str(resolved.config.get("model", "gemini-2.5-flash"))
        )
        source = "critic_llm"

        lf_client = self.prompt_manager.get_client()
        if has_any_llm:
            if lf_client is not None and hasattr(lf_client, "start_as_current_observation"):
                try:
                    with lf_client.start_as_current_observation(
                        as_type="generation",
                        name="movie-critic-generation",
                        model=model_used,
                        input=resolved.messages,
                        prompt=resolved.raw_prompt,
                        model_parameters={
                            "temperature": float(resolved.config.get("temperature", 0.7)),
                            "max_output_tokens": int(resolved.config.get("max_output_tokens", 512)),
                        },
                        metadata={
                            "prompt_name": resolved.name,
                            "prompt_version": resolved.version,
                            "prompt_label": resolved.label,
                            "prompt_source": resolved.source,
                            "bm25_hits": len(hits),
                            "colab_hosted": bool(effective_colab),
                        },
                    ) as gen:
                        trace_id = getattr(gen, "trace_id", None)
                        reply_text, usage, model_used = self._invoke_llm(resolved, colab_url_override=effective_colab)
                        if hasattr(gen, "update"):
                            gen.update(output=reply_text, usage_details=usage or None, model=model_used)
                except Exception as exc:
                    llm_error = str(exc)
            else:
                try:
                    reply_text, _usage, model_used = self._invoke_llm(resolved, colab_url_override=effective_colab)
                except Exception as exc:
                    llm_error = str(exc)
        else:
            llm_error = "No COLAB_LLM_URL, GEMINI_API_KEY, or OPENAI_API_KEY configured."

        if not reply_text:
            source = "critic_fallback"
            if hits and hits[0].candidate_reply:
                top = hits[0]
                speakers = ", ".join(top.speakers) if top.speakers else "Character"
                reply_text = (
                    f"[Critic Fallback · Prompt {resolved.name} v{resolved.version or '?'}] "
                    f"That echoes a classic exchange in movie {top.movie_id} ({speakers}): "
                    f"\"{top.candidate_reply}\""
                )
            elif lstm_draft != "None":
                reply_text = (
                    f"[Critic Fallback · Prompt {resolved.name} v{resolved.version or '?'}] "
                    f"{lstm_draft}"
                )
            else:
                reply_text = (
                    f"[Critic Fallback · Prompt {resolved.name} v{resolved.version or '?'}] "
                    "Connect your Colab small-LLM URL (or set GEMINI_API_KEY) to enable full Movie Critic replies."
                )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "reply": reply_text,
            "latency_ms": latency_ms,
            "tokens": len(normalize_text(reply_text).split()),
            "context_turns": len(trimmed_hist) + 1,
            "mode": "critic",
            "source": source,
            "bm25_score": hits[0].bm25_score if hits else None,
            "retrieved_chunks": [h.to_dict() for h in hits[:3]],
            "prompt_name": resolved.name,
            "prompt_version": resolved.version,
            "prompt_label": resolved.label,
            "prompt_source": resolved.source,
            "llm_model": model_used if source == "critic_llm" else None,
            "trace_id": trace_id,
            "error": llm_error or resolved.error,
        }
