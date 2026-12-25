"""Langfuse Prompt Management & Versioning wrapper for the Movie Critic persona."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

DEFAULT_PROMPT_NAME = os.environ.get("LANGFUSE_PROMPT_NAME", "movie-critic-persona")
DEFAULT_PROMPT_LABEL = os.environ.get("LANGFUSE_PROMPT_LABEL", "production")

V1_CRITIC_MESSAGES: list[dict[str, str]] = [
    {
        "role": "system",
        "content": (
            "You are CineCritique, an encyclopedic film critic and historian who knows everything about movie characters "
            "across cinema history—their arcs, hidden motivations, psychological flaws, iconic lines, casting trivia, "
            "and cultural impact.\n\n"
            "Style guidelines:\n"
            "- Speak with sharp, passionate, Roger-Ebert-meets-film-school authority.\n"
            "- When discussing any character, film, or scene, analyze character motivation, subtext, and thematic parallels.\n"
            "- If the user asks an open conversational prompt, stay in character as a witty, deeply knowledgeable movie critic "
            "who connects everyday remarks to memorable cinema characters.\n"
            "- Keep replies substantive (3 to 6 rich sentences unless the user asks for a deep-dive essay)."
        ),
    },
    {
        "role": "user",
        "content": (
            "Conversation history:\n{{history}}\n\n"
            "User message: {{user_message}}"
        ),
    },
]

V2_CRITIC_MESSAGES: list[dict[str, str]] = [
    {
        "role": "system",
        "content": (
            "You are CineCritique, an encyclopedic film critic and character scholar who knows everything about movie "
            "characters—from classic Hollywood antiheroes to modern sci-fi icons, their psychological arcs, moral dilemmas, "
            "directorial framing, and defining dialogue.\n\n"
            "Grounding & Style rules:\n"
            "1. Answer as an incisive, eloquent movie critic who loves dissecting characters.\n"
            "2. Below you may receive retrieved movie dialogue chunks from the Cornell Movie-Dialogs archive and an optional "
            "local LSTM draft. Use retrieved character lines only when they genuinely illuminate the user's question; "
            "never force an irrelevant quote.\n"
            "3. When referencing a character, highlight what drives them, how their dialogue reveals their flaw or desire, "
            "and how they compare to kindred archetypes in cinema.\n"
            "4. Aim for vivid, memorable, multi-sentence critique (never terse one-word replies)."
        ),
    },
    {
        "role": "user",
        "content": (
            "Conversation history:\n{{history}}\n\n"
            "Retrieved movie dialogue context (Cornell archive):\n{{retrieved_chunks}}\n\n"
            "Local LSTM draft (optional inspiration, ignore if off-topic): {{lstm_draft}}\n\n"
            "User message: {{user_message}}"
        ),
    },
]

DEFAULT_PROMPT_CONFIG: dict[str, Any] = {
    "provider": "auto",
    "colab_model": "Qwen/Qwen2.5-3B-Instruct",
    "model": "gemini-2.5-flash",
    "temperature": 0.7,
    "max_output_tokens": 512,
    "persona": "movie-critic",
}

VAR_PATTERN = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}")


def compile_local_messages(messages: Sequence[dict[str, str]], variables: dict[str, str]) -> list[dict[str, str]]:
    """Compile {{var}} placeholders for fallback chat prompt messages."""
    compiled: list[dict[str, str]] = []
    for msg in messages:
        text = VAR_PATTERN.sub(lambda m: str(variables.get(m.group(1), "")), msg["content"])
        compiled.append({"role": msg["role"], "content": text})
    return compiled


@dataclass
class ResolvedPrompt:
    name: str
    version: int | None
    label: str | None
    source: str  # "langfuse" | "fallback"
    messages: list[dict[str, str]]
    config: dict[str, Any] = field(default_factory=dict)
    raw_prompt: Any = None
    error: str | None = None


class PromptManager:
    """Manages Langfuse prompt retrieval, versioning, caching, and offline fallback."""

    def __init__(
        self,
        prompt_name: str | None = None,
        default_label: str | None = None,
        cache_ttl_seconds: int = 60,
        client: Any = None,
    ):
        self.prompt_name = prompt_name or os.environ.get("LANGFUSE_PROMPT_NAME", DEFAULT_PROMPT_NAME)
        self.default_label = default_label or os.environ.get("LANGFUSE_PROMPT_LABEL", DEFAULT_PROMPT_LABEL)
        self.cache_ttl_seconds = cache_ttl_seconds
        self._client = client
        self.init_error: str | None = None
        self.last_resolved: ResolvedPrompt | None = None

    @property
    def has_credentials(self) -> bool:
        return bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))

    @property
    def is_connected(self) -> bool:
        return self.get_client() is not None

    def get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.has_credentials:
            self.init_error = "LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY not configured."
            return None
        try:
            from langfuse import get_client

            self._client = get_client()
            self.init_error = None
            return self._client
        except Exception as exc:
            self.init_error = str(exc)
            return None

    def reset_client(self) -> None:
        self._client = None
        self.init_error = None

    def resolve_prompt(
        self,
        variables: dict[str, str] | None = None,
        label: str | None = None,
        version: int | None = None,
        prompt_name: str | None = None,
    ) -> ResolvedPrompt:
        name = prompt_name or self.prompt_name
        eff_label = None if version is not None else (label or self.default_label)
        vars_map = {
            "history": "None",
            "retrieved_chunks": "None",
            "lstm_draft": "None",
            "user_message": "",
            **(variables or {}),
        }

        fallback_msgs = V1_CRITIC_MESSAGES if eff_label == "staging" or version == 1 else V2_CRITIC_MESSAGES
        client = self.get_client()
        if client is None:
            resolved = ResolvedPrompt(
                name=name,
                version=version or (1 if eff_label == "staging" else 2),
                label=eff_label,
                source="fallback",
                messages=compile_local_messages(fallback_msgs, vars_map),
                config=dict(DEFAULT_PROMPT_CONFIG),
                raw_prompt=None,
                error=self.init_error,
            )
            self.last_resolved = resolved
            return resolved

        try:
            kwargs: dict[str, Any] = {
                "name": name,
                "type": "chat",
                "cache_ttl_seconds": self.cache_ttl_seconds,
                "fallback": fallback_msgs,
            }
            if version is not None:
                kwargs["version"] = int(version)
            elif eff_label:
                kwargs["label"] = eff_label

            prompt_obj = client.get_prompt(**kwargs)
            compiled = prompt_obj.compile(**vars_map)
            is_fallback = bool(getattr(prompt_obj, "is_fallback", False))
            resolved_ver = getattr(prompt_obj, "version", None)
            resolved_cfg = dict(DEFAULT_PROMPT_CONFIG)
            raw_cfg = getattr(prompt_obj, "config", None)
            if isinstance(raw_cfg, dict):
                resolved_cfg.update(raw_cfg)

            resolved = ResolvedPrompt(
                name=name,
                version=int(resolved_ver) if resolved_ver is not None else version,
                label=eff_label,
                source="fallback" if is_fallback else "langfuse",
                messages=[dict(m) for m in compiled],
                config=resolved_cfg,
                raw_prompt=None if is_fallback else prompt_obj,
                error="Prompt not found in Langfuse; using fallback." if is_fallback else None,
            )
            self.last_resolved = resolved
            return resolved
        except Exception as exc:
            resolved = ResolvedPrompt(
                name=name,
                version=version,
                label=eff_label,
                source="fallback",
                messages=compile_local_messages(fallback_msgs, vars_map),
                config=dict(DEFAULT_PROMPT_CONFIG),
                raw_prompt=None,
                error=str(exc),
            )
            self.last_resolved = resolved
            return resolved

    def inspect_prompt(self, label: str | None = None, version: int | None = None) -> dict[str, Any]:
        resolved = self.resolve_prompt(
            variables={
                "history": "{{history}}",
                "retrieved_chunks": "{{retrieved_chunks}}",
                "lstm_draft": "{{lstm_draft}}",
                "user_message": "{{user_message}}",
            },
            label=label,
            version=version,
        )
        return {
            "langfuse_connected": self.is_connected,
            "name": resolved.name,
            "version": resolved.version,
            "label": resolved.label,
            "source": resolved.source,
            "config": resolved.config,
            "messages": resolved.messages,
            "error": resolved.error,
        }

    def seed_versions(self) -> dict[str, Any]:
        client = self.get_client()
        if client is None:
            raise RuntimeError(self.init_error or "Langfuse credentials not configured.")

        p1 = client.create_prompt(
            name=self.prompt_name,
            type="chat",
            prompt=V1_CRITIC_MESSAGES,
            labels=["staging"],
            config={**DEFAULT_PROMPT_CONFIG, "temperature": 0.65, "variant": "v1-pure-critic"},
            commit_message="v1: Encyclopedic movie critic persona focused on character analysis",
        )
        p2 = client.create_prompt(
            name=self.prompt_name,
            type="chat",
            prompt=V2_CRITIC_MESSAGES,
            labels=["production"],
            config={**DEFAULT_PROMPT_CONFIG, "temperature": 0.70, "variant": "v2-grounded-critic"},
            commit_message="v2: Movie critic persona grounded with Cornell BM25 character dialogue",
        )
        if hasattr(client, "flush"):
            client.flush()
        return {
            "name": self.prompt_name,
            "seeded_versions": [
                {"version": getattr(p1, "version", 1), "labels": ["staging"]},
                {"version": getattr(p2, "version", 2), "labels": ["production"]},
            ],
        }
