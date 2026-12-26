"""Unit and FastAPI integration tests for Langfuse prompt versioning & Movie Critic persona."""

from __future__ import annotations

import os
import pickle
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from artifact_loader import download_if_missing
from bm25_searcher import BM25Searcher, SearchHit, bm25_tokenize
from critic_engine import CriticEngine
from model import ChatbotEngine
from prompt_manager import PromptManager


class FakeLangfusePrompt:
    def __init__(self, name: str, version: int, template: list[dict], config: dict | None = None, is_fallback: bool = False):
        self.name = name
        self.version = version
        self.prompt = template
        self.config = config or {"provider": "gemini", "model": "gemini-2.5-flash", "temperature": 0.75}
        self.is_fallback = is_fallback

    def compile(self, **kwargs):
        out = []
        for m in self.prompt:
            txt = m["content"]
            for k, v in kwargs.items():
                txt = txt.replace("{{" + k + "}}", str(v))
            out.append({"role": m["role"], "content": txt})
        return out


class FakeObservation:
    def __init__(self, trace_id: str = "trace-abc12345"):
        self.trace_id = trace_id
        self.updated: dict | None = None

    def update(self, **kwargs):
        self.updated = kwargs


class FakeLangfuseClient:
    def __init__(self):
        self.get_calls: list[dict] = []
        self.create_calls: list[dict] = []
        self.observation_calls: list[dict] = []
        self.last_obs: FakeObservation | None = None

    def get_prompt(self, name: str, **kwargs):
        self.get_calls.append({"name": name, **kwargs})
        ver = kwargs.get("version") or (1 if kwargs.get("label") == "staging" else 2)
        tpl = [
            {"role": "system", "content": f"Movie critic persona v{ver}"},
            {"role": "user", "content": "Chunks: {{retrieved_chunks}} | Q: {{user_message}}"},
        ]
        return FakeLangfusePrompt(name=name, version=ver, template=tpl)

    def create_prompt(self, **kwargs):
        self.create_calls.append(kwargs)
        return FakeLangfusePrompt(
            name=kwargs["name"],
            version=len(self.create_calls),
            template=kwargs["prompt"],
            config=kwargs.get("config"),
        )

    @contextmanager
    def start_as_current_observation(self, **kwargs):
        self.observation_calls.append(kwargs)
        obs = FakeObservation()
        self.last_obs = obs
        yield obs

    def flush(self):
        pass


class TestPromptManager(unittest.TestCase):
    def test_offline_fallback_compiles_variables(self):
        with patch.dict(os.environ, {"LANGFUSE_PUBLIC_KEY": "", "LANGFUSE_SECRET_KEY": ""}, clear=False):
            pm = PromptManager()
            res = pm.resolve_prompt(
                variables={
                    "user_message": "Who is Travis Bickle?",
                    "history": "None",
                    "retrieved_chunks": "Scene 1",
                    "lstm_draft": "None",
                },
                label="production",
            )
            self.assertEqual(res.source, "fallback")
            self.assertEqual(res.version, 2)
            self.assertIn("Who is Travis Bickle?", res.messages[-1]["content"])
            self.assertIn("Scene 1", res.messages[-1]["content"])

    def test_langfuse_label_and_pinned_version(self):
        fake_client = FakeLangfuseClient()
        pm = PromptManager(client=fake_client)

        res_staging = pm.resolve_prompt(variables={"user_message": "Tell me about Joker"}, label="staging")
        self.assertEqual(res_staging.source, "langfuse")
        self.assertEqual(res_staging.version, 1)
        self.assertEqual(fake_client.get_calls[-1]["label"], "staging")

        res_pinned = pm.resolve_prompt(variables={"user_message": "Tell me about Joker"}, label="production", version=4)
        self.assertEqual(res_pinned.version, 4)
        self.assertNotIn("label", fake_client.get_calls[-1])
        self.assertEqual(fake_client.get_calls[-1]["version"], 4)

    def test_seed_versions(self):
        fake_client = FakeLangfuseClient()
        pm = PromptManager(client=fake_client)
        seeded = pm.seed_versions()
        self.assertEqual(len(seeded["seeded_versions"]), 2)
        self.assertEqual(fake_client.create_calls[0]["labels"], ["staging"])
        self.assertEqual(fake_client.create_calls[1]["labels"], ["production"])


class TestCriticEngineAndFastAPI(unittest.TestCase):
    def test_critic_engine_with_mocked_llm_and_langfuse(self):
        fake_client = FakeLangfuseClient()
        pm = PromptManager(client=fake_client)
        dummy_bot = ChatbotEngine("nonexistent.pt")
        critic = CriticEngine(prompt_manager=pm, chatbot_engine=dummy_bot)

        hits = [
            SearchHit(
                chunk_id=0,
                movie_id="m42",
                bm25_score=9.5,
                token_count=75,
                speakers=["TRAVIS", "BETSY"],
                matched_prompt="Are you talking to me?",
                candidate_reply="There is nobody else here, so you must be talking to me.",
                chunk_text="TRAVIS: You talkin' to me?",
            )
        ]

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=False):
            with patch.object(
                critic,
                "_call_gemini",
                return_value=("Travis Bickle embodies urban alienation through fractured monologues.", {"input": 42, "output": 11}),
            ):
                res = critic.generate(
                    message="Analyze Travis Bickle.",
                    hits=hits,
                    prompt_label="production",
                )

        self.assertEqual(res["source"], "critic_llm")
        self.assertEqual(res["prompt_source"], "langfuse")
        self.assertEqual(res["prompt_version"], 2)
        self.assertEqual(res["trace_id"], "trace-abc12345")
        self.assertIn("Travis Bickle", res["reply"])
        self.assertIsNotNone(fake_client.observation_calls[0]["prompt"])
        self.assertEqual(fake_client.last_obs.updated["usage_details"], {"input": 42, "output": 11})

    def test_fastapi_endpoints_critic_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pkl_path = Path(tmpdir) / "bm25_index.pkl"
            sample_chunks = [
                {
                    "chunk_id": 0,
                    "movie_id": "m0",
                    "speakers": ["CAMERON", "BIANCA"],
                    "turns": [
                        {"line_id": "L1", "speaker": "CAMERON", "text": "I think we have a big problem."},
                        {"line_id": "L2", "speaker": "BIANCA", "text": "You are always worrying about things we cannot control right now."},
                    ],
                    "text": "CAMERON: I think we have a big problem.\nBIANCA: You are always worrying about things we cannot control right now.",
                    "token_count": 19,
                },
                {
                    "chunk_id": 1,
                    "movie_id": "m1",
                    "speakers": ["ALICE", "BOB"],
                    "turns": [
                        {"line_id": "L3", "speaker": "ALICE", "text": "Where are we going tonight?"},
                        {"line_id": "L4", "speaker": "BOB", "text": "We are heading downtown to meet the rest of the team."},
                    ],
                    "text": "ALICE: Where are we going tonight?\nBOB: We are heading downtown to meet the rest of the team.",
                    "token_count": 18,
                },
                {
                    "chunk_id": 2,
                    "movie_id": "m2",
                    "speakers": ["DAN", "EVE"],
                    "turns": [
                        {"line_id": "L5", "speaker": "DAN", "text": "Why did you lie to me?"},
                        {"line_id": "L6", "speaker": "EVE", "text": "I only told you that because I did not want you to panic."},
                    ],
                    "text": "DAN: Why did you lie to me?\nEVE: I only told you that because I did not want you to panic.",
                    "token_count": 21,
                },
                {
                    "chunk_id": 3,
                    "movie_id": "m3",
                    "speakers": ["SAM", "MAX"],
                    "turns": [
                        {"line_id": "L7", "speaker": "SAM", "text": "Tell me the truth."},
                        {"line_id": "L8", "speaker": "MAX", "text": "Every single page made me realize how much we missed."},
                    ],
                    "text": "SAM: Tell me the truth.\nMAX: Every single page made me realize how much we missed.",
                    "token_count": 17,
                },
            ]
            with pkl_path.open("wb") as f:
                pickle.dump(
                    {
                        "chunks": sample_chunks,
                        "tokenized_chunks": [bm25_tokenize(c["text"]) for c in sample_chunks],
                        "embed_backend": "sentence-transformers/all-MiniLM-L6-v2",
                    },
                    f,
                )

            import app as app_mod

            app_mod.searcher = BM25Searcher([pkl_path])
            app_mod.searcher.load_cache()
            fake_lf = FakeLangfuseClient()
            app_mod.prompt_manager = PromptManager(client=fake_lf)
            app_mod.critic_engine = CriticEngine(prompt_manager=app_mod.prompt_manager, chatbot_engine=app_mod.engine)

            with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=False):
                with patch.object(
                    app_mod.critic_engine,
                    "_call_gemini",
                    return_value=("As a film critic, Michael Corleone's cold restraint defines tragedy.", {"input": 30, "output": 12}),
                ):
                    with TestClient(app_mod.app) as client:
                        assert client.get("/").status_code == 200
                        health = client.get("/api/health").json()
                        self.assertTrue(health["langfuse_connected"])
                        self.assertTrue(health["llm_configured"])
                        self.assertTrue(health["bm25_ready"])

                        prompt_info = client.get("/api/prompts?label=staging").json()
                        self.assertEqual(prompt_info["version"], 1)
                        self.assertEqual(prompt_info["source"], "langfuse")

                        seeded = client.post("/api/prompts/seed").json()
                        self.assertEqual(len(seeded["seeded_versions"]), 2)

                        critic_reply = client.post(
                            "/api/chat",
                            json={"message": "Analyze Michael Corleone.", "strategy": "critic", "prompt_label": "production"},
                        ).json()
                        self.assertEqual(critic_reply["source"], "critic_llm")
                        self.assertEqual(critic_reply["prompt_version"], 2)
                        self.assertEqual(critic_reply["trace_id"], "trace-abc12345")

                        hybrid_reply = client.post(
                            "/api/chat",
                            json={"message": "I think we have a big problem.", "strategy": "hybrid", "bm25_threshold": 0.5},
                        ).json()
                        self.assertEqual(hybrid_reply["source"], "bm25")

            with patch.object(
                app_mod.critic_engine,
                "_call_openai_compatible",
                return_value=("Travis Bickle descends into vigilante obsession.", {"input": 50, "output": 8}, "Qwen/Qwen2.5-3B-Instruct"),
            ) as mock_colab:
                with TestClient(app_mod.app) as client:
                    colab_res = client.post(
                        "/api/chat",
                        json={
                            "message": "Analyze Travis Bickle.",
                            "strategy": "critic",
                            "colab_llm_url": "https://demo-tunnel.trycloudflare.com",
                        },
                    ).json()
                    self.assertEqual(colab_res["source"], "critic_llm")
                    self.assertEqual(colab_res["llm_model"], "Qwen/Qwen2.5-3B-Instruct")
                    self.assertIn("Travis Bickle", colab_res["reply"])
                    self.assertEqual(mock_colab.call_args.kwargs["base_url"], "https://demo-tunnel.trycloudflare.com")


class TestArtifactLoaderAndCloudFallback(unittest.TestCase):
    def test_download_if_missing_atomic_and_skip_existing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dest = Path(tmpdir) / "model.pt"

            fake_resp = MagicMock()
            fake_resp.raise_for_status = MagicMock()
            fake_resp.iter_bytes.return_value = [b"chunk1", b"chunk2"]

            @contextmanager
            def fake_stream(_method, _url, **_kwargs):
                yield fake_resp

            with patch("artifact_loader.httpx.stream", side_effect=fake_stream):
                ok, err = download_if_missing("https://example.com/model.pt", dest)
                self.assertTrue(ok)
                self.assertIsNone(err)
                self.assertEqual(dest.read_bytes(), b"chunk1chunk2")
                self.assertFalse(dest.with_suffix(".pt.part").exists())

            with patch("artifact_loader.httpx.stream") as mock_stream:
                ok2, err2 = download_if_missing("https://example.com/model.pt", dest)
                self.assertTrue(ok2)
                self.assertIsNone(err2)
                mock_stream.assert_not_called()

    def test_lstm_503_message_when_missing_in_cloud(self):
        import app as app_mod

        orig_engine = app_mod.engine
        try:
            app_mod.engine = ChatbotEngine("nonexistent_cloud_model.pt")
            with patch.dict(os.environ, {"MODEL_DOWNLOAD_URL": ""}, clear=False):
                with TestClient(app_mod.app) as client:
                    health = client.get("/api/health").json()
                    self.assertIn("artifact_download_status", health)
                    res = client.post("/api/chat", json={"message": "Hello", "strategy": "lstm"})
                    self.assertEqual(res.status_code, 503)
                    self.assertIn("MODEL_DOWNLOAD_URL", res.json()["detail"])
        finally:
            app_mod.engine = orig_engine


if __name__ == "__main__":
    unittest.main()
