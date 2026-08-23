import asyncio
import importlib
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

os.environ.setdefault("PROVIDER", "openrouter")
os.environ.setdefault("MODEL", "openai/gpt-5")
os.environ.setdefault("API_KEY", "test-openrouter-key")


class OpenRouterProviderTests(unittest.TestCase):
    def test_application_imports_with_openrouter_settings(self):
        try:
            importlib.import_module("app.main")
        except AttributeError as exc:
            self.fail(f"Application still depends on removed provider settings: {exc}")

    def test_chat_and_embeddings_share_one_openrouter_client(self):
        main = importlib.import_module("app.main")
        embeddings = importlib.import_module("app.embeddings")

        self.assertIs(main.client, embeddings.client)
        self.assertEqual(
            str(main.client.base_url),
            "https://openrouter.ai/api/v1/",
        )

    def test_query_always_reports_the_environment_configured_model(self):
        main = importlib.import_module("app.main")

        async def no_job(_workspace_id):
            return None

        async def successful_completion(*_args, **_kwargs):
            return "answer", None

        with patch.object(main, "get_latest_successful_job", no_job), patch.object(
            main, "call_llm_inference", successful_completion
        ):
            response = TestClient(main.app).post(
                "/query",
                json={
                    "workspace_id": "workspace-1",
                    "query": "question",
                    "model": "request/override",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["model"], main.settings.model)

    def test_embedding_requests_use_an_openrouter_model_slug(self):
        embeddings = importlib.import_module("app.embeddings")

        class FakeEmbeddingsApi:
            def __init__(self):
                self.request = None

            def create(self, *, input, model):
                self.request = {"input": input, "model": model}
                return SimpleNamespace(
                    data=[SimpleNamespace(embedding=[3.0, 4.0])]
                )

        fake_embeddings_api = FakeEmbeddingsApi()
        fake_client = SimpleNamespace(embeddings=fake_embeddings_api)

        with patch.object(embeddings, "client", fake_client):
            vector = asyncio.run(embeddings.embed_text("hello"))

        self.assertEqual(fake_embeddings_api.request, {
            "input": ["hello"],
            "model": "openai/text-embedding-3-small",
        })
        self.assertEqual(vector, [0.6, 0.8])

    def test_chat_requests_use_the_environment_configured_model(self):
        main = importlib.import_module("app.main")

        class FakeChatCompletionsApi:
            def __init__(self):
                self.request = None

            def create(self, **request):
                self.request = request
                return SimpleNamespace(
                    choices=[SimpleNamespace(
                        message=SimpleNamespace(content="answer"))]
                )

        fake_completions_api = FakeChatCompletionsApi()
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=fake_completions_api)
        )

        with patch.object(main, "client", fake_client), patch.object(
            main.settings, "model", "anthropic/claude-sonnet-4"
        ):
            text, _raw = asyncio.run(main.call_llm_inference("question"))

        self.assertEqual(text, "answer")
        self.assertEqual(
            fake_completions_api.request["model"],
            "anthropic/claude-sonnet-4",
        )


if __name__ == "__main__":
    unittest.main()
