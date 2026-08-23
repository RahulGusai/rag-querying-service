import os
import unittest
from unittest.mock import patch

from pydantic import ValidationError

os.environ.setdefault("PROVIDER", "openrouter")
os.environ.setdefault("MODEL", "openai/gpt-5")
os.environ.setdefault("API_KEY", "test-openrouter-key")

from app.config import Settings


class SettingsTests(unittest.TestCase):
    def test_reads_openrouter_provider_model_and_api_key_from_environment(self):
        env = {
            "PROVIDER": "openrouter",
            "MODEL": "anthropic/claude-sonnet-4",
            "API_KEY": "test-openrouter-key",
        }

        with patch.dict(os.environ, env, clear=True):
            configured = Settings(_env_file=None)

        self.assertEqual(getattr(configured, "provider", None), "openrouter")
        self.assertEqual(getattr(configured, "model", None), env["MODEL"])
        self.assertEqual(getattr(configured, "api_key", None), env["API_KEY"])

    def test_rejects_any_provider_other_than_openrouter(self):
        env = {
            "PROVIDER": "openai",
            "MODEL": "openai/gpt-5",
            "API_KEY": "test-api-key",
        }

        with patch.dict(os.environ, env, clear=True):
            with self.assertRaises(ValidationError):
                Settings(_env_file=None)

    def test_requires_provider_model_and_api_key(self):
        complete_env = {
            "PROVIDER": "openrouter",
            "MODEL": "openai/gpt-5",
            "API_KEY": "test-openrouter-key",
        }

        for required_name in complete_env:
            with self.subTest(missing=required_name):
                incomplete_env = complete_env | {required_name: ""}
                with patch.dict(os.environ, incomplete_env, clear=True):
                    with self.assertRaises(ValidationError):
                        Settings(_env_file=None)


if __name__ == "__main__":
    unittest.main()
