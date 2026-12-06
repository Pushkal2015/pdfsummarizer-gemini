import os
import unittest
from unittest import mock

from src import config


class ConfigTests(unittest.TestCase):
    def test_model_defaults_when_unset(self):
        env = {k: v for k, v in os.environ.items() if k != "GEMINI_MODEL"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(config.get_model_name(), config.DEFAULT_MODEL_NAME)

    def test_model_override_from_environment(self):
        with mock.patch.dict(os.environ, {"GEMINI_MODEL": "gemini-custom"}):
            self.assertEqual(config.get_model_name(), "gemini-custom")

    def test_blank_model_falls_back_to_default(self):
        with mock.patch.dict(os.environ, {"GEMINI_MODEL": "   "}):
            self.assertEqual(config.get_model_name(), config.DEFAULT_MODEL_NAME)

    def test_gemini_api_key_takes_precedence(self):
        with mock.patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "primary", "GOOGLE_API_KEY": "fallback"},
        ):
            self.assertEqual(config.get_api_key(), "primary")

    def test_google_api_key_is_a_fallback(self):
        env = {k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"}
        env["GOOGLE_API_KEY"] = "fallback"
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(config.get_api_key(), "fallback")

    def test_blank_gemini_key_falls_back(self):
        with mock.patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "  ", "GOOGLE_API_KEY": "fallback"},
        ):
            self.assertEqual(config.get_api_key(), "fallback")


if __name__ == "__main__":
    unittest.main()
