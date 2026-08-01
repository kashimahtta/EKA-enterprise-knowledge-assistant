import os
import unittest
from unittest.mock import patch

from config import get_openai_api_key, has_openai_api_key


class ConfigTests(unittest.TestCase):
    def test_missing_api_key_returns_empty_string(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(get_openai_api_key(), "")
            self.assertFalse(has_openai_api_key())

    def test_env_api_key_is_returned(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True):
            self.assertEqual(get_openai_api_key(), "test-key")
            self.assertTrue(has_openai_api_key())


if __name__ == "__main__":
    unittest.main()
