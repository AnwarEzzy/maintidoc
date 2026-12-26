import json
import tempfile
import unittest
from pathlib import Path

from dotenv import dotenv_values

from scripts.configure_access import link_telegram


class ConfigureAccessTests(unittest.TestCase):
    def test_link_keeps_existing_access_and_rejects_duplicate_assignment(self):
        identities = [
            {"id": "operator", "token": "existing-web-key", "equipment": ["MX-10"], "can_approve": True},
            {"id": "observer", "token": "other-web-key", "telegram_id": 123},
        ]
        with tempfile.TemporaryDirectory() as directory:
            env = Path(directory) / ".env"
            env.write_text("MAINTIDOC_BOT_API_KEY=existing-gateway-key\n", encoding="utf-8")
            link_telegram(env, identities, "operator", 456)
            values = dotenv_values(env)
            self.assertEqual(values["MAINTIDOC_BOT_API_KEY"], "existing-gateway-key")
            self.assertEqual(json.loads(values["MAINTIDOC_IDENTITIES"])[0], {
                "id": "operator", "token": "existing-web-key", "equipment": ["MX-10"],
                "can_approve": True, "telegram_id": 456,
            })
            with self.assertRaisesRegex(ValueError, "already assigned"):
                link_telegram(env, identities, "operator", 123)
            self.assertEqual(dotenv_values(env), values)
