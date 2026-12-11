"""Generate local operator credentials without displaying any secret."""

import argparse
import json
import secrets
from pathlib import Path

from dotenv import dotenv_values, set_key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--telegram-id", type=int)
    parser.add_argument("--embedding-port", type=int, default=8080)
    parser.add_argument("--web-port", type=int, default=8501)
    parser.add_argument("--api-port", type=int, default=8000)
    options = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    env = root / ".env"
    if not env.is_file():
        parser.error("Create .env from .env.example and configure POSTGRES_PASSWORD first.")
    values = dotenv_values(env)
    if values.get("MAINTIDOC_IDENTITIES", "[]") != "[]":
        parser.error("Identities are already configured. Edit the existing operator deliberately.")
    documents = []
    for path in (root / "data/processed/library").glob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("status") == "ready":
            documents.append(record["document"])
    if not documents:
        parser.error("Index at least one authorised PDF before creating the local operator.")
    operator = {
        "id": "technicien-local", "token": secrets.token_urlsafe(32),
        "equipment": ["MX-10", "CP-20"], "documents": sorted(documents), "can_approve": True,
    }
    if options.telegram_id:
        operator["telegram_id"] = options.telegram_id
    for key in ("MAINTIDOC_APPROVAL_SECRET", "MAINTIDOC_BOT_API_KEY"):
        if not values.get(key):
            set_key(env, key, secrets.token_urlsafe(32))
    set_key(env, "MAINTIDOC_IDENTITIES", json.dumps([operator], ensure_ascii=False))
    set_key(env, "MAINTIDOC_SECURE_WEB", "1")
    set_key(env, "MAINTIDOC_EMBEDDING_PORT", str(options.embedding_port))
    set_key(env, "MAINTIDOC_WEB_PORT", str(options.web_port))
    set_key(env, "MAINTIDOC_API_PORT", str(options.api_port))
    credentials = root / "data/processed/local-access.json"
    credentials.parent.mkdir(parents=True, exist_ok=True)
    credentials.write_text(json.dumps({
        "operator": operator["id"], "web_access_key": operator["token"],
        "url": f"http://127.0.0.1:{options.web_port}",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Local access configured. Credentials are in data/processed/local-access.json (Git ignored).")


if __name__ == "__main__":
    main()
