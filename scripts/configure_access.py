"""Generate local operator credentials without displaying any secret."""

import argparse
import json
import secrets
from pathlib import Path

from dotenv import dotenv_values, set_key


def link_telegram(env: Path, identities: list[dict], operator_id: str, telegram_id: int) -> None:
    """Associate Telegram with one existing identity and preserve its web access."""
    operator = next((item for item in identities if item["id"] == operator_id), None)
    if operator is None:
        raise ValueError("Unknown operator. Use the id from MAINTIDOC_IDENTITIES.")
    if telegram_id < 1:
        raise ValueError("The Telegram ID must be a positive integer.")
    if any(item is not operator and item.get("telegram_id") == telegram_id for item in identities):
        raise ValueError("This Telegram account is already assigned to another operator.")
    operator["telegram_id"] = telegram_id
    if not dotenv_values(env).get("MAINTIDOC_BOT_API_KEY"):
        set_key(env, "MAINTIDOC_BOT_API_KEY", secrets.token_urlsafe(32))
    set_key(env, "MAINTIDOC_IDENTITIES", json.dumps(identities, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--telegram-id", type=int)
    parser.add_argument("--link-operator", help="Link Telegram to an existing operator ID.")
    parser.add_argument("--embedding-port", type=int, default=8080)
    parser.add_argument("--web-port", type=int, default=8501)
    parser.add_argument("--api-port", type=int, default=8000)
    options = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    env = root / ".env"
    if not env.is_file():
        parser.error("Create .env from .env.example and configure POSTGRES_PASSWORD first.")
    values = dotenv_values(env)
    if options.telegram_id is not None and options.telegram_id < 1:
        parser.error("The Telegram ID must be a positive integer.")
    identities = json.loads(values.get("MAINTIDOC_IDENTITIES") or "[]")
    if options.link_operator:
        if options.telegram_id is None:
            parser.error("--link-operator requires --telegram-id.")
        try:
            link_telegram(env, identities, options.link_operator, options.telegram_id)
        except ValueError as error:
            parser.error(str(error))
        print("Telegram account linked to the existing operator.")
        return
    if identities:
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
