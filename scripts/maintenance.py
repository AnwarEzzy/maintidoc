"""Demo maintenance records and transactional ticket approval."""

import hashlib
import hmac
import json
import os
import sqlite3
import time
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


HISTORY = {
    "MX-10": [
        {"date": "2026-10-21", "reference": "INT-104", "summary": "Contrôle visuel du filtre."},
        {"date": "2026-11-19", "reference": "INT-127", "summary": "Inspection du panneau STATUS."},
    ],
    "CP-20": [
        {"date": "2026-11-16", "reference": "INT-130", "summary": "Relevé du compteur horaire."},
    ],
}


class AccessDenied(PermissionError):
    pass


class TicketConflict(ValueError):
    pass


class Operator(BaseModel):
    id: str = Field(min_length=1, max_length=80)
    equipment: tuple[str, ...]
    can_approve: bool = False

    def require(self, equipment_id: str, *, approve: bool = False) -> None:
        if equipment_id not in self.equipment or (approve and not self.can_approve):
            raise AccessDenied("Équipement ou action hors de vos autorisations.")
        if equipment_id not in HISTORY:
            raise ValueError("Équipement inconnu.")


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    equipment_id: str = Field(min_length=1, max_length=32)
    title: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=1800)


@contextmanager
def ticket_db(path: Path | None = None):
    path = path or Path(os.getenv("MAINTIDOC_TICKET_DB", "data/processed/maintenance.sqlite3"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=10)) as connection, connection:
        connection.row_factory = sqlite3.Row
        connection.execute("""
            CREATE TABLE IF NOT EXISTS ticket_requests (
                id TEXT PRIMARY KEY, owner TEXT NOT NULL, equipment_id TEXT NOT NULL,
                title TEXT NOT NULL, description TEXT NOT NULL, created_at INTEGER NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('pending', 'cancelled', 'created')),
                decided_at INTEGER
            )
        """)
        yield connection


def prepare(operator: Operator, draft: Draft) -> dict:
    operator.require(draft.equipment_id)
    identifier = uuid4().hex
    with ticket_db() as db:
        db.execute("""
            INSERT INTO ticket_requests
                (id, owner, equipment_id, title, description, created_at, status)
            VALUES (?, ?, ?, ?, ?, ?, 'pending')
        """, (identifier, operator.id, draft.equipment_id, draft.title, draft.description, int(time.time())))
    return get_request(operator, identifier)


def get_request(operator: Operator, request_id: str, *, db=None) -> dict:
    if db is None:
        with ticket_db() as connection:
            return get_request(operator, request_id, db=connection)
    row = db.execute(
        "SELECT * FROM ticket_requests WHERE id = ? AND owner = ?",
        (request_id, operator.id),
    ).fetchone()
    if row is None:
        raise AccessDenied("Brouillon indisponible.")
    operator.require(row["equipment_id"])
    return dict(row)


def cancel(operator: Operator, request_id: str) -> dict:
    with ticket_db() as db:
        db.execute("BEGIN IMMEDIATE")
        request = get_request(operator, request_id, db=db)
        if request["status"] == "created":
            raise TicketConflict("Ce ticket a déjà été créé.")
        db.execute("""
            UPDATE ticket_requests SET status = 'cancelled', decided_at = ?
            WHERE id = ? AND status = 'pending'
        """, (int(time.time()), request_id))
        return get_request(operator, request_id, db=db)


def open_tickets(operator: Operator, equipment_id: str) -> list[dict]:
    operator.require(equipment_id)
    with ticket_db() as db:
        return [dict(row) for row in db.execute("""
            SELECT id, equipment_id, title, description, decided_at FROM ticket_requests
            WHERE equipment_id = ? AND status = 'created' ORDER BY decided_at DESC, id LIMIT 20
        """, (equipment_id,))]


def approval_signature(operator: Operator, request_id: str, draft: Draft, expires: int) -> str:
    secret = os.environ.get("MAINTIDOC_APPROVAL_SECRET", "")
    if len(secret) < 32:
        raise RuntimeError("Configurez la clé d’approbation du serveur.")
    message = json.dumps(
        [operator.id, request_id, draft.equipment_id, draft.title, draft.description, expires],
        ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")
    return hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()


def issue_approval(operator: Operator, request_id: str, draft: Draft) -> str:
    operator.require(draft.equipment_id, approve=True)
    expires = int(time.time()) + 120
    return f"{request_id}.{expires}.{approval_signature(operator, request_id, draft, expires)}"


def create_ticket(operator: Operator, draft: Draft, approval_token: str) -> dict:
    operator.require(draft.equipment_id, approve=True)
    try:
        request_id, expiry, signature = approval_token.split(".")
        expires = int(expiry)
    except ValueError as error:
        raise AccessDenied("Approbation invalide.") from error
    if (
        expires < int(time.time()) or not signature.isascii()
        or not hmac.compare_digest(signature, approval_signature(operator, request_id, draft, expires))
    ):
        raise AccessDenied("Approbation invalide ou expirée.")
    with ticket_db() as db:
        db.execute("BEGIN IMMEDIATE")
        request = get_request(operator, request_id, db=db)
        if (
            any(request[key] != value for key, value in draft.model_dump().items())
            or request["status"] == "cancelled"
        ):
            raise TicketConflict("Le contenu a changé ou le brouillon est annulé.")
        db.execute("""
            UPDATE ticket_requests SET status = 'created', decided_at = ?
            WHERE id = ? AND status = 'pending'
        """, (int(time.time()), request_id))
        return get_request(operator, request_id, db=db)
