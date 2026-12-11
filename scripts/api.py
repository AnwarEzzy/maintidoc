"""Authenticated API for the documentary and maintenance workflows."""

import base64
import binascii
import hmac
import logging
import os
import threading
import httpx
from collections import defaultdict, deque
from functools import lru_cache
from time import monotonic
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, TypeAdapter

from scripts.maintenance import AccessDenied, Draft, Operator, TicketConflict, get_request
from scripts.maintenance_flow import begin_ticket, call_maintenance, decide_ticket
from scripts.photo import MAX_PHOTO_MB


app = FastAPI(title="MaintiDoc")
model_lock = threading.Lock()
rate_lock = threading.Lock()
requests_by_operator = defaultdict(deque)
MAX_REQUEST_BYTES = 4 * ((MAX_PHOTO_MB * 1024**2 + 2) // 3) + 24_000


class Identity(Operator):
    token: str | None = Field(default=None, min_length=32)
    telegram_id: int | None = Field(default=None, gt=0)
    documents: tuple[str, ...] = ()


@lru_cache(maxsize=8)
def identities(config: str) -> list[Identity]:
    records = TypeAdapter(list[Identity]).validate_json(config)
    for key in ("id", "token", "telegram_id"):
        values = [getattr(record, key) for record in records if getattr(record, key) is not None]
        if len(values) != len(set(values)):
            raise RuntimeError("Une identité, un jeton ou un compte Telegram figure en double.")
    return records


def same_secret(left: str, right: str) -> bool:
    return hmac.compare_digest(left.encode("utf-8"), right.encode("utf-8"))


@app.middleware("http")
async def bound_request_body(request: Request, call_next):
    if request.method == "POST" and request.url.path in {"/ask", "/tickets"}:
        length = request.headers.get("content-length", "")
        if not length.isascii() or not length.isdigit() or len(length) > 10:
            return JSONResponse(status_code=411, content={"detail": "Taille de la requête requise."})
        if int(length) > MAX_REQUEST_BYTES:
            return JSONResponse(status_code=413, content={"detail": "Requête trop volumineuse."})
    return await call_next(request)


def authenticated(
    authorization: Annotated[str | None, Header()] = None,
    x_telegram_user: Annotated[int | None, Header()] = None,
) -> Identity:
    scheme, _, presented = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not presented:
        raise HTTPException(401, "Authentification requise.")
    configured = identities(os.getenv("MAINTIDOC_IDENTITIES", "[]"))
    if x_telegram_user is not None:
        gateway_key = os.getenv("MAINTIDOC_BOT_API_KEY", "")
        identity = next((item for item in configured if item.telegram_id == x_telegram_user), None)
        if len(gateway_key) < 32 or not same_secret(presented, gateway_key):
            identity = None
    else:
        identity = next((item for item in configured if item.token and same_secret(presented, item.token)), None)
    if identity is None:
        raise HTTPException(401, "Identité non autorisée.")
    with rate_lock:
        now = monotonic()
        requests = requests_by_operator[identity.id]
        while requests and now - requests[0] >= 60:
            requests.popleft()
        if len(requests) >= 30:
            raise HTTPException(429, "Trop de requêtes. Réessayez dans une minute.")
        requests.append(now)
    return identity


CurrentIdentity = Annotated[Identity, Depends(authenticated)]
RequestId = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]


class Question(BaseModel):
    document: str = Field(min_length=1, max_length=512)
    question: str = Field(default="", max_length=3000)
    photo_base64: str | None = Field(default=None, max_length=4 * ((MAX_PHOTO_MB * 1024**2 + 2) // 3))


@app.exception_handler(AccessDenied)
async def forbidden(request: Request, error: AccessDenied):
    return JSONResponse(status_code=403, content={"detail": str(error)})


@app.exception_handler(TicketConflict)
async def conflict(request: Request, error: TicketConflict):
    return JSONResponse(status_code=409, content={"detail": str(error)})


@app.exception_handler(RuntimeError)
@app.exception_handler(httpx.HTTPError)
async def unavailable(request: Request, error: Exception):
    logging.warning("MaintiDoc operation failed at %s", request.url.path)
    return JSONResponse(status_code=503, content={"detail": "Le service est momentanément indisponible."})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/me")
def me(identity: CurrentIdentity):
    return {key: getattr(identity, key) for key in ("id", "equipment", "can_approve")}


@app.get("/documents")
def documents(identity: CurrentIdentity):
    from scripts.library import list_documents

    return [
        {"id": doc["document"], "name": doc["display_name"]}
        for doc in list_documents() if doc["document"] in identity.documents
    ]


@app.post("/ask")
def ask(payload: Question, identity: CurrentIdentity):
    if payload.document not in identity.documents:
        raise AccessDenied("Document hors de vos autorisations.")
    from scripts.agent import answer_with_agent
    from scripts.photo import InvalidPhoto, prepare_photo
    from scripts.photo_rag import answer_about_photo

    try:
        photo = prepare_photo(base64.b64decode(payload.photo_base64, validate=True)) if payload.photo_base64 else None
        if photo is None and not payload.question.strip():
            raise ValueError("Saisissez une question ou joignez une photo.")
    except (InvalidPhoto, ValueError, binascii.Error) as error:
        raise HTTPException(422, "Question ou image invalide.") from error

    if not model_lock.acquire(blocking=False):
        raise HTTPException(429, "Une analyse est déjà en cours. Réessayez dans un instant.")
    try:
        result = (
            answer_about_photo(payload.question, photo, payload.document) if photo
            else answer_with_agent(payload.question, document=payload.document)
        )
    finally:
        model_lock.release()
    if any(source["document"] != payload.document for source in result["sources"]):
        raise RuntimeError("La réponse contient une référence hors du document autorisé.")
    return {
        "answer": result["answer"], "uncertainty": result.get("uncertainty"),
        "sources": [
            {key: source[key] for key in ("id", "document", "page", "source_type", "text")}
            for source in result["sources"]
        ],
    }


@app.get("/equipment/{equipment_id}/history")
async def history(equipment_id: str, identity: CurrentIdentity):
    identity.require(equipment_id)
    return await call_maintenance(identity, "get_equipment_history", equipment_id=equipment_id)


@app.get("/equipment/{equipment_id}/tickets")
async def tickets(equipment_id: str, identity: CurrentIdentity):
    identity.require(equipment_id)
    return await call_maintenance(identity, "get_open_tickets", equipment_id=equipment_id)


@app.post("/tickets")
async def draft(payload: Draft, identity: CurrentIdentity):
    return await begin_ticket(identity, payload)


@app.get("/tickets/{request_id}")
def ticket(request_id: RequestId, identity: CurrentIdentity):
    return get_request(identity, request_id)


@app.post("/tickets/{request_id}/{decision}")
async def decide(request_id: RequestId, decision: Literal["approve", "cancel"], identity: CurrentIdentity):
    return await decide_ticket(identity, request_id, decision)
