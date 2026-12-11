"""Private Telegram client for the authenticated MaintiDoc API."""

import asyncio
import base64
import os
from io import BytesIO

import httpx
from aiogram import Bot, Dispatcher, F, Router
from aiogram.filters import Command, CommandObject
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message

from scripts.photo import MAX_PHOTO_MB


router = Router()
router.message.filter(F.chat.type == "private")
selected_documents: dict[int, str] = {}
last_answers: dict[int, str] = {}
HELP = (
    "/documents — documents autorisés\n"
    "/document 1 — choisir un document\n"
    "/ask question — interroger le document\n"
    "Joignez une photo avec votre question en légende.\n"
    "/history MX-10 — historique\n"
    "/tickets MX-10 — tickets ouverts\n"
    "/create_ticket MX-10 — préparer un brouillon depuis la dernière réponse\n"
    "/create_ticket MX-10 | objet | description — saisir un brouillon\n"
    "/approve identifiant — revoir le brouillon\n"
    "/cancel identifiant — annuler le brouillon"
)


class BotAPIError(RuntimeError):
    pass


async def request(user_id: int, method: str, path: str, **kwargs):
    token = os.environ["MAINTIDOC_BOT_API_KEY"]
    host = os.getenv("MAINTIDOC_API_URL", "http://127.0.0.1:8000")
    try:
        async with httpx.AsyncClient(base_url=host, timeout=660, trust_env=False) as client:
            response = await client.request(method, path, headers={
                "Authorization": f"Bearer {token}",
                "X-Telegram-User": str(user_id),
            }, **kwargs)
    except httpx.RequestError as error:
        raise BotAPIError("MaintiDoc est momentanément indisponible.") from error
    if response.is_error:
        if response.status_code == 401:
            raise BotAPIError("Ce compte Telegram n’est pas autorisé.")
        if response.status_code == 422:
            raise BotAPIError("Vérifiez le format de votre demande.")
        raise BotAPIError(response.json().get("detail", "La demande a échoué."))
    return response.json()


@router.message(Command("start", "help"))
async def start(message: Message):
    try:
        await request(message.from_user.id, "GET", "/me")
        await message.answer(HELP)
    except BotAPIError as error:
        await message.answer(str(error))


@router.message(Command("documents", "document"))
async def documents(message: Message, command: CommandObject):
    user_id = message.from_user.id
    try:
        choices = await request(user_id, "GET", "/documents")
        if not choices:
            await message.answer("Aucun document autorisé.")
        elif command.command == "document":
            index = int(command.args or "")
            if not 1 <= index <= len(choices):
                raise ValueError
            chosen = choices[index - 1]
            selected_documents[user_id] = chosen["id"]
            last_answers.pop(user_id, None)
            await message.answer(f"Document choisi · {chosen['name']}")
        else:
            await message.answer("\n".join(f"{i}. {doc['name']}" for i, doc in enumerate(choices, 1))[:3900])
    except ValueError:
        await message.answer("Indiquez le numéro affiché par /documents.")
    except BotAPIError as error:
        await message.answer(str(error))


async def answer_question(message: Message, question: str, photo: bytes | None = None):
    user_id = message.from_user.id
    last_answers.pop(user_id, None)
    choices = await request(user_id, "GET", "/documents")
    allowed = {doc["id"]: doc["name"] for doc in choices}
    document = selected_documents.get(user_id)
    if document not in allowed:
        if len(choices) != 1:
            await message.answer("Choisissez d’abord un document avec /documents puis /document.")
            return
        document = choices[0]["id"]
    result = await request(user_id, "POST", "/ask", json={
        "document": document, "question": question,
        "photo_base64": base64.b64encode(photo).decode("ascii") if photo else None,
    })
    citations = [
        f"[{source['id']}] {allowed[document]} · p. {source['page']}"
        for source in result["sources"]
    ]
    text = result["answer"][:2100]
    if result.get("uncertainty"):
        text += "\n\n" + result["uncertainty"][:300]
    if citations:
        last_answers[user_id] = "\n".join([result["answer"][:1250], *citations])[:1800]
        text += "\n\n" + "\n".join(citations)[:1200]
    await message.answer(text)


@router.message(F.photo)
async def analyze(message: Message, bot: Bot):
    try:
        await request(message.from_user.id, "GET", "/me")
        photo = message.photo[-1]
        if photo.file_size and photo.file_size > MAX_PHOTO_MB * 1024**2:
            await message.answer(f"Envoyez une photo de {MAX_PHOTO_MB} Mo maximum.")
            return
        with BytesIO() as content:
            await bot.download(photo, destination=content, timeout=25)
            await answer_question(message, message.caption or "", content.getvalue())
    except BotAPIError as error:
        await message.answer(str(error))


@router.message(Command("ask", "analyze"))
async def ask(message: Message, command: CommandObject):
    try:
        if command.command == "analyze":
            await message.answer("Joignez la photo et écrivez votre question dans sa légende.")
        elif command.args:
            await answer_question(message, command.args)
        else:
            await message.answer("Écrivez votre question après /ask.")
    except BotAPIError as error:
        await message.answer(str(error))


@router.message(Command("history", "tickets"))
async def equipment(message: Message, command: CommandObject):
    equipment_id = (command.args or "").strip().upper()
    if equipment_id not in {"MX-10", "CP-20"}:
        await message.answer("Indiquez la référence de l’équipement après la commande.")
        return
    try:
        response = await request(message.from_user.id, "GET", f"/equipment/{equipment_id}/{command.command}")
        if command.command == "history":
            lines = [f"{entry['date']} · {entry['reference']} · {entry['summary']}"
                     for entry in response["interventions"]]
        else:
            lines = [f"{entry['id']} · {entry['title']}" for entry in response["tickets"]]
        await message.answer("\n".join(lines)[:3900] or "Aucun résultat pour cet équipement.")
    except BotAPIError as error:
        await message.answer(str(error))


async def display_draft(message: Message, draft: dict):
    text = f"{draft['equipment_id']} · {draft['title']}\n\n{draft['description']}\n\nRéférence {draft['id']}"
    if draft["status"] == "pending":
        buttons = InlineKeyboardMarkup(inline_keyboard=[[
            InlineKeyboardButton(text="Approuver et créer", callback_data=f"approve:{draft['id']}"),
            InlineKeyboardButton(text="Annuler", callback_data=f"cancel:{draft['id']}"),
        ]])
        await message.answer(text, reply_markup=buttons)
    else:
        status = "Ticket créé" if draft["status"] == "created" else "Brouillon annulé"
        await message.answer(f"{status}\n{text}")


def valid_request_id(value: str) -> bool:
    return len(value) == 32 and all(character in "0123456789abcdef" for character in value)


@router.message(Command("create_ticket", "approve", "cancel"))
async def draft_ticket(message: Message, command: CommandObject):
    user_id = message.from_user.id
    args = (command.args or "").strip()
    try:
        if command.command == "create_ticket":
            fields = [field.strip() for field in args.split("|", 2)]
            if len(fields) == 1 and fields[0] and user_id in last_answers:
                fields += [f"Contrôle de {fields[0].upper()}", last_answers[user_id]]
            if len(fields) != 3 or not all(fields):
                await message.answer("Utilisez /create_ticket MX-10 | objet | description.")
                return
            draft = await request(user_id, "POST", "/tickets", json=dict(zip(
                ("equipment_id", "title", "description"), (fields[0].upper(), *fields[1:]), strict=True,
            )))
        elif valid_request_id(args):
            if command.command == "cancel":
                draft = await request(user_id, "POST", f"/tickets/{args}/cancel")
            else:
                draft = await request(user_id, "GET", f"/tickets/{args}")
        else:
            await message.answer("Fournissez la référence du brouillon.")
            return
        await display_draft(message, draft)
    except BotAPIError as error:
        await message.answer(str(error))


@router.callback_query(F.message.chat.type == "private", F.data.regexp(r"^(approve|cancel):[a-f0-9]{32}$"))
async def decide(callback: CallbackQuery):
    if not isinstance(callback.message, Message):
        await callback.answer("Rouvrez le brouillon avec /approve avant de décider.", show_alert=True)
        return
    decision, request_id = callback.data.split(":")
    await callback.answer()
    try:
        result = await request(callback.from_user.id, "POST", f"/tickets/{request_id}/{decision}")
        await callback.message.edit_reply_markup(reply_markup=None)
        await display_draft(callback.message, result)
    except BotAPIError as error:
        await callback.message.answer(str(error))


async def main():
    dispatcher = Dispatcher()
    dispatcher.include_router(router)
    async with Bot(os.environ["TELEGRAM_BOT_TOKEN"]) as bot:
        await dispatcher.start_polling(bot, tasks_concurrency_limit=4)


if __name__ == "__main__":
    asyncio.run(main())
