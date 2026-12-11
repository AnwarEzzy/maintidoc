import unittest
from unittest.mock import AsyncMock, patch

from aiogram import Bot, Dispatcher
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.methods import SendMessage
from aiogram.types import Update

from scripts.telegram_bot import router


class TelegramTests(unittest.IsolatedAsyncioTestCase):
    async def test_private_photo_reply_and_exact_draft_confirmation(self):
        user = {"id": 231, "is_bot": False, "first_name": "Léa"}
        chat = {"id": 231, "type": "private"}
        identifier = "a" * 32
        draft = {"id": identifier, "equipment_id": "MX-10", "title": "Inspection",
                 "description": "Inspecter le filtre.", "status": "pending"}
        dispatcher = Dispatcher()
        dispatcher.include_router(router)
        self.addCleanup(setattr, router, "_parent_router", None)

        def message(update_id, **content):
            return Update.model_validate({
                "update_id": update_id,
                "message": {"message_id": update_id, "date": 1700000000, "chat": chat, "from": user, **content},
            })

        gateway = AsyncMock(side_effect=[
            {"id": "lea"}, [{"id": "manual.pdf", "name": "Manuel"}],
            {"answer": "Contrôler le filtre [S1]", "sources": [{"id": "S1", "page": 1}]},
            draft, {**draft, "status": "created"},
        ])
        async with Bot("123456:fake-token-for-local-tests") as bot:
            with (
                patch("scripts.telegram_bot.request", gateway),
                patch.object(AiohttpSession, "make_request", new_callable=AsyncMock, return_value=True) as send,
                patch.object(Bot, "download", new_callable=AsyncMock) as download,
            ):
                download.side_effect = lambda photo, destination, timeout: destination.write(b"photo")
                await dispatcher.feed_update(bot, message(1, caption="Que signifie le voyant ?", photo=[
                    {"file_id": "photo", "file_unique_id": "unique", "width": 10, "height": 10},
                ]))
                photo_request = gateway.await_args_list[2]
                self.assertEqual(photo_request.args, (231, "POST", "/ask"))
                self.assertEqual(photo_request.kwargs["json"]["photo_base64"], "cGhvdG8=")
                await dispatcher.feed_update(bot, message(2, text="/create_ticket MX-10"))
                self.assertEqual(gateway.await_args_list[-1].args, (231, "POST", "/tickets"))
                sends = [call.args[1] for call in send.await_args_list if isinstance(call.args[1], SendMessage)]
                self.assertIn("Manuel · p. 1", sends[0].text)
                self.assertIn(draft["description"], sends[1].text)
                callback_data = sends[1].reply_markup.inline_keyboard[0][0].callback_data
                self.assertEqual(callback_data, f"approve:{identifier}")
                callback = Update.model_validate({"update_id": 3, "callback_query": {
                    "id": "callback", "from": user, "chat_instance": "demo", "data": callback_data,
                    "message": {"message_id": 2, "date": 1700000000, "chat": chat, "text": draft["description"]},
                }})
                await dispatcher.feed_update(bot, callback)
                self.assertEqual(gateway.await_args.args, (231, "POST", f"/tickets/{identifier}/approve"))
