import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from PIL import Image

APP = Path(__file__).resolve().parents[1] / "app.py"


class AppTests(unittest.TestCase):
    @patch("scripts.library.list_documents", return_value=[])
    def test_empty_library_offers_upload_and_disables_questions(self, _):
        app = AppTest.from_file(APP, default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertTrue(app.chat_input[0].disabled)
        self.assertTrue(app.button[0].disabled)

    @patch("scripts.library.source_pdf", return_value=None)
    @patch("scripts.library.list_documents", return_value=[
        {"document": "manual.pdf", "display_name": "Manual", "passages": 3, "descriptions": 1},
        {"document": "other.pdf", "display_name": "Other manual", "passages": 2, "descriptions": 0},
    ])
    @patch("scripts.agent.answer_with_agent")
    def test_chat_displays_sources_and_switching_pdf_clears_history(self, answer, *_):
        answer.return_value = {
            "answer": "Inspecter le filtre [S1].",
            "sources": [{"id": "S1", "document": "manual.pdf", "page": 1,
                         "source_type": "pdf_text", "text": "Inspect the filter.", "image_path": None}],
            "trace": [{"tool": "search_passages", "query": "filter", "results": 1}],
        }
        app = AppTest.from_file(APP, default_timeout=30).run()
        app.chat_input[0].set_value("Que signifie le voyant ?").run()
        self.assertFalse(app.exception)
        self.assertIn("[S1]", app.session_state["messages"][-1]["content"])
        self.assertEqual(answer.call_args.kwargs["document"], "manual.pdf")
        self.assertEqual(answer.call_args.kwargs["history"], [])
        app.selectbox[0].select("other.pdf").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["messages"], [])

    @patch("scripts.library.source_pdf", return_value=None)
    @patch("scripts.library.list_documents", return_value=[
        {"document": "manual.pdf", "display_name": "Manual", "passages": 3, "descriptions": 1},
    ])
    @patch("scripts.photo_rag.answer_about_photo")
    def test_chat_photo_submission_uses_the_selected_manual(self, answer, *_):
        answer.return_value = {"answer": "Précisez le voyant.", "sources": [], "uncertainty": ""}
        with BytesIO() as buffer:
            Image.new("RGB", (32, 32), "white").save(buffer, format="PNG")
            content = buffer.getvalue()

        app = AppTest.from_file(APP, default_timeout=30).run()
        app.chat_input[0].upload("panel.png", content)
        app.chat_input[0].set_value("Quel est ce voyant ?").run()
        self.assertFalse(app.exception)
        question, photo = answer.call_args.args
        self.assertEqual(question, "Quel est ce voyant ?")
        self.assertTrue(photo.startswith(b"\xff\xd8"))
        self.assertEqual(answer.call_args.kwargs["document"], "manual.pdf")
        self.assertEqual(app.session_state["messages"][-1]["content"], "Précisez le voyant.")


if __name__ == "__main__":
    unittest.main()
