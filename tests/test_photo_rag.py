import unittest
from io import BytesIO
from unittest.mock import patch

from llama_index.core.schema import TextNode
from PIL import Image

from scripts.photo import PhotoObservation
from scripts.photo_rag import Passage, PhotoDraft, answer_about_photo, fuse_passages


def node(identifier, page):
    return TextNode(id_=identifier, text="The steady orange STATUS light indicates a filter inspection.",
                    metadata={"document": "manual.pdf", "page": page})


class PhotoRagTests(unittest.TestCase):
    def test_text_and_visual_rankings_are_fused_without_duplicate_passages(self):
        a, b = node("a", 1), node("b", 2)
        results = fuse_passages([[a, b], [b, a]], [1])
        self.assertEqual([item.node.node_id for item in results], ["a", "b"])

    @patch("scripts.photo_rag.retrieve_photo_passages")
    @patch("scripts.photo_rag.observe_photo")
    @patch("scripts.photo_rag.has_visible_detail", return_value=True)
    def test_unclear_photo_prompts_for_clarification_before_retrieval(self, _, observe, retrieve):
        observe.return_value = PhotoObservation(description="Photo floue", labels=[],
                                                target_visibility="uncertain",
                                                clarification="Quel voyant est allumé ?")
        response = answer_about_photo("Quel est ce voyant ?", b"photo", "manual.pdf")
        self.assertEqual(response["status"], "clarify")
        self.assertEqual(response["sources"], [])
        retrieve.assert_not_called()

    @patch("scripts.photo_rag.structured_chat")
    @patch("scripts.photo_rag.retrieve_photo_passages")
    @patch("scripts.photo_rag.observe_photo")
    @patch("scripts.photo_rag.has_visible_detail", return_value=True)
    def test_answer_uses_only_citations_to_retrieved_pages(self, _, observe, retrieve, chat):
        observe.return_value = PhotoObservation(description="Voyant orange", labels=["STATUS"],
                                                target_visibility="visible", clarification="")
        retrieve.return_value = [Passage(node("a", 1), 0.1)]
        chat.return_value = PhotoDraft(status="answered", answer="Le filtre doit être inspecté.",
                                      citations=["S1"], uncertainty="")
        response = answer_about_photo("Que signifie ce voyant orange ?", b"photo", "manual.pdf")
        self.assertEqual(response["sources"][0]["page"], 1)
        chat.return_value.citations = ["S3"]
        with self.assertRaisesRegex(RuntimeError, "inconnues"):
            answer_about_photo("Que signifie ce voyant orange ?", b"photo", "manual.pdf")

    @patch("scripts.photo_rag.observe_photo")
    def test_blank_jpeg_cannot_inherit_a_detail_from_the_question(self, observe):
        with BytesIO() as buffer:
            Image.new("RGB", (128, 128), "gray").save(buffer, format="JPEG")
            response = answer_about_photo("Que signifie ce voyant orange ?", buffer.getvalue(), "manual.pdf")
        self.assertEqual(response["status"], "clarify")
        self.assertEqual(response["sources"], [])
        observe.assert_not_called()
