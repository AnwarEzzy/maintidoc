import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.library import local_asset, source_pdf


class LibraryTests(unittest.TestCase):
    def test_legacy_pdf_can_be_read_from_mounted_upload_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pdf = root / "data" / "uploads" / "manual.pdf"
            pdf.parent.mkdir(parents=True)
            pdf.write_bytes(b"%PDF-test")
            with patch("scripts.library.ROOT", root), patch("scripts.library.catalog_records", return_value=[]):
                self.assertEqual(source_pdf("manual.pdf"), pdf)

    def test_local_asset_cannot_escape_project(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("scripts.library.ROOT", Path(directory)):
                with self.assertRaises(ValueError):
                    local_asset("../outside.pdf")


if __name__ == "__main__":
    unittest.main()
